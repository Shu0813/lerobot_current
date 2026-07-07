"""Offline rewrite of a LeRobotDataset's gripper-current channel.

把 ``observation.state[:, CURRENT_DIM]`` 以 **episode 為單位** 套用 :func:`filter_offline`,
寫出一份新的資料集副本(原始資料集保持不動),並**重算 observation.state 的 statistics**。

設計原則(對應 spec 第 3.2 / 第 6 節 checklist):
  * 逐 episode 濾波、episode 邊界重置,絕不跨 episode 連續濾波。
  * 只動電流維度,其餘 state 維度與 action / 影像 / 其它 metadata 一律保持原樣。
  * 重算 stats:濾波後電流通道分布改變(抖動消失 → std 變小),沿用舊 stats 會做錯誤標準化。
  * 不修改 lerobot 任何原始檔案:只讀取其 public API + 直接操作 parquet 副本。

注意:這份模組只負責「重寫資料」,不做任何向量化版本的濾波——濾波永遠經由
``current_filter.filter`` 的同一份 ``step()``,保證與推論端 bit-level 一致。
"""

import logging
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import (
    DATA_DIR,
    EPISODES_DIR,
    load_stats,
    write_stats,
)
from lerobot.utils.constants import HF_LEROBOT_HOME

from current_filter.config import CURRENT_DIM, M_CONFIRM, T_JUMP
from current_filter.filter import filter_offline

STATE_KEY = "observation.state"


def _state_matrix(table: pa.Table) -> np.ndarray:
    """Extract observation.state as a contiguous (T, D) float32 array."""
    col = table.column(STATE_KEY)
    arr = np.asarray(col.combine_chunks().to_numpy(zero_copy_only=False).tolist(), dtype=np.float32)
    return arr.reshape(len(table), -1)


def _contiguous_runs(values: np.ndarray):
    """Yield (start, end, value) for each maximal run of equal consecutive values."""
    if len(values) == 0:
        return
    change = np.flatnonzero(np.diff(values)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(values)]])
    for s, e in zip(starts, ends):
        yield int(s), int(e), values[s]


def _filter_data_files(
    root: Path,
    features: dict,
    current_dim: int,
    t_jump: float,
    m_confirm: int,
) -> dict[int, np.ndarray]:
    """Rewrite every data parquet in-place under ``root`` and return per-episode states.

    所有 data parquet 依 chunk/file 排序串接成單一全域序列(以 ``index`` 欄驗證連續),
    這樣即使某個 episode 跨越多個 parquet 檔,也能正確地以 episode 為單位濾波並重置。
    濾波後再依各檔原本的列數切回、保留原 schema 寫回。

    Returns:
        episode_index -> 濾波後該 episode 的 (T, D) state 陣列,供之後重算 stats。
    """
    data_files = sorted((root / DATA_DIR).glob("chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No data parquet files found under {root / DATA_DIR}")

    tables = [pq.read_table(p) for p in data_files]
    lengths = [t.num_rows for t in tables]
    state_type = tables[0].schema.field(STATE_KEY).type

    states = np.concatenate([_state_matrix(t) for t in tables], axis=0)
    ep_index = np.concatenate([t.column("episode_index").to_numpy() for t in tables])
    glob_index = np.concatenate([t.column("index").to_numpy() for t in tables])

    # 確認串接順序 == 全域 frame 順序;否則 episode 邊界判定會錯。
    if not np.array_equal(glob_index, np.arange(glob_index[0], glob_index[0] + len(glob_index))):
        raise RuntimeError(
            "Concatenated data files are not in contiguous global-index order; "
            "cannot guarantee correct per-episode boundaries."
        )

    # 逐 episode(= ep_index 的連續 run)濾波電流通道。
    per_episode: dict[int, np.ndarray] = {}
    for start, end, ep_id in _contiguous_runs(ep_index):
        states[start:end, current_dim] = filter_offline(
            states[start:end, current_dim], t_jump, m_confirm
        )
        per_episode[int(ep_id)] = states[start:end].copy()

    # 依原本各檔列數切回並保留 schema 寫回。
    offset = 0
    for path, table, n in zip(data_files, tables, lengths):
        seg = states[offset : offset + n]
        offset += n
        new_col = pa.array(seg.tolist(), type=state_type)
        idx = table.schema.get_field_index(STATE_KEY)
        new_table = table.set_column(idx, table.schema.field(idx), new_col)
        pq.write_table(new_table, path)

    logging.info("Filtered current channel in %d data file(s), %d episode(s).",
                 len(data_files), len(per_episode))
    return per_episode


def _recompute_state_stats(
    root: Path,
    features: dict,
    per_episode_states: dict[int, np.ndarray],
) -> None:
    """Recompute observation.state stats (per-episode metadata + aggregate stats.json).

    只重算 ``observation.state``;其餘 feature(影像 / action 等)的 stats 完全沿用,
    既正確(它們沒被改動)又避免重新取樣影片的高昂成本。
    """
    state_features = {STATE_KEY: features[STATE_KEY]}

    # 1) 逐 episode 重算 observation.state stats。
    ep_stats: dict[int, dict] = {}
    for ep_id, state_arr in per_episode_states.items():
        ep_stats[ep_id] = compute_episode_stats({STATE_KEY: state_arr}, state_features)[STATE_KEY]

    # 2) 覆寫 episodes metadata parquet 中 stats/observation.state/* 欄位。
    ep_meta_files = sorted((root / EPISODES_DIR).glob("chunk-*/file-*.parquet"))
    if not ep_meta_files:
        raise FileNotFoundError(f"No episodes metadata parquet found under {root / EPISODES_DIR}")

    for path in ep_meta_files:
        table = pq.read_table(path)
        ep_ids = table.column("episode_index").to_pylist()
        new_table = table
        for stat_name in ep_stats[ep_ids[0]].keys():
            col_name = f"stats/{STATE_KEY}/{stat_name}"
            if col_name not in new_table.schema.names:
                continue
            col_type = new_table.schema.field(col_name).type
            new_values = [np.asarray(ep_stats[ep]["%s" % stat_name]).reshape(-1).tolist() for ep in ep_ids]
            idx = new_table.schema.get_field_index(col_name)
            new_col = pa.array(new_values, type=col_type)
            new_table = new_table.set_column(idx, new_table.schema.field(idx), new_col)
        pq.write_table(new_table, path)

    # 3) 重算並覆寫 meta/stats.json 中 observation.state 的 aggregate 值(其餘 feature 不動)。
    stats = load_stats(root) or {}
    agg_state = aggregate_stats([{STATE_KEY: s} for s in ep_stats.values()])[STATE_KEY]
    stats[STATE_KEY] = agg_state
    write_stats(stats, root)
    logging.info("Recomputed observation.state stats for %d episode(s).", len(ep_stats))


def rewrite_dataset_current(
    repo_id: str,
    output_repo_id: str | None = None,
    current_dim: int = CURRENT_DIM,
    t_jump: float = T_JUMP,
    m_confirm: int = M_CONFIRM,
    src_root: str | Path | None = None,
    output_root: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Create a current-filtered copy of a LeRobotDataset.

    Args:
        repo_id: 原始資料集 repo_id。
        output_repo_id: 輸出 repo_id(預設 ``<repo_id>_filtcur``)。
        current_dim: 電流通道在 observation.state 的索引(預設 6)。
        t_jump / m_confirm: 濾波參數,必須與推論端一致。
        src_root / output_root: 自訂讀寫根目錄(預設 HF_LEROBOT_HOME 下)。
        overwrite: 輸出目錄已存在時是否覆蓋。

    Returns:
        新資料集的根目錄 Path。
    """
    if output_repo_id is None:
        output_repo_id = f"{repo_id}_filtcur"

    src = LeRobotDataset(repo_id, root=src_root)
    features = src.meta.features

    if STATE_KEY not in features:
        raise KeyError(f"Dataset has no '{STATE_KEY}' feature; nothing to filter.")
    state_dim = features[STATE_KEY]["shape"][0]
    if not (0 <= current_dim < state_dim):
        raise ValueError(f"current_dim={current_dim} out of range for state dim {state_dim}.")

    out_root = Path(output_root) if output_root is not None else HF_LEROBOT_HOME / output_repo_id
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output dir {out_root} already exists. Pass overwrite=True (or --overwrite) to replace."
            )
        shutil.rmtree(out_root)

    logging.info("Copying %s -> %s", src.root, out_root)
    shutil.copytree(src.root, out_root)

    per_episode_states = _filter_data_files(out_root, features, current_dim, t_jump, m_confirm)
    _recompute_state_stats(out_root, features, per_episode_states)

    # Sanity: 新資料集應可被 lerobot 正常載入。
    LeRobotDataset(output_repo_id, root=out_root)
    logging.info("Done. Filtered dataset at %s (current_dim=%d, T_JUMP=%s, M_CONFIRM=%s).",
                 out_root, current_dim, t_jump, m_confirm)
    return out_root
