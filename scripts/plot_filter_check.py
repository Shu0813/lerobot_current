#!/usr/bin/env python
"""Signal-level verification of the current filter (spec section 5.1).

對原始資料集即時套用濾波(不需先產生副本),畫「原始電流 vs 濾波後電流」疊圖,
並印出兩個量化指標:
  * 抖動消除率:相鄰幀 |Δ|==1 的轉換次數,濾波前 vs 後(預期大幅下降)。
  * 峰值保留率:scipy.signal.find_peaks(prominence>=2) 在原始訊號上找峰,
    檢查每個峰在濾波後同一幀是否仍達相同峰值(預期 100%)。

Example:
    python scripts/plot_filter_check.py --repo-id user/record-current-wrench \
        --num-episodes 5 --out-dir current_test/filter_check
"""

import argparse
import logging
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from current_filter.config import CURRENT_DIM, M_CONFIRM, T_JUMP
from current_filter.dataset_rewrite import _contiguous_runs, _state_matrix
from current_filter.filter import filter_offline


def _load_per_episode_current(root: Path, current_dim: int) -> dict[int, np.ndarray]:
    import pyarrow.parquet as pq

    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    tables = [pq.read_table(p) for p in data_files]
    states = np.concatenate([_state_matrix(t) for t in tables], axis=0)
    ep_index = np.concatenate([t.column("episode_index").to_numpy() for t in tables])
    out: dict[int, np.ndarray] = {}
    for s, e, ep_id in _contiguous_runs(ep_index):
        out[int(ep_id)] = states[s:e, current_dim].astype(np.float32)
    return out


def _jitter_transitions(x: np.ndarray) -> int:
    """Number of adjacent-frame transitions with |Δ| == 1."""
    return int(np.sum(np.abs(np.diff(x)) == 1))


def _peak_preservation(raw: np.ndarray, filt: np.ndarray) -> tuple[int, int]:
    """(#peaks preserved at same frame & value, #peaks found) using prominence>=2."""
    try:
        from scipy.signal import find_peaks
    except ImportError:
        return (0, 0)
    peaks, _ = find_peaks(raw, prominence=2)
    preserved = int(np.sum(filt[peaks] == raw[peaks])) if len(peaks) else 0
    return preserved, len(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--current-dim", type=int, default=CURRENT_DIM)
    parser.add_argument("--t-jump", type=float, default=T_JUMP)
    parser.add_argument("--m-confirm", type=int, default=M_CONFIRM)
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--src-root", default=None)
    parser.add_argument("--out-dir", default="current_test/filter_check")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    src = LeRobotDataset(args.repo_id, root=args.src_root)
    per_ep_raw = _load_per_episode_current(src.root, args.current_dim)

    # ---- 量化指標(全 episode 彙總) ----
    jit_before = jit_after = 0
    peaks_preserved = peaks_total = 0
    per_ep_filt: dict[int, np.ndarray] = {}
    for ep_id, raw in per_ep_raw.items():
        filt = filter_offline(raw, args.t_jump, args.m_confirm)
        per_ep_filt[ep_id] = filt
        jit_before += _jitter_transitions(raw)
        jit_after += _jitter_transitions(filt)
        p, t = _peak_preservation(raw, filt)
        peaks_preserved += p
        peaks_total += t

    print("\n==== 量化指標(全 %d episodes) ====" % len(per_ep_raw))
    reduction = (1 - jit_after / jit_before) * 100 if jit_before else float("nan")
    print(f"抖動轉換 |Δ|==1 : before={jit_before}  after={jit_after}  下降 {reduction:.1f}%")
    if peaks_total:
        print(f"峰值保留率 (prominence>=2): {peaks_preserved}/{peaks_total} "
              f"= {100 * peaks_preserved / peaks_total:.1f}%")
    else:
        print("峰值保留率: 未找到 prominence>=2 的峰(或未安裝 scipy)")

    # ---- 疊圖 ----
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib 未安裝,跳過疊圖)")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(list(per_ep_raw.keys()),
                               size=min(args.num_episodes, len(per_ep_raw)), replace=False))
    for ep_id in chosen:
        raw, filt = per_ep_raw[ep_id], per_ep_filt[ep_id]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(raw, color="0.6", lw=1.0, label="raw current")
        ax.plot(filt, color="C3", lw=1.2, label="filtered")
        ax.set_title(f"{args.repo_id}  ep {ep_id}  (T_JUMP={args.t_jump}, M_CONFIRM={args.m_confirm})")
        ax.set_xlabel("frame")
        ax.set_ylabel("gripper current")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fpath = out_dir / f"ep_{ep_id:04d}.png"
        fig.savefig(fpath, dpi=120)
        plt.close(fig)
        print(f"saved {fpath}")


if __name__ == "__main__":
    main()
