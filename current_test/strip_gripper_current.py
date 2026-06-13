#!/usr/bin/env python
"""Make a copy of a LeRobotDataset with `gripper.current` removed.

Source dataset must have `observation.state` of shape (7,) where the last
channel is `gripper.current`. Output dataset has `observation.state` of
shape (6,) — pose only. Videos are copied byte-for-byte (no re-encoding).

Usage:
    python current_test/strip_gripper_current.py \
        --src ~/.cache/huggingface/lerobot/ShuHung/record-current-BlueTube \
        --dst ~/.cache/huggingface/lerobot/ShuHung/record-current-BlueTube_nocurrent
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FEATURE = "observation.state"
DROP_NAME = "gripper.current"


def truncate_data_parquet(src: Path, dst: Path, n_keep: int) -> None:
    """Rewrite a data parquet, truncating observation.state to n_keep channels."""
    table = pq.read_table(src)
    arr = np.array(table[FEATURE].to_pylist(), dtype=np.float32)
    if arr.shape[1] <= n_keep:
        raise ValueError(f"{src}: observation.state has {arr.shape[1]} channels, expected > {n_keep}")
    truncated = arr[:, :n_keep].copy()
    flat = pa.array(truncated.reshape(-1))
    new_col = pa.FixedSizeListArray.from_arrays(flat, n_keep)

    idx = table.schema.get_field_index(FEATURE)
    new_field = pa.field(FEATURE, pa.list_(pa.float32(), n_keep))
    new_table = table.set_column(idx, new_field, new_col)
    # Drop stale HuggingFace schema metadata (info.json is the source of truth at load time).
    new_table = new_table.replace_schema_metadata(None)

    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, dst)


def truncate_episode_stats_parquet(src: Path, dst: Path, n_keep: int) -> None:
    """Rewrite an episodes meta parquet, truncating per-episode stats for observation.state."""
    table = pq.read_table(src)
    prefix = f"stats/{FEATURE}/"
    columns = {}
    for name in table.column_names:
        col = table[name]
        if not name.startswith(prefix):
            columns[name] = col
            continue
        # Each row is a list; only truncate if length matches the channel dim.
        truncated_rows = []
        for row in col.to_pylist():
            if row is None:
                truncated_rows.append(row)
            elif isinstance(row, list) and len(row) > n_keep:
                truncated_rows.append(row[:n_keep])
            else:
                truncated_rows.append(row)
        columns[name] = pa.array(truncated_rows, type=col.type)

    new_table = pa.table(columns)
    new_table = new_table.replace_schema_metadata(None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, dst)


def patch_info_json(path: Path, n_keep: int) -> None:
    info = json.loads(path.read_text())
    feat = info["features"][FEATURE]
    if feat["shape"] != [n_keep + 1] or feat["names"][-1] != DROP_NAME:
        raise ValueError(
            f"{path}: expected shape [{n_keep + 1}] with last name '{DROP_NAME}', "
            f"got shape {feat['shape']} names {feat['names']}"
        )
    feat["shape"] = [n_keep]
    feat["names"] = feat["names"][:n_keep]
    path.write_text(json.dumps(info, indent=4))


def patch_stats_json(path: Path, n_keep: int) -> None:
    stats = json.loads(path.read_text())
    if FEATURE not in stats:
        return
    for stat_name, values in stats[FEATURE].items():
        if isinstance(values, list) and len(values) > n_keep:
            stats[FEATURE][stat_name] = values[:n_keep]
    path.write_text(json.dumps(stats, indent=4))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True, help="Source dataset root")
    parser.add_argument("--dst", type=Path, required=True, help="Destination dataset root")
    parser.add_argument(
        "--n-keep",
        type=int,
        default=6,
        help="Number of leading channels to keep in observation.state (default 6: 6 motor positions)",
    )
    args = parser.parse_args()

    src: Path = args.src.expanduser().resolve()
    dst: Path = args.dst.expanduser().resolve()
    if not src.is_dir():
        raise SystemExit(f"src not found: {src}")
    if dst.exists():
        raise SystemExit(f"dst already exists: {dst}")

    print(f"Copying directory tree {src} -> {dst}")
    # Copy meta + videos as-is; data parquets will be overwritten below.
    shutil.copytree(src, dst)

    print("Patching meta/info.json")
    patch_info_json(dst / "meta" / "info.json", args.n_keep)

    stats_json = dst / "meta" / "stats.json"
    if stats_json.exists():
        print("Patching meta/stats.json")
        patch_stats_json(stats_json, args.n_keep)

    episodes_dir = dst / "meta" / "episodes"
    if episodes_dir.is_dir():
        for ep_parquet in sorted(episodes_dir.rglob("*.parquet")):
            print(f"Truncating episode stats: {ep_parquet.relative_to(dst)}")
            truncate_episode_stats_parquet(ep_parquet, ep_parquet, args.n_keep)

    data_dir = dst / "data"
    parquets = sorted(data_dir.rglob("*.parquet"))
    for i, p in enumerate(parquets, 1):
        print(f"[{i}/{len(parquets)}] Truncating data: {p.relative_to(dst)}")
        truncate_data_parquet(p, p, args.n_keep)

    print(f"Done. New dataset at: {dst}")


if __name__ == "__main__":
    main()
