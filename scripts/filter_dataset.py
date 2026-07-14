#!/usr/bin/env python
"""CLI: produce a current-filtered copy of a LeRobotDataset + recompute stats.

Example:
    python scripts/filter_dataset.py \
        --repo-id user/record-current-wrench \
        --output-repo-id user/record-current-wrench_filtcur \
        --current-dim 6 --t-jump 1.5 --m-confirm 5

原始資料集保持不動;輸出為新副本(預設 <repo-id>_filtcur),並重算 observation.state stats。
"""

import argparse
import logging

from current_filter.config import CURRENT_DIM, M_CONFIRM, T_JUMP
from current_filter.dataset_rewrite import rewrite_dataset_current


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", required=True, help="原始資料集 repo_id")
    parser.add_argument("--output-repo-id", default=None, help="輸出 repo_id(預設 <repo-id>_filtcur)")
    parser.add_argument("--current-dim", type=int, default=CURRENT_DIM, help="電流通道索引(預設 6)")
    parser.add_argument("--t-jump", type=float, default=T_JUMP, help="跳變閾值(預設 1.5)")
    parser.add_argument("--m-confirm", type=int, default=M_CONFIRM, help="持續確認幀數(預設 5)")
    parser.add_argument("--src-root", default=None, help="原始資料集根目錄(預設 HF_LEROBOT_HOME 下)")
    parser.add_argument("--output-root", default=None, help="輸出根目錄(預設 HF_LEROBOT_HOME 下)")
    parser.add_argument("--overwrite", action="store_true", help="輸出目錄已存在時覆蓋")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = rewrite_dataset_current(
        repo_id=args.repo_id,
        output_repo_id=args.output_repo_id,
        current_dim=args.current_dim,
        t_jump=args.t_jump,
        m_confirm=args.m_confirm,
        src_root=args.src_root,
        output_root=args.output_root,
        overwrite=args.overwrite,
    )
    print(f"\nFiltered dataset written to: {out}")


if __name__ == "__main__":
    main()
