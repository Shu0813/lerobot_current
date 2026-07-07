#!/usr/bin/env python
"""Phase-conditional offline MSE: `act_filtcur` vs `act_current_wrench` (100k).

兩顆模型同架構(ACT, 7 維 state = 6 關節 + gripper.current),差別只在訓練時
電流通道有沒有過濾。本腳本做「各自配對輸入」的公平對比:

  - act_filtcur     ← 餵 *過濾後* 電流(record-current-wrench-sample-filtcur)
  - act_current_wrench ← 餵 *原始* 電流(record-current-wrench-sample)

兩個資料集是同 30 episodes / 24902 frames、同一 task,逐幀對齊,動作 / 關節 /
影像完全相同,只有 observation.state[6](gripper.current)不同。因此:
  - 影像 / 動作 / 相位切分只解碼/讀取一次(raw 資料集)。
  - filtered 電流直接從 filtcur 資料集的 hf_dataset 讀取(不重複解碼影片)。

每幀流程(對每顆模型各自):
    raw_obs(top/wrist/side 影像 + 7 維 state + task)
        -> policy preprocessor(各自的 normalizer stats)
        -> policy.select_action
        -> policy postprocessor(unnormalize)
    與 ground-truth action 比 MSE。

相位切分沿用 phase_a_offline_mse 的 gripper-position 法(pre/grip/post,
再細分 grip_onset/hold/release),因為 gripper_pos 兩資料集相同。

輸出(--output-dir):
    phase_a_mse.csv      — 逐幀 MSE + metadata(mse_filt / mse_wrench ...)
    phase_a_summary.txt  — 相位別 Wilcoxon 檢定
    fig_phase_mse.png    — 粗相位 boxplot
    fig_sub_phase_mse.png— 細相位 boxplot

CSV/summary 慣例: 「filt」= act_filtcur(過濾電流),「wrench」= act_current_wrench
(原始電流)。Δ%% = (MSE_wrench - MSE_filt) / MSE_wrench * 100,正值代表 filtcur 較低
(較好)。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

# 沿用既有 phase_a 腳本的相位切分 / policy 載入 / obs 建構工具,避免重複實作。
from phase_a_offline_mse import (
    ACTION_GRIPPER_POS_DIM,
    DATASET_IMAGE_KEYS,
    classify_phases_gripper_motion,
    gather_episode_frames,
    load_policy,
    subdivide_grip_phase,
)

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CURRENT_DIM = 6  # observation.state[6] = gripper.current

log = logging.getLogger("phase_a_filtcur")


def read_column_matrix(ds: LeRobotDataset, key: str) -> np.ndarray:
    """從 hf_dataset 取得整個數值欄位矩陣 [N, D](不解碼影片)。"""
    col = ds.hf_dataset[key]
    if hasattr(col, "to_pylist"):
        col = col.to_pylist()
    return np.asarray(col, dtype=np.float32)


def build_obs_from(images: dict, state_7: np.ndarray, state_dim: int,
                   task_str: str, include_task: bool) -> dict:
    """用共用影像 + 指定 7 維 state(切到 state_dim)組一個 raw observation。"""
    state = torch.from_numpy(state_7[:state_dim].astype(np.float32)).unsqueeze(0)
    obs: dict = {"observation.state": state}
    if include_task:
        obs["task"] = task_str
    obs.update(images)
    return obs


def extract_images(sample: dict) -> dict:
    """從一個 dataset frame 取出三路影像,補上 batch 維。影像兩資料集相同,只取一次。"""
    images = {}
    for k in DATASET_IMAGE_KEYS:
        v = sample[k].float()
        if v.dim() == 3:  # [C,H,W] -> [1,C,H,W]
            v = v.unsqueeze(0)
        images[k] = v
    return images


def run_episode(
    ds_raw: LeRobotDataset,
    ep_idx: int,
    raw_state_all: np.ndarray,
    filt_state_all: np.ndarray,
    action_all: np.ndarray,
    policy_filt, pre_filt, post_filt, sd_filt, nt_filt,
    policy_wrench, pre_wrench, post_wrench, sd_wrench, nt_wrench,
    task_filter_substr: str | None,
    subdivide_grip: bool = True,
    onset_window: int = 8,
) -> list[dict] | None:
    frame_indices = gather_episode_frames(ds_raw, ep_idx)
    if not frame_indices:
        return None

    task_str = ds_raw[frame_indices[0]]["task"]  # 單幀解碼,只為取 task 字串
    if task_filter_substr and task_filter_substr not in task_str:
        log.info("ep %d skipped (task=%r doesn't match filter)", ep_idx, task_str)
        return None

    # state / action 從 hf_dataset 直接取(不解碼影片);影片只在第二遍解碼一次。
    fi_arr = np.asarray(frame_indices)
    raw_state_arr = raw_state_all[fi_arr]    # [T,7] 原始電流
    filt_state_arr = filt_state_all[fi_arr]  # [T,7] 過濾電流
    action_arr = action_all[fi_arr]          # [T,6]

    if raw_state_arr.shape[1] < 7:
        log.warning("ep %d state dim %d < 7; skipping", ep_idx, raw_state_arr.shape[1])
        return None

    gripper_pos_state = raw_state_arr[:, 5]
    arm_joints = raw_state_arr[:, 0:5]
    phases, seg_meta = classify_phases_gripper_motion(gripper_pos_state, arm_joints)
    sub_phases = subdivide_grip_phase(phases, onset_window) if subdivide_grip else list(phases)

    log.info("ep %d task=%r T=%d seg=%s (pre=%d grip=%d post=%d)",
             ep_idx, task_str, len(phases), seg_meta,
             phases.count("pre"), phases.count("grip"), phases.count("post"))

    policy_filt.reset()
    policy_wrench.reset()

    rows = []
    for t, fi in enumerate(frame_indices):
        sample = ds_raw[fi]
        images = extract_images(sample)  # 兩顆共用,只解碼一次
        gt_action = action_arr[t]

        obs_filt = build_obs_from(images, filt_state_arr[t], sd_filt, task_str, nt_filt)
        obs_wrench = build_obs_from(images, raw_state_arr[t], sd_wrench, task_str, nt_wrench)

        proc_filt = pre_filt(obs_filt)
        proc_wrench = pre_wrench(obs_wrench)
        with torch.inference_mode():
            a_filt_t = policy_filt.select_action(proc_filt)
            a_wrench_t = policy_wrench.select_action(proc_wrench)
        a_filt = post_filt(a_filt_t).detach().cpu().numpy().reshape(-1)[:6]
        a_wrench = post_wrench(a_wrench_t).detach().cpu().numpy().reshape(-1)[:6]

        gd = ACTION_GRIPPER_POS_DIM
        rows.append({
            "episode": ep_idx,
            "t": t,
            "phase": phases[t],
            "sub_phase": sub_phases[t],
            "task": task_str,
            "current_raw": float(raw_state_arr[t, CURRENT_DIM]),
            "current_filt": float(filt_state_arr[t, CURRENT_DIM]),
            "gripper_pos_state": float(gripper_pos_state[t]),
            "gt_gripper": float(gt_action[gd]),
            "mse_filt": float(np.mean((a_filt - gt_action) ** 2)),
            "mse_wrench": float(np.mean((a_wrench - gt_action) ** 2)),
            "gripper_err_filt": float(abs(a_filt[gd] - gt_action[gd])),
            "gripper_err_wrench": float(abs(a_wrench[gd] - gt_action[gd])),
        })
    return rows


def append_phase_stats(df: pd.DataFrame, col: str, phase_order: list[str],
                       lines: list[str]) -> None:
    """相位別 Wilcoxon:整體 action MSE(filt vs wrench)+ gripper 通道誤差。"""
    for phase in phase_order:
        sub = df[df[col] == phase]
        if len(sub) < 5:
            lines.append(f"{phase:14s}: n={len(sub)} (too few; skipping)")
            continue
        try:
            stat, p = wilcoxon(sub["mse_filt"], sub["mse_wrench"])
        except ValueError as e:
            lines.append(f"{phase:14s}: wilcoxon failed ({e})")
            continue
        mf, mw = sub["mse_filt"].mean(), sub["mse_wrench"].mean()
        delta = (mw - mf) / mw * 100 if mw > 0 else float("nan")
        lines.append(
            f"{phase:14s}: n={len(sub):6d}  MSE_filt={mf:.5f}  MSE_wrench={mw:.5f}  "
            f"Δ={delta:+.1f}%  W={stat:.1f}  p={p:.4e}"
        )
    lines.append("")
    lines.append(f"  gripper-channel only ({col}):")
    for phase in phase_order:
        sub = df[df[col] == phase]
        if len(sub) < 5:
            continue
        try:
            _, p = wilcoxon(sub["gripper_err_filt"], sub["gripper_err_wrench"])
        except ValueError:
            p = float("nan")
        lines.append(
            f"  {phase:14s}: |err_filt|={sub['gripper_err_filt'].mean():.4f}  "
            f"|err_wrench|={sub['gripper_err_wrench'].mean():.4f}  p={p:.4e}"
        )


def compute_stats_and_plots(df: pd.DataFrame, out_dir: Path) -> str:
    lines: list[str] = []
    lines.append("filt   = act_filtcur (過濾電流輸入)")
    lines.append("wrench = act_current_wrench (原始電流輸入)")
    lines.append("Δ% = (MSE_wrench - MSE_filt)/MSE_wrench*100  → 正值代表 filtcur 較低(較好)")
    lines.append("=" * 64)
    lines.append("Coarse phases (pre / grip / post)")
    lines.append("=" * 64)
    append_phase_stats(df, "phase", ["pre", "grip", "post"], lines)

    if "sub_phase" in df.columns:
        lines.append("")
        lines.append("=" * 64)
        lines.append("Fine sub-phases (pre / grip_onset / grip_hold / grip_release / post)")
        lines.append("=" * 64)
        append_phase_stats(
            df, "sub_phase",
            ["pre", "grip_onset", "grip_hold", "grip_release", "post"], lines)

    total = len(df)
    lines.append("")
    lines.append(f"Overall: MSE_filt={df['mse_filt'].mean():.5f}  "
                 f"MSE_wrench={df['mse_wrench'].mean():.5f}  n={total}")
    lines.append("Phase frame distribution:")
    for phase, count in df["phase"].value_counts().items():
        lines.append(f"  {phase:14s}: {count:6d} ({100*count/total:5.1f}%)")

    summary = "\n".join(lines)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        label_map = {"mse_filt": "act_filtcur (filtered)",
                     "mse_wrench": "act_current_wrench (raw)"}

        df_melt = df.melt(id_vars=["phase"], value_vars=["mse_filt", "mse_wrench"],
                          var_name="model", value_name="mse")
        df_melt["model"] = df_melt["model"].map(label_map)
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df_melt, x="phase", y="mse", hue="model",
                    order=["pre", "grip", "post"])
        plt.yscale("log")
        plt.ylabel("Action MSE (log scale)")
        plt.title("Phase-conditional MSE: act_filtcur vs act_current_wrench (100k)")
        plt.tight_layout()
        plt.savefig(out_dir / "fig_phase_mse.png", dpi=200, bbox_inches="tight")
        plt.close()

        if "sub_phase" in df.columns:
            df_sub = df.melt(id_vars=["sub_phase"], value_vars=["mse_filt", "mse_wrench"],
                             var_name="model", value_name="mse")
            df_sub["model"] = df_sub["model"].map(label_map)
            plt.figure(figsize=(10, 5))
            sns.boxplot(data=df_sub, x="sub_phase", y="mse", hue="model",
                        order=["pre", "grip_onset", "grip_hold", "grip_release", "post"])
            plt.yscale("log")
            plt.ylabel("Action MSE (log scale)")
            plt.title("Sub-phase MSE: act_filtcur vs act_current_wrench (100k)")
            plt.tight_layout()
            plt.savefig(out_dir / "fig_sub_phase_mse.png", dpi=200, bbox_inches="tight")
            plt.close()
    except ImportError as e:
        log.warning("plotting skipped: %s", e)

    return summary


def parse_args() -> argparse.Namespace:
    repo_root = Path("/home/user/lerobot")
    cache = Path("/home/user/.cache/huggingface/lerobot/user")
    p = argparse.ArgumentParser(description="act_filtcur vs act_current_wrench offline MSE.")
    p.add_argument("--checkpoint-filtcur", type=Path,
                   default=repo_root / "vla_models/act_filtcur/100000/pretrained_model")
    p.add_argument("--checkpoint-wrench", type=Path,
                   default=repo_root / "vla_models/act_current_wrench/checkpoints/100000/pretrained_model")
    p.add_argument("--repo-id-raw", default="user/record-current-wrench-sample")
    p.add_argument("--root-raw", type=Path, default=cache / "record-current-wrench-sample")
    p.add_argument("--repo-id-filt", default="user/record-current-wrench-sample-filtcur")
    p.add_argument("--root-filt", type=Path, default=cache / "record-current-wrench-sample-filtcur")
    p.add_argument("--episodes", type=int, nargs="*", default=None)
    p.add_argument("--num-episodes", type=int, default=30)
    p.add_argument("--task-filter", default="Pick up",
                   help="只取 task 字串含此子字串的 episodes(空字串停用)。")
    p.add_argument("--output-dir", type=Path,
                   default=repo_root / "current_test/phase_a_results_filtcur_vs_wrench_100k")
    p.add_argument("--smoke", action="store_true", help="快速驗證:只跑 2 episodes。")
    p.add_argument("--no-subdivide-grip", action="store_true")
    p.add_argument("--onset-window", type=int, default=8)
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        stream=sys.stdout, force=True)  # force: 蓋掉 lerobot 預設 handler
    args = parse_args()
    if args.smoke:
        args.num_episodes = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s", device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log.info("loading raw dataset %s", args.root_raw)
    ds_raw = LeRobotDataset(repo_id=args.repo_id_raw, root=args.root_raw)
    log.info("loading filtered dataset %s", args.root_filt)
    ds_filt = LeRobotDataset(repo_id=args.repo_id_filt, root=args.root_filt)
    if ds_raw.num_frames != ds_filt.num_frames:
        log.error("frame count mismatch raw=%d filt=%d; datasets not aligned",
                  ds_raw.num_frames, ds_filt.num_frames)
        return 2
    raw_state_all = read_column_matrix(ds_raw, "observation.state")    # [N,7] 原始電流
    filt_state_all = read_column_matrix(ds_filt, "observation.state")  # [N,7] 過濾電流
    action_all = read_column_matrix(ds_raw, "action")                  # [N,6]
    log.info("datasets aligned: %d frames, %d episodes", ds_raw.num_frames,
             ds_raw.meta.total_episodes)

    log.info("loading act_filtcur from %s", args.checkpoint_filtcur)
    pol_f, pre_f, post_f, sd_f, nt_f = load_policy(args.checkpoint_filtcur, device)
    log.info("loading act_current_wrench from %s", args.checkpoint_wrench)
    pol_w, pre_w, post_w, sd_w, nt_w = load_policy(args.checkpoint_wrench, device)
    if sd_f is None or sd_w is None:
        log.error("could not infer state dim from normalizer; aborting")
        return 2
    if sd_f != 7 or sd_w != 7:
        log.warning("expected both state dims = 7; got filt=%s wrench=%s", sd_f, sd_w)

    task_filter = args.task_filter if args.task_filter.strip() else None
    if args.episodes:
        ep_list = args.episodes
    else:
        ep_list = list(range(min(args.num_episodes, ds_raw.meta.total_episodes)))
    log.info("processing %d episodes (task filter=%r): %s",
             len(ep_list), task_filter, ep_list)

    all_rows: list[dict] = []
    for ep_idx in ep_list:
        rows = run_episode(
            ds_raw, ep_idx, raw_state_all, filt_state_all, action_all,
            pol_f, pre_f, post_f, sd_f, nt_f,
            pol_w, pre_w, post_w, sd_w, nt_w,
            task_filter,
            subdivide_grip=not args.no_subdivide_grip,
            onset_window=args.onset_window,
        )
        if rows:
            all_rows.extend(rows)

    if not all_rows:
        log.error("no frames processed; check --task-filter or dataset")
        return 1

    df = pd.DataFrame(all_rows)
    csv_path = args.output_dir / "phase_a_mse.csv"
    df.to_csv(csv_path, index=False)
    log.info("wrote %s (%d rows)", csv_path, len(df))

    summary = compute_stats_and_plots(df, args.output_dir)
    (args.output_dir / "phase_a_summary.txt").write_text(summary + "\n")
    log.info("\n--- summary ---\n%s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
