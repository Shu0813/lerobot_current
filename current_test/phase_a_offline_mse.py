#!/usr/bin/env python
"""Phase A — offline phase-conditional MSE for `model-mix` (with current) vs
`model-mix-nocurrent`.

Implements section 3 of `current_signal_analysis_protocol.md`, adapted to the
SmolVLA policy and the `record-mix` dataset layout actually present on disk:

  - dataset `observation.state` is 7-dim: 6 joint positions + gripper.current
  - dataset action is 6-dim, gripper.pos at index 5
  - cameras are recorded as observation.images.{top,wrist,side} and renamed to
    camera1/camera2/camera3 by the policy preprocessor
  - `model-mix` was trained with 7-dim state (normalizer stats shape (7,))
  - `model-mix-nocurrent` was trained with 6-dim state (stats shape (6,))

Per-frame protocol:
    raw_obs (top/wrist/side images, state, task string)
        -> policy preprocessor (rename + tokenize + normalize)
        -> policy.select_action  (gives one action from the chunk queue)
        -> policy postprocessor  (unnormalize action)

Outputs (under --output-dir):
    phase_a_mse.csv         — per-frame MSE + metadata
    phase_a_summary.txt     — phase-wise Wilcoxon results
    fig_phase_mse.png       — boxplot
    fig_current_vs_t.png    — per-episode current trace with phase shading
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

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

STATE_POS_SLICE = slice(0, 6)
STATE_CURR_SLICE = slice(6, 7)
ACTION_GRIPPER_POS_DIM = 5  # gripper.pos is the 6th action channel

DATASET_IMAGE_KEYS = (
    "observation.images.top",
    "observation.images.wrist",
    "observation.images.side",
)


log = logging.getLogger("phase_a")


def classify_phases(
    currents: np.ndarray,
    contact_threshold: float | None,
    baseline_frac: float = 0.10,
    sigma: float = 3.0,
) -> tuple[list[str], float]:
    """Split an episode into pre / grip / post using gripper.current.

    Threshold = baseline_mean + sigma * baseline_std, computed on the first
    `baseline_frac` of the episode (assumed to be reach phase, no contact).
    """
    abs_curr = np.abs(np.asarray(currents).squeeze())
    if contact_threshold is None:
        n_base = max(1, int(len(abs_curr) * baseline_frac))
        base = abs_curr[:n_base]
        contact_threshold = float(base.mean() + sigma * base.std())
    contact_idx = np.where(abs_curr > contact_threshold)[0]
    if len(contact_idx) == 0:
        return ["pre"] * len(abs_curr), contact_threshold
    first, last = int(contact_idx[0]), int(contact_idx[-1])
    labels = []
    for t in range(len(abs_curr)):
        if t < first:
            labels.append("pre")
        elif t <= last:
            labels.append("grip")
        else:
            labels.append("post")
    return labels, contact_threshold


def classify_phases_gripper_motion(
    gripper_pos: np.ndarray,
    arm_joints: np.ndarray,
    closed_frac: float = 0.5,
    stable_window: int = 10,
    stable_tol_frac: float = 0.03,
    arm_vel_percentile: float = 40.0,
    smooth_window: int = 5,
    head_frames: int = 5,
    min_closed_run: int = 5,
) -> tuple[list[str], dict]:
    """Split an episode into pre / grip / post using gripper position.

    Auto-detects open direction from the FIRST `head_frames` frames (recordings
    reliably start in the rest/open pose; the end state may be mid-grip, so
    we don't average with the tail).

    The grip span is [first_closed, last_closed] — i.e. the gripper-position
    analog of the original current-based protocol's first-to-last contact
    rule, applied to a far less noisy signal. Stray short closed bursts in
    the reach phase are filtered with `min_closed_run`. `is_stable` and
    `is_arm_moving` are computed and returned in meta only (they were too
    restrictive when combined via AND in earlier iterations).
    """
    T = len(gripper_pos)
    gp = np.asarray(gripper_pos, dtype=np.float64).squeeze()

    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        gp_smooth = np.convolve(gp, kernel, mode="same")
    else:
        gp_smooth = gp

    g_max = float(np.percentile(gp_smooth, 97))
    g_min = float(np.percentile(gp_smooth, 3))
    g_range = g_max - g_min
    if g_range < 1e-6:
        return ["pre"] * T, {"reason": "gripper static", "g_range": g_range}

    # Auto-detect open direction from head frames only (reliably open).
    head = gp_smooth[:max(1, min(head_frames, T))]
    head_med = float(np.median(head))
    if abs(head_med - g_max) < abs(head_med - g_min):
        open_end = g_max
        closed_threshold = g_max - closed_frac * g_range
        is_closed = gp_smooth < closed_threshold
    else:
        open_end = g_min
        closed_threshold = g_min + closed_frac * g_range
        is_closed = gp_smooth > closed_threshold

    # Drop closed runs shorter than min_closed_run (reach noise / brief blips).
    if min_closed_run > 1 and is_closed.any():
        runs = np.diff(np.concatenate([[0], is_closed.astype(np.int32), [0]]))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s) < min_closed_run:
                is_closed[s:e] = False

    # Diagnostic signals (not used to gate the grip boundary).
    half = stable_window // 2
    rolling_std = np.array([
        gp_smooth[max(0, t - half):min(T, t + half + 1)].std()
        for t in range(T)
    ])
    is_stable = rolling_std < stable_tol_frac * g_range
    arm = np.asarray(arm_joints, dtype=np.float64)
    arm_vel = np.zeros(T)
    if T > 1:
        arm_vel[1:] = np.linalg.norm(np.diff(arm, axis=0), axis=1)
    motion_threshold = float(np.percentile(arm_vel, arm_vel_percentile))
    is_arm_moving = arm_vel > motion_threshold

    meta: dict = {
        "g_min": g_min, "g_max": g_max, "open_end": open_end,
        "closed_threshold": float(closed_threshold),
        "motion_threshold": motion_threshold,
        "head_median": head_med,
        "n_stable": int(is_stable.sum()),
        "n_arm_moving": int(is_arm_moving.sum()),
        "n_closed": int(is_closed.sum()),
    }

    closed_idx = np.where(is_closed)[0]
    if len(closed_idx) == 0:
        meta["reason"] = "no closed frames"
        return ["pre"] * T, meta

    first, last = int(closed_idx[0]), int(closed_idx[-1])
    meta["grip_first"] = first
    meta["grip_last"] = last

    labels = [
        "pre" if t < first else "post" if t > last else "grip"
        for t in range(T)
    ]
    return labels, meta


def subdivide_grip_phase(
    phase_labels: list[str],
    onset_release_window: int = 8,
) -> list[str]:
    """Refine the grip segment into grip_onset / grip_hold / grip_release.

    grip_onset / grip_release each cover the first/last `onset_release_window`
    frames of the grip segment; the middle stays grip_hold. If the grip
    segment is shorter than 2*window, label all of it as grip_hold.
    pre/post labels are left untouched.
    """
    T = len(phase_labels)
    new_labels = list(phase_labels)

    grip_positions = [t for t in range(T) if phase_labels[t] == "grip"]
    if not grip_positions:
        return new_labels

    first, last = grip_positions[0], grip_positions[-1]
    n_grip = last - first + 1

    if n_grip < 2 * onset_release_window:
        for t in range(first, last + 1):
            new_labels[t] = "grip_hold"
        return new_labels

    for t in range(first, last + 1):
        if t < first + onset_release_window:
            new_labels[t] = "grip_onset"
        elif t > last - onset_release_window:
            new_labels[t] = "grip_release"
        else:
            new_labels[t] = "grip_hold"
    return new_labels


def load_policy(checkpoint_dir: Path, device: str):
    """Load policy + pre/postprocessor bundle and report key shapes.

    Dispatches on cfg.type (ACT vs SmolVLA vs others). Returns the policy
    along with a flag telling callers whether to attach a `task` string to
    raw observations (SmolVLA-style policies need it for the tokenizer).
    """
    cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
    cfg.device = device
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(str(checkpoint_dir), config=cfg)
    policy.to(device).eval()

    preprocessor, postprocessor = make_pre_post_processors(
        cfg, pretrained_path=str(checkpoint_dir)
    )

    # Inspect normalizer to determine actual state dim it expects.
    state_dim = None
    for step in preprocessor.steps:
        stats = getattr(step, "_tensor_stats", None)
        if stats and "observation.state" in stats:
            mean = stats["observation.state"].get("mean")
            if mean is not None:
                state_dim = int(mean.shape[-1])
                break

    needs_task = any(
        type(step).__name__.lower().startswith("tokenizer")
        for step in preprocessor.steps
    )
    max_state_dim = getattr(cfg, "max_state_dim", None)
    log.info(
        "loaded %s (type=%s) | normalizer state_dim=%s | max_state_dim=%s | needs_task=%s",
        checkpoint_dir.parent.parent.parent.name,
        cfg.type, state_dim, max_state_dim, needs_task,
    )
    return policy, preprocessor, postprocessor, state_dim, needs_task


def build_raw_obs(frame: dict, state_dim: int, task_str: str, include_task: bool) -> dict:
    """Build a single-frame raw observation dict suitable for the preprocessor."""
    state = frame["observation.state"].float()
    if state.dim() == 1:
        state = state.unsqueeze(0)  # [1, D]
    state = state[:, :state_dim].contiguous()

    obs: dict = {"observation.state": state}
    if include_task:
        obs["task"] = task_str
    for k in DATASET_IMAGE_KEYS:
        v = frame[k].float()
        if v.dim() == 3:  # [C, H, W]
            v = v.unsqueeze(0)
        obs[k] = v
    return obs


def gather_episode_frames(ds: LeRobotDataset, ep_idx: int) -> list[int]:
    """Return absolute frame indices for episode `ep_idx` in dataset order."""
    episode_indices = ds.hf_dataset["episode_index"]
    if hasattr(episode_indices, "to_pylist"):
        episode_indices = episode_indices.to_pylist()
    else:
        episode_indices = list(episode_indices)
    return [i for i, e in enumerate(episode_indices) if int(e) == ep_idx]


def select_episodes_by_task(
    ds: LeRobotDataset,
    task_filter_substr: str | None,
    n: int,
    explicit: list[int] | None = None,
) -> list[int]:
    """Pick the first `n` episodes whose task string matches the substring.

    Uses the metadata only (one task_index per episode), so no video decode.
    If `explicit` is given, return it unchanged.
    """
    if explicit:
        return explicit
    if not task_filter_substr:
        return list(range(min(n, ds.meta.total_episodes)))

    ep_indices_col = ds.hf_dataset["episode_index"]
    task_indices_col = ds.hf_dataset["task_index"]
    if hasattr(ep_indices_col, "to_pylist"):
        ep_indices_col = ep_indices_col.to_pylist()
        task_indices_col = task_indices_col.to_pylist()
    ep_to_task: dict[int, int] = {}
    for ei, ti in zip(ep_indices_col, task_indices_col):
        ei = int(ei)
        if ei not in ep_to_task:
            ep_to_task[ei] = int(ti)

    matching_task_indices = {
        int(row["task_index"])
        for name, row in ds.meta.tasks.iterrows()
        if task_filter_substr in name
    }
    if not matching_task_indices:
        log.warning("task filter %r matches no tasks; falling back to all",
                    task_filter_substr)
        return list(range(min(n, ds.meta.total_episodes)))

    matching_eps = sorted(ei for ei, ti in ep_to_task.items()
                          if ti in matching_task_indices)
    return matching_eps[:n]


def run_episode(
    ds: LeRobotDataset,
    ep_idx: int,
    policy_w,
    pre_w,
    post_w,
    state_dim_w: int,
    needs_task_w: bool,
    policy_wo,
    pre_wo,
    post_wo,
    state_dim_wo: int,
    needs_task_wo: bool,
    task_filter_substr: str | None,
    segmentation_method: str = "gripper",
    subdivide_grip: bool = True,
    onset_window: int = 8,
) -> list[dict] | None:
    frame_indices = gather_episode_frames(ds, ep_idx)
    if not frame_indices:
        return None

    # First pass: collect state & action for phase classification.
    first = ds[frame_indices[0]]
    task_str = first["task"]
    if task_filter_substr and task_filter_substr not in task_str:
        log.info("ep %d skipped (task=%r doesn't match filter)", ep_idx, task_str)
        return None

    states, actions = [], []
    for fi in frame_indices:
        sample = ds[fi]
        states.append(sample["observation.state"].numpy())
        actions.append(sample["action"].numpy())
    state_arr = np.stack(states)  # [T, 7]
    action_arr = np.stack(actions)  # [T, 6]

    if state_arr.shape[1] < 7:
        log.warning("ep %d has %d-dim state (no current); skipping", ep_idx, state_arr.shape[1])
        return None

    currents = state_arr[:, STATE_CURR_SLICE]
    gripper_pos_state = state_arr[:, 5]
    arm_joints = state_arr[:, 0:5]
    if segmentation_method == "current":
        phases, threshold = classify_phases(currents, contact_threshold=None)
        seg_meta: dict = {"threshold": threshold}
    elif segmentation_method == "gripper":
        phases, seg_meta = classify_phases_gripper_motion(gripper_pos_state, arm_joints)
    else:
        raise ValueError(f"unknown segmentation_method: {segmentation_method!r}")

    if subdivide_grip:
        sub_phases = subdivide_grip_phase(phases, onset_release_window=onset_window)
    else:
        sub_phases = list(phases)

    pre_n = phases.count("pre")
    grip_n = phases.count("grip")
    post_n = phases.count("post")
    log.info(
        "ep %d task=%r T=%d method=%s seg=%s (pre=%d grip=%d post=%d)",
        ep_idx, task_str, len(phases), segmentation_method, seg_meta,
        pre_n, grip_n, post_n,
    )
    if grip_n == 0:
        log.warning("ep %d has no grip phase; including anyway", ep_idx)

    policy_w.reset()
    policy_wo.reset()

    rows = []
    for t, fi in enumerate(frame_indices):
        sample = ds[fi]
        gt_action = action_arr[t]  # [6]

        # Build raw obs for each model (different state dim, language flag).
        raw_w = build_raw_obs(sample, state_dim_w, task_str, needs_task_w)
        raw_wo = build_raw_obs(sample, state_dim_wo, task_str, needs_task_wo)

        proc_w = pre_w(raw_w)
        proc_wo = pre_wo(raw_wo)

        with torch.inference_mode():
            a_w_t = policy_w.select_action(proc_w)
            a_wo_t = policy_wo.select_action(proc_wo)

        a_w = post_w(a_w_t).detach().cpu().numpy().reshape(-1)[:6]
        a_wo = post_wo(a_wo_t).detach().cpu().numpy().reshape(-1)[:6]

        rows.append({
            "episode": ep_idx,
            "t": t,
            "phase": phases[t],
            "sub_phase": sub_phases[t],
            "task": task_str,
            "current": float(currents[t][0]),
            "gripper_pos_state": float(gripper_pos_state[t]),
            "gripper_pos_action": float(gt_action[ACTION_GRIPPER_POS_DIM]),
            "pos_track_err": float(abs(gt_action[ACTION_GRIPPER_POS_DIM] - gripper_pos_state[t])),
            "gt_gripper": float(gt_action[ACTION_GRIPPER_POS_DIM]),
            "mse_w": float(np.mean((a_w - gt_action) ** 2)),
            "mse_wo": float(np.mean((a_wo - gt_action) ** 2)),
            "gripper_err_w": float(abs(a_w[ACTION_GRIPPER_POS_DIM] - gt_action[ACTION_GRIPPER_POS_DIM])),
            "gripper_err_wo": float(abs(a_wo[ACTION_GRIPPER_POS_DIM] - gt_action[ACTION_GRIPPER_POS_DIM])),
        })
    return rows


def _append_phase_stats(df: pd.DataFrame, col: str, phase_order: list[str],
                        lines: list[str]) -> None:
    """Append per-phase Wilcoxon stats (overall MSE + gripper-only) to `lines`."""
    for phase in phase_order:
        sub = df[df[col] == phase]
        if len(sub) < 5:
            lines.append(f"{phase:14s}: n={len(sub)} (too few; skipping)")
            continue
        try:
            stat, p = wilcoxon(sub["mse_w"], sub["mse_wo"])
        except ValueError as e:
            lines.append(f"{phase:14s}: wilcoxon failed ({e})")
            continue
        mw, mwo = sub["mse_w"].mean(), sub["mse_wo"].mean()
        delta = (mwo - mw) / mwo * 100 if mwo > 0 else float("nan")
        lines.append(
            f"{phase:14s}: n={len(sub):6d}  MSE_w={mw:.5f}  MSE_wo={mwo:.5f}  "
            f"Δ={delta:+.1f}%  W={stat:.1f}  p={p:.4e}"
        )

    lines.append("")
    lines.append(f"  gripper-channel only ({col}):")
    for phase in phase_order:
        sub = df[df[col] == phase]
        if len(sub) < 5:
            continue
        try:
            _, p = wilcoxon(sub["gripper_err_w"], sub["gripper_err_wo"])
        except ValueError:
            p = float("nan")
        lines.append(
            f"  {phase:14s}: |err_w|={sub['gripper_err_w'].mean():.4f}  "
            f"|err_wo|={sub['gripper_err_wo'].mean():.4f}  p={p:.4e}"
        )


def compute_stats_and_plots(df: pd.DataFrame, out_dir: Path) -> str:
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("Coarse phases (pre / grip / post)")
    lines.append("=" * 60)
    _append_phase_stats(df, "phase", ["pre", "grip", "post"], lines)

    if "sub_phase" in df.columns:
        lines.append("")
        lines.append("=" * 60)
        lines.append("Fine sub-phases (pre / grip_onset / grip_hold / grip_release / post)")
        lines.append("=" * 60)
        _append_phase_stats(
            df, "sub_phase",
            ["pre", "grip_onset", "grip_hold", "grip_release", "post"],
            lines,
        )

    total = len(df)
    lines.append("")
    lines.append("Phase frame distribution:")
    for phase, count in df["phase"].value_counts().items():
        lines.append(f"  {phase:14s}: {count:6d} ({100*count/total:5.1f}%)")
    if "sub_phase" in df.columns:
        lines.append("Sub-phase frame distribution:")
        for sp, count in df["sub_phase"].value_counts().items():
            lines.append(f"  {sp:14s}: {count:6d} ({100*count/total:5.1f}%)")

    summary = "\n".join(lines)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        # 1. Coarse boxplot
        df_melt = df.melt(
            id_vars=["phase"], value_vars=["mse_w", "mse_wo"],
            var_name="model", value_name="mse",
        )
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df_melt, x="phase", y="mse", hue="model",
                    order=["pre", "grip", "post"])
        plt.yscale("log")
        plt.ylabel("Action MSE (log scale)")
        plt.title("Phase-conditional MSE: with vs without gripper.current")
        plt.tight_layout()
        plt.savefig(out_dir / "fig_phase_mse.png", dpi=200, bbox_inches="tight")
        plt.close()

        # 2. Fine sub_phase boxplot
        if "sub_phase" in df.columns:
            df_sub = df.melt(
                id_vars=["sub_phase"], value_vars=["mse_w", "mse_wo"],
                var_name="model", value_name="mse",
            )
            plt.figure(figsize=(10, 5))
            sns.boxplot(data=df_sub, x="sub_phase", y="mse", hue="model",
                        order=["pre", "grip_onset", "grip_hold", "grip_release", "post"])
            plt.yscale("log")
            plt.ylabel("Action MSE (log scale)")
            plt.title("Sub-phase MSE: with vs without gripper.current")
            plt.tight_layout()
            plt.savefig(out_dir / "fig_sub_phase_mse.png", dpi=200, bbox_inches="tight")
            plt.close()

        # 3. Per-episode phase distribution (stacked bar)
        sp_col = "sub_phase" if "sub_phase" in df.columns else "phase"
        sp_order = (["pre", "grip_onset", "grip_hold", "grip_release", "post"]
                    if sp_col == "sub_phase" else ["pre", "grip", "post"])
        counts = (df.groupby(["episode", sp_col]).size()
                    .unstack(fill_value=0)
                    .reindex(columns=sp_order, fill_value=0))
        fracs = counts.div(counts.sum(axis=1), axis=0)
        colors_map = {
            "pre": "#4C72B0", "grip": "#C44E52", "post": "#55A868",
            "grip_onset": "#E67E22", "grip_hold": "#C44E52", "grip_release": "#9B59B6",
        }
        fig, ax = plt.subplots(figsize=(max(8, 0.3 * len(fracs)), 5))
        bottom = np.zeros(len(fracs))
        for sp in sp_order:
            if sp not in fracs.columns:
                continue
            ax.bar(fracs.index.astype(str), fracs[sp].values, bottom=bottom,
                   label=sp, color=colors_map.get(sp, "#888888"))
            bottom += fracs[sp].values
        ax.set_xlabel("episode")
        ax.set_ylabel("fraction of frames")
        ax.set_title("Per-episode phase distribution")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        plt.xticks(rotation=45, fontsize=7)
        plt.tight_layout()
        plt.savefig(out_dir / "fig_phase_distribution.png", dpi=200, bbox_inches="tight")
        plt.close()

        # 4. Gripper position + current overlay with phase shading (first 4 eps)
        coarse_colors = {"pre": "#4C72B0", "grip": "#C44E52", "post": "#55A868"}
        eps_to_plot = list(df["episode"].drop_duplicates())[:4]
        if eps_to_plot:
            fig, axes = plt.subplots(
                len(eps_to_plot), 1,
                figsize=(10, 2.4 * len(eps_to_plot)), sharex=False,
            )
            if len(eps_to_plot) == 1:
                axes = [axes]
            for ax, ep_id in zip(axes, eps_to_plot):
                g = df[df["episode"] == ep_id].sort_values("t")
                ax.plot(g["t"], g["gripper_pos_state"], color="black",
                        lw=1.2, label="gripper_pos")
                ax2 = ax.twinx()
                ax2.plot(g["t"], g["current"], color="#999999",
                         lw=0.8, alpha=0.6, label="current")
                # Shade phase regions
                phase_arr = g["phase"].values
                ts = g["t"].values
                start = 0
                for i in range(1, len(phase_arr) + 1):
                    if i == len(phase_arr) or phase_arr[i] != phase_arr[start]:
                        ax.axvspan(ts[start], ts[i - 1] + 1,
                                   color=coarse_colors.get(phase_arr[start], "#888888"),
                                   alpha=0.18)
                        start = i
                ax.set_title(f"episode {ep_id}")
                ax.set_ylabel("gripper_pos (state[5])")
                ax2.set_ylabel("current")
            axes[-1].set_xlabel("frame index")
            from matplotlib.patches import Patch
            handles = [Patch(facecolor=c, alpha=0.4, label=p)
                       for p, c in coarse_colors.items()]
            axes[0].legend(handles=handles, loc="upper right", fontsize=7)
            plt.tight_layout()
            plt.savefig(out_dir / "fig_gripper_phase_overlay.png", dpi=200,
                        bbox_inches="tight")
            plt.close()
    except ImportError as e:
        log.warning("plotting skipped: %s", e)

    return summary


def parse_args() -> argparse.Namespace:
    repo_root = Path("/home/user/lerobot")
    p = argparse.ArgumentParser(description="Phase A: offline MSE attribution.")
    p.add_argument(
        "--checkpoint-with-current",
        type=Path,
        default=repo_root / "vla_models/model-mix/checkpoints/020000/pretrained_model",
    )
    p.add_argument(
        "--checkpoint-without-current",
        type=Path,
        default=repo_root / "vla_models/model-mix-nocurrent/checkpoints/020000/pretrained_model",
    )
    p.add_argument("--repo-id", default="user/record-mix")
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/user/.cache/huggingface/lerobot/user/record-mix"),
    )
    p.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="Specific episode indices (default: first --num-episodes episodes).",
    )
    p.add_argument("--num-episodes", type=int, default=30)
    p.add_argument(
        "--task-filter",
        default="Pick up",
        help="Only include episodes whose task string contains this substring "
             "(empty string disables filtering). Default 'Pick up' skips drawer tasks.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "current_test/phase_a_results",
    )
    p.add_argument("--smoke", action="store_true",
                   help="Quick run with --num-episodes=2 for pipeline validation.")
    p.add_argument(
        "--segmentation",
        choices=["current", "gripper"],
        default="gripper",
        help="Segmentation method. 'current' = legacy gripper.current threshold; "
             "'gripper' = new gripper-position + arm-motion combo (default).",
    )
    p.add_argument(
        "--no-subdivide-grip",
        action="store_true",
        help="Disable the grip → onset/hold/release subdivision.",
    )
    p.add_argument(
        "--onset-window",
        type=int,
        default=8,
        help="Frames covered by grip_onset and grip_release each.",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    if args.smoke:
        args.num_episodes = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s", device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log.info("loading dataset %s root=%s", args.repo_id, args.dataset_root)
    ds = LeRobotDataset(repo_id=args.repo_id, root=args.dataset_root)
    log.info("dataset: %d frames, %d episodes total, fps=%d, tasks=%s",
             ds.num_frames, ds.meta.total_episodes, ds.meta.fps,
             list(ds.meta.tasks.index))

    log.info("loading policy_w from %s", args.checkpoint_with_current)
    policy_w, pre_w, post_w, sd_w, nt_w = load_policy(args.checkpoint_with_current, device)
    log.info("loading policy_wo from %s", args.checkpoint_without_current)
    policy_wo, pre_wo, post_wo, sd_wo, nt_wo = load_policy(args.checkpoint_without_current, device)

    if sd_w is None or sd_wo is None:
        log.error("could not infer state dim from normalizer; aborting")
        return 2
    if sd_w != 7 or sd_wo != 6:
        log.warning("expected (7,6) state dims; got (%s,%s). Continuing.", sd_w, sd_wo)

    task_filter = args.task_filter if args.task_filter.strip() else None
    ep_list = select_episodes_by_task(ds, task_filter, args.num_episodes, args.episodes)
    log.info("processing %d episodes (task filter=%r): %s",
             len(ep_list), task_filter, ep_list)
    all_rows: list[dict] = []
    for ep_idx in ep_list:
        rows = run_episode(
            ds, ep_idx,
            policy_w, pre_w, post_w, sd_w, nt_w,
            policy_wo, pre_wo, post_wo, sd_wo, nt_wo,
            task_filter,
            segmentation_method=args.segmentation,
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
    summary_path = args.output_dir / "phase_a_summary.txt"
    summary_path.write_text(summary + "\n")
    log.info("wrote %s", summary_path)
    log.info("\n--- summary ---\n%s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
