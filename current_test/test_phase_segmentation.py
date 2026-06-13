#!/usr/bin/env python
"""Visual test: does the new gripper-motion segmentation match the videos?

Iterates a handful of episodes, runs both segmentation methods (the legacy
current-threshold one and the new gripper-motion one), then renders an
inspection sheet per episode with:

  - top camera frames sampled at fixed positions in the episode (one row)
  - a second row showing only the frames at pre→grip and grip→post boundaries
  - a time-series panel underneath showing gripper_pos, gripper.current, and
    arm joint velocity, with the phase shading overlaid

Run:
    python current_test/test_phase_segmentation.py \
        --repo-id user/record-current-wrench \
        --dataset-root /home/user/.cache/huggingface/lerobot/user/record-current-wrench \
        --episodes 0 1 2 3 4

Outputs:
    --output-dir/ep{N}_segmentation_check.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Re-use the segmentation helpers from the main script (same folder).
sys.path.insert(0, str(Path(__file__).parent))
from phase_a_offline_mse import (
    classify_phases,
    classify_phases_gripper_motion,
    gather_episode_frames,
    subdivide_grip_phase,
)

log = logging.getLogger("phase_test")

COARSE_COLORS = {"pre": "#4C72B0", "grip": "#C44E52", "post": "#55A868"}
SUB_COLORS = {
    "pre": "#4C72B0",
    "grip_onset": "#E67E22",
    "grip_hold": "#C44E52",
    "grip_release": "#9B59B6",
    "post": "#55A868",
}


def to_uint8_hwc(img_tensor) -> np.ndarray:
    """Convert a [C,H,W] float tensor in [0,1] to HxWxC uint8."""
    arr = img_tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def find_phase_boundaries(phases: list[str]) -> list[tuple[int, str, str]]:
    """Return list of (t, prev_phase, new_phase) tuples at phase transitions."""
    out = []
    for t in range(1, len(phases)):
        if phases[t] != phases[t - 1]:
            out.append((t, phases[t - 1], phases[t]))
    return out


def render_episode(
    ds: LeRobotDataset,
    ep_idx: int,
    out_path: Path,
    image_key: str = "observation.images.top",
    n_strip: int = 8,
) -> None:
    frame_indices = gather_episode_frames(ds, ep_idx)
    if not frame_indices:
        log.warning("ep %d has no frames", ep_idx)
        return

    # Pull states/actions for segmentation (cheap, no video decode).
    states, actions = [], []
    for fi in frame_indices:
        item = ds.hf_dataset[fi]
        states.append(np.asarray(item["observation.state"]).reshape(-1))
        actions.append(np.asarray(item["action"]).reshape(-1))
    state_arr = np.stack(states)
    action_arr = np.stack(actions)
    T = len(state_arr)
    if state_arr.shape[1] < 7:
        log.warning("ep %d state has %d dims (need 7); skipping",
                    ep_idx, state_arr.shape[1])
        return

    currents = state_arr[:, 6:7]
    gripper_pos = state_arr[:, 5]
    arm = state_arr[:, 0:5]

    phases_curr, threshold = classify_phases(currents, contact_threshold=None)
    phases_grip, meta = classify_phases_gripper_motion(gripper_pos, arm)
    sub_phases = subdivide_grip_phase(phases_grip)

    arm_vel = np.zeros(T)
    if T > 1:
        arm_vel[1:] = np.linalg.norm(np.diff(arm, axis=0), axis=1)

    # Pick frames to render: an evenly-spaced strip + each boundary frame.
    strip_ts = np.linspace(0, T - 1, n_strip).astype(int).tolist()
    boundary_curr = find_phase_boundaries(phases_curr)
    boundary_grip = find_phase_boundaries(phases_grip)
    boundary_ts = sorted({t for t, _, _ in boundary_curr + boundary_grip})

    def load_image(t: int) -> np.ndarray:
        item = ds[frame_indices[t]]
        return to_uint8_hwc(item[image_key])

    # Layout: 4 rows.
    # Row 0: evenly-spaced strip of frames (top camera).
    # Row 1: gripper_pos trace + phase shading (new method).
    # Row 2: current trace + phase shading (legacy method).
    # Row 3: arm velocity + phase shading (new method).
    # Boundary-frame strip is shown only if there are any.
    n_extra = 1 if boundary_ts else 0
    fig = plt.figure(figsize=(max(14, n_strip * 1.8),
                              5 + 2.5 * n_extra + 6.0))
    gs = fig.add_gridspec(
        2 + n_extra + 3, max(n_strip, len(boundary_ts) or 1),
        height_ratios=[2.4] * (2 + n_extra) + [1.4, 1.4, 1.4],
    )

    # Row 0: evenly-spaced strip.
    cols = gs.ncols
    for col, t in enumerate(strip_ts):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(load_image(t))
        ax.set_title(
            f"t={t}\nlegacy:{phases_curr[t]}\nnew:{phases_grip[t]}",
            fontsize=8,
        )
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2)
            spine.set_edgecolor(COARSE_COLORS[phases_grip[t]])

    # Pad the first row visually with empty subplots.
    for col in range(len(strip_ts), cols):
        ax = fig.add_subplot(gs[0, col])
        ax.axis("off")

    # Row 1: boundary strip (if any).
    next_row = 1
    if boundary_ts:
        for col in range(cols):
            ax = fig.add_subplot(gs[next_row, col])
            if col < len(boundary_ts):
                t = boundary_ts[col]
                ax.imshow(load_image(t))
                title = f"t={t}\n"
                prevs = [b for b in boundary_curr if b[0] == t]
                if prevs:
                    title += f"L:{prevs[0][1]}→{prevs[0][2]}\n"
                else:
                    title += "L:—\n"
                prevs = [b for b in boundary_grip if b[0] == t]
                if prevs:
                    title += f"N:{prevs[0][1]}→{prevs[0][2]}"
                else:
                    title += "N:—"
                ax.set_title(title, fontsize=7)
            ax.axis("off")
        next_row += 1

    # Row 2: gripper position trace with phase shading.
    ax = fig.add_subplot(gs[next_row, :])
    ts = np.arange(T)
    ax.plot(ts, gripper_pos, color="black", lw=1.0, label="gripper_pos")
    _shade_phases(ax, ts, phases_grip, COARSE_COLORS, alpha=0.18)
    ax.set_ylabel("gripper_pos")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(f"NEW segmentation (gripper+motion) | meta={meta}", fontsize=8)
    next_row += 1

    # Row 3: current trace with legacy shading.
    ax = fig.add_subplot(gs[next_row, :])
    ax.plot(ts, np.abs(currents.squeeze()), color="#666666", lw=1.0,
            label="|gripper.current|")
    ax.axhline(threshold, color="red", lw=0.6, linestyle="--",
               label=f"legacy thresh={threshold:.2f}")
    _shade_phases(ax, ts, phases_curr, COARSE_COLORS, alpha=0.18)
    ax.set_ylabel("|current|")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("LEGACY segmentation (gripper.current threshold)", fontsize=8)
    next_row += 1

    # Row 4: arm velocity + sub-phase shading (new method).
    ax = fig.add_subplot(gs[next_row, :])
    ax.plot(ts, arm_vel, color="black", lw=1.0, label="||arm_vel||")
    _shade_phases(ax, ts, sub_phases, SUB_COLORS, alpha=0.22)
    ax.set_ylabel("arm vel")
    ax.set_xlabel("frame index")
    handles = [Patch(facecolor=c, alpha=0.45, label=p)
               for p, c in SUB_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", fontsize=6, ncol=5)
    ax.set_title("Sub-phase shading (grip_onset / grip_hold / grip_release)",
                 fontsize=8)

    plt.suptitle(
        f"episode {ep_idx}  |  T={T}  |  "
        f"new: pre={phases_grip.count('pre')} grip={phases_grip.count('grip')} "
        f"post={phases_grip.count('post')}  |  "
        f"legacy: pre={phases_curr.count('pre')} grip={phases_curr.count('grip')} "
        f"post={phases_curr.count('post')}",
        fontsize=10,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", out_path)


def _shade_phases(ax, ts: np.ndarray, phases: list[str],
                  colors: dict[str, str], alpha: float) -> None:
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            ax.axvspan(ts[start], ts[i - 1] + 1,
                       color=colors.get(phases[start], "#888888"),
                       alpha=alpha)
            start = i


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize phase segmentation.")
    p.add_argument("--repo-id", default="user/record-current-wrench")
    p.add_argument(
        "--dataset-root", type=Path,
        default=Path("/home/user/.cache/huggingface/lerobot/user/record-current-wrench"),
    )
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--image-key", default="observation.images.top",
        help="Camera key to render in the frame strips.",
    )
    p.add_argument(
        "--n-strip", type=int, default=8,
        help="Frames to render in the evenly-spaced strip.",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=Path("/home/user/lerobot/current_test/phase_segmentation_check"),
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log.info("loading dataset %s root=%s", args.repo_id, args.dataset_root)
    ds = LeRobotDataset(repo_id=args.repo_id, root=args.dataset_root)
    log.info("dataset: %d episodes, %d frames", ds.meta.total_episodes, ds.num_frames)

    for ep_idx in args.episodes:
        out_path = args.output_dir / f"ep{ep_idx:03d}_segmentation_check.png"
        render_episode(
            ds, ep_idx, out_path,
            image_key=args.image_key, n_strip=args.n_strip,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
