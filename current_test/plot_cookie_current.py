#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot record-cookie episodes in the fig_current_state_phase_v3 format.

Two-row figure (gripper state on top, raw gripper current below) with phase
segmentation shading, matching plot_current_state_phase.py:
    Approach      (blue)  : start -> gripper begins to open
    Grasp & Place (red)   : opening -> object released and gripper re-closed
    Retreat       (green) : re-closed -> end

On top of that, the stable-grasp window (detected by the post-open rule of
calibrate_from_dataset.py: first opening -> gradual closing -> lowest plateau
before release) is over-shaded in darker red, and the data-driven current
limit T_high is drawn on the current subplot.

record-cookie schema (lerobot v3.0):
    observation.state[5] = gripper.pos, observation.state[6] = gripper.current

Run (conda lerobot env):
    python current_test/plot_cookie_current.py                # eps 0, 4, 14
    python current_test/plot_cookie_current.py --episodes 0,7
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from calibrate_from_dataset import medfilt, post_open_window

REPO_ID = "user/record-cookie"
POS_IDX, CUR_IDX = 5, 6

# ---- thresholds from calibrate_from_dataset.py -----------------------------
# --grasp-mode post-open --exclude-outliers --pos-tol-frac 0.03
# (46/50 eps; ep4, ep14 IQR-excluded; ep17, ep40 hold too short)
T_HIGH = 3.00        # max(mu + 2*sigma, pooled_P95)
MU_GRASP = 0.43      # two-level mean of per-episode stable-grasp current

# post-open window parameters (must match the calibration run above)
WIN_ARGS = SimpleNamespace(open_frac=0.5, release_frac=0.1,
                           pos_tol_frac=0.03, pos_tol_abs=None)
SMOOTH_K = 5

OUT_DIR = Path("/home/user/lerobot/current_test/cookie_current_plots")

PHASE_LABELS = {"pre": "Approach", "grip": "Grasp & Place", "post": "Retreat"}
PHASE_COLORS = {"pre": "#4C72B0", "grip": "#C44E52", "post": "#55A868"}


# ----------------------------------------------------------------------------
# dataset access (v3.0)
# ----------------------------------------------------------------------------

def load_dataset():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset(REPO_ID)


def episode_arrays(ds, ep: int) -> tuple[np.ndarray, np.ndarray]:
    epi = ds.meta.episodes
    a = int(epi["dataset_from_index"][ep])
    b = int(epi["dataset_to_index"][ep])
    rows = ds.hf_dataset.select(range(a, b))
    arr = np.stack([np.asarray(v, dtype=np.float64).reshape(-1)
                    for v in rows["observation.state"]])
    return arr[:, POS_IDX], arr[:, CUR_IDX]


# ----------------------------------------------------------------------------
# phase segmentation (built on the post-open stable-grasp window)
# ----------------------------------------------------------------------------

def segment_phases(g_s: np.ndarray, win: dict) -> tuple[int, int]:
    """Return (grip_start, retreat_start) frame indices.

    grip_start   : onset of the first opening motion
    retreat_start: first frame after release where the gripper has re-closed
                   (position back near the initial closed baseline)
    """
    n = len(g_s)
    rng = float(g_s.max() - g_s.min())
    baseline = float(np.median(g_s[:15]))
    thr = baseline + 0.05 * rng

    # walk back from the first crossing of the open threshold to the rise onset
    above = g_s > g_s.min() + WIN_ARGS.open_frac * rng
    k = int(np.argmax(above))
    while k > 0 and g_s[k - 1] > thr:
        k -= 1
    grip_start = k

    # retreat: after release, first return below the closed baseline band
    r = win["release"]
    while r < n and g_s[r] > thr:
        r += 1
    return grip_start, r


# ----------------------------------------------------------------------------
# plotting (format of fig_current_state_phase_v3.png)
# ----------------------------------------------------------------------------

def plot_episode(ds, ep: int, out_dir: Path) -> Path:
    pos, cur = episode_arrays(ds, ep)
    n = len(pos)
    frames = np.arange(n)
    g_s = medfilt(pos, SMOOTH_K)

    win, reason = post_open_window(g_s, WIN_ARGS)
    if win is None:
        raise SystemExit(f"episode {ep}: cannot locate grasp window ({reason})")
    grip_start, retreat_start = segment_phases(g_s, win)

    phases = np.full(n, "grip", dtype=object)
    phases[:grip_start] = "pre"
    phases[retreat_start:] = "post"

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)

    def shade_phases(ax, alpha: float = 0.18) -> None:
        start = 0
        for i in range(1, n + 1):
            if i == n or phases[i] != phases[start]:
                ax.axvspan(frames[start], frames[i - 1] + 1,
                           color=PHASE_COLORS[phases[start]], alpha=alpha)
                start = i

    def shade_window(ax, label: str | None = None) -> None:
        ax.axvspan(win["s"], win["e"], color=PHASE_COLORS["grip"],
                   alpha=0.38, label=label)

    # top: gripper state
    ax_top.plot(frames, pos, color="black", lw=1.2, label="gripper_pos")
    shade_phases(ax_top)
    shade_window(ax_top)
    ax_top.set_ylabel("gripper_pos (state[5])")
    ax_top.set_title("gripper state")

    # bottom: raw current
    ax_bot.plot(frames, cur, color="#1f77b4", lw=1.2, label="current (raw)")
    shade_phases(ax_bot)
    shade_window(ax_bot, label="stable-grasp window")
    ax_bot.axhline(T_HIGH, color="r", lw=1.2, label=f"T_high = {T_HIGH:.1f}")
    ax_bot.axhline(MU_GRASP, color="k", ls="--", lw=0.9,
                   label=f"mu = {MU_GRASP:.2f}")
    ax_bot.set_ylabel("current")
    ax_bot.set_xlabel("frame index")
    ax_bot.set_title("gripper current")

    phase_handles = [
        Patch(facecolor=PHASE_COLORS[p], alpha=0.45, label=PHASE_LABELS[p])
        for p in ("pre", "grip", "post")
    ]
    ax_top.legend(
        handles=phase_handles + [
            plt.Line2D([], [], color="black", lw=1.2, label="gripper_pos"),
        ],
        loc="upper right", fontsize=8, ncol=2,
    )
    ax_bot.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"record-cookie episode {ep}", y=0.995)
    plt.tight_layout()
    out = out_dir / f"fig_current_state_phase_ep{ep:03d}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fps = float(ds.meta.fps)
    print(f"ep{ep}: stable-grasp window frames {win['s']}-{win['e']} "
          f"({win['s'] / fps:.1f}-{win['e'] / fps:.1f}s), "
          f"grasp pos={win['g_min']:.2f}")
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="0,4,14",
                   help="comma-separated episode indices")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset()
    for ep in (int(x) for x in args.episodes.split(",")):
        print("wrote", plot_episode(ds, ep, OUT_DIR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
