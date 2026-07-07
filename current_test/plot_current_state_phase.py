#!/usr/bin/env python3
"""Plot episode 0 with separate gripper-state and gripper-current subplots.

Reads phase_a_mse.csv from phase_a_results_act_wrench_100k_v2/ and writes a
two-row figure with phase segmentation shading (raw current, no filtering).
Phase labels are renamed:
    pre  -> Approach
    grip -> Grasp & Place
    post -> Retreat

Run:
    python current_test/plot_current_state_phase.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

RESULTS_DIR = Path(
    "/home/user/lerobot/current_test/phase_a_results_act_wrench_100k_v2"
)
CSV_PATH = RESULTS_DIR / "phase_a_mse.csv"
OUT_PATH = RESULTS_DIR / "fig_current_state_phase_v3.png"

EPISODE = 0

PHASE_LABELS = {
    "pre": "Approach",
    "grip": "Grasp & Place",
    "post": "Retreat",
}
PHASE_COLORS = {
    "pre": "#4C72B0",
    "grip": "#C44E52",
    "post": "#55A868",
}


def shade_phases(ax, ts: np.ndarray, phases: np.ndarray, alpha: float = 0.18) -> None:
    start = 0
    n = len(phases)
    for i in range(1, n + 1):
        if i == n or phases[i] != phases[start]:
            ax.axvspan(
                ts[start], ts[i - 1] + 1,
                color=PHASE_COLORS.get(phases[start], "#888888"),
                alpha=alpha,
            )
            start = i


def main() -> int:
    df = pd.read_csv(CSV_PATH)
    g = df[df["episode"] == EPISODE].sort_values("t").reset_index(drop=True)
    if g.empty:
        raise SystemExit(f"episode {EPISODE} not found in {CSV_PATH}")

    ts = g["t"].to_numpy()
    gripper_pos = g["gripper_pos_state"].to_numpy()
    current_raw = g["current"].to_numpy()
    phases = g["phase"].to_numpy()

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10, 5.6), sharex=True,
    )

    # Top: gripper state
    ax_top.plot(ts, gripper_pos, color="black", lw=1.2, label="gripper_pos")
    shade_phases(ax_top, ts, phases)
    ax_top.set_ylabel("gripper_pos (state[5])")
    ax_top.set_title("gripper state")

    # Bottom: raw current
    ax_bot.plot(ts, current_raw, color="#1f77b4", lw=1.2, label="current (raw)")
    shade_phases(ax_bot, ts, phases)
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

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
