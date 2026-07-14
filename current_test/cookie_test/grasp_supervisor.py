#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""act_cookie 執行期夾爪電流監督層（wrapper，不修改 lerobot 原始碼）。

以 monkey-patch 掛在 SOFollower 上，於 record_loop 的 send_action 之前閘控
（規格書 §9：temporal ensembling 之後、send_action 之前）：

  1. 觸發：median-of-3 濾波後之 |gripper.current| > T_high（預設 3.0，
     由 calibrate_from_dataset.py 於 record-cookie 資料集推導）連續 n_consec 幀，
     且 (a) 當下命令為「閉合或持住」（cmd ≤ 實測位置 + closing_margin）、
     (b) 夾爪位置準靜止（近 n_consec 幀位移 ≤ static_eps）——
     過夾 = 高電流＋位置被物體擋住不動；開合運動暫態（高電流＋位置快速
     變化，如空爪快閉時的 8–9 LSB）依 (b) 排除。
  2. 鎖存（LATCHED）：夾爪目標指令凍結在觸發當下已送出的值，
     之後 cmd_out = max(cmd_in, latch_cmd)——不再夾緊，但允許張開。
     其餘關節不受影響。
  3. 解鎖：策略命令張開超過 latch_cmd + release_margin（釋放動作），
     解鎖後有 refractory_s 不應期，避免釋放暫態立即再鎖存。
  4. 每次鎖存 / 解鎖寫一列 events CSV（增量寫入、即時 flush）；
     「超出上限次數」= event=latch 之列數（event_idx 為累計計數）。

用法（其餘引數原封不動轉給 lerobot-record）:
    python grasp_supervisor.py [--t-high 3.0] [--events-csv PATH] \
        --robot.type=so101_follower --robot.port=... （原 lerobot-record 引數）

注意：teleop 重置階段同樣受閘控（同一條 send_action 路徑），
      事件列的 t_s 可對照時間軸區分。
"""

from __future__ import annotations

import argparse
import atexit
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path


class GraspSupervisor:
    def __init__(self, t_high: float, n_consec: int, closing_margin: float,
                 release_margin: float, refractory_s: float, static_eps: float,
                 csv_path: Path):
        self.t_high = t_high
        self.n_consec = n_consec
        self.closing_margin = closing_margin
        self.release_margin = release_margin
        self.refractory_s = refractory_s
        self.static_eps = static_eps

        self.buf: deque[float] = deque(maxlen=3)   # median-of-3
        self.pos_hist: deque[float] = deque(maxlen=n_consec + 1)
        self.above = 0                              # 連續超限幀數
        self.latched = False
        self.latch_cmd = float("nan")               # latched=True 時有效
        self.last_sent_cmd: float | None = None
        self.refractory_until = 0.0
        self.n_events = 0

        self.cur_raw = float("nan")
        self.cur_filt = float("nan")
        self.pos = float("nan")

        self.t0 = time.monotonic()
        self.csv_path = csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = csv_path.open("w", encoding="utf-8")
        self._f.write(
            f"# grasp_supervisor t_high={t_high} n_consec={n_consec} "
            f"closing_margin={closing_margin} release_margin={release_margin} "
            f"refractory_s={refractory_s} static_eps={static_eps} "
            f"start={datetime.now().isoformat()}\n"
            "event_idx,event,wall_time,t_s,current_raw,current_filt,"
            "gripper_pos,cmd_in,latch_cmd\n")
        self._f.flush()
        atexit.register(self.close)

    # -- record_loop 每幀先 get_observation --------------------------------
    def observe(self, current: float, pos: float) -> None:
        self.cur_raw = abs(current)
        self.buf.append(self.cur_raw)
        med = sorted(self.buf)[len(self.buf) // 2]
        self.cur_filt = med
        self.pos = pos
        self.pos_hist.append(pos)
        self.above = self.above + 1 if med > self.t_high else 0

    # -- send_action 之前閘控 ----------------------------------------------
    def gate(self, cmd: float) -> float:
        now = time.monotonic()

        if self.latched:
            if cmd > self.latch_cmd + self.release_margin:   # 策略張開 → 解鎖
                self._log("release", cmd)
                self.latched = False
                self.refractory_until = now + self.refractory_s
                return cmd
            return max(cmd, self.latch_cmd)                  # 不再夾緊

        closing_or_holding = cmd <= self.pos + self.closing_margin
        quasi_static = (len(self.pos_hist) == self.pos_hist.maxlen
                        and max(self.pos_hist) - min(self.pos_hist)
                        <= self.static_eps)
        if (self.above >= self.n_consec and closing_or_holding
                and quasi_static and now >= self.refractory_until):
            base = self.last_sent_cmd if self.last_sent_cmd is not None else self.pos
            self.latch_cmd = max(cmd, base)
            self.latched = True
            self.n_events += 1
            self._log("latch", cmd)
            print(f"[grasp_supervisor] LATCH #{self.n_events}: "
                  f"I_filt={self.cur_filt:.1f} > T_high={self.t_high:.1f}, "
                  f"gripper cmd frozen at {self.latch_cmd:.2f}", flush=True)
            return self.latch_cmd
        return cmd

    def _log(self, event: str, cmd_in: float) -> None:
        self._f.write(
            f"{self.n_events},{event},{datetime.now().isoformat()},"
            f"{time.monotonic() - self.t0:.3f},{self.cur_raw:.1f},"
            f"{self.cur_filt:.1f},{self.pos:.3f},{cmd_in:.3f},"
            f"{self.latch_cmd:.3f}\n")
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()
        print(f"[grasp_supervisor] 超出上限（鎖存）次數 = {self.n_events}，"
              f"事件記錄: {self.csv_path}", flush=True)


def install(sup: GraspSupervisor) -> None:
    """把監督層掛到 SOFollower（so101_follower 即此類別）。"""
    from lerobot.robots.so_follower.so_follower import SOFollower

    orig_get_obs = SOFollower.get_observation
    orig_send = SOFollower.send_action

    def get_observation(self):
        obs = orig_get_obs(self)
        if "gripper.current" in obs and "gripper.pos" in obs:
            sup.observe(obs["gripper.current"], obs["gripper.pos"])
        return obs

    def send_action(self, action):
        if "gripper.pos" in action:
            action = dict(action)
            action["gripper.pos"] = sup.gate(float(action["gripper.pos"]))
        sent = orig_send(self, action)
        if "gripper.pos" in sent:
            sup.last_sent_cmd = float(sent["gripper.pos"])
        return sent

    SOFollower.get_observation = get_observation
    SOFollower.send_action = send_action


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--t-high", type=float, default=3.0)
    p.add_argument("--n-consec", type=int, default=4,
                   help="連續超限幀數（4 幀 ≈ 0.13s @30fps，可濾 1–3 幀運動暫態）")
    p.add_argument("--closing-margin", type=float, default=1.0)
    p.add_argument("--release-margin", type=float, default=5.0)
    p.add_argument("--refractory-s", type=float, default=1.0)
    p.add_argument("--static-eps", type=float, default=1.0,
                   help="準靜止判定：近 n_consec+1 幀位置全距 ≤ 此值才可鎖存"
                        "（排除高電流之開合運動暫態）")
    p.add_argument("--events-csv", default=None)
    sup_args, rest = p.parse_known_args()

    csv_path = Path(sup_args.events_csv) if sup_args.events_csv else (
        Path(__file__).parent /
        f"grasp_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

    sup = GraspSupervisor(sup_args.t_high, sup_args.n_consec,
                          sup_args.closing_margin, sup_args.release_margin,
                          sup_args.refractory_s, sup_args.static_eps, csv_path)
    install(sup)
    print(f"[grasp_supervisor] T_high={sup_args.t_high}  events → {csv_path}",
          flush=True)

    sys.argv = [sys.argv[0], *rest]           # 其餘引數交給 lerobot-record
    from lerobot.scripts.lerobot_record import main as record_main
    record_main()


if __name__ == "__main__":
    main()
