#!/usr/bin/env python3
"""
即時夾爪電流監控工具
在錄製 lerobot 資料集的同時，即時顯示 SO101 夾爪電流變化圖。

使用方式：
  1. 先啟動此腳本
  2. 再啟動 lerobot-record 開始錄製

原理：錄製腳本透過 /tmp/lerobot_gripper_current 暫存檔傳遞電流資料，
      本腳本即時讀取並繪圖。

執行：
  python current_test/plot_gripper_current.py
  python current_test/plot_gripper_current.py --window 60 --interval 50
"""

import argparse
import os
import time
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.ticker as ticker
import numpy as np

TEMP_FILE = "/tmp/lerobot_gripper_current"

# STS3215 電流單位換算：每個 raw count ≈ 6.5 mA（依實際硬體調整）
CURRENT_MA_PER_UNIT = 6.5


def parse_args():
    parser = argparse.ArgumentParser(description="即時夾爪電流監控")
    parser.add_argument(
        "--window", type=float, default=30.0,
        help="顯示視窗時間長度（秒，預設 30）"
    )
    parser.add_argument(
        "--interval", type=int, default=50,
        help="圖表更新間隔（毫秒，預設 50）"
    )
    parser.add_argument(
        "--raw", action="store_true",
        help="顯示 raw ADC 值而非換算後的 mA"
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="錄製結束後將資料存成 CSV，例如 --save output.csv"
    )
    return parser.parse_args()


def clear_temp_file():
    """清除暫存檔，開始新的一段監控"""
    try:
        open(TEMP_FILE, "w").close()
    except OSError:
        pass


class CurrentMonitor:
    def __init__(self, window_s: float, use_raw: bool, save_path: str | None):
        self.window_s = window_s
        self.use_raw = use_raw
        self.save_path = save_path

        self.times: deque[float] = deque()
        self.values: deque[float] = deque()
        self.all_times: list[float] = []
        self.all_values: list[float] = []

        self._file_pos = 0          # 已讀到暫存檔的位元組位置
        self._start_time: float | None = None
        self._last_data_time: float | None = None

        # ── 建立圖表 ──────────────────────────────────────────────
        self.fig, self.ax = plt.subplots(figsize=(10, 5))
        self.fig.patch.set_facecolor("#1e1e2e")
        self.ax.set_facecolor("#181825")

        self.line, = self.ax.plot([], [], color="#89dceb", linewidth=1.5, label="夾爪電流")
        self.fill = None

        ylabel = "電流（raw ADC）" if use_raw else "電流（mA）"
        self.ax.set_ylabel(ylabel, color="#cdd6f4", fontsize=11)
        self.ax.set_xlabel("時間（秒）", color="#cdd6f4", fontsize=11)
        self.ax.tick_params(colors="#cdd6f4")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#45475a")
        self.ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        self.ax.grid(True, color="#313244", linestyle="--", linewidth=0.5)
        self.ax.grid(True, which="minor", color="#262637", linestyle=":", linewidth=0.3)

        # 資訊文字框
        info_kw = dict(transform=self.ax.transAxes, fontsize=10,
                       color="#cdd6f4", verticalalignment="top",
                       bbox=dict(boxstyle="round,pad=0.4", facecolor="#313244", alpha=0.8))
        self.text_cur = self.ax.text(0.01, 0.98, "", **info_kw)
        self.text_stats = self.ax.text(0.99, 0.98, "", ha="right", **info_kw)

        self.ax.set_title("SO101 夾爪電流即時監控", color="#cdd6f4", fontsize=13, pad=10)
        self.fig.tight_layout()

        # 等待提示
        self._waiting_text = self.ax.text(
            0.5, 0.5, "等待錄製開始...\n請啟動 lerobot-record",
            transform=self.ax.transAxes, ha="center", va="center",
            fontsize=14, color="#f38ba8",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#313244", alpha=0.9),
        )

    def _read_new_lines(self) -> list[tuple[float, float]]:
        """只讀取暫存檔中新增的行"""
        results = []
        try:
            if not os.path.exists(TEMP_FILE):
                return results
            with open(TEMP_FILE, "r") as f:
                f.seek(self._file_pos)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ts_str, val_str = line.split(",", 1)
                        results.append((float(ts_str), float(val_str)))
                    except ValueError:
                        continue
                self._file_pos = f.tell()
        except OSError:
            pass
        return results

    def _convert(self, raw: float) -> float:
        return raw if self.use_raw else raw * CURRENT_MA_PER_UNIT

    def update(self, frame):
        new_points = self._read_new_lines()

        for ts, raw in new_points:
            if self._start_time is None:
                self._start_time = ts
            val = self._convert(raw)
            rel_t = ts - self._start_time
            self.times.append(rel_t)
            self.values.append(val)
            self.all_times.append(rel_t)
            self.all_values.append(val)
            self._last_data_time = rel_t

        # 移除超出視窗的舊資料
        if self._last_data_time is not None:
            cutoff = self._last_data_time - self.window_s
            while self.times and self.times[0] < cutoff:
                self.times.popleft()
                self.values.popleft()

        if not self.times:
            return self.line, self.text_cur, self.text_stats

        # 有資料後隱藏等待提示
        if self._waiting_text.get_visible():
            self._waiting_text.set_visible(False)

        t_arr = np.array(self.times)
        v_arr = np.array(self.values)

        self.line.set_data(t_arr, v_arr)

        # 更新填色區域
        if self.fill:
            self.fill.remove()
        self.fill = self.ax.fill_between(t_arr, v_arr, alpha=0.15, color="#89dceb")

        # 自動縮放
        self.ax.set_xlim(t_arr[0], max(t_arr[-1], t_arr[0] + self.window_s))
        ymin, ymax = v_arr.min(), v_arr.max()
        margin = max((ymax - ymin) * 0.2, 5.0)
        self.ax.set_ylim(ymin - margin, ymax + margin)

        # 更新資訊文字
        unit = "raw" if self.use_raw else "mA"
        self.text_cur.set_text(f"目前: {v_arr[-1]:.1f} {unit}")
        elapsed = self._last_data_time or 0
        n = len(self.all_values)
        self.text_stats.set_text(
            f"最大: {max(self.all_values):.1f} {unit}  "
            f"最小: {min(self.all_values):.1f} {unit}  "
            f"平均: {np.mean(self.all_values):.1f} {unit}\n"
            f"已錄: {elapsed:.1f}s  共 {n} 筆"
        )

        return self.line, self.text_cur, self.text_stats

    def save_csv(self):
        if not self.save_path or not self.all_times:
            return
        unit = "raw" if self.use_raw else "mA"
        try:
            with open(self.save_path, "w") as f:
                f.write(f"time_s,gripper_current_{unit}\n")
                for t, v in zip(self.all_times, self.all_values):
                    f.write(f"{t:.3f},{v:.2f}\n")
            print(f"\n資料已儲存至 {self.save_path}（{len(self.all_times)} 筆）")
        except OSError as e:
            print(f"\n儲存失敗: {e}")


def main():
    args = parse_args()

    print("=" * 55)
    print("  SO101 夾爪電流即時監控")
    print("=" * 55)
    print(f"  暫存檔 : {TEMP_FILE}")
    print(f"  顯示視窗: {args.window} 秒")
    print(f"  更新間隔: {args.interval} ms")
    print(f"  單位    : {'raw ADC' if args.raw else 'mA（raw × 6.5）'}")
    if args.save:
        print(f"  儲存至  : {args.save}")
    print("-" * 55)
    print("請啟動 lerobot-record，圖表將自動開始顯示。")
    print("關閉圖表視窗即可結束監控。")
    print("=" * 55)

    # 清除舊的暫存資料，從頭開始
    clear_temp_file()

    monitor = CurrentMonitor(
        window_s=args.window,
        use_raw=args.raw,
        save_path=args.save,
    )

    ani = animation.FuncAnimation(
        monitor.fig,
        monitor.update,
        interval=args.interval,
        blit=False,
        cache_frame_data=False,
    )

    try:
        plt.show()
    finally:
        if args.save:
            monitor.save_csv()
        print("監控結束。")


if __name__ == "__main__":
    main()
