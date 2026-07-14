#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_from_dataset.py — 程式碼 1
從 LeRobot 資料集萃取「穩定握持階段」之夾爪電流統計，推導電流上限 T_high。

方法（與規格書 §2 定義一致）:
  1. 每一集: 對夾爪位置做中值平滑 g̃ → 取最小值 g_min（最閉合點）
  2. 穩定段 = { g̃ ≤ g_min + tol } 之最長連續區段
     tol = pos_tol_frac × 該集閉合深度（g_open − g_min），另可用 --pos-tol-abs 覆寫
     去除前緣 trim_start_s（接觸暫態）與尾端 trim_end_s
  3. 每集平均 μ_e = 穩定段電流平均；總平均 μ = 全部有效集 μ_e 之平均（兩層平均）
  4. 建議 T_high = max(μ + k·σ_between, pooled_P95)
     另輸出 ΔT_high = T_high − I_idle_demo（供執行期 idle 自動歸零）

用法:
  # 步驟 0: 先檢視資料集欄位，確認電流所在 key 與 index（強制）
  python calibrate_from_dataset.py --repo-id <repo_or_local_path> --inspect

  # 步驟 1: 正式分析
  python calibrate_from_dataset.py --repo-id <repo_or_local_path> \
      --gripper-pos-key observation.state --gripper-pos-index -1 \
      --current-key <確認後填入> --current-index <確認後填入> \
      --tool-name cookie --out thresholds_cookie.yaml --plot-dir ./calib_plots
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# 資料集載入（相容不同 lerobot 版本的模組路徑）
# ----------------------------------------------------------------------------

def load_dataset(repo_id: str, root: str | None):
    last_err = None
    for modpath in (
        "lerobot.common.datasets.lerobot_dataset",
        "lerobot.datasets.lerobot_dataset",
    ):
        try:
            mod = __import__(modpath, fromlist=["LeRobotDataset"])
            return mod.LeRobotDataset(repo_id, root=root) if root else mod.LeRobotDataset(repo_id)
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"無法載入 LeRobotDataset，請確認 lerobot 版本與安裝: {last_err}")


def get_fps(ds) -> float:
    for getter in (lambda: ds.fps, lambda: ds.meta.fps):
        try:
            v = getter()
            if v:
                return float(v)
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError("讀不到資料集 fps，請以 --fps 手動指定")


def num_episodes(ds) -> int:
    for getter in (lambda: ds.num_episodes, lambda: ds.meta.total_episodes,
                   lambda: len(ds.episode_data_index["from"])):
        try:
            v = getter()
            if v:
                return int(v)
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError("讀不到 episode 數量")


def episode_rows(ds, ep: int):
    # v2.x: ds.episode_data_index["from"/"to"]
    try:
        a = int(ds.episode_data_index["from"][ep])
        b = int(ds.episode_data_index["to"][ep])
        return ds.hf_dataset.select(range(a, b))
    except Exception:  # noqa: BLE001
        pass
    # v3.0: ds.meta.episodes 內含 dataset_from_index / dataset_to_index
    try:
        epi = ds.meta.episodes
        a = int(epi["dataset_from_index"][ep])
        b = int(epi["dataset_to_index"][ep])
        return ds.hf_dataset.select(range(a, b))
    except Exception:  # noqa: BLE001
        pass
    # 最後手段：以 episode_index 欄位過濾
    ei = np.asarray(ds.hf_dataset["episode_index"])
    idx = np.nonzero(ei == ep)[0]
    return ds.hf_dataset.select(idx.tolist())


def get_column(rows, key: str, index: int) -> np.ndarray:
    """取出指定 key 的第 index 維，回傳 shape=(T,) 的 float64 陣列。"""
    col = rows[key]
    arr = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in col])
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr[:, index].astype(np.float64)


# ----------------------------------------------------------------------------
# 訊號工具
# ----------------------------------------------------------------------------

def medfilt(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[j:j + k]) for j in range(len(x))])


def longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """回傳最長連續 True 區段之 [start, end)；無 True 回傳 (0, 0)。"""
    best_s, best_e, cur = 0, 0, None
    for k in range(len(mask)):
        if mask[k] and cur is None:
            cur = k
        if cur is not None and (not mask[k] or k == len(mask) - 1):
            e = k + 1 if mask[k] else k
            if e - cur > best_e - best_s:
                best_s, best_e = cur, e
            cur = None
    return best_s, best_e


# ----------------------------------------------------------------------------
# 單集分析
# ----------------------------------------------------------------------------

def post_open_window(g_s: np.ndarray, args):
    """post-open 模式：穩定握持段 = 第一次明顯開啟後、逐漸閉合到達之最低平台。

    適用於「episode 開頭夾爪已（空夾）閉合、且閉合位置低於實際握持位置」
    的資料（如 record-cookie）：全域最小值會誤標到空夾段，故改以
    「開啟 → 閉合 → 釋放前之最低點」定位真正握持平台。

    回傳 (dict(s, e, g_min, g_open, tol, release), None) 或 (None, 原因)。
    """
    g_lo, g_hi = float(g_s.min()), float(g_s.max())
    rng = g_hi - g_lo
    if rng <= 0:
        return None, "位置無變化"

    # 第一段明顯開啟（高於全幅 open_frac 處）
    above = g_s > g_lo + args.open_frac * rng
    if not above.any():
        return None, "無明顯開啟段"
    i0 = int(np.argmax(above))
    j = i0
    while j + 1 < len(g_s) and above[j + 1]:
        j += 1
    peak = float(g_s[i0:j + 1].max())

    # 開啟後追蹤 running-min；回升超過 release_frac×全幅 即視為釋放
    release_delta = args.release_frac * rng
    run_min, rel = float("inf"), len(g_s)
    for k in range(j, len(g_s)):
        v = float(g_s[k])
        if v < run_min:
            run_min = v
        elif v > run_min + release_delta:
            rel = k
            break
    g_min = run_min
    depth = peak - g_min
    if depth <= 0:
        return None, "開啟後無閉合"

    tol = args.pos_tol_abs if args.pos_tol_abs is not None else args.pos_tol_frac * depth
    mask = np.zeros(len(g_s), dtype=bool)
    mask[j:rel] = g_s[j:rel] <= g_min + tol
    s, e = longest_true_run(mask)
    return dict(s=s, e=e, g_min=g_min, g_open=peak, tol=float(tol), release=rel), None


def analyze_episode(g: np.ndarray, i: np.ndarray, fps: float, args):
    """回傳 (stats_dict, None) 或 (None, 排除原因字串)。

    g: 夾爪位置（已轉為「越小越閉」的工作座標）
    i: 電流（已取絕對值、乘 unit-scale、medfilt-3 平滑）
    """
    if len(g) < int(2 * fps):
        return None, "episode 過短"

    g_s = medfilt(g, args.smooth_k)
    n0 = max(3, int(args.idle_s * fps))

    if args.grasp_mode == "post-open":
        win, reason = post_open_window(g_s, args)
        if win is None:
            return None, reason
        s, e = win["s"], win["e"]
        g_min, g_open, tol = win["g_min"], win["g_open"], win["tol"]
    else:  # global-min（規格書 §2 原始定義）
        g_min = float(g_s.min())
        # 待機基準：開頭 idle_s 內的中位數
        g_open = float(np.median(g_s[:n0]))
        depth = g_open - g_min
        if depth <= 0:
            return None, "閉合深度 <= 0（檢查 closing-direction 設定）"
        tol = args.pos_tol_abs if args.pos_tol_abs is not None else args.pos_tol_frac * depth
        # 穩定握持段：最長連續之 g̃ ≤ g_min + tol
        mask = g_s <= g_min + tol
        s, e = longest_true_run(mask)

    # 待機電流：開頭 idle_s 段，要求位置穩定
    idle_ref = float(np.median(g_s[:n0]))
    idle_ok = float(np.max(np.abs(g_s[:n0] - idle_ref))) <= tol
    i_idle = float(np.mean(i[:n0])) if idle_ok else None
    k0 = s + int(args.trim_start_s * fps)
    k1 = e - int(args.trim_end_s * fps)
    if k1 - k0 < int(args.min_hold_s * fps):
        return None, f"穩定段過短（{(e - s) / fps:.2f}s，去頭尾後不足 {args.min_hold_s}s）"

    w = i[k0:k1]
    stats = dict(
        n=int(k1 - k0),
        t_start=k0 / fps,
        t_end=k1 / fps,
        mu=float(np.mean(w)),
        std=float(np.std(w, ddof=1)) if len(w) > 1 else 0.0,
        max=float(np.max(w)),
        p95=float(np.percentile(w, 95)),
        i_idle=i_idle,
        g_min=g_min,
        g_open=g_open,
        tol=float(tol),
        seg=(s, e),
        window=(k0, k1),
    )
    return stats, None


# ----------------------------------------------------------------------------
# 檢視模式
# ----------------------------------------------------------------------------

def run_inspect(ds):
    n = num_episodes(ds)
    try:
        fps = get_fps(ds)
    except RuntimeError:
        fps = float("nan")
    print(f"episodes = {n}, fps = {fps}")
    item = ds.hf_dataset[0]
    print("\n第 0 幀各欄位（影像類僅列 shape）:")
    for k, v in item.items():
        try:
            a = np.asarray(v)
            if a.ndim >= 3 or a.size > 64:  # 影像或大張量
                print(f"  {k:36s} shape={tuple(a.shape)}")
            else:
                with np.printoptions(precision=2, suppress=True):
                    print(f"  {k:36s} shape={tuple(a.shape)}  值={a.reshape(-1)}")
        except Exception:  # noqa: BLE001
            print(f"  {k:36s} <無法轉為陣列>")
    print("\n請由上表確認：夾爪位置 key/index、電流 key/index、單位。"
          "\n確認後以 --current-key / --current-index 正式執行分析。")


# ----------------------------------------------------------------------------
# 繪圖（論文圖素材；標籤用英文避免中文字型問題）
# ----------------------------------------------------------------------------

def save_plots(plot_dir: Path, examples: list, agg: dict, fps: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    for ep, g, i, st in examples:
        t = np.arange(len(g)) / fps
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        ax1.plot(t, g, lw=1)
        ax1.axhline(st["g_min"] + st["tol"], ls="--", lw=0.8)
        ax1.axvspan(st["window"][0] / fps, st["window"][1] / fps, alpha=0.2)
        ax1.set_ylabel("Gripper position")
        ax2.plot(t, i, lw=1)
        ax2.axhline(agg["mu"], ls="--", lw=0.8, label="mu (demo mean)")
        ax2.axhline(agg["t_high"], ls="-", lw=0.8, color="r", label="T_high")
        ax2.axvspan(st["window"][0] / fps, st["window"][1] / fps, alpha=0.2,
                    label="stable-grasp window")
        ax2.set_ylabel("Current")
        ax2.set_xlabel("Time (s)")
        ax2.legend(fontsize=8)
        fig.suptitle(f"Episode {ep}")
        fig.tight_layout()
        fig.savefig(plot_dir / f"episode_{ep:03d}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(agg["mu_list"], bins=15)
    ax.axvline(agg["mu"], ls="--", label="mu")
    ax.axvline(agg["t_high"], color="r", label="T_high")
    ax.set_xlabel("Per-episode stable-grasp mean current")
    ax.set_ylabel("Episodes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "summary_hist.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="從 LeRobot 資料集推導夾爪電流閾值")
    p.add_argument("--repo-id", required=True, help="HF repo id 或本機資料集路徑")
    p.add_argument("--root", default=None)
    p.add_argument("--inspect", action="store_true", help="僅列出欄位供確認 key/index")
    p.add_argument("--episodes", default=None, help="僅分析指定集，如 0,1,2（預設全部）")
    p.add_argument("--fps", type=float, default=None, help="覆寫 fps")

    p.add_argument("--gripper-pos-key", default="observation.state")
    p.add_argument("--gripper-pos-index", type=int, default=-1)
    p.add_argument("--current-key", default=None, help="電流所在欄位（--inspect 確認後填）")
    p.add_argument("--current-index", type=int, default=None)
    p.add_argument("--closing-direction", choices=["min", "max"], default="min",
                   help="min: 位置越小越閉合（預設，符合『位置最低點』定義）")
    p.add_argument("--no-abs", dest="abs_current", action="store_false",
                   help="不取電流絕對值（預設取絕對值）")
    p.add_argument("--unit-scale", type=float, default=1.0,
                   help="電流單位換算係數，如 STS3215 raw→mA 約 6.5（需實機驗證）")

    p.add_argument("--grasp-mode", choices=["global-min", "post-open"],
                   default="global-min",
                   help="global-min: 規格書 §2（全域最閉合點）；"
                        "post-open: 第一次開啟後逐漸閉合之最低平台"
                        "（episode 開頭已空夾閉合時使用）")
    p.add_argument("--open-frac", type=float, default=0.5,
                   help="post-open: 開啟段判定 = 位置 > 全幅此比例處")
    p.add_argument("--release-frac", type=float, default=0.1,
                   help="post-open: 自最低點回升超過全幅此比例即視為釋放")
    p.add_argument("--pos-tol-frac", type=float, default=0.05,
                   help="穩定段容差 = 此比例 × 每集閉合深度")
    p.add_argument("--pos-tol-abs", type=float, default=None,
                   help="以絕對值覆寫容差（位置單位）")
    p.add_argument("--smooth-k", type=int, default=5, help="位置中值平滑窗")
    p.add_argument("--trim-start-s", type=float, default=0.3)
    p.add_argument("--trim-end-s", type=float, default=0.1)
    p.add_argument("--min-hold-s", type=float, default=0.5)
    p.add_argument("--idle-s", type=float, default=0.5)
    p.add_argument("--k-sigma", type=float, default=2.0,
                   help="T_high = μ + k·σ_between；易碎物可改 1.0（較保守）")
    p.add_argument("--exclude-outliers", action="store_true",
                   help="以 IQR 圍籬（Q1−1.5·IQR, Q3+1.5·IQR on μ_e）剔除離群集")

    p.add_argument("--tool-name", default="cookie")
    p.add_argument("--out", default="thresholds_cookie.yaml")
    p.add_argument("--csv", default=None, help="每集統計 CSV（預設 <out>.per_episode.csv）")
    p.add_argument("--plot-dir", default=None)
    p.add_argument("--plot-episodes", type=int, default=3)
    args = p.parse_args()

    ds = load_dataset(args.repo_id, args.root)

    if args.inspect:
        run_inspect(ds)
        return

    if args.current_key is None or args.current_index is None:
        sys.exit("錯誤：必須先以 --inspect 確認電流欄位後，"
                 "以 --current-key 與 --current-index 明確指定（避免平均到錯誤欄位）。")

    fps = args.fps or get_fps(ds)
    n_ep = num_episodes(ds)
    ep_list = ([int(x) for x in args.episodes.split(",")]
               if args.episodes else list(range(n_ep)))

    per_ep, excluded, examples = [], [], []
    for ep in ep_list:
        rows = episode_rows(ds, ep)
        g = get_column(rows, args.gripper_pos_key, args.gripper_pos_index)
        if args.closing_direction == "max":
            g = -g  # 轉為「越小越閉」的工作座標
        i = get_column(rows, args.current_key, args.current_index)
        if args.abs_current:
            i = np.abs(i)
        i = medfilt(i * args.unit_scale, 3)

        st, reason = analyze_episode(g, i, fps, args)
        if st is None:
            excluded.append((ep, reason))
            continue
        st["ep"] = ep
        per_ep.append(st)
        if len(examples) < args.plot_episodes:
            examples.append((ep, g, i, st))

    if len(per_ep) < 3:
        sys.exit(f"有效集數不足（{len(per_ep)}），排除原因：{excluded}")

    # ---- 離群集剔除（選用；IQR 圍籬 on μ_e）----
    if args.exclude_outliers and len(per_ep) >= 5:
        mus_all = np.array([s["mu"] for s in per_ep])
        q1, q3 = np.percentile(mus_all, [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers = [s for s in per_ep if not (lo <= s["mu"] <= hi)]
        if outliers:
            per_ep = [s for s in per_ep if lo <= s["mu"] <= hi]
            for s in outliers:
                excluded.append((s["ep"],
                                 f"離群值 μ_e={s['mu']:.2f}"
                                 f"（IQR 圍籬 [{lo:.2f}, {hi:.2f}]）"))

    # ---- 聚合：兩層平均（使用者定義之主結果）----
    mu_list = np.array([s["mu"] for s in per_ep])
    mu = float(np.mean(mu_list))
    sigma_b = float(np.std(mu_list, ddof=1))
    # pooled 上界：以「各集窗口 P95 / max 的最大值」彙整（免重存全部窗口樣本）
    p95_pool = float(np.max([s["p95"] for s in per_ep]))
    max_pool = float(np.max([s["max"] for s in per_ep]))
    idle_vals = [s["i_idle"] for s in per_ep if s["i_idle"] is not None]
    i_idle = float(np.mean(idle_vals)) if idle_vals else float("nan")

    t_high = max(mu + args.k_sigma * sigma_b, p95_pool)
    hyst = max(0.3 * (mu - i_idle), 1e-6) if np.isfinite(i_idle) else 0.3 * sigma_b
    t_stall = 1.3 * max_pool
    delta_t_high = t_high - i_idle if np.isfinite(i_idle) else float("nan")

    # ---- 報表 ----
    print("=" * 64)
    print(f"穩定握持電流統計  工具={args.tool_name}  有效集數={len(per_ep)}/{len(ep_list)}")
    print(f"  兩層平均 μ（主結果）      = {mu:.2f}")
    print(f"  集間標準差 σ_between      = {sigma_b:.2f}")
    print(f"  各集窗口 P95 之最大值     = {p95_pool:.2f}")
    print(f"  各集窗口 max 之最大值     = {max_pool:.2f}")
    print(f"  示教待機電流 I_idle_demo  = {i_idle:.2f}（{len(idle_vals)} 集有效）")
    print("-" * 64)
    print(f"  建議 T_high  = max(μ + {args.k_sigma:g}σ, P95) = {t_high:.2f}")
    print(f"  建議 T_low   = T_high − hysteresis = {t_high - hyst:.2f}")
    print(f"  建議 T_stall = 1.3 × max = {t_stall:.2f}")
    print(f"  ΔT_high（執行期 idle 歸零用）= {delta_t_high:.2f}")
    if excluded:
        print(f"  排除 {len(excluded)} 集: {excluded}")
        if len(excluded) / len(ep_list) > 0.2:
            print("  ⚠ 排除率 > 20%，請調整 --pos-tol-frac 或 --min-hold-s")
    print("=" * 64)

    # ---- 每集 CSV ----
    csv_path = Path(args.csv or (str(args.out) + ".per_episode.csv"))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["ep", "t_start_s", "t_end_s", "n_frames",
                      "mu_e", "std_e", "max_e", "p95_e", "i_idle_e"])
        for s in per_ep:
            wtr.writerow([s["ep"], f"{s['t_start']:.2f}", f"{s['t_end']:.2f}", s["n"],
                          f"{s['mu']:.3f}", f"{s['std']:.3f}", f"{s['max']:.3f}",
                          f"{s['p95']:.3f}",
                          f"{s['i_idle']:.3f}" if s["i_idle"] is not None else ""])
        for ep, reason in excluded:
            wtr.writerow([ep, "", "", "", "", "", "", "", f"EXCLUDED: {reason}"])

    # ---- YAML（相容 GraspFeedbackConfig / thresholds.yaml）----
    yaml_text = f"""# 由 calibrate_from_dataset.py 產生（資料驅動閾值）
# dataset: {args.repo_id}  valid_episodes: {len(per_ep)}/{len(ep_list)}  k_sigma: {args.k_sigma:g}
{args.tool_name}:
  closing_sign: {-1 if args.closing_direction == 'min' else 1}
  delta_t_high_ma: {delta_t_high:.2f}
  hysteresis_ma: {hyst:.2f}
  t_stall_ma: {t_stall:.2f}
  # 參考統計（絕對值，單位 = 記錄單位 × unit_scale {args.unit_scale:g}）
  stats:
    mu_grasp: {mu:.2f}
    sigma_between: {sigma_b:.2f}
    pooled_p95: {p95_pool:.2f}
    pooled_max: {max_pool:.2f}
    i_idle_demo: {i_idle:.2f}
    t_high_abs: {t_high:.2f}
"""
    Path(args.out).write_text(yaml_text, encoding="utf-8")
    print(f"已輸出: {args.out} 與 {csv_path}")

    if args.plot_dir:
        save_plots(Path(args.plot_dir),
                   examples,
                   dict(mu=mu, t_high=t_high, mu_list=mu_list),
                   fps)
        print(f"已輸出圖檔至: {args.plot_dir}")


if __name__ == "__main__":
    main()
