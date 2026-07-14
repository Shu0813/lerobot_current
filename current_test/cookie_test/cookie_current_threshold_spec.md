# 資料驅動之夾爪電流閾值萃取規格（夾餅乾任務，50 集）

> 目的：從 50 集夾餅乾示教資料集，自動推導穩定握持電流統計與電流上限 T_high，
> 取代人工校正程序。供 Claude Code (Opus) 依此驗證、補完與整合。
> 參考實作：`calibrate_from_dataset.py`（程式碼 1，核心演算法已通過合成波形驗證）。

---

## 0. 與既有規格的關係

- `gripper_current_feedback_spec.md`（前份規格）之 **§6 人工校正 CLI 在本任務由本文件之資料驅動流程取代**。
- 狀態機（MONITOR/LATCHED/不應期）、控制迴圈整合點、失效處理、執行期測試，**全部沿用前份規格 §4–§10**，不重複定義。
- 本文件輸出之 YAML 條目與前份 `GraspFeedbackConfig` / `thresholds.yaml` 格式相容，可直接載入。

---

## 1. 目標

1. 每一集找出「穩定握持段」，計算該段電流平均 μ_e。
2. 兩層平均：μ = mean(μ_e)（50 集），並附 σ_between、各集 P95/max 上界統計。
3. 推導並輸出：T_high、hysteresis、T_stall、ΔT_high（執行期 idle 歸零用）。
4. 產出論文可用素材：每集統計 CSV、範例集軌跡圖（含窗口標示）、μ_e 分布直方圖。

---

## 2. 正式定義（實作與測試以此為準）

設某集夾爪位置序列 g（工作座標：**值越小越閉合**；若實機相反，載入時取負轉換），電流序列 i（取絕對值 → 乘 unit_scale → median-of-3 平滑）。

1. 位置平滑：g̃ = median-of-k(g)，k = 5。
2. 開啟基準：g_open = median(g̃[0 : idle_s·fps])，idle_s = 0.5。
3. 最閉合點：g_min = min(g̃)；閉合深度 depth = g_open − g_min（≤ 0 則該集無效）。
4. 容差：tol = pos_tol_frac × depth（預設 0.05），可用絕對值覆寫。
5. 穩定握持段：mask = { g̃ ≤ g_min + tol } 之**最長連續區段** [s, e)。
6. 有效窗口：[k0, k1) = [s + trim_start_s·fps, e − trim_end_s·fps)，
   trim_start_s = 0.3（排除接觸瞬間電流尖峰）、trim_end_s = 0.1（排除釋放前緣）。
   若窗口長 < min_hold_s（0.5 s）→ 該集排除並記錄原因。
7. 每集統計：μ_e = mean(i[k0:k1])，另記 std_e、max_e、p95_e。
8. 待機電流：i_idle_e = mean(i[0 : idle_s·fps])，僅在該段位置波動 ≤ tol 時有效。

聚合（N 集有效）：
- **μ = mean(μ_e)** ← 兩層平均，主結果（每集穩定段先平均、再對 50 集平均）
- σ_between = std(μ_e, ddof=1)
- P95_pool = max(p95_e)、max_pool = max(max_e)（上界彙整）
- I_idle_demo = mean(i_idle_e)

---

## 3. 閾值公式與理由

| 參數 | 公式 | 理由 |
|---|---|---|
| T_high | max(μ + k·σ_between, P95_pool)，預設 k = 2 | 高於示教之自然變異，正常夾取不誤觸發；異常過夾（物件偏厚、對位偏差）才鎖存 |
| k 取捨 | 易碎物（餅乾）防壓碎優先 → k = 1 | 較保守，代價是偶發過早鎖存；取捨須在論文寫明 |
| hysteresis | 0.3 × (μ − I_idle_demo) | T_low = T_high − hysteresis，防抖動 |
| T_stall | 1.3 × max_pool | 硬性保護，且不得超過伺服規格上限 |
| ΔT_high | T_high − I_idle_demo | 執行期以 T_high = I_idle_runtime + ΔT_high 抗溫漂 |

n = 50 之統計基礎遠優於先前小樣本實驗，論文可正面陳述；建議同時報告 μ ± σ 與有效集數。

---

## 4. CLI 介面（已實作於程式碼 1）

```
--repo-id（必填）  --root  --inspect  --episodes  --fps
--gripper-pos-key（預設 observation.state） --gripper-pos-index（預設 -1）
--current-key --current-index（分析時必填，見 §5 安全規則）
--closing-direction {min,max}（預設 min）  --no-abs  --unit-scale（預設 1.0）
--pos-tol-frac 0.05  --pos-tol-abs  --smooth-k 5
--trim-start-s 0.3  --trim-end-s 0.1  --min-hold-s 0.5  --idle-s 0.5
--k-sigma 2.0  --tool-name cookie  --out  --csv  --plot-dir  --plot-episodes 3
```

---

## 5. 輸入資料 schema：待確認清單（Claude Code 第一步）

**安全規則：`--current-key/--current-index` 未明確指定即中止**，強制先跑
`--inspect` 確認，避免默默平均到錯誤欄位。

- [ ] 電流存放位置：獨立 key（如 `observation.current`）或併入 `observation.state` 的額外維度？index 為何？
- [ ] 電流單位：raw LSB 或已換算 mA？（STS3215 標稱約 6.5 mA/LSB，需實機驗證）→ 決定 `--unit-scale`
- [ ] 夾爪位置維度 index（預設取 state 最後一維）與方向（越小越閉？）→ `--closing-direction`
- [ ] 資料集 fps 與 lerobot 版本（loader 已相容新舊模組路徑，仍需實測）
- [ ] 每集是否含釋放動作（影響窗口尾端；演算法以最長連續段處理，多段夾取取最長者）

---

## 6. 輸出

1. Console 報表：μ、σ_between、P95_pool、max_pool、I_idle_demo、建議 T_high/T_low/T_stall/ΔT_high、排除清單。
2. `<out>.per_episode.csv`：每集 ep、窗口起迄、μ_e、std_e、max_e、p95_e、i_idle_e；排除集附原因。
3. `thresholds_cookie.yaml`：相容 `GraspFeedbackConfig` 之條目 ＋ `stats` 溯源區塊（dataset、有效集數、k 值）——論文再現性用。
4. 圖（`--plot-dir`）：前 3 集雙欄軌跡圖（位置＋電流，窗口著色、μ 與 T_high 水平線）與 μ_e 直方圖。**可直接作為論文圖**；標籤為英文以避免 matplotlib 中文字型問題。

---

## 7. 例外處理

| 情況 | 行為 |
|---|---|
| 窗口過短 / 深度 ≤ 0 | 該集排除，CSV 與報表記錄原因 |
| 排除率 > 20% | 警告，建議調整 pos-tol-frac 或 min-hold-s |
| 有效集 < 3 | 中止（統計無意義） |
| idle 段位置不穩 | 該集 i_idle 記為無效，不納入 I_idle_demo |
| current-key/index 未指定 | 中止並提示先 --inspect |

---

## 8. 單元測試情境（Claude Code 需補齊為 pytest；U1 已於交付前以合成波形驗證通過）

- U1 梯形軌跡（開→閉→持→開）＋已知電流（idle 50 / 接觸尖峰 400 / 穩態 200 / 釋放 350）：
  窗口落在持握段、μ_e ≈ 200（尖峰被 trim 排除）、i_idle = 50。
- U2 尖峰移至穩定段中段（單幀 2×）：median-of-3 後對 μ_e 影響 < 1%。
- U3 位置兩段觸底（短 0.3 s ＋ 長 2 s）：取最長段。
- U4 持握 0.6 s、trim 後不足 min_hold_s：正確排除且原因正確。
- U5 `--closing-direction max`（位置越大越閉）：結果與 U1 鏡像一致。
- U6 聚合：3 集 μ_e = {200, 210, 190} → μ = 200、σ = 10、T_high(k=2) = 220，
  且 T_high 取 max(μ+kσ, P95_pool) 分支正確。

真實資料 sanity（驗收準則）：排除率 < 20%；I_idle_demo < μ < max_pool；
T_high ≥ P95_pool；CSV / YAML / 圖全數產出。

---

## 9. 與執行期 GraspSupervisor 的銜接

1. LLM 分派「夾餅乾」→ 載入 cookie 的 ACT checkpoint ＋ `thresholds_cookie.yaml` 條目。
2. Episode 開頭量測 I_idle_runtime（0.5 s）→ T_high = I_idle_runtime + ΔT_high。
3. 狀態機、鎖存、不應期依前份規格 §4；閘控點在 temporal ensembling 之後、`send_action` 之前。

---

## 10. Claude Code 實作順序

1. 讀本規格與 `calibrate_from_dataset.py`；跑 §5 清單（--inspect 於實際資料集）。
2. 補齊 §8 之 pytest（U1–U6），全過。
3. 於 50 集資料正式執行，檢查 §8 驗收準則與圖檔。
4. 依 §9 將 YAML 接入 GraspSupervisor 載入流程（前份規格 §7–§8 之模組）。

---

## 11. 論文論述模板

「監督層之電流上限並非人工指定，而是由 50 集示教資料之穩定握持統計自動推導：
取各集穩定握持段之平均電流，再對全體示教取平均（μ ± σ），並以 μ + kσ 與示教
P95 上界之較大者作為 T_high。此設計使安全邊界與模仿學習之示教分布一致，對
易碎物（餅乾）任務即『不超過人類示教之握持力度』的量化實現。」
