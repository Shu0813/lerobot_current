# 夾爪電流訊號濾波規格書
## Causal Deadband Filter with Persistence Confirmation

> 目的：提供給 Claude Code / Codex 的實作規格。
> 適用範圍:LeRobot ACT 訓練資料前處理 + 線上推論前處理,兩者必須使用**同一份濾波實作**。

---

## 1. 背景與目標

- 機器人系統:leader-follower 夾爪手臂,observation state 為 7 維 = 6 個關節角 + 1 個夾爪電流(**index 6,最後一維**)。
- 擷取頻率:**30 Hz**(frame 間隔 ≈ 33.3 ms)。
- 電流值為整數量化訊號,靜止時存在 **±1 unit 的量化抖動**(在相鄰兩個整數值間來回跳動)。
- **重要訊號特徵**:幅度 ≥ 2 unit 的跳變與峰值(對應抓取接觸、握持、釋放等事件),其中部分峰值僅持續 1–2 frame,**不可被濾除或延遲**。

### 目標
1. 移除 ±1 的量化抖動。
2. 完整保留幅度 ≥ 2 unit 的峰值,且**零延遲**(峰值出現的那一幀,濾波輸出立即跟上)。
3. 訓練資料(離線批次)與推論(線上逐幀)的濾波輸出 **bit-level 完全一致**。
4. 緩慢但真實的電流爬升(每次只 +1,但持續存在)不可被永久壓制。

### 為何不用其他方法(決策紀錄)

| 方法 | 問題 |
|---|---|
| EMA / 移動平均 | 線性低通,削峰 + 拖尾,已實測不可用 |
| 置中中值濾波 (centered median) | 非因果,推論端無法使用 → train/inference mismatch |
| 因果中值濾波 (k=5, 只看過去) | 峰值起始延遲最多 2 frame (≈66 ms);1–2 frame 的窄 spike 會被直接吃掉 |
| Hampel filter | 同樣依賴窗口,有延遲;且 MAD 在大量恆定值的量化訊號上常為 0,行為不穩定 |
| **Causal deadband + 持續確認(本方案)** | 零延遲保峰、O(1) 狀態、串流/批次可完全等價;唯一弱點(壓制緩慢爬升)由持續確認機制解決 |

---

## 2. 演算法規格

### 2.1 狀態變數

| 變數 | 型別 | 初始值 | 意義 |
|---|---|---|---|
| `y` | float | 第一個輸入值 `x[0]` | 目前的保持輸出值 |
| `cand` | float or None | None | 持續確認中的候選值 |
| `count` | int | 0 | 候選值已連續出現的幀數 |

### 2.2 參數

| 參數 | 預設值 | 意義 |
|---|---|---|
| `T_JUMP` | 1.5 | 跳變閾值(原始電流單位)。`|x - y| > T_JUMP` 視為真實事件,立即放行。1.5 介於抖動幅度 1 與最小重要跳變 2 之間 |
| `M_CONFIRM` | 5 | 持續確認幀數。小偏差(=±1)若連續出現 M 幀(30Hz 下 ≈167ms)則接受為新基準值 |

### 2.3 逐幀更新邏輯(pseudocode)

```
function step(x):
    if |x - y| > T_JUMP:
        # 大跳變 → 真實事件,零延遲放行
        y = x
        cand = None; count = 0
    elif x == y:
        # 回到基準值 → 候選清空(±1 來回抖動永遠走到這裡被重置)
        cand = None; count = 0
    else:
        # 小偏差(0 < |x-y| <= T_JUMP)
        if cand is not None and x == cand:
            count += 1
        else:
            cand = x; count = 1
        if count >= M_CONFIRM:
            # 小偏差持續存在 → 是真實的緩慢變化,接受
            y = cand
            cand = None; count = 0
    return y
```

### 2.4 行為驗證(設計時推導,必須寫成單元測試)

| 輸入情境 | 預期輸出 |
|---|---|
| `3,4,3,4,3,4,...`(±1 抖動) | 全部輸出 3(候選每次被 `x==y` 重置,永遠到不了 M) |
| `3,3,9,9,3`(2-frame 窄峰) | `3,3,9,9,3`(完整保留,零延遲) |
| `3,3,8,3,3`(1-frame spike) | `3,3,8,3,3`(完整保留) |
| `3,4,4,4,4,4,...`(持續 +1) | 前 M-1 幀輸出 3,第 M 幀起輸出 4 |
| `3,4,5,7,10`(快速爬升,每步 ≥2 除了第一步) | `3,3,5,7,10`(只有 3→4 這步被暫時擋住;一旦 |x-y|=|5-3|=2 > 1.5 即放行) |

---

## 3. 程式架構

```
src/current_filter/
├── __init__.py
├── filter.py            # 核心演算法(唯一實作來源,訓練/推論共用)
├── dataset_rewrite.py   # 離線:重寫 LeRobotDataset 的電流維度
└── tests/
    └── test_filter.py   # 單元測試
scripts/
├── filter_dataset.py    # CLI:產生濾波後的資料集副本 + 重算 stats
└── plot_filter_check.py # 視覺化驗證:濾波前後疊圖
```

### 3.1 `filter.py` — 核心(規格)

```python
import numpy as np

class CausalDeadbandFilter:
    """串流版。推論端使用。每個 episode 開始時必須呼叫 reset()。"""

    def __init__(self, t_jump: float = 1.5, m_confirm: int = 5):
        self.t_jump = t_jump
        self.m_confirm = m_confirm
        self.reset()

    def reset(self) -> None:
        self._y = None          # None 表示尚未收到第一個樣本
        self._cand = None
        self._count = 0

    def step(self, x: float) -> float:
        x = float(x)
        if self._y is None:
            self._y = x
            return self._y
        # ...依照 2.3 的 pseudocode 實作...
        return self._y


def filter_offline(x: np.ndarray,
                   t_jump: float = 1.5,
                   m_confirm: int = 5) -> np.ndarray:
    """批次版。訓練資料前處理使用。
    實作要求:內部直接建立 CausalDeadbandFilter 逐幀呼叫 step(),
    不要另寫一份向量化邏輯 —— 用同一份程式碼保證一致性。
    30Hz、單通道、episode 長度數百~數千幀,Python 迴圈效能完全足夠。
    """
    f = CausalDeadbandFilter(t_jump, m_confirm)
    return np.array([f.step(v) for v in x], dtype=np.float32)
```

**關鍵設計約束:`filter_offline` 必須是 `CausalDeadbandFilter` 的薄包裝。** 嚴禁為了效能寫第二份向量化實作,這是 train/inference 一致性的根本保證。

### 3.2 `dataset_rewrite.py` / `scripts/filter_dataset.py` — 訓練端整合

流程:

1. 載入原始 `LeRobotDataset`。
2. **逐 episode** 取出 `observation.state[:, 6]`(電流通道),呼叫 `filter_offline()`。
   - ⚠️ 必須以 episode 為單位濾波並在 episode 邊界重置,**絕不可跨 episode 連續濾波**(episode 間電流不連續,且推論時每個 episode 也會 reset)。
3. 寫回新的資料集副本(建議命名:`<原資料集名>_filtcur`),原始資料集保持不動。
4. **重新計算 dataset statistics**(`observation.state` 的 mean/std/min/max)。
   - 這一步不可省略:ACT 的輸入 normalization 依賴 stats,濾波後電流通道的分布會改變(抖動消失 → std 變小)。若沿用舊 stats,等於對濾波後訊號做了錯誤的標準化。
5. `action` 不做任何修改(濾波只針對 observation 的電流感測值;若 action 也包含夾爪指令,那是指令值不是感測值,不需濾波)。

CLI 介面:

```bash
python scripts/filter_dataset.py \
    --repo-id <原資料集> \
    --output-repo-id <原資料集>_filtcur \
    --current-dim 6 \
    --t-jump 1.5 \
    --m-confirm 5
```

### 3.3 推論端整合

在現有的推論迴圈中,於 **取得 raw observation 之後、送入 policy 之前** 插入:

```python
filt = CausalDeadbandFilter(t_jump=1.5, m_confirm=5)

# --- 每個 episode 開始 ---
policy.reset()
filt.reset()          # 與 policy.reset() 成對出現,缺一不可

# --- 每一幀 ---
obs = robot.capture_observation()
state = obs["observation.state"]          # raw(未 normalize)的 7 維
state[6] = filt.step(state[6])            # 只動電流維度
# 之後照原流程 normalize + policy.select_action(obs)
```

注意事項:
- 濾波作用在 **raw(pre-normalization)空間**,因為 `T_JUMP=1.5` 是以原始電流單位定義的。這與既有的 sensitivity sweep 在 raw 空間操作的慣例一致。
- 訓練用了濾波資料集的模型,推論就**必須**掛濾波;`model-mix-nocurrent` 不使用電流維度,不受影響,但若兩個模型共用同一份推論腳本,對 nocurrent 模型掛濾波也無害(該維度被忽略)。
- 既有的離線評估腳本(phase-conditional MSE、Captum 分析)讀取的若是濾波後資料集,輸入端自然一致,不需額外修改;但 **sensitivity sweep 的掃描範圍**應改用濾波後資料的觀測範圍。

---

## 4. 單元測試規格(`tests/test_filter.py`)

必須全部通過才算實作完成:

1. **`test_stream_equals_offline`**:隨機整數序列(含抖動與跳變)x 1000 幀,驗證
   `filter_offline(x) == [f.step(v) for v in x]` 完全相等(本測試在「薄包裝」設計下必然通過,留著防止未來有人改寫成第二份實作)。
2. **`test_jitter_removed`**:輸入 `[3,4,3,4,...]` x 100,輸出全為 3。
3. **`test_narrow_peak_preserved_zero_latency`**:輸入 `[3,3,9,9,3,3]`,輸出逐幀相等;特別斷言 index 2 的輸出 == 9(零延遲)。
4. **`test_single_frame_spike_preserved`**:`[3,3,8,3,3]` → 原樣輸出。
5. **`test_slow_drift_accepted`**:`[3] + [4]*20`,前段輸出 3,自第 `1+M_CONFIRM` 幀起(含)輸出 4。
6. **`test_reset_between_episodes`**:兩段序列分別濾波 == 串接後在邊界手動 reset 的結果;且**不等於**不 reset 直接串接的結果(構造一個會暴露差異的案例)。
7. **`test_first_sample_passthrough`**:任意首樣本直接輸出自身。

---

## 5. 驗證計畫(實作完成後執行)

### 5.1 訊號層驗證(`scripts/plot_filter_check.py`)
- 隨機抽 5 個 episode,畫「原始電流 vs 濾波後電流」疊圖,並標出 grip onset / release 附近區段放大圖。
- 量化指標:
  - **抖動消除率**:相鄰幀 |Δ|==1 的轉換次數,濾波前 vs 後(預期大幅下降)。
  - **峰值保留率**:用 `scipy.signal.find_peaks(prominence>=2)` 在原始訊號上找峰,檢查每個峰在濾波後訊號的同一幀是否仍達到相同峰值(預期 100%)。

### 5.2 下游驗證
1. 用 `<dataset>_filtcur` 重新訓練 `model-mix`(超參數不變),得到 `model-mix-filtcur`。
2. 在 held-out 集(同樣經過濾波)上重跑 phase-conditional MSE,與下列兩者比較:
   - 原 `model-mix`(未濾波)
   - `model-mix-nocurrent`
3. 預期/可接受結果:`model-mix-filtcur` 相對 nocurrent 的優勢至少持平;若 grip_onset 的改善幅度變大,代表去抖動讓電流訊號更乾淨。若優勢消失,需檢討 `T_JUMP` 是否誤殺了訊號(回到 5.1 的疊圖檢查)。

### 5.3 參數調整指南
- 若疊圖發現**重要峰值被擋**(峰值幅度恰好只有 +1):這代表 ±1 不全是雜訊,需改變策略 —— 降低 `M_CONFIRM`(如 3,≈100ms)讓小變化更快被接受,而不是降低 `T_JUMP`(降到 <1 會讓抖動全數通過,濾波失效)。
- 若仍有殘留抖動(抖動偶爾達 ±2):將 `T_JUMP` 提到 2.5,但必須重新確認最小重要跳變幅度 ≥ 3。
- 任何參數變更後:重跑資料集重寫 + stats 重算 + 5.1 全部檢查。

---

## 6. 風險與注意事項(checklist)

- [ ] 訓練資料與推論使用**同一份** `filter.py`,同一組參數(建議參數寫入 config 檔,兩端共同引用)。
- [ ] 資料集重寫以 episode 為單位,邊界 reset。
- [ ] stats 重算完成,訓練 config 指向新 stats。
- [ ] 推論迴圈中 `filt.reset()` 與 `policy.reset()` 成對。
- [ ] Captum / sensitivity sweep 等分析腳本若改用濾波資料集,掃描範圍同步更新。
- [ ] 論文方法章節記錄:濾波器類型、參數(T_JUMP=1.5, M_CONFIRM=5 @ 30Hz)、以及「訓練/推論一致」的設計理由。
- [ ] 保留原始(未濾波)資料集,所有比較實驗可回溯。
