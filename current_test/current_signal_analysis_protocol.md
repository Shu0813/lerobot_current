# 電流訊號對 ACT 模型輸出貢獻之分析實驗

> **實驗目標**:驗證在 leader-follower 夾爪系統中,將 follower current 加入 `observation.state` 是否真的對模型輸出有貢獻,並識別貢獻發生在抓取流程的哪個階段。
>
> **核心假設**:電流訊號的價值集中於物件接觸/夾取瞬間,在 reach 階段近乎無貢獻。因此整體成功率差異可能不顯著,但 gripping 階段的 action 偏差會顯著降低。

---

## 1. 實驗總覽

### 1.1 兩個比較對象

| 模型 | observation.state 維度 | 結構 | 備註 |
|------|----------------------|------|------|
| `model_w` (帶電流) | 7 維 | `[joint_0, joint_1, ..., joint_5, gripper_current]` | 主要研究對象 |
| `model_wo` (不帶電流) | 6 維 | `[joint_0, joint_1, ..., joint_5]` | Baseline |

> ⚠️ **重要**:兩個模型的 `input_features` schema 不同,推論時不能共用同一個 batch dict。需要為兩個模型各自準備對應的 batch。

### 1.2 三階段實驗架構

```
┌─────────────────────────────────────────────────────────────┐
│  階段 A — 離線階段條件式 MSE 分析            (機制證據)        │
│  • 用 30~50 條人類示範                                       │
│  • 切 pre-contact / gripping / post-release 三階段           │
│  • 比較兩模型 action MSE                                     │
│  • Captum / SHAP 歸因驗證                                    │
│  └ 答:電流在「哪個階段」貢獻                                  │
├─────────────────────────────────────────────────────────────┤
│  階段 B — 配對實體實驗                          (主結論)       │
│  • 10 個固定位置 × 3 重複 = 30 paired trials                  │
│  • 交錯順序 ABBA、紀錄多指標                                  │
│  • McNemar / paired t-test                                  │
│  └ 答:電流訊號在「實際性能」上是否有差                        │
├─────────────────────────────────────────────────────────────┤
│  階段 C — 失敗案例歸因                          (因果鏈)       │
│  • 挑 model_wo 失敗、model_w 成功的 paired trial              │
│  • 在失敗瞬間做 Captum IG 歸因                                │
│  └ 答:特定案例中,model_w 是否「真的依賴電流」做出正確決策     │
└─────────────────────────────────────────────────────────────┘
```

### 1.3 時間估算

| 階段 | 工作 | 預估時間 |
|------|------|---------|
| A | 收 demo + 寫 pipeline + 跑分析 | 2 天 |
| B | 30 paired trials + 紀錄 | 2 天 |
| C | 挑案例 + Captum 跑歸因 + 出圖 | 1 天 |
| **總計** | | **5 天** |

---

## 2. 前置準備

### 2.1 套件

```bash
pip install lerobot captum shap scipy pandas matplotlib seaborn
```

### 2.2 載入兩個模型

```python
import torch
from lerobot.policies.act.modeling_act import ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"

policy_w  = ACTPolicy.from_pretrained("path/to/checkpoint_with_current").to(device).eval()
policy_wo = ACTPolicy.from_pretrained("path/to/checkpoint_without_current").to(device).eval()

# 確認兩個 config 的差異
print("w  state shape:", policy_w.config.input_features["observation.state"].shape)
print("wo state shape:", policy_wo.config.input_features["observation.state"].shape)
```

### 2.3 確認 state 切片

`observation.state` 為 7 維,前 6 維是關節角度,最後 1 維是 gripper current:

```python
STATE_POS_SLICE  = slice(0, 6)   # 6 個關節角度
STATE_CURR_SLICE = slice(6, 7)   # gripper current(1 維,只在 model_w 用到)
ACTION_DIM_GRIPPER = 6           # action 中 gripper 對應的維度
```

> Slice 寫成 `slice(6, 7)` 而非 `slice(6, None)` 或 index `6`,是為了讓 wrapper 內部 `state[:, slice]` 拿到的 tensor 維持 `[B, 1]` 而非 `[B]`,避免 broadcasting 出問題。

---

## 3. 階段 A — 離線階段條件式 MSE 分析

### 3.1 資料收集規範

收集 **30-50 條示範 episode**,需符合:
- 涵蓋 10 個桌上標記位置,每位置 3-5 條
- 兩種 grip mode 各佔約一半
- 物件擺放姿態包含正、偏斜兩種狀況
- 每條 episode 完整紀錄三相機影像、state(含電流)、leader action 作為 ground truth

存成 `LeRobotDataset` 格式或 HDF5,確保時間軸對齊。

### 3.2 階段分類規則

```python
def classify_phases(currents, gripper_actions, contact_threshold=None):
    """
    切分 episode 為 pre / grip / post 三階段。
    
    Args:
        currents: [T, 1] gripper current 隨時間 (取 observation.state[:, 6:7])
        gripper_actions: [T] gripper action 隨時間 (>0 表示閉合命令)
        contact_threshold: float, 接觸電流閾值; None 則取 baseline + 3*std
    
    Returns:
        phase_labels: list[str] of length T, each in {"pre","grip","post"}
    """
    import numpy as np
    # 1-D current,直接取絕對值
    current_abs = np.abs(np.asarray(currents).squeeze())  # [T]
    
    if contact_threshold is None:
        # 前 10% 時間視為無接觸 baseline
        baseline = current_abs[:max(1, len(current_abs)//10)]
        contact_threshold = baseline.mean() + 3 * baseline.std()
    
    contact = current_abs > contact_threshold
    
    # 找第一次接觸與最後一次接觸
    contact_idx = np.where(contact)[0]
    if len(contact_idx) == 0:
        return ["pre"] * len(current_abs)  # episode 沒有接觸
    
    first_contact = contact_idx[0]
    last_contact  = contact_idx[-1]
    
    labels = []
    for t in range(len(current_abs)):
        if t < first_contact:
            labels.append("pre")
        elif t <= last_contact:
            labels.append("grip")
        else:
            labels.append("post")
    return labels
```

> **建議**:首次跑分析時印出每條 episode 的 first_contact / last_contact 對應的影格,**目視確認分類正確**。如果 gripper current 雜訊大導致誤判,改用 gripper command (action 的最後一維) 切換點作為主要判準。

### 3.3 兩模型推論並計算 MSE

```python
import torch
import torch.nn.functional as F
import pandas as pd

def run_offline_analysis(episodes, policy_w, policy_wo, device):
    rows = []
    
    for ep_idx, ep in enumerate(episodes):
        currents = ep["observation.state"][:, STATE_CURR_SLICE].numpy()
        gripper_actions = ep["action"][:, ACTION_DIM_GRIPPER].numpy()
        phases = classify_phases(currents, gripper_actions)
        
        for t in range(len(phases)):
            # 為 model_w 準備 batch(含電流)
            batch_w = {
                "observation.images.cam_high":  ep["observation.images.cam_high"][t:t+1].to(device),
                "observation.images.cam_low":   ep["observation.images.cam_low"][t:t+1].to(device),
                "observation.images.cam_wrist": ep["observation.images.cam_wrist"][t:t+1].to(device),
                "observation.state": ep["observation.state"][t:t+1].to(device),  # 9-dim
            }
            # 為 model_wo 準備 batch(去掉電流)
            batch_wo = {**batch_w}
            batch_wo["observation.state"] = ep["observation.state"][t:t+1, STATE_POS_SLICE].to(device)  # 6-dim
            
            with torch.no_grad():
                a_w  = policy_w.select_action(batch_w).cpu()       # [1, action_dim]
                a_wo = policy_wo.select_action(batch_wo).cpu()
            a_gt = ep["action"][t:t+1]
            
            rows.append({
                "episode": ep_idx,
                "t": t,
                "phase": phases[t],
                "mse_w":  F.mse_loss(a_w, a_gt).item(),
                "mse_wo": F.mse_loss(a_wo, a_gt).item(),
                "gripper_err_w":  abs(a_w[0, ACTION_DIM_GRIPPER]  - a_gt[0, ACTION_DIM_GRIPPER]).item(),
                "gripper_err_wo": abs(a_wo[0, ACTION_DIM_GRIPPER] - a_gt[0, ACTION_DIM_GRIPPER]).item(),
            })
    
    return pd.DataFrame(rows)

df = run_offline_analysis(episodes, policy_w, policy_wo, device)
df.to_csv("offline_phase_mse.csv", index=False)
```

> **注意**:`select_action` 內含 temporal ensembling 與 action queue,每步呼叫之間有 state。**做歸因時要繞過**(見第 5 節);但純跑 MSE 比較,用 `select_action` 是公平的(因為部署時兩個模型都這樣用)。每跑一個 episode 前記得 `policy.reset()`。

### 3.4 統計檢定

```python
from scipy.stats import wilcoxon

for phase in ["pre", "grip", "post"]:
    sub = df[df["phase"] == phase]
    stat, p = wilcoxon(sub["mse_w"], sub["mse_wo"])
    delta = (sub["mse_wo"].mean() - sub["mse_w"].mean()) / sub["mse_wo"].mean() * 100
    print(f"{phase:5s}: n={len(sub):5d}, MSE_w={sub['mse_w'].mean():.5f}, "
          f"MSE_wo={sub['mse_wo'].mean():.5f}, Δ={delta:+.1f}%, p={p:.4e}")
```

**核心預期表格**:

```
              MSE_w      MSE_wo     Δ          p
pre           0.0120     0.0125     +4%        n.s.
grip          0.0080     0.0240     +200%      < 0.001  ← 關鍵發現
post          0.0110     0.0115     +5%        n.s.
```

### 3.5 視覺化

```python
import seaborn as sns
import matplotlib.pyplot as plt

df_melt = df.melt(id_vars=["phase"], value_vars=["mse_w","mse_wo"],
                  var_name="model", value_name="mse")
plt.figure(figsize=(8,5))
sns.boxplot(data=df_melt, x="phase", y="mse", hue="model",
            order=["pre","grip","post"])
plt.yscale("log")
plt.ylabel("Action MSE (log scale)")
plt.title("Phase-conditional MSE: with vs without current")
plt.savefig("fig_phase_mse.png", dpi=200, bbox_inches="tight")
```

---

## 4. 階段 B — 配對實體實驗

### 4.1 桌面標記與物件 reset

- 桌上貼 10 個位置標記(編號 P1–P10),建議用 L 型膠帶定位物件角點
- 推薦使用 3D 列印 fixture 確保物件姿態一致(姿態漂移會破壞 paired 設計)
- 每位置進行 3 次重複 = **30 paired trials**

### 4.2 Trial 順序(交錯設計)

避免「model A 永遠先做」造成的順序效應:

```
Trial 順序(W = model_w, O = model_wo):
P1: W O O W
P2: O W W O
P3: W O O W
...
```

每 paired trial 內順序輪替 W→O 或 O→W,**每個位置記錄 3 對(6 trials)**。

### 4.3 紀錄表格

每個 trial 記錄以下欄位:

| 欄位 | 型別 | 說明 |
|------|------|------|
| `trial_id` | int | 全域編號 1–60 |
| `position` | str | P1–P10 |
| `repeat` | int | 1–3 |
| `model` | str | "w" / "wo" |
| `pickup_success` | 0/1 | 是否成功抓起(離桌 5cm 以上維持 3 秒) |
| `first_try_success` | 0/1 | 第一次嘗試即成功(無需 regrasp) |
| `time_to_contact` | float | 從動作開始到首次接觸的秒數 |
| `time_to_lift` | float | 從動作開始到抬起的秒數 |
| `slip_or_drop_count` | int | 過程中滑落/掉落次數 |
| `over_force` | 0/1 | 是否觀察到過度施力(物件變形/位移) |
| `failure_mode` | str | "no_contact"/"slip"/"miss_position"/"none" |
| `notes` | str | 任何異常 |

### 4.4 紀錄表範本(可印出)

```
=========================================
電流訊號實驗 - Trial 紀錄表
日期: ____________  操作員: __________
=========================================

Trial #___  Position: P___  Repeat: __  Model: [W] [O]

[ ] Pickup Success (離桌 5cm + 維持 3 秒)
[ ] First-try Success (無需 regrasp)
[ ] Over-force (物件變形/位移)

Time to contact: ____.__s
Time to lift:    ____.__s
Slip/drop count: ___

Failure mode:
[ ] no_contact   [ ] slip      [ ] miss_position
[ ] over_force   [ ] none

Notes: _____________________________________

=========================================
```

### 4.5 統計分析

```python
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from scipy.stats import wilcoxon

trials = pd.read_csv("physical_trials.csv")

# 將 paired trial 對齊
pairs = trials.pivot_table(
    index=["position","repeat"], columns="model",
    values=["pickup_success","first_try_success","time_to_lift","slip_or_drop_count"]
)

# McNemar 對成功率
def paired_mcnemar(col):
    a = pairs[(col, "w")].astype(int)
    b = pairs[(col, "wo")].astype(int)
    table = [[((a==1)&(b==1)).sum(), ((a==1)&(b==0)).sum()],
             [((a==0)&(b==1)).sum(), ((a==0)&(b==0)).sum()]]
    res = mcnemar(table, exact=True)
    return res.statistic, res.pvalue, a.mean(), b.mean()

for col in ["pickup_success", "first_try_success"]:
    stat, p, mean_w, mean_wo = paired_mcnemar(col)
    print(f"{col:20s}: w={mean_w:.2f}, wo={mean_wo:.2f}, p={p:.4f}")

# Wilcoxon 對連續指標
for col in ["time_to_lift", "slip_or_drop_count"]:
    stat, p = wilcoxon(pairs[(col,"w")], pairs[(col,"wo")])
    print(f"{col:20s}: w={pairs[(col,'w')].mean():.3f}, "
          f"wo={pairs[(col,'wo')].mean():.3f}, p={p:.4f}")
```

> **解讀邏輯**:
> - 若 `first_try_success` 或 `slip_or_drop_count` 差異顯著 → 電流貢獻體現於「夾取品質」
> - 若僅 `pickup_success` 看不出差異 → 結合階段 A 結果,主張電流貢獻於 action precision 而非 task feasibility

---

## 5. 階段 C — Captum 歸因分析

### 5.1 Captum Wrapper

歸因時必須**繞過 select_action 的 ensembling**,直接呼叫底層 `policy.model`。並且為了讓 Captum 能對「電流」單獨歸因,需要把 state 拆成 position 和 current 兩個輸入。

```python
import torch
from lerobot.policies.act.modeling_act import ACTPolicy

class ACTAttributionWrapper(torch.nn.Module):
    """
    將 ACT 模型包成 Captum 可用的單純 forward 函數。
    - 拆 state 為 pos / curr,讓 Captum 能分別歸因
    - 輸出單一 scalar(指定 action_step 和 action_dim)
    - 已套用 input normalization(這樣 baseline=0 在正規化空間中有意義)
    """
    
    def __init__(self, policy, action_step=0, action_dim=0,
                 pos_slice=STATE_POS_SLICE, curr_slice=STATE_CURR_SLICE,
                 image_keys=None, has_current=True):
        super().__init__()
        self.policy = policy
        self.action_step = action_step
        self.action_dim = action_dim
        self.pos_slice = pos_slice
        self.curr_slice = curr_slice
        self.has_current = has_current
        self.image_keys = image_keys or [
            "observation.images.cam_high",
            "observation.images.cam_low",
            "observation.images.cam_wrist",
        ]
    
    def _build_state(self, state_pos, state_curr):
        if not self.has_current:
            return state_pos  # model_wo 不需要 current
        B = state_pos.shape[0]
        state = torch.zeros(B, self.curr_slice.stop, 
                            device=state_pos.device, dtype=state_pos.dtype)
        state[:, self.pos_slice] = state_pos
        state[:, self.curr_slice] = state_curr
        return state
    
    def forward(self, img1, img2, img3, state_pos, state_curr):
        state = self._build_state(state_pos, state_curr)
        batch = {
            self.image_keys[0]: img1,
            self.image_keys[1]: img2,
            self.image_keys[2]: img3,
            "observation.state": state,
        }
        # 套用模型內建的 normalization
        batch = self.policy.normalize_inputs(batch)
        if self.policy.config.image_features:
            # 某些版本還有 stacked image
            batch = dict(batch)
        # 呼叫底層 ACT 模型,bypass select_action
        actions, _ = self.policy.model(batch)   # [B, chunk_size, action_dim]
        return actions[:, self.action_step, self.action_dim]
```

> ⚠️ **lerobot 版本相容性**:不同版本的 `policy.model(batch)` 回傳格式略有不同(有的版本回傳 tuple,有的回傳單一 tensor)。第一次使用時請先 `print(type(actions), actions.shape)` 確認。

### 5.2 Integrated Gradients(主方法)

```python
from captum.attr import IntegratedGradients

def attribute_current_via_ig(wrapper, sample, target_action_dim, n_steps=50):
    """
    對單一 sample 做電流維度的 IG 歸因。
    sample: dict 包含 img1, img2, img3, state_pos, state_curr (都是 [1, ...])
    """
    wrapper.action_dim = target_action_dim
    ig = IntegratedGradients(wrapper)
    
    inputs = (sample["img1"], sample["img2"], sample["img3"],
              sample["state_pos"], sample["state_curr"])
    baselines = tuple(torch.zeros_like(x) for x in inputs)
    
    attrs = ig.attribute(inputs=inputs, baselines=baselines, n_steps=n_steps)
    # attrs 是 tuple,對應五個輸入
    return {
        "img1": attrs[0],
        "img2": attrs[1],
        "img3": attrs[2],
        "state_pos": attrs[3],
        "state_curr": attrs[4],
    }
```

### 5.3 對階段的 attribution 比較

```python
import numpy as np

def collect_current_attribution_by_phase(wrapper, episodes, target_dim):
    records = []
    for ep_idx, ep in enumerate(episodes):
        currents = ep["observation.state"][:, STATE_CURR_SLICE].numpy()
        gripper_actions = ep["action"][:, ACTION_DIM_GRIPPER].numpy()
        phases = classify_phases(currents, gripper_actions)
        
        # 每個 episode 抽 10 個影格做歸因(全跑太慢)
        sample_indices = np.linspace(0, len(phases)-1, 10).astype(int)
        for t in sample_indices:
            sample = {
                "img1": ep["observation.images.cam_high"][t:t+1].to(device),
                "img2": ep["observation.images.cam_low"][t:t+1].to(device),
                "img3": ep["observation.images.cam_wrist"][t:t+1].to(device),
                "state_pos":  ep["observation.state"][t:t+1, STATE_POS_SLICE].to(device),
                "state_curr": ep["observation.state"][t:t+1, STATE_CURR_SLICE].to(device),
            }
            attrs = attribute_current_via_ig(wrapper, sample, target_dim)
            records.append({
                "episode": ep_idx, "t": t, "phase": phases[t],
                "attr_curr_abs_sum": attrs["state_curr"].abs().sum().item(),
                "attr_pos_abs_sum":  attrs["state_pos"].abs().sum().item(),
                "attr_imgs_abs_sum": sum(a.abs().sum().item() 
                                          for a in [attrs["img1"], attrs["img2"], attrs["img3"]]),
            })
    return pd.DataFrame(records)

wrapper_w = ACTAttributionWrapper(policy_w, has_current=True).to(device).eval()
attr_df = collect_current_attribution_by_phase(wrapper_w, episodes, ACTION_DIM_GRIPPER)
attr_df.to_csv("attribution_by_phase.csv", index=False)
```

### 5.4 Feature Ablation(因果驗證)

IG 是相關性歸因,做不出因果。Feature Ablation 直接把電流替換掉看 action 變化:

```python
def current_causal_ablation(policy_w, episodes, replacement="mean"):
    """
    在 model_w 推論時,把 current 換成 mean/zero/noise,
    比較 action 與原本的差異。
    """
    # 先算電流的均值
    all_currents = torch.cat([ep["observation.state"][:, STATE_CURR_SLICE] 
                              for ep in episodes], dim=0)
    curr_mean = all_currents.mean(0).to(device)
    
    rows = []
    for ep_idx, ep in enumerate(episodes):
        phases = classify_phases(
            ep["observation.state"][:, STATE_CURR_SLICE].numpy(),
            ep["action"][:, ACTION_DIM_GRIPPER].numpy())
        
        policy_w.reset()
        for t in range(len(phases)):
            batch_orig = {
                "observation.images.cam_high":  ep["observation.images.cam_high"][t:t+1].to(device),
                "observation.images.cam_low":   ep["observation.images.cam_low"][t:t+1].to(device),
                "observation.images.cam_wrist": ep["observation.images.cam_wrist"][t:t+1].to(device),
                "observation.state": ep["observation.state"][t:t+1].to(device),
            }
            batch_abl = {k: v.clone() for k, v in batch_orig.items()}
            if replacement == "mean":
                batch_abl["observation.state"][:, STATE_CURR_SLICE] = curr_mean
            elif replacement == "zero":
                batch_abl["observation.state"][:, STATE_CURR_SLICE] = 0
            elif replacement == "noise":
                batch_abl["observation.state"][:, STATE_CURR_SLICE] = torch.randn_like(curr_mean)
            
            with torch.no_grad():
                policy_w.reset()  # 避免 ensembling 跨樣本污染
                a_orig = policy_w.select_action(batch_orig)
                policy_w.reset()
                a_abl  = policy_w.select_action(batch_abl)
            
            rows.append({
                "episode": ep_idx, "t": t, "phase": phases[t],
                "delta_action": (a_orig - a_abl).abs().sum().item(),
                "delta_gripper": abs(a_orig[0, ACTION_DIM_GRIPPER] - a_abl[0, ACTION_DIM_GRIPPER]).item(),
            })
    return pd.DataFrame(rows)
```

### 5.5 失敗案例個別歸因

從階段 B 找出 `model_w success & model_wo fail` 的 trial,重播觀測序列,在「決定性瞬間」(通常是接觸前 0.2 秒)做 IG,並把結果視覺化:

```python
from captum.attr import LayerGradCam, LayerAttribution
import matplotlib.pyplot as plt

def visualize_critical_frame(wrapper, sample, save_path):
    # IG 對影像的歸因
    ig = IntegratedGradients(wrapper)
    attrs = ig.attribute(
        (sample["img1"], sample["img2"], sample["img3"],
         sample["state_pos"], sample["state_curr"]),
        baselines=tuple(torch.zeros_like(x) for x in sample.values()),
        n_steps=50)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, name in enumerate(["cam_high","cam_low","cam_wrist"]):
        img = sample[f"img{i+1}"][0].permute(1,2,0).cpu().numpy()
        attr = attrs[i][0].abs().sum(0).cpu().numpy()
        axes[0, i].imshow(img); axes[0, i].set_title(name); axes[0, i].axis("off")
        axes[1, i].imshow(img); axes[1, i].imshow(attr, alpha=0.5, cmap="hot")
        axes[1, i].set_title(f"{name} IG"); axes[1, i].axis("off")
    
    plt.suptitle(f"Critical Frame Attribution | "
                 f"|attr_curr|={attrs[4].abs().sum():.3f}, "
                 f"|attr_pos|={attrs[3].abs().sum():.3f}")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
```

### 5.6 Sensitivity Sweep(1D 電流專屬,推薦做)

因為 gripper current 只有 1 維,可以做一個比 IG boxplot 更直觀的分析:**固定影像與 6 個關節角度,把電流值掃過整個觀察值域,看模型輸出如何響應**。

```python
import numpy as np
import matplotlib.pyplot as plt

def current_sensitivity_sweep(wrapper, fixed_sample, current_range, n_points=50):
    """
    對單一 sample 做電流 sensitivity sweep。
    
    Args:
        wrapper: ACTAttributionWrapper
        fixed_sample: dict {"img1","img2","img3","state_pos"} 每個都是 [1, ...]
        current_range: (min, max) 在原始(未正規化)空間中的電流範圍
        n_points: sweep 點數
    
    Returns:
        sweep_values: [n_points] 電流值
        actions: [n_points] 模型對 target action_dim 的預測
    """
    sweep_values = np.linspace(current_range[0], current_range[1], n_points)
    actions = []
    for c in sweep_values:
        state_curr = torch.tensor([[c]], dtype=torch.float32, device=device)
        with torch.no_grad():
            a = wrapper(fixed_sample["img1"], fixed_sample["img2"], fixed_sample["img3"],
                       fixed_sample["state_pos"], state_curr)
        actions.append(a.item())
    return sweep_values, np.array(actions)


def compare_phase_sensitivity(wrapper, episodes, current_range, n_samples_per_phase=5):
    """
    從 pre / grip / post 三階段各挑幾個 sample 跑 sweep,畫對比圖。
    """
    import random
    
    # 收集各階段的 frame 索引
    phase_frames = {"pre": [], "grip": [], "post": []}
    for ep_idx, ep in enumerate(episodes):
        currents = ep["observation.state"][:, STATE_CURR_SLICE].numpy()
        gripper_actions = ep["action"][:, ACTION_DIM_GRIPPER].numpy()
        phases = classify_phases(currents, gripper_actions)
        for t, p in enumerate(phases):
            phase_frames[p].append((ep_idx, t))
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    colors = {"pre":"tab:blue", "grip":"tab:red", "post":"tab:green"}
    
    for ax, phase in zip(axes, ["pre","grip","post"]):
        chosen = random.sample(phase_frames[phase], 
                               min(n_samples_per_phase, len(phase_frames[phase])))
        for ep_idx, t in chosen:
            ep = episodes[ep_idx]
            fixed_sample = {
                "img1": ep["observation.images.cam_high"][t:t+1].to(device),
                "img2": ep["observation.images.cam_low"][t:t+1].to(device),
                "img3": ep["observation.images.cam_wrist"][t:t+1].to(device),
                "state_pos": ep["observation.state"][t:t+1, STATE_POS_SLICE].to(device),
            }
            xs, ys = current_sensitivity_sweep(wrapper, fixed_sample, current_range)
            ax.plot(xs, ys, color=colors[phase], alpha=0.5)
            # 標出該 sample 實際電流值
            actual_c = ep["observation.state"][t, STATE_CURR_SLICE].item()
            ax.axvline(actual_c, color=colors[phase], linestyle=":", alpha=0.3)
        
        ax.set_title(f"{phase} phase (n={len(chosen)})")
        ax.set_xlabel("Gripper current (raw)")
        if ax is axes[0]:
            ax.set_ylabel(f"Predicted action[{ACTION_DIM_GRIPPER}]")
    
    plt.suptitle("Action response to gripper current — by phase")
    plt.tight_layout()
    plt.savefig("fig_current_sensitivity.png", dpi=200, bbox_inches="tight")


# 用法:先看你資料集中電流的範圍
all_curr = torch.cat([ep["observation.state"][:, STATE_CURR_SLICE] for ep in episodes])
curr_min, curr_max = all_curr.min().item(), all_curr.max().item()
print(f"Current range: [{curr_min:.3f}, {curr_max:.3f}]")

compare_phase_sensitivity(wrapper_w, episodes, 
                          current_range=(curr_min, curr_max),
                          n_samples_per_phase=5)
```

**預期圖樣**(如果假設成立):

```
   pre phase        grip phase        post phase
   ┌──────────┐    ┌──────────┐     ┌──────────┐
   │          │    │      ╱   │     │          │
   │ ─────────│    │    ╱     │     │ ─────────│
   │          │    │  ╱       │     │          │
   └──────────┘    └──────────┘     └──────────┘
   斜率 ≈ 0         斜率明顯         斜率 ≈ 0
```

- **pre / post 階段**:曲線近水平 → 模型「忽略」電流值
- **grip 階段**:曲線斜率明顯 → 模型「真的依賴」電流做決策

這張圖是 IG boxplot 的函數空間版本,**直接展示模型對電流的依賴是分階段啟動的**——不是統計差異而已,是函數行為的差異。論文 figure 推薦放這個。

> ⚠️ **正規化注意**:wrapper 內部 `policy.normalize_inputs(batch)` 會把原始電流值正規化。你傳給 wrapper 的 `state_curr` 應該是**原始空間的值**,wrapper 會幫你 normalize。如果你的 wrapper 沒呼叫 normalize_inputs(看你怎麼寫),則 sweep 要在正規化空間做。確認一次再跑 sweep。

---

## 6. SHAP 程式架構

### 6.1 GradientExplainer(影像 + state)

```python
import shap

# 準備 background samples(50-100 個典型 observation)
def collect_background(episodes, n=80):
    samples_img1, samples_img2, samples_img3 = [], [], []
    samples_pos, samples_curr = [], []
    all_frames = [(ep, t) for ep in episodes for t in range(len(ep))]
    chosen = np.random.choice(len(all_frames), n, replace=False)
    for idx in chosen:
        ep, t = all_frames[idx]
        samples_img1.append(ep["observation.images.cam_high"][t])
        samples_img2.append(ep["observation.images.cam_low"][t])
        samples_img3.append(ep["observation.images.cam_wrist"][t])
        samples_pos.append(ep["observation.state"][t, STATE_POS_SLICE])
        samples_curr.append(ep["observation.state"][t, STATE_CURR_SLICE])
    return [torch.stack(samples_img1).to(device),
            torch.stack(samples_img2).to(device),
            torch.stack(samples_img3).to(device),
            torch.stack(samples_pos).to(device),
            torch.stack(samples_curr).to(device)]

background = collect_background(episodes, n=80)
explainer = shap.GradientExplainer(wrapper_w, background)

# 對 test samples 求 shap value
shap_values = explainer.shap_values(
    [test_img1, test_img2, test_img3, test_pos, test_curr],
    nsamples=200)
# shap_values 是 list of 5 ndarrays
```

### 6.2 KernelExplainer(專門對電流維度,model-agnostic)

當你不信任梯度方法時,可用 KernelExplainer 做 sanity check。1 維輸入時 KernelExplainer 非常快(原本慢主要是因為高維 feature 組合爆炸):

```python
def predict_fn_for_current(current_np):
    """
    給定電流陣列 [N, 1],回傳 N 個 sample 的 target action。
    其他 state 和 image 固定為當前 sample(closure 變數)。
    """
    N = current_np.shape[0]
    state_curr = torch.tensor(current_np, dtype=torch.float32, device=device)
    if state_curr.dim() == 1:
        state_curr = state_curr.unsqueeze(-1)  # 確保 [N, 1]
    img1 = fixed_img1.expand(N, -1, -1, -1)
    img2 = fixed_img2.expand(N, -1, -1, -1)
    img3 = fixed_img3.expand(N, -1, -1, -1)
    pos = fixed_pos.expand(N, -1)
    with torch.no_grad():
        out = wrapper_w(img1, img2, img3, pos, state_curr)
    return out.cpu().numpy()

# 背景為各 episode 中隨機抽的電流值
current_bg = torch.stack([ep["observation.state"][np.random.randint(len(ep)), 
                                                    STATE_CURR_SLICE] 
                          for ep in episodes for _ in range(2)]).cpu().numpy()
explainer_curr = shap.KernelExplainer(predict_fn_for_current, current_bg[:50])
shap_curr = explainer_curr.shap_values(test_curr.cpu().numpy(), nsamples=100)
# 1-D 輸入 nsamples 不用設太大,100 就收斂
```

> 對 1-D 輸入,KernelExplainer 的結果跟 sensitivity sweep 在某個基準點的局部斜率本質上等價,只是 SHAP 還會給你 baseline 對應的 expected value。如果跑 sweep 已經完整呈現響應曲線,KernelExplainer 屬於可省略的 sanity check。

### 6.3 結果驗證

理想情況下,IG 跟 SHAP 對「電流階段條件式重要性」的結論應該一致。畫一張對比圖:

```python
# 比較 IG attr_curr_abs_sum 與 SHAP |shap_curr|.sum
# 兩者在 grip 階段都應該顯著高於 pre/post
```

---

## 7. 預期結果與 Sanity Check

### 7.1 預期 pattern(若假設成立)

| 證據層 | 預期 |
|--------|------|
| 階段 A MSE | `grip` 階段 MSE_wo > MSE_w 顯著(p < 0.01),其他階段差異不顯著 |
| 階段 B 配對 | `first_try_success` 或 `slip_count` 上 model_w 顯著優於 model_wo |
| 階段 C IG | `attr_state_curr` 在 grip 階段顯著高於 pre/post |
| 階段 C 消融 | 把 current 換成 mean,grip 階段 action 大幅偏移,其他階段微擾動 |

**四層證據一致 → 結論強且機制清楚**。

### 7.2 反例的解讀

- **若階段 A 顯著但階段 B 不顯著** → 電流貢獻於 action precision 但 ACT 的 closed-loop 校正補償了開環誤差。可主張「離線指標低估了模型差距」或「在更精細任務(細小物件、不規則表面)上電流會體現」。
- **若階段 A 不顯著** → 你的訓練資料可能未充分利用電流訊號,或夾爪硬度太高使得電流變化噪音 > 訊號。重新檢查資料對齊和電流尺度。
- **若 IG 與 ablation 不一致** → IG 受 baseline 選擇影響,改用 GradientShap 或試多個 baseline。

### 7.3 Sanity Check 清單

- [ ] 兩個模型在同一個 obs 上輸出形狀正確,且 normalize 後值域合理
- [ ] `classify_phases` 印出來目視確認對應實際接觸時間
- [ ] Wrapper 的 forward 對單 sample 跑通,輸出是純量(`shape=[]` 或 `[1]`)
- [ ] IG 的 `n_steps=50` 收斂(可跑 `n_steps=100` 比較,差異 < 5%)
- [ ] Baseline=zeros 的 attribution 跟 baseline=mean image 的不應有質的差異
- [ ] McNemar 的 contingency table 在執行前手算驗證一次

---

## 8. 執行流程總覽

```
Day 1 ─ 上午 ─ 環境 + 模型載入 + 確認 input schema
       └ 下午 ─ 收 10 條示範作為 pilot,跑 classify_phases 目視驗證

Day 2 ─ 上午 ─ 補齊到 30-50 條 episode
       └ 下午 ─ 跑階段 A(MSE 比較 + 統計 + 出圖)

Day 3 ─ 全天 ─ 階段 B 配對實體實驗 30 paired trials
       └ 晚上 ─ 統計分析

Day 4 ─ 上午 ─ Captum wrapper 寫好並驗證
       └ 下午 ─ 階段 C 之 IG 歸因 + Feature Ablation

Day 5 ─ 上午 ─ SHAP 交叉驗證
       └ 下午 ─ 出論文用的 figures + 整理結論
```

---

## 9. 輸出物清單

實驗結束時應產生:

- `offline_phase_mse.csv` — 階段 A 原始數據
- `physical_trials.csv` — 階段 B 原始數據
- `attribution_by_phase.csv` — Captum 歸因彙整
- `ablation_results.csv` — Feature ablation 結果
- `fig_phase_mse.png` — boxplot
- `fig_attribution_by_phase.png` — attribution boxplot
- `fig_current_sensitivity.png` — sensitivity sweep 三階段對比圖
- `fig_critical_frame_*.png` — 失敗案例歸因熱圖
- `stats_report.md` — 所有 p-value 與 effect size

---

## 附錄 A:lerobot 版本相容性

```python
# 確認你的 lerobot 版本
import lerobot
print(lerobot.__version__)

# 如果 policy.model(batch) 報錯,試:
# 1. 確認 batch 已經 normalize 過
# 2. 確認 batch 的 key 跟 config.input_features 對應
# 3. 在新版本可能要用 policy.model.forward(batch)
```

## 附錄 B:GPU 記憶體不足時

IG `n_steps=50` 對三張影像會把 batch 內部展開為 50 倍,容易 OOM。對策:
- 降 `n_steps` 到 20,或
- 用 `internal_batch_size=8` 參數:`ig.attribute(..., internal_batch_size=8)`,Captum 會自動分批

## 附錄 C:Paired McNemar 不顯著時的補救

如果 30 paired trials 中 first_try_success 是 22/30 vs 26/30,McNemar 可能 p ≈ 0.1。可:
- 補做 10-20 個 paired trials(目標 n ≥ 40)
- 改報告 effect size(success rate Δ ± CI)而非僅 p-value
- 主結論改用階段 A 的 MSE 差距(統計 power 高很多)+ 階段 B 作為趨勢佐證

