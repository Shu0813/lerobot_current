# current_filter

夾爪電流訊號濾波(Causal Deadband + Persistence Confirmation)。
自包覆套件,**不修改 lerobot 其他原始檔案**。訓練與推論共用同一份 `filter.py`。

規格來源:[`current_test/current_filter_spec.md`](../../current_test/current_filter_spec.md)

## 結構

```
src/current_filter/
├── config.py          # T_JUMP=1.5, M_CONFIRM=5, CURRENT_DIM=6（兩端共用,別各自寫死）
├── filter.py          # CausalDeadbandFilter（串流）+ filter_offline（批次薄包裝）
├── dataset_rewrite.py # 離線:重寫 LeRobotDataset 電流維度 + 重算 stats
└── tests/test_filter.py
scripts/
├── filter_dataset.py    # CLI:產生濾波後資料集副本
└── plot_filter_check.py # 視覺化 + 抖動消除率 / 峰值保留率
```

## 訓練端:離線重寫資料集

```bash
python scripts/filter_dataset.py \
    --repo-id user/record-current-wrench \
    --output-repo-id user/record-current-wrench_filtcur \
    --current-dim 6 --t-jump 1.5 --m-confirm 5
```

- 以 **episode 為單位** 濾波並在邊界 reset;`action`、影像、其它 state 維度一律不動。
- **重算 `observation.state` 的 stats**(per-episode metadata + `meta/stats.json`);
  其它 feature 的 stats 原樣保留。訓練 config 指向新資料集即可。
- 原始資料集保持不動,可回溯比較。

## 推論端整合(3 行,作用在 raw / pre-normalization 空間)

刻意不直接改 lerobot 的推論迴圈;在你的推論腳本「取得 raw observation 之後、
送入 policy 之前」插入:

```python
from current_filter import CausalDeadbandFilter, CURRENT_DIM, T_JUMP, M_CONFIRM

filt = CausalDeadbandFilter(T_JUMP, M_CONFIRM)

# --- 每個 episode 開始 ---
policy.reset()
filt.reset()                                   # 與 policy.reset() 成對,缺一不可

# --- 每一幀 ---
state = obs["observation.state"]               # raw 的 7 維
state[CURRENT_DIM] = filt.step(state[CURRENT_DIM])  # 只動電流維度
# 之後照原流程 normalize + policy.select_action(obs)
```

> 訓練用了濾波資料集的模型,推論就**必須**掛濾波,且參數一致。`nocurrent` 模型忽略該維度,掛了也無害。

## 測試

```bash
python -m pytest src/current_filter/tests/test_filter.py     # 有 pytest 時
```

## 已知行為(設計取捨)

`plot_filter_check.py` 的峰值保留率若 < 100%,被擋的峰其 `raw - filt` 恆為 **+1**——
即「幅度恰好 +1 的瞬時峰」,deadband 無法在零延遲下與 ±1 量化抖動區分。
若這些 +1 峰對下游重要,依規格 §5.3 **降低 `M_CONFIRM`**(如 3),不要降 `T_JUMP`。
任何參數變更後需重跑資料集重寫 + stats 重算 + `plot_filter_check`。
