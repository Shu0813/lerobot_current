# LeRobot 夾爪電流 / 電流濾波 / ROS 整合 — 改動備份與復現說明

這個分支 **只包含我在 lerobot 之上的改動**，不含未修改的 lerobot 原始碼，也不含
`vla_models/` 裡的模型檔（那些太大且是訓練產物，不進 git）。要在別台電腦上復現，
請照下面步驟：先裝好對應版本的 lerobot，再把本分支的檔案疊上去。

---

## 1. 基底版本（很重要）

| 項目 | 值 |
|---|---|
| 上游 | `huggingface/lerobot` |
| 基底 commit | `095856b06af7e4bd6e79f9f741303701d052ba2d`（`git describe` = `v0.4.2-180-g095856b0`） |
| 基底日期 | 2026-02-28 |
| `pyproject.toml` version | `0.4.5` |
| 我的 fork | `https://github.com/Shu0813/lerobot_current`（`main` 是完整 fork，本 `changes-only` 分支只放改動） |
| Python | 3.10（conda 環境 `lerobot`） |

> 我的所有改動都是相對「上游 `095856b0`」這個點。復現時務必先 checkout 到這個 commit，
> patch 才能乾淨套用。

---

## 2. 先裝好 lerobot（基底環境）

```bash
# 取得上游並釘到同一個 commit
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 095856b06af7e4bd6e79f9f741303701d052ba2d

# conda 環境（本專案一律用 conda 的 lerobot 環境，Python 3.10）
conda create -n lerobot python=3.10 -y
conda activate lerobot
pip install -e ".[smolvla]"      # 依你要用的 policy 調整 extras（例：act / smolvla）
```

---

## 3. 把本分支的改動疊上去

把本分支 clone / 下載後，內容的資料夾結構「刻意」對齊 lerobot 根目錄，直接複製覆蓋即可：

```bash
# 假設 CHANGES=本 changes-only 分支的資料夾、LEROBOT=上一節裝好的 lerobot 根目錄

# 3-1. 新增的獨立檔案／資料夾（不覆蓋 lerobot 任何東西）
cp -r "$CHANGES/current_test"        "$LEROBOT/"
cp -r "$CHANGES/scripts"             "$LEROBOT/"
cp -r "$CHANGES/ros"                 "$LEROBOT/"
cp -r "$CHANGES/src/current_filter"  "$LEROBOT/src/"

# 3-2. 對 lerobot 核心的 2 個檔案改動 —— 二選一

# (A) 用 patch 套用（推薦，能看清楚改了什麼；已 checkout 到 095856b0 時可乾淨套用）
cd "$LEROBOT"
git apply "$CHANGES/patches/lerobot-gripper-current.patch"

# (B) 或直接用改好的整檔覆蓋（若你的 lerobot 不是 095856b0，patch 套不上時用這個）
cp "$CHANGES/src/lerobot/robots/so_follower/so_follower.py" "$LEROBOT/src/lerobot/robots/so_follower/so_follower.py"
cp "$CHANGES/src/lerobot/scripts/lerobot_record.py"        "$LEROBOT/src/lerobot/scripts/lerobot_record.py"
```

---

## 4. 我改了哪些東西

### 4-1. 修改 lerobot 核心（2 個檔，共 +35 −1，見 `patches/lerobot-gripper-current.patch`）

| 檔案 | 改動 |
|---|---|
| `src/lerobot/robots/so_follower/so_follower.py` | SO101 follower 每次讀狀態時多讀夾爪電流 `Present_Current`，加進 `observation_features` 與觀測（key = `gripper.current`）；同時把電流寫進 `/tmp/lerobot_gripper_current` 供即時監控工具讀取。→ 這是「electric current 進 observation.state」的來源。 |
| `src/lerobot/scripts/lerobot_record.py` | `DatasetRecordConfig` 新增 `current: bool = True`。設 `--dataset.current=false` 時，錄製前把 `gripper.current` 從 `observation.state` 拿掉（7 維→6 維），方便用同一套硬體 A/B 比較「有/無電流輸入」訓練出來的策略。 |

### 4-2. 新增：電流濾波套件 `src/current_filter/`（自包覆，不改 lerobot）

Causal Deadband + Persistence Confirmation 濾波，訓練端與推論端共用同一份 `filter.py`。
細節見 `src/current_filter/README.md`。

| 檔案 | 職責 |
|---|---|
| `config.py` | 共用參數：`T_JUMP=1.5`、`M_CONFIRM=5`、`CURRENT_DIM=6`（兩端別各自寫死） |
| `filter.py` | `CausalDeadbandFilter`（串流）+ `filter_offline`（批次） |
| `dataset_rewrite.py` | 離線重寫 LeRobotDataset 的電流維度並重算 stats |
| `tests/test_filter.py` | 單元測試（`python -m pytest src/current_filter/tests/test_filter.py`） |

### 4-3. 新增：資料處理／檢查腳本 `scripts/`

| 檔案 | 用途 |
|---|---|
| `filter_dataset.py` | CLI：對整個 dataset 做電流濾波，產生濾波後副本（以 episode 為單位、重算 stats） |
| `plot_filter_check.py` | 視覺化濾波前後 + 抖動消除率 / 峰值保留率 |

### 4-4. 新增：電流訊號分析 `current_test/`（只含程式與文件，不含結果圖）

- 文件：`current_filter_spec.md`、`current_signal_analysis_protocol.md`、`new_fig.md`
- 腳本：`phase_a_offline_mse.py`、`phase_a_filtcur_vs_wrench.py`、`plot_current_state_phase.py`、
  `plot_current_state_phase_filtered.py`、`plot_gripper_current.py`、`strip_gripper_current.py`、
  `test_phase_segmentation.py`
- ⚠️ 產生的結果圖 / CSV（`phase_a_results*/`、`phase_segmentation_check*/`）**未備份**（屬產物，重新跑腳本即可再生）。

### 4-5. 新增：ROS 2 整合 `ros/`

- `arm_executor.py`、`ros2_local_arm_node.py`、`ros2_remote_policy_node.py`：獨立節點腳本。
- `ros2_task_executor/`：完整 ROS 2 package（任務執行 / policy runner），訂閱 `/task_command`，
  載入 LeRobot 策略（SmolVLA / ACT）驅動 SO101，回報 `/task_state`。細節見
  `ros/ros2_task_executor/README.md`。

> ⚠️ **ROS 環境相容性**：ROS 2 Jazzy 的 `rclpy` 是為系統 Python 3.12 編譯，**無法**在 conda `lerobot`
> （3.10）裡 import。要跑 ROS 節點需另建「看得到系統 rclpy」的 venv：
> ```bash
> source /opt/ros/jazzy/setup.bash
> python3 -m venv --system-site-packages ~/ros2_lerobot_venv
> source ~/ros2_lerobot_venv/bin/activate
> pip install -e ".[smolvla]"     # 之後可能要補 pip install "scipy==1.15.3"
> ```
> 詳見 `ros/ros2_task_executor/README.md` 的「執行環境」與 Troubleshooting 段。

---

## 5. 沒有備份的東西（刻意排除）

| 項目 | 原因 / 如何取得 |
|---|---|
| `vla_models/`（約 43 GB） | 訓練出來的 SmolVLA / ACT checkpoint，太大不進 git。請自行從你的訓練輸出 / 儲存空間取得，放回 `vla_models/`。ROS `config/config.yaml` 內的 policy path 需指到這些模型。 |
| 未修改的 lerobot 原始碼 | 依第 2 節裝上游 `095856b0` 即可。 |
| `current_test/phase_a_results*/`、`phase_segmentation_check*/` | 分析結果圖 / CSV，屬產物，重跑腳本可再生。 |
| `ros/ros2_task_executor_spec.md`、`CLAUDE.md` | 本地開發用文件，原本就在 `.gitignore` 內，未納入。（`ros2_task_executor/README.md` 有引用 spec；若需要可另外手動補上。） |

---

## 6. 快速自我檢查

```bash
# 電流有沒有進觀測
python -c "from lerobot.robots.so_follower.so_follower import SOFollower; print('gripper.current patched')"

# 濾波套件能否 import（在 repo 根目錄，或把 src/ 加進 PYTHONPATH）
python -c "from current_filter import CausalDeadbandFilter, CURRENT_DIM; print('current_filter ok', CURRENT_DIM)"
```

---

_本說明由改動備份時自動整理；基底 lerobot commit `095856b0`，version 0.4.5。_
