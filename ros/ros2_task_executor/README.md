# ros2_task_executor

ROS 2 任務執行節點（Task Executor / Policy Runner）— 依 `ros/ros2_task_executor_spec.md` 實作。
訂閱 `/task_command`，把對應的 LeRobot 策略（SmolVLA / ACT）載入 GPU 驅動 SO101 執行任務，
完成時回報 `/task_state` 並補發 `/Top_image`。

控制完全走 LeRobot，比照 `lerobot record --policy.path` 的 evaluate 路徑（`predict_action`）。

---

## ⚠️ 執行環境（重要，請先讀）

實測結果（本機）：

| 環境 | Python | `import rclpy` | `import lerobot` / torch.cuda |
|---|---|---|---|
| conda `lerobot` | 3.10 | ❌ 失敗（`No module named 'rclpy._rclpy_pybind11'`） | ✅ |
| 系統 + Jazzy | 3.12 | ✅ | 需另行安裝 lerobot |

**結論**：ROS 2 Jazzy 的 `rclpy` 是為系統 Python 3.12 編譯的，conda `lerobot`（3.10）**無法 import rclpy**。
因此本節點**不能**在 conda `lerobot` 下執行（與專案 CLAUDE.md「一律用 conda」相衝突，需你裁示）。

建議照 spec §3.1 用「看得到系統 rclpy」的 venv（**此步會安裝套件，請你同意後再做**）：

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages ~/ros2_lerobot_venv   # 看得到系統 rclpy(3.12)
source ~/ros2_lerobot_venv/bin/activate
cd /home/user/lerobot && pip install -e ".[smolvla]"          # 需支援 sm_75 的 CUDA torch
python3 -c "import rclpy, lerobot, torch; print(torch.cuda.is_available())"
```

> 若你已有可同時 import `rclpy` + `lerobot` 的環境，直接用它即可。

### Troubleshooting：`cannot import name 'Inf' from 'numpy'`
`--system-site-packages` venv 的陷阱：venv 是 NumPy 2.x，但 `pip install -e .` 時 pip 把
**系統的舊 scipy（1.11.4，NumPy 1.x 時代）**當成「已安裝」，沒把 lerobot 釘的 `scipy==1.15.3`
裝進 venv；執行時 scipy 退回系統舊版 → 用到已被移除的 `numpy.Inf` 而崩。
修法：把 scipy 裝進 venv 蓋掉系統版（venv site-packages 在 sys.path 優先）：
```bash
source ~/ros2_lerobot_venv/bin/activate
pip install "scipy==1.15.3"
```
> 若之後還有別的套件出現類似 `numpy.Xxx` 不存在的錯，多半是同一個成因（系統舊版被沿用），
> 同樣 `pip install <該套件>` 裝進 venv 即可。

---

## 執行方式

### A. 直接執行（最簡單，不需 colcon）
在「同時可 import rclpy + lerobot」的環境下：
```bash
source /opt/ros/jazzy/setup.bash
cd /home/user/lerobot/ros/ros2_task_executor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # 4GB VRAM 緩解（§8.2）
python3 -m ros2_task_executor.executor_node --config config/config.yaml
```

### B. 經 colcon 安裝
把本資料夾放進 ROS 2 workspace 的 `src/`：
```bash
cd ~/ros2_ws && colcon build --packages-select ros2_task_executor
source install/setup.bash
ros2 launch ros2_task_executor task_executor.launch.py
# 或：ros2 run ros2_task_executor executor_node --ros-args
```

---

## ROS 2 介面（§5）

| 方向 | Topic | 型別 | 說明 |
|---|---|---|---|
| 訂閱 | `/task_command` | `std_msgs/String` | 指令字串（§6 合約）；single-flight |
| 發布 | `/Top_image` | `sensor_msgs/CompressedImage`(預設) 或 `Image` | 每 10s + 完成時補發 |
| 發布 | `/task_state` | `std_msgs/String` | `running` / `done` / `rejected` / `error`（TRANSIENT_LOCAL） |

測試指令：
```bash
ros2 topic pub --once /task_command std_msgs/String '{data: "Pick up the green socket wrench."}'
ros2 topic echo /task_state
ros2 topic echo /Top_image --no-arr
```

---

## 設定（`config/`）

- `config.yaml`：主設定（topics、dispatch、completion 參數、device）。
- `vla_config.yaml`：SmolVLA 家族（camera1/2/3、policy path、fp16）。
- `act_config.yaml`：ACT 家族（top/wrist/side）。

### 你需要填 / 確認的項目

1. **ACT 三把螺絲起子的 path（placeholder）** — `config.yaml` 的 dispatch 內
   `<FILL_ME_red_phillips>` / `<FILL_ME_green_flathead>` / `<FILL_ME_gray_torx>`。
   填入前，這三個任務會回 `/task_state=error`；節點仍可正常啟動並跑 wrench + SmolVLA。
   （磁碟上候選：`act_red_dataset` / `act_green_dataset` / `act_gray_dataset(_continued)`，請自行確認對應與 checkpoint。）
2. **夾爪開/合門檻**（`gripper_open_threshold` / `gripper_closed_threshold`，0~100）— 目前預設 50 / 30，
   請依你的錄製資料微調（用來偵測「開→合循環」）。
3. **home_pose** — 留空時**啟動連線後自動以 follower 當前手臂位置為原點**（你指定的做法）；
   `home_tolerance` 預設 12 度，可調或改逐關節向量。
4. **相機 fourcc** — 目前統一 `MJPG`。spec §11.2 提到 camera1 錄製時為 `UYUV`（非標準，可能被忽略回退預設）。
   若你的 SmolVLA 模型對輸入格式敏感，請改成與錄製一致。

---

## 設計重點對照 spec

- **電流訊號開關（current switch）**：so101_follower 一律會讀 `gripper.current`，LeRobot 會把它
  併入 `observation.state`。是否使用由你切換模型時決定，優先序：
  1. 每筆 dispatch 的 `current: true/false`（最優先）
  2. `act.default_current`（ACT 家族預設）/ `vla_config.robot.current`（SmolVLA）
  3. 都沒設 → 依各 policy 的 `input_features` **自動偵測**（6 維→排除、7 維→併入）
  實測：`act_current_wrench` state=**7**（含電流）、`act_nocurrent_wrench` / red/green/gray / `model-mix-0623`
  state=**6**（不含）。不論 6 或 7 維，`gripper.pos` 都在 index 5，故夾爪循環/回原點判定不受影響。
  > 切換模型用法：在 `config.yaml` 該指令加 `current: true`（如範例
  > `"Pick up the green socket wrench with current."` 指向 `act_current_wrench`）；
  > 之後新 ACT 都要電流的話，把 `act.default_current` 設 `true`，再對舊的 nocurrent 模型寫 `current: false`。
- **GPU 記憶體**：SmolVLA fp16 常駐；ACT MRU-on-GPU（同時最多 1 個，§8.3）。
- **完成條件**：30s 逾時（硬上限）；提早完成 = 夾爪開→合循環 **且** 手臂回原點容差內（§9.2）。
- **single-flight**：執行中收到新指令 → 丟棄 + warning + `/task_state=rejected`（§10）。
- **執行緒**：`MultiThreadedExecutor`（subscriber / 10s timer 各自 callback group）+ worker thread；
  共享狀態以 `threading.Lock` 保護。

## 模組

| 檔案 | 職責 |
|---|---|
| `executor_node.py` | 主節點：訂閱、10s timer、/task_state、生命週期、worker 迴圈 |
| `config_loader.py` | 載入 / 解析設定（純資料，無 ROS/lerobot 相依） |
| `dispatch.py` | 指令字串 → TaskSpec（§6） |
| `policy_manager.py` | SmolVLA 常駐 + ACT MRU（RAM↔VRAM） |
| `robot_io.py` | robot 建構/重連、觀測組裝、完成條件判定 |
| `image_pub.py` | `/Top_image` 編碼/發布（compressed/raw、RGB→BGR） |

> 本節點尚未在實機（`/dev/ttyACM0` + GPU + ROS）跑過端到端；config/dispatch/完成判定邏輯已通過離線測試。
> 首次上機建議先用最小腳本驗證 `from_pretrained → reset → predict_action` 的輸入輸出形狀（spec §17 註）。
