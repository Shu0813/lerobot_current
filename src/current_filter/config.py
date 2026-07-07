"""Shared filtering parameters.

訓練資料前處理與線上推論必須引用「同一份」參數,避免 train/inference mismatch。
任何端點都應該從這裡 import,而不是各自寫死數字。
"""

# 跳變閾值(原始電流單位)。|x - y| > T_JUMP 視為真實事件,零延遲放行。
# 1.5 介於量化抖動幅度 1 與最小重要跳變 2 之間。
T_JUMP: float = 1.5

# 持續確認幀數。小偏差(=±1)連續出現 M_CONFIRM 幀(30Hz 下 ≈167ms)才接受為新基準。
M_CONFIRM: int = 5

# observation.state 中的電流通道索引(7 維 = 6 關節角 + 1 夾爪電流,最後一維)。
CURRENT_DIM: int = 6

# 擷取頻率,僅供文件 / 參數推導參考(濾波演算法本身不依賴它)。
FPS: int = 30
