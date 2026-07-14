"""Causal deadband filter with persistence confirmation.

夾爪電流訊號濾波核心。**唯一實作來源**:訓練資料離線前處理與線上推論逐幀前處理
共用同一份 ``CausalDeadbandFilter.step()``,以保證輸出 bit-level 完全一致。

設計目標(見 current_test/current_filter_spec.md):
  1. 移除 ±1 量化抖動。
  2. 完整保留幅度 >= 2 unit 的峰值,且零延遲。
  3. 緩慢但真實的電流爬升(每次 +1)不被永久壓制 → 持續確認機制。
"""

import numpy as np

from current_filter.config import M_CONFIRM, T_JUMP


class CausalDeadbandFilter:
    """串流版。推論端使用。每個 episode 開始時必須呼叫 :meth:`reset`。

    O(1) 狀態、純因果(只看當下與保持值),因此串流與批次結果可完全等價。
    """

    def __init__(self, t_jump: float = T_JUMP, m_confirm: int = M_CONFIRM):
        self.t_jump = float(t_jump)
        self.m_confirm = int(m_confirm)
        self.reset()

    def reset(self) -> None:
        self._y: float | None = None  # None 表示尚未收到第一個樣本
        self._cand: float | None = None
        self._count: int = 0

    def step(self, x: float) -> float:
        x = float(x)

        # 首樣本直接放行,成為初始保持值。
        if self._y is None:
            self._y = x
            return self._y

        if abs(x - self._y) > self.t_jump:
            # 大跳變 → 真實事件,零延遲放行。
            self._y = x
            self._cand = None
            self._count = 0
        elif x == self._y:
            # 回到基準值 → 候選清空(±1 來回抖動永遠走到這裡被重置)。
            self._cand = None
            self._count = 0
        else:
            # 小偏差(0 < |x - y| <= T_JUMP)。
            if self._cand is not None and x == self._cand:
                self._count += 1
            else:
                self._cand = x
                self._count = 1
            if self._count >= self.m_confirm:
                # 小偏差持續存在 → 真實的緩慢變化,接受為新基準。
                self._y = self._cand
                self._cand = None
                self._count = 0

        return self._y


def filter_offline(
    x: np.ndarray,
    t_jump: float = T_JUMP,
    m_confirm: int = M_CONFIRM,
) -> np.ndarray:
    """批次版。訓練資料前處理使用。

    刻意做成 :class:`CausalDeadbandFilter` 的**薄包裝**:逐幀呼叫 ``step()``,
    不另寫向量化邏輯——這是 train/inference 一致性的根本保證。
    30Hz、單通道、episode 數百~數千幀,Python 迴圈效能完全足夠。

    Args:
        x: 一維電流序列(單一 episode,呼叫端負責以 episode 為單位切分)。
    Returns:
        與輸入等長的 float32 濾波輸出。
    """
    x = np.asarray(x).reshape(-1)
    f = CausalDeadbandFilter(t_jump, m_confirm)
    return np.array([f.step(v) for v in x], dtype=np.float32)
