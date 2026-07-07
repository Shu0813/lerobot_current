"""Unit tests for the causal deadband filter (spec section 4).

全部通過才算實作完成。對應 current_test/current_filter_spec.md 的 2.4 行為驗證表。
"""

import numpy as np

from current_filter.config import M_CONFIRM
from current_filter.filter import CausalDeadbandFilter, filter_offline


def test_stream_equals_offline():
    """串流 step() 與 filter_offline 對同一序列必須 bit-level 相等。

    薄包裝設計下必然通過,留著防止未來有人改寫成第二份(向量化)實作。
    """
    rng = np.random.default_rng(0)
    base = 3
    x = []
    for _ in range(1000):
        # 混合 ±1 抖動與偶發大跳變,接近真實電流分布。
        if rng.random() < 0.1:
            base = int(rng.integers(0, 15))
        x.append(base + int(rng.integers(-1, 2)))
    x = np.array(x, dtype=np.float32)

    f = CausalDeadbandFilter()
    stream = np.array([f.step(v) for v in x], dtype=np.float32)
    offline = filter_offline(x)
    np.testing.assert_array_equal(stream, offline)


def test_jitter_removed():
    """[3,4,3,4,...] x100 → 全為 3(候選每次被 x==y 重置,到不了 M)。"""
    x = np.array([3, 4] * 50, dtype=np.float32)
    y = filter_offline(x)
    np.testing.assert_array_equal(y, np.full_like(x, 3))


def test_narrow_peak_preserved_zero_latency():
    """[3,3,9,9,3,3] → 逐幀相等;特別斷言峰值那一幀零延遲。"""
    x = np.array([3, 3, 9, 9, 3, 3], dtype=np.float32)
    y = filter_offline(x)
    np.testing.assert_array_equal(y, x)
    assert y[2] == 9  # 峰值出現的那一幀立即跟上,零延遲


def test_single_frame_spike_preserved():
    """[3,3,8,3,3] 單幀 spike 原樣輸出。"""
    x = np.array([3, 3, 8, 3, 3], dtype=np.float32)
    y = filter_offline(x)
    np.testing.assert_array_equal(y, x)


def test_slow_drift_accepted():
    """[3] + [4]*20:前段輸出 3,自第 1+M_CONFIRM 幀起(含)輸出 4。"""
    x = np.array([3] + [4] * 20, dtype=np.float32)
    y = filter_offline(x)
    # 首樣本(index 0)是 3,4 從 index 1 開始;第 M_CONFIRM 個 4 落在 index M_CONFIRM,
    # 此幀 count 達標被接受為新基準(= spec 1-based 的「第 1+M_CONFIRM 幀」)。
    onset = M_CONFIRM
    np.testing.assert_array_equal(y[:onset], np.full(onset, 3))
    np.testing.assert_array_equal(y[onset:], np.full(len(x) - onset, 4))


def test_fast_ramp_passthrough():
    """[3,4,5,7,10] → [3,3,5,7,10]:只有 3→4 這步被暫擋,|5-3|=2>1.5 即放行。"""
    x = np.array([3, 4, 5, 7, 10], dtype=np.float32)
    y = filter_offline(x)
    np.testing.assert_array_equal(y, np.array([3, 3, 5, 7, 10], dtype=np.float32))


def test_reset_between_episodes():
    """逐 episode 濾波 == 串接後在邊界 reset;且 != 不 reset 直接串接。"""
    seg_a = np.array([3, 4, 4, 4], dtype=np.float32)
    seg_b = np.array([4, 4], dtype=np.float32)

    # 1) 兩段分別濾波(等價於每段一個全新 filter)。
    per_episode = np.concatenate([filter_offline(seg_a), filter_offline(seg_b)])

    # 2) 串接後在邊界手動 reset:一個 filter,跨段時 reset()。
    f = CausalDeadbandFilter()
    manual_reset = [f.step(v) for v in seg_a]
    f.reset()
    manual_reset += [f.step(v) for v in seg_b]
    manual_reset = np.array(manual_reset, dtype=np.float32)

    # 3) 不 reset,直接連續濾波整段。
    no_reset = filter_offline(np.concatenate([seg_a, seg_b]))

    np.testing.assert_array_equal(per_episode, manual_reset)
    assert not np.array_equal(per_episode, no_reset), (
        "構造案例應暴露 reset 與不 reset 的差異"
    )


def test_first_sample_passthrough():
    """任意首樣本直接輸出自身。"""
    for v in [-7.0, 0.0, 3.0, 42.0]:
        f = CausalDeadbandFilter()
        assert f.step(v) == v
