"""Gripper current signal filtering (causal deadband + persistence confirmation).

自包覆套件,不修改 lerobot 既有檔案。訓練與推論共用 :class:`CausalDeadbandFilter`。
"""

from current_filter.config import CURRENT_DIM, FPS, M_CONFIRM, T_JUMP
from current_filter.filter import CausalDeadbandFilter, filter_offline

__all__ = [
    "CausalDeadbandFilter",
    "filter_offline",
    "T_JUMP",
    "M_CONFIRM",
    "CURRENT_DIM",
    "FPS",
]
