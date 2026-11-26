"""预测与分层逻辑的单元测试。

重点测：Croston 在间歇序列上要比移动平均「更保守」，
以及 ABC 分层必须严格按累计销售额切——这两处写错了，
结论会整体反向，但表面数字照样能跑出来。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forecast import croston, ma_forecast, ses_forecast, tsb  # noqa: E402
from src.segment import _abc  # noqa: E402


def test_croston_on_intermittent_is_conservative() -> None:
    # 每 4 周卖 10 件，其余为 0
    y = np.array([0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10], dtype=float)
    c = croston(y, 0.1, True)
    m = ma_forecast(y, 4)
    assert 0 < c < m, (c, m)          # Croston 应低于移动平均
    assert abs(c - 2.5) < 1.0          # 真实强度 10/4 = 2.5 左右


def test_croston_handles_all_zero() -> None:
    assert croston(np.zeros(20), 0.1, True) == 0.0


def test_tsb_decays_after_dead_period() -> None:
    """断销越久，TSB 的预测应该越小；Croston 则基本不动。"""
    hist = np.array([0, 5, 0, 0, 6, 0, 0, 4, 0, 0], dtype=float)
    short_dead = np.concatenate([hist, np.zeros(4)])
    long_dead = np.concatenate([hist, np.zeros(20)])
    assert tsb(long_dead) < tsb(short_dead) < tsb(hist)
    assert abs(croston(long_dead) - croston(short_dead)) < 0.5


def test_ses_tracks_level() -> None:
    y = np.full(20, 7.0)
    assert abs(ses_forecast(y, 0.3) - 7.0) < 1e-9


def test_abc_boundaries() -> None:
    rev = pd.Series([50.0, 20.0, 15.0, 10.0, 5.0])
    labels = _abc(rev)
    # 累计到 85% 时已进入 B 段；前两个 70% 内为 A
    assert labels.iloc[0] == "A"
    assert labels.iloc[-1] == "C"
    assert set(labels) <= {"A", "B", "C"}
    # A 类销售额应覆盖 70% 上下
    a_share = rev[labels == "A"].sum() / rev.sum()
    assert 0.55 <= a_share <= 0.80, a_share


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"✓ {name}")
