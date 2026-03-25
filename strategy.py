
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class BaseStrategy:
    """策略基类。"""

    name: str = "base"

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range，使用 Wilder 平滑。"""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return _wilder_smooth(true_range, period)


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index，使用 Wilder 平滑。"""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    atr = _wilder_smooth(true_range, period)
    plus_di = 100 * _wilder_smooth(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100 * _wilder_smooth(minus_dm, period) / atr.replace(0, np.nan)

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    return _wilder_smooth(dx, period)


@dataclass
class DoubleMAStrategy(BaseStrategy):
    """双均线趋势策略：金叉买入，死叉卖出，并结合 ADX 过滤震荡市场。"""

    fast_window: int = 20
    slow_window: int = 60
    adx_window: int = 14
    adx_threshold: float = 18.0
    atr_window: int = 14

    name: str = "double_ma"

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["fast_ma"] = data["close"].rolling(self.fast_window).mean()
        data["slow_ma"] = data["close"].rolling(self.slow_window).mean()
        data["atr"] = calculate_atr(data, self.atr_window)
        data["adx"] = calculate_adx(data, self.adx_window)

        prev_fast = data["fast_ma"].shift(1)
        prev_slow = data["slow_ma"].shift(1)

        golden_cross = (prev_fast <= prev_slow) & (data["fast_ma"] > data["slow_ma"])
        death_cross = (prev_fast >= prev_slow) & (data["fast_ma"] < data["slow_ma"])
        trend_filter = data["adx"] >= self.adx_threshold

        data["entry_signal"] = np.where(golden_cross & trend_filter, 1, 0)
        data["exit_signal"] = np.where(death_cross, -1, 0)
        return data


@dataclass
class BreakoutStrategy(BaseStrategy):
    """
    改进型唐奇安突破策略：
    - 入场：收盘价突破前 lookback 日最高价，且 ADX 高于阈值
    - 出场：收盘价跌破前 exit_lookback 日最低价
    """

    lookback: int = 20
    exit_lookback: int = 10
    adx_window: int = 14
    adx_threshold: float = 18.0
    atr_window: int = 14

    name: str = "breakout"

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["atr"] = calculate_atr(data, self.atr_window)
        data["adx"] = calculate_adx(data, self.adx_window)
        data["breakout_high"] = data["high"].shift(1).rolling(self.lookback).max()
        data["breakout_low"] = data["low"].shift(1).rolling(self.exit_lookback).min()

        trend_filter = data["adx"] >= self.adx_threshold
        data["entry_signal"] = np.where(
            (data["close"] > data["breakout_high"]) & trend_filter,
            1,
            0,
        )
        data["exit_signal"] = np.where(data["close"] < data["breakout_low"], -1, 0)
        return data
