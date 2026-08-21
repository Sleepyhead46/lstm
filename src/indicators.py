"""
Technical Indicators & Feature Engineering Module for Stock Price Time Series.
Supports: SMA, EMA, RSI, MACD, Bollinger Bands, Stochastic Oscillator, ATR, OBV, VWAP, Rolling Stats, and Lags.
"""

from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

from src.utils import get_logger

logger = get_logger("Indicators")


class TechnicalIndicators:
    """Computes technical indicators and features from OHLCV market data."""

    @staticmethod
    def add_all_indicators(
        df: pd.DataFrame,
        sma_periods: List[int] = [20, 50, 200],
        ema_periods: List[int] = [12, 26, 50],
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_period: int = 20,
        bb_std: float = 2.0,
        stoch_k: int = 14,
        stoch_d: int = 3,
        atr_period: int = 14,
        volume_sma_period: int = 20,
        lags: List[int] = [1, 2, 3, 5],
        rolling_windows: List[int] = [5, 20],
    ) -> pd.DataFrame:
        """
        Adds full suite of technical indicators and statistical features to the dataframe.
        
        Args:
            df: DataFrame containing at least ['open', 'high', 'low', 'close', 'traded_quantity']
            
        Returns:
            pd.DataFrame: New DataFrame enriched with technical indicators.
        """
        data = df.copy()

        # 1. Simple Moving Averages (SMA)
        for p in sma_periods:
            data[f"sma_{p}"] = data["close"].rolling(window=p, min_periods=1).mean()

        # 2. Exponential Moving Averages (EMA)
        for p in ema_periods:
            data[f"ema_{p}"] = data["close"].ewm(span=p, adjust=False).mean()

        # 3. Relative Strength Index (RSI)
        data[f"rsi_{rsi_period}"] = TechnicalIndicators.calculate_rsi(data["close"], period=rsi_period)

        # 4. Moving Average Convergence Divergence (MACD)
        macd, signal, hist = TechnicalIndicators.calculate_macd(
            data["close"], fast=macd_fast, slow=macd_slow, signal=macd_signal
        )
        data["macd"] = macd
        data["macd_signal"] = signal
        data["macd_hist"] = hist

        # 5. Bollinger Bands
        bb_upper, bb_mid, bb_lower, bb_width = TechnicalIndicators.calculate_bollinger_bands(
            data["close"], period=bb_period, std_dev=bb_std
        )
        data["bb_upper"] = bb_upper
        data["bb_mid"] = bb_mid
        data["bb_lower"] = bb_lower
        data["bb_width"] = bb_width

        # 6. Stochastic Oscillator
        stoch_k_series, stoch_d_series = TechnicalIndicators.calculate_stochastic(
            high=data["high"], low=data["low"], close=data["close"], k_period=stoch_k, d_period=stoch_d
        )
        data["stoch_k"] = stoch_k_series
        data["stoch_d"] = stoch_d_series

        # 7. Average True Range (ATR)
        data[f"atr_{atr_period}"] = TechnicalIndicators.calculate_atr(
            high=data["high"], low=data["low"], close=data["close"], period=atr_period
        )

        # 8. On-Balance Volume (OBV) and Volume SMA
        if "traded_quantity" in data.columns:
            data["obv"] = TechnicalIndicators.calculate_obv(data["close"], data["traded_quantity"])
            data[f"volume_sma_{volume_sma_period}"] = (
                data["traded_quantity"].rolling(window=volume_sma_period, min_periods=1).mean()
            )

        # 9. Volume Weighted Average Price (VWAP)
        if "traded_quantity" in data.columns:
            data["vwap"] = TechnicalIndicators.calculate_vwap(data)

        # 10. Lagged Returns & Features
        for lag in lags:
            data[f"close_lag_{lag}"] = data["close"].shift(lag)
            data[f"return_lag_{lag}"] = (data["close"] / data[f"close_lag_{lag}"]) - 1.0

        # 11. Rolling Statistics
        for rw in rolling_windows:
            data[f"rolling_mean_{rw}"] = data["close"].rolling(window=rw, min_periods=1).mean()
            data[f"rolling_std_{rw}"] = data["close"].rolling(window=rw, min_periods=1).std().fillna(0)
            data[f"rolling_max_{rw}"] = data["close"].rolling(window=rw, min_periods=1).max()
            data[f"rolling_min_{rw}"] = data["close"].rolling(window=rw, min_periods=1).min()

        # Handle any initial NaNs created by lags/rolling
        data = data.bfill().ffill()

        logger.debug(f"Enriched dataset with indicators. Total columns: {len(data.columns)}")
        return data

    @staticmethod
    def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Calculates RSI using standard Wilder's smoothing."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50.0)

    @staticmethod
    def calculate_macd(
        series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculates MACD, Signal line, and MACD Histogram."""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        hist = macd - signal_line
        return macd, signal_line, hist

    @staticmethod
    def calculate_bollinger_bands(
        series: pd.Series, period: int = 20, std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Calculates Bollinger Upper, Middle, Lower bands and Bandwidth."""
        mid = series.rolling(window=period, min_periods=1).mean()
        std = series.rolling(window=period, min_periods=1).std().fillna(0)
        upper = mid + (std_dev * std)
        lower = mid - (std_dev * std)
        width = (upper - lower) / (mid + 1e-10)
        return upper, mid, lower, width

    @staticmethod
    def calculate_stochastic(
        high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3
    ) -> Tuple[pd.Series, pd.Series]:
        """Calculates Fast/Slow Stochastic Oscillator (%K and %D)."""
        lowest_low = low.rolling(window=k_period, min_periods=1).min()
        highest_high = high.rolling(window=k_period, min_periods=1).max()
        stoch_k = 100 * ((close - lowest_low) / (highest_high - lowest_low + 1e-10))
        stoch_d = stoch_k.rolling(window=d_period, min_periods=1).mean()
        return stoch_k.fillna(50.0), stoch_d.fillna(50.0)

    @staticmethod
    def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Calculates Average True Range (ATR)."""
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        return atr.bfill().fillna(0.0)

    @staticmethod
    def calculate_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """Calculates On-Balance Volume (OBV)."""
        price_change = close.diff()
        direction = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))
        obv = (direction * volume).cumsum()
        return pd.Series(obv, index=close.index).fillna(0.0)

    @staticmethod
    def calculate_vwap(df: pd.DataFrame) -> pd.Series:
        """
        Calculates Volume-Weighted Average Price (VWAP).
        Resets per trading session / date where possible, or rolling VWAP.
        """
        typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
        volume = df["traded_quantity"]

        # Group by date if datetime index is available
        if isinstance(df.index, pd.DatetimeIndex):
            dates = df.index.date
            cum_vol = volume.groupby(dates).cumsum()
            cum_vol_price = (typical_price * volume).groupby(dates).cumsum()
            vwap = cum_vol_price / (cum_vol + 1e-10)
        else:
            cum_vol = volume.cumsum()
            cum_vol_price = (typical_price * volume).cumsum()
            vwap = cum_vol_price / (cum_vol + 1e-10)

        return vwap.fillna(typical_price)
