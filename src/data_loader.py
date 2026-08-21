"""
Data Loader Module for Nepali Stock Market (NEPSE) hourly CSV records.
"""

import os
from pathlib import Path
from typing import List, Optional, Union, Dict, Tuple
import pandas as pd
import numpy as np

from src.utils import get_logger

logger = get_logger("DataLoader")


class NEPSEDataLoader:
    """Handles discovery, loading, and initial structural validation of NEPSE hourly data."""

    def __init__(self, data_dir: Union[str, Path] = "data/company-wise-hourly"):
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory '{self.data_dir.resolve()}' does not exist.")

    def list_available_symbols(self) -> List[str]:
        """Returns a sorted list of company symbols based on CSV filenames."""
        csv_files = list(self.data_dir.glob("*.csv"))
        symbols = sorted([f.stem for f in csv_files if f.stem != "README"])
        return symbols

    def load_raw_data(self, symbol: str) -> pd.DataFrame:
        """
        Loads raw CSV for a given company ticker symbol.
        
        Args:
            symbol: Company ticker (e.g., 'ADBL', 'NABIL').
            
        Returns:
            pd.DataFrame: Raw loaded dataframe.
        """
        file_path = self.data_dir / f"{symbol.upper()}.csv"
        if not file_path.exists():
            # Try case-sensitive fallback if exact match not found
            matches = list(self.data_dir.glob(f"{symbol}.csv"))
            if matches:
                file_path = matches[0]
            else:
                raise FileNotFoundError(f"No CSV file found for symbol '{symbol}' at {file_path}")

        logger.debug(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        return df

    def load_clean_data(
        self,
        symbol: str,
        clean_zero_volume: bool = True,
        status_filter: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Loads, cleans, and indexes hourly stock data.
        
        Steps:
        1. Read CSV and lowercase column names.
        2. Convert timestamp to datetime and set as index.
        3. Sort chronologically and drop duplicate timestamps.
        4. Cast numerical columns (open, high, low, close, traded_quantity, traded_amount).
        5. Filter zero-volume rows if clean_zero_volume is True.
        6. Filter by status code if status_filter is provided.
        7. Handle and interpolate minor missing values.
        
        Args:
            symbol: Stock symbol ticker.
            clean_zero_volume: Whether to remove rows where traded_quantity == 0.
            status_filter: Optional status code filter (e.g. 1).
            
        Returns:
            pd.DataFrame: Cleaned DataFrame with DatetimeIndex.
        """
        df = self.load_raw_data(symbol)
        df.columns = [c.strip().lower() for c in df.columns]

        # Check required columns
        required_cols = ["timestamp", "open", "high", "low", "close", "traded_quantity"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"CSV for {symbol} missing required columns: {missing}")

        # Convert timestamp to datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df = df.sort_values("timestamp")
        df = df.drop_duplicates(subset=["timestamp"], keep="last")

        # Cast numeric fields
        num_cols = ["open", "high", "low", "close", "traded_quantity"]
        if "traded_amount" in df.columns:
            num_cols.append("traded_amount")
        if "per_change" in df.columns:
            num_cols.append("per_change")
        if "status" in df.columns:
            num_cols.append("status")

        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Apply status filter if requested
        if status_filter is not None and "status" in df.columns:
            df = df[df["status"] == status_filter]

        # Filter out zero or negative prices
        df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]

        # Filter zero volume if configured
        if clean_zero_volume and "traded_quantity" in df.columns:
            df = df[df["traded_quantity"] > 0]

        # Forward fill and backward fill any occasional missing values
        df = df.ffill().bfill()

        # Set datetime index
        df = df.set_index("timestamp")
        df = df.sort_index()

        logger.info(f"Loaded and cleaned {len(df)} hourly bars for {symbol.upper()} "
                    f"from {df.index.min()} to {df.index.max()}")
        return df


def load_all_symbols_summary(data_dir: Union[str, Path] = "data/company-wise-hourly") -> pd.DataFrame:
    """
    Summarizes all available datasets (symbol, total records, start date, end date, latest price).
    """
    loader = NEPSEDataLoader(data_dir)
    symbols = loader.list_available_symbols()
    summary_list = []

    for sym in symbols:
        try:
            df = loader.load_clean_data(sym, clean_zero_volume=False)
            if len(df) > 0:
                summary_list.append({
                    "symbol": sym,
                    "records": len(df),
                    "start_date": df.index.min().strftime("%Y-%m-%d"),
                    "end_date": df.index.max().strftime("%Y-%m-%d"),
                    "latest_close": round(df["close"].iloc[-1], 2),
                    "volume_mean": round(df["traded_quantity"].mean(), 1)
                })
        except Exception as e:
            logger.warning(f"Error reading summary for {sym}: {e}")

    return pd.DataFrame(summary_list)
