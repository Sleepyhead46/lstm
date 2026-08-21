"""
Preprocessing and Dataset Preparation Module.
Handles strict chronological train/val/test splits, data scaling without data leakage,
and sliding window sequence creation for LSTM models.
"""

from typing import Tuple, List, Dict, Optional, Union
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

from src.utils import get_logger

logger = get_logger("Preprocessing")


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset wrapper for sequential time series data."""

    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]


class DataPreprocessor:
    """Prepares and scales tabular time series into sliding window tensors."""

    def __init__(
        self,
        lookback_window: int = 40,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        scaler_type: str = "minmax",
        target_col: str = "close",
        feature_cols: Optional[List[str]] = None,
    ):
        self.lookback_window = lookback_window
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.scaler_type = scaler_type.lower()
        self.target_col = target_col
        self.feature_cols = feature_cols or [target_col]

        self.scaler: Optional[Union[MinMaxScaler, StandardScaler]] = None
        self.target_scaler: Optional[Union[MinMaxScaler, StandardScaler]] = None
        self.target_col_index: int = 0

    def _get_scaler_instance(self):
        if self.scaler_type == "standard":
            return StandardScaler()
        return MinMaxScaler(feature_range=(0, 1))

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits DataFrame chronologically into train, validation, and test sets.
        """
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        logger.info(
            f"Chronological split -> Train: {len(train_df)} ({train_df.index.min()} to {train_df.index.max()}), "
            f"Val: {len(val_df)} ({val_df.index.min()} to {val_df.index.max()}), "
            f"Test: {len(test_df)} ({test_df.index.min()} to {test_df.index.max()})"
        )
        return train_df, val_df, test_df

    def create_sequences(
        self, data_array: np.ndarray, target_array: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transforms 2D array into 3D sliding window sequences (samples, lookback, features).
        """
        X, y = [], []
        for i in range(len(data_array) - self.lookback_window):
            X.append(data_array[i : i + self.lookback_window])
            y.append(target_array[i + self.lookback_window])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def prepare_data(
        self, df: pd.DataFrame
    ) -> Dict[str, Union[np.ndarray, pd.DataFrame, pd.DatetimeIndex]]:
        """
        Full pipeline: split -> fit scaler on train -> transform all -> create sequences.
        """
        # Ensure available feature columns
        available_features = [c for c in self.feature_cols if c in df.columns]
        if not available_features:
            available_features = [self.target_col]
        self.feature_cols = available_features

        if self.target_col not in self.feature_cols:
            self.feature_cols.insert(0, self.target_col)

        self.target_col_index = self.feature_cols.index(self.target_col)

        # Chronological Split
        train_df, val_df, test_df = self.split_data(df)

        # Scale features strictly fitted on train set
        self.scaler = self._get_scaler_instance()
        train_scaled = self.scaler.fit_transform(train_df[self.feature_cols].values)
        val_scaled = self.scaler.transform(val_df[self.feature_cols].values)
        test_scaled = self.scaler.transform(test_df[self.feature_cols].values)

        # Also fit dedicated 1D target scaler for easy inverse transform
        self.target_scaler = self._get_scaler_instance()
        self.target_scaler.fit(train_df[[self.target_col]].values)

        train_target = train_scaled[:, self.target_col_index]
        val_target = val_scaled[:, self.target_col_index]
        test_target = test_scaled[:, self.target_col_index]

        # Form windowed sequences
        X_train, y_train = self.create_sequences(train_scaled, train_target)

        # For validation & test, attach the lookback buffer from previous split to avoid dropping starting rows
        val_concat = np.vstack([train_scaled[-self.lookback_window :], val_scaled])
        val_concat_target = np.concatenate(
            [train_target[-self.lookback_window :], val_target]
        )
        X_val, y_val = self.create_sequences(val_concat, val_concat_target)

        test_concat = np.vstack([val_scaled[-self.lookback_window :], test_scaled])
        test_concat_target = np.concatenate(
            [val_target[-self.lookback_window :], test_target]
        )
        X_test, y_test = self.create_sequences(test_concat, test_concat_target)

        test_dates = test_df.index
        train_dates = train_df.index
        val_dates = val_df.index

        logger.info(
            f"Sequences generated -> X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}"
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "train_dates": train_dates,
            "val_dates": val_dates,
            "test_dates": test_dates,
            "feature_cols": self.feature_cols,
        }

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse transforms scaled target predictions back to original currency / price scale."""
        y_arr = np.asarray(y_scaled).reshape(-1, 1)
        if self.target_scaler is None:
            raise ValueError("Target scaler is not fitted yet.")
        return self.target_scaler.inverse_transform(y_arr).ravel()

    def save_scaler(self, file_path: Union[str, Path]) -> None:
        """Saves scaler state and configuration to disk."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(
                {
                    "scaler": self.scaler,
                    "target_scaler": self.target_scaler,
                    "feature_cols": self.feature_cols,
                    "target_col": self.target_col,
                    "target_col_index": self.target_col_index,
                    "lookback_window": self.lookback_window,
                    "scaler_type": self.scaler_type,
                },
                f,
            )
        logger.info(f"Saved scaler metadata to {file_path}")

    @classmethod
    def load_scaler(cls, file_path: Union[str, Path]) -> "DataPreprocessor":
        """Loads preprocessor state from disk."""
        file_path = Path(file_path)
        with open(file_path, "rb") as f:
            data = pickle.load(f)

        instance = cls(
            lookback_window=data["lookback_window"],
            scaler_type=data["scaler_type"],
            target_col=data["target_col"],
            feature_cols=data["feature_cols"],
        )
        instance.scaler = data["scaler"]
        instance.target_scaler = data["target_scaler"]
        instance.target_col_index = data["target_col_index"]
        return instance
