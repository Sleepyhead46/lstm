"""
Multi-Step Time Series Forecasting Engine with Confidence Bounds and Timestamp Projection.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
import torch

from src.utils import get_logger, ensure_dir
from src.preprocessing import DataPreprocessor
from src.model import StackedLSTM

logger = get_logger("Predictor")


def generate_future_market_timestamps(
    last_timestamp: pd.Timestamp,
    num_steps: int = 24,
    hours_per_day: int = 4
) -> List[pd.Timestamp]:
    """
    Generates realistic NEPSE trading timestamps (Sunday-Thursday, typical trading hours 11:00-15:00).
    Falls back to regular hourly cadence if timestamps are custom.
    """
    timestamps = []
    curr = last_timestamp

    # Detect if hourly data
    time_diff = timedelta(hours=1)

    for _ in range(num_steps):
        curr = curr + time_diff
        # If weekend (Friday=4, Saturday=5 in Python 0-indexed weekday: Mon=0, Sun=6)
        # NEPSE trades Sun(6), Mon(0), Tue(1), Wed(2), Thu(3). Closed on Fri(4), Sat(5).
        # We handle trading hour wrap:
        if curr.weekday() == 4:  # Friday -> skip to Sunday 11:00
            curr = curr + timedelta(days=2)
            curr = curr.replace(hour=11, minute=0, second=0)
        elif curr.weekday() == 5:  # Saturday -> skip to Sunday 11:00
            curr = curr + timedelta(days=1)
            curr = curr.replace(hour=11, minute=0, second=0)
        elif curr.hour > 15:  # Past trading hours -> skip to next day 11:00
            curr = curr + timedelta(days=1)
            curr = curr.replace(hour=11, minute=0, second=0)
            if curr.weekday() == 4:  # If landed on Friday
                curr = curr + timedelta(days=2)
        elif curr.hour < 11:
            curr = curr.replace(hour=11, minute=0, second=0)

        timestamps.append(curr)

    return timestamps


class TimeSeriesPredictor:
    """Handles recursive multi-step forecasting using trained LSTM models."""

    def __init__(
        self,
        model: StackedLSTM,
        preprocessor: DataPreprocessor,
        device: Optional[torch.device] = None,
        residual_std: float = 1.0,
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.residual_std = max(residual_std, 1e-4)

    def forecast_multistep(
        self,
        recent_df: pd.DataFrame,
        horizon: int = 24,
        confidence_level: float = 0.95,
    ) -> pd.DataFrame:
        """
        Performs recursive auto-regressive multi-step forecast.
        
        Args:
            recent_df: Historical clean DataFrame containing at least lookback_window rows.
            horizon: Number of forward periods (hours) to forecast.
            confidence_level: Confidence level for uncertainty interval (e.g. 0.95 -> z=1.96).
            
        Returns:
            pd.DataFrame: Forecast with columns ['forecast_close', 'lower_bound', 'upper_bound']
        """
        lookback = self.preprocessor.lookback_window
        feature_cols = self.preprocessor.feature_cols
        target_idx = self.preprocessor.target_col_index

        if len(recent_df) < lookback:
            raise ValueError(
                f"Input dataframe has {len(recent_df)} rows, but lookback_window is {lookback}."
            )

        # Extract last lookback window and scale
        recent_window_raw = recent_df[feature_cols].iloc[-lookback:].values
        recent_window_scaled = self.preprocessor.scaler.transform(recent_window_raw)

        # Buffer shape: (1, lookback, n_features)
        curr_buffer = torch.tensor(
            recent_window_scaled, dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        scaled_predictions = []

        with torch.no_grad():
            for step in range(horizon):
                # Predict next single step
                next_pred_scaled = self.model(curr_buffer).cpu().numpy().ravel()[0]
                scaled_predictions.append(next_pred_scaled)

                # Create next feature vector starting from the latest vector
                next_feature_vec = curr_buffer[0, -1, :].clone()
                # Update target column
                next_feature_vec[target_idx] = float(next_pred_scaled)

                # Append to buffer and drop oldest
                next_feature_tensor = next_feature_vec.unsqueeze(0).unsqueeze(0)  # (1, 1, n_features)
                curr_buffer = torch.cat([curr_buffer[:, 1:, :], next_feature_tensor], dim=1)

        # Inverse transform predictions to original price scale
        pred_prices = self.preprocessor.inverse_transform_target(np.array(scaled_predictions))

        # Confidence intervals: uncertainty grows with sqrt of forecast horizon step
        z_multiplier = 1.96 if confidence_level >= 0.95 else 1.645
        step_factors = np.sqrt(np.arange(1, horizon + 1))
        half_width = z_multiplier * self.residual_std * (step_factors / np.sqrt(horizon))

        lower_bound = np.maximum(pred_prices - half_width, 0.0)
        upper_bound = pred_prices + half_width

        # Generate future timestamps
        last_ts = recent_df.index[-1]
        future_timestamps = generate_future_market_timestamps(last_ts, num_steps=horizon)

        forecast_df = pd.DataFrame(
            {
                "timestamp": future_timestamps,
                "forecast_close": np.round(pred_prices, 2),
                "lower_bound": np.round(lower_bound, 2),
                "upper_bound": np.round(upper_bound, 2),
                "step": np.arange(1, horizon + 1),
            }
        ).set_index("timestamp")

        logger.info(
            f"Generated {horizon}-step recursive forecast starting from {future_timestamps[0]} "
            f"to {future_timestamps[-1]}"
        )
        return forecast_df

    def save_forecast(self, forecast_df: pd.DataFrame, symbol: str, outputs_dir: Union[str, Path] = "outputs") -> Path:
        """Saves forecasted values to CSV."""
        out_dir = ensure_dir(outputs_dir)
        csv_path = out_dir / f"{symbol.upper()}_future_{len(forecast_df)}h_forecast.csv"
        forecast_df.to_csv(csv_path)
        logger.info(f"Saved forecast results to {csv_path}")
        return csv_path
