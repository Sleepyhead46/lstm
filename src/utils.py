"""
Utility functions for configuration, random seed management, logging, and evaluation metrics.
"""

import os
import random
import logging
from pathlib import Path
from typing import Dict, Any, Union
import yaml
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def get_logger(name: str = "NEPSE_Forecast", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for Python, NumPy, and PyTorch to ensure reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: Union[str, Path] = "config.yaml") -> Dict[str, Any]:
    """Loads configuration dictionary from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_file.resolve()}")
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensures that a directory exists, creating parents if necessary."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes regression metrics: RMSE, MAE, MAPE (%), and R^2 score.
    
    Args:
        y_true: 1D array of ground truth values.
        y_pred: 1D array of predicted values.
        
    Returns:
        Dictionary containing metric names and values.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    # Mask NaNs or Infs if any
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(valid_mask) == 0:
        return {"rmse": np.nan, "mae": np.nan, "mape": np.nan, "r2": np.nan}

    y_t = y_true[valid_mask]
    y_p = y_pred[valid_mask]

    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))

    # Calculate MAPE safely preventing zero division
    epsilon = 1e-8
    mape = float(np.mean(np.abs((y_t - y_p) / (y_t + epsilon))) * 100)

    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 else 0.0

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4)
    }
