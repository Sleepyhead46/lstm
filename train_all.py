"""
Batch Training Engine for Nepali Stock Market (NEPSE) Time Series Models.
Trains PyTorch Stacked LSTM models on backend and saves checkpoints to models/ directory.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import List, Optional
import pandas as pd
import torch

from src.utils import get_logger, load_config, set_seed, ensure_dir
from src.data_loader import NEPSEDataLoader
from src.indicators import TechnicalIndicators
from src.preprocessing import DataPreprocessor
from src.train import LSTMTrainer
from src.predict import TimeSeriesPredictor

logger = get_logger("BatchTrainer")


def train_single_symbol(
    symbol: str,
    config: dict,
    epochs: int = 25,
    min_rows: int = 150,
) -> Optional[dict]:
    """Trains a single symbol and saves its model checkpoint and scaler."""
    data_dir = config["data"].get("raw_data_dir", "data/company-wise-hourly")
    loader = NEPSEDataLoader(data_dir=data_dir)

    try:
        raw_df = loader.load_clean_data(
            symbol=symbol,
            clean_zero_volume=config["data"].get("clean_zero_volume", True),
            status_filter=config["data"].get("filter_status", None),
        )
    except Exception as e:
        logger.warning(f"Skipping {symbol}: Failed to load data ({e})")
        return None

    if len(raw_df) < min_rows:
        logger.warning(f"Skipping {symbol}: Insufficient records ({len(raw_df)} < {min_rows})")
        return None

    # Compute Indicators
    ind_cfg = config.get("indicators", {})
    df_enriched = TechnicalIndicators.add_all_indicators(
        raw_df,
        sma_periods=ind_cfg.get("sma_periods", [20, 50, 200]),
        ema_periods=ind_cfg.get("ema_periods", [12, 26, 50]),
        rsi_period=ind_cfg.get("rsi_period", 14),
        macd_fast=ind_cfg.get("macd_fast", 12),
        macd_slow=ind_cfg.get("macd_slow", 26),
        macd_signal=ind_cfg.get("macd_signal", 9),
        bb_period=ind_cfg.get("bb_period", 20),
        bb_std=ind_cfg.get("bb_std", 2.0),
        stoch_k=ind_cfg.get("stoch_k", 14),
        stoch_d=ind_cfg.get("stoch_d", 3),
        atr_period=ind_cfg.get("atr_period", 14),
        volume_sma_period=ind_cfg.get("volume_sma_period", 20),
        lags=ind_cfg.get("lags", [1, 2, 3, 5]),
        rolling_windows=ind_cfg.get("rolling_windows", [5, 20]),
    )

    # Preprocessing
    prep_cfg = config.get("preprocessing", {})
    feature_mode = prep_cfg.get("feature_mode", "multivariate")
    feature_cols = (
        prep_cfg.get("selected_features", [])
        if feature_mode == "multivariate"
        else [config["data"].get("target_col", "close")]
    )

    lookback = prep_cfg.get("lookback_window", 40)
    preprocessor = DataPreprocessor(
        lookback_window=lookback,
        train_ratio=prep_cfg.get("train_ratio", 0.70),
        val_ratio=prep_cfg.get("val_ratio", 0.15),
        test_ratio=prep_cfg.get("test_ratio", 0.15),
        scaler_type=prep_cfg.get("scaler_type", "minmax"),
        target_col="close",
        feature_cols=feature_cols,
    )

    data_bundle = preprocessor.prepare_data(df_enriched)

    # Train
    trainer_cfg = dict(config)
    trainer_cfg["training"]["epochs"] = epochs
    trainer = LSTMTrainer(config=trainer_cfg)

    train_results = trainer.train(
        symbol=symbol,
        processed_data=data_bundle,
        preprocessor=preprocessor,
    )

    # Also generate initial 24h forecast file
    residual_std = train_results["metrics"].get("residual_std", 1.0)
    predictor = TimeSeriesPredictor(
        model=train_results["model"],
        preprocessor=preprocessor,
        residual_std=residual_std,
    )
    forecast_df = predictor.forecast_multistep(
        recent_df=df_enriched,
        horizon=config.get("forecast", {}).get("default_horizon", 24),
        confidence_level=config.get("forecast", {}).get("confidence_level", 0.95),
    )
    predictor.save_forecast(
        forecast_df=forecast_df,
        symbol=symbol,
        outputs_dir=config["paths"].get("outputs_dir", "outputs"),
    )

    return {
        "symbol": symbol,
        "rows": len(raw_df),
        "rmse": train_results["metrics"]["rmse"],
        "mae": train_results["metrics"]["mae"],
        "mape": train_results["metrics"]["mape"],
        "r2": train_results["metrics"]["r2"],
        "train_time_sec": train_results["training_time"],
        "model_path": train_results["model_path"],
    }


def train_all(
    symbols: Optional[List[str]] = None,
    limit: Optional[int] = None,
    epochs: int = 25,
    config_path: str = "config.yaml",
):
    """Batch trains models for requested or all symbols."""
    config = load_config(config_path)
    set_seed(config["training"].get("seed", 42))

    data_dir = config["data"].get("raw_data_dir", "data/company-wise-hourly")
    loader = NEPSEDataLoader(data_dir=data_dir)

    all_symbols = loader.list_available_symbols()
    if symbols:
        target_symbols = [s.strip().upper() for s in symbols if s.strip().upper() in all_symbols]
    else:
        target_symbols = all_symbols

    if limit and limit > 0:
        target_symbols = target_symbols[:limit]

    total = len(target_symbols)
    logger.info(f"=== Starting Batch Training for {total} NEPSE Companies (Epochs: {epochs}) ===")

    summary_records = []
    start_total_time = time.time()

    for idx, sym in enumerate(target_symbols, 1):
        print(f"\n[{idx}/{total}] Processing {sym}...")
        res = train_single_symbol(symbol=sym, config=config, epochs=epochs)
        if res:
            summary_records.append(res)
            print(f"  -> {sym} Done: RMSE={res['rmse']:.2f}, MAE={res['mae']:.2f}, R2={res['r2']:.4f} ({res['train_time_sec']}s)")

    elapsed = round(time.time() - start_total_time, 2)
    summary_df = pd.DataFrame(summary_records)

    outputs_dir = ensure_dir(config["paths"].get("outputs_dir", "outputs"))
    summary_csv = outputs_dir / "batch_training_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 60)
    print(" BATCH TRAINING COMPLETE ")
    print("=" * 60)
    print(f"Successfully trained: {len(summary_df)} / {total} symbols in {elapsed}s")
    print(f"Summary report saved to: {summary_csv}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="NEPSE Backend Batch Model Trainer")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols (e.g. ADBL,NABIL,CIT) or omit for all")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of companies to train")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs per symbol")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")

    args = parser.parse_args()
    sym_list = args.symbols.split(",") if args.symbols else None
    train_all(
        symbols=sym_list,
        limit=args.limit,
        epochs=args.epochs,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
