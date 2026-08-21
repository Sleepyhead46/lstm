"""
CLI Runner for Nepali Stock Market Time Series Analysis & Forecasting System.
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

from src.utils import get_logger, load_config, set_seed
from src.data_loader import NEPSEDataLoader
from src.indicators import TechnicalIndicators
from src.preprocessing import DataPreprocessor
from src.train import LSTMTrainer
from src.predict import TimeSeriesPredictor
from src.model import StackedLSTM

logger = get_logger("MainCLI")


def run_pipeline(
    symbol: str = "ADBL",
    mode: str = "all",
    horizon: int = 56,
    epochs: int = 40,
    config_path: str = "config.yaml",
):
    """Executes the full forecasting pipeline."""
    config = load_config(config_path)
    if epochs:
        config["training"]["epochs"] = epochs

    set_seed(config["training"].get("seed", 42))

    logger.info(f"=== Starting NEPSE Time Series Forecasting Pipeline for Symbol: {symbol.upper()} ===")

    # 1. Load Data
    data_dir = config["data"].get("raw_data_dir", "data/company-wise-hourly")
    loader = NEPSEDataLoader(data_dir=data_dir)
    raw_df = loader.load_clean_data(
        symbol=symbol,
        clean_zero_volume=config["data"].get("clean_zero_volume", True),
        status_filter=config["data"].get("filter_status", None),
    )
    logger.info(f"Loaded {len(raw_df)} clean hourly bars.")

    # 2. Add Technical Indicators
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
    logger.info(f"Feature engineering completed. Total columns: {len(df_enriched.columns)}")

    # 3. Preprocessing & Splitting
    prep_cfg = config.get("preprocessing", {})
    feature_mode = prep_cfg.get("feature_mode", "multivariate")
    feature_cols = (
        prep_cfg.get("selected_features", [])
        if feature_mode == "multivariate"
        else [config["data"].get("target_col", "close")]
    )

    preprocessor = DataPreprocessor(
        lookback_window=prep_cfg.get("lookback_window", 40),
        train_ratio=prep_cfg.get("train_ratio", 0.70),
        val_ratio=prep_cfg.get("val_ratio", 0.15),
        test_ratio=prep_cfg.get("test_ratio", 0.15),
        scaler_type=prep_cfg.get("scaler_type", "minmax"),
        target_col=config["data"].get("target_col", "close"),
        feature_cols=feature_cols,
    )

    data_bundle = preprocessor.prepare_data(df_enriched)

    # 4. Train Model
    trainer = LSTMTrainer(config=config)
    train_results = trainer.train(
        symbol=symbol,
        processed_data=data_bundle,
        preprocessor=preprocessor,
    )

    train_metrics = train_results.get("train_metrics", {})
    test_metrics = train_results["metrics"]
    all_keys = list(test_metrics.keys())

    col_w = 18
    print("\n" + "=" * (10 + col_w * 2 + 4))
    print(f" MODEL EVALUATION METRICS — {symbol.upper()} ")
    print("=" * (10 + col_w * 2 + 4))
    print(f"  {'METRIC':<14} {'TRAIN':>{col_w}} {'TEST':>{col_w}}")
    print("-" * (10 + col_w * 2 + 4))
    for k in all_keys:
        t_val = train_metrics.get(k, "N/A")
        s_val = test_metrics.get(k, "N/A")
        t_str = f"{t_val:.4f}" if isinstance(t_val, float) else str(t_val)
        s_str = f"{s_val:.4f}" if isinstance(s_val, float) else str(s_val)
        print(f"  {k.upper():<14} {t_str:>{col_w}} {s_str:>{col_w}}")
    print("=" * (10 + col_w * 2 + 4) + "\n")

    # 5. Future Forecasting
    residual_std = train_results["metrics"].get("residual_std", 1.0)
    predictor = TimeSeriesPredictor(
        model=train_results["model"],
        preprocessor=preprocessor,
        residual_std=residual_std,
    )

    forecast_df = predictor.forecast_multistep(
        recent_df=df_enriched,
        horizon=horizon,
        confidence_level=config.get("forecast", {}).get("confidence_level", 0.95),
    )

    csv_path = predictor.save_forecast(
        forecast_df=forecast_df,
        symbol=symbol,
        outputs_dir=config["paths"].get("outputs_dir", "outputs"),
    )

    print(f"Multi-step forecast preview ({horizon} hours ahead):")
    print(forecast_df.head(10))
    print(f"\nSaved forecast CSV to: {csv_path}")
    print("\nPipeline execution finished successfully.")


def _build_enriched_df(symbol: str, config: dict) -> pd.DataFrame:
    """Shared helper: load raw data and compute all technical indicators."""
    data_dir = config["data"].get("raw_data_dir", "data/company-wise-hourly")
    loader = NEPSEDataLoader(data_dir=data_dir)
    raw_df = loader.load_clean_data(
        symbol=symbol,
        clean_zero_volume=config["data"].get("clean_zero_volume", True),
        status_filter=config["data"].get("filter_status", None),
    )
    ind_cfg = config.get("indicators", {})
    return TechnicalIndicators.add_all_indicators(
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


def run_finetune(symbol: str, config_path: str = "config.yaml") -> None:
    """Fine-tune an existing saved model on any new data rows."""
    config = load_config(config_path)
    logger.info(f"=== Fine-tune mode for {symbol.upper()} ===")
    df_enriched = _build_enriched_df(symbol, config)
    trainer = LSTMTrainer(config=config)
    result = trainer.fine_tune(symbol=symbol, enriched_df=df_enriched)
    if result["skipped"]:
        print(f"[{symbol.upper()}] No new data — nothing to fine-tune.")
    else:
        print(f"\n[{symbol.upper()}] Fine-tuned on {result['new_rows']} new rows.")
        print("  Metrics on new data:")
        for k, v in result["metrics"].items():
            print(f"    {k.upper():<16}: {v}")


def main():
    parser = argparse.ArgumentParser(
        description="Nepali Stock Market (NEPSE) Time Series Analysis & Forecasting"
    )
    parser.add_argument("--symbol", type=str, default="ADBL", help="Company ticker symbol")
    parser.add_argument("--all", action="store_true", help="Train all available company datasets in batch")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of companies when using --all")
    parser.add_argument("--mode", type=str, default="all", choices=["train", "predict", "all"])
    parser.add_argument("--horizon", type=int, default=56, help="Forecast horizon in trading hours (default: 56 = 14 trading days)")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--finetune", action="store_true",
                        help="Fine-tune the saved model for --symbol on any new data rows")
    parser.add_argument("--finetune-all", action="store_true",
                        help="Fine-tune all companies that have a saved model")

    args = parser.parse_args()

    if getattr(args, "finetune_all", False):
        from src.data_loader import NEPSEDataLoader as _Loader
        config = load_config(args.config)
        models_dir = Path(config["paths"].get("models_dir", "models"))
        saved = sorted(models_dir.glob("*_lstm.pt"))
        symbols = [p.stem.replace("_lstm", "") for p in saved]
        logger.info(f"Fine-tuning {len(symbols)} saved models: {symbols}")
        for sym in symbols:
            try:
                run_finetune(symbol=sym, config_path=args.config)
            except Exception as exc:
                logger.error(f"[{sym}] Fine-tune failed: {exc}")
    elif args.finetune:
        run_finetune(symbol=args.symbol, config_path=args.config)
    elif args.all:
        from train_all import train_all
        train_all(
            symbols=None,
            limit=args.limit,
            epochs=args.epochs,
            config_path=args.config,
        )
    else:
        run_pipeline(
            symbol=args.symbol,
            mode=args.mode,
            horizon=args.horizon,
            epochs=args.epochs,
            config_path=args.config,
        )


if __name__ == "__main__":
    main()
