"""
Training Engine for PyTorch LSTM Stock Price Forecasting Model.
Implements Early Stopping, Learning Rate Scheduling, Checkpointing, and Test Evaluation.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import get_logger, set_seed, calculate_metrics, ensure_dir
from src.preprocessing import TimeSeriesDataset, DataPreprocessor
from src.model import StackedLSTM

logger = get_logger("Trainer")


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return True  # Improved
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False  # Not improved


class LSTMTrainer:
    """Orchestrates model training, validation, checkpointing, and evaluation."""

    def __init__(
        self,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        self.config = config
        if device is None:
            dev_str = config["training"].get("device", "auto")
            if dev_str == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(dev_str)
        else:
            self.device = device

        set_seed(config["training"].get("seed", 42))
        logger.info(f"Initialized LSTMTrainer using compute device: {self.device}")

    def train(
        self,
        symbol: str,
        processed_data: Dict[str, Any],
        preprocessor: DataPreprocessor,
    ) -> Dict[str, Any]:
        """
        Trains LSTM model on preprocessed data splits.
        
        Args:
            symbol: Ticker symbol (e.g. 'ADBL').
            processed_data: Dict containing X_train, y_train, X_val, y_val, X_test, y_test, etc.
            preprocessor: Fitted DataPreprocessor instance.
            
        Returns:
            Dict containing trained model, history, metrics, predictions, and paths.
        """
        cfg_train = self.config["training"]
        cfg_model = self.config["model"]
        cfg_paths = self.config["paths"]

        X_train, y_train = processed_data["X_train"], processed_data["y_train"]
        X_val, y_val = processed_data["X_val"], processed_data["y_val"]
        X_test, y_test = processed_data["X_test"], processed_data["y_test"]

        # Build PyTorch DataLoaders
        batch_size = cfg_train.get("batch_size", 64)
        train_dataset = TimeSeriesDataset(X_train, y_train)
        val_dataset = TimeSeriesDataset(X_val, y_val)
        test_dataset = TimeSeriesDataset(X_test, y_test)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Initialize Model
        input_dim = X_train.shape[2]
        model = StackedLSTM(
            input_dim=input_dim,
            hidden_dim=cfg_model.get("hidden_dim", 64),
            num_layers=cfg_model.get("num_layers", 2),
            dropout=cfg_model.get("dropout", 0.2),
            bidirectional=cfg_model.get("bidirectional", False),
            dense_units=cfg_model.get("dense_units", [32]),
            output_dim=1,
        ).to(self.device)

        logger.info(f"Model Architecture: {model.count_parameters():,} trainable parameters.")

        # Optimizer, Loss, Scheduler & Early Stopping
        criterion = nn.HuberLoss(delta=1.0)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg_train.get("learning_rate", 0.001),
            weight_decay=cfg_train.get("weight_decay", 1e-5),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg_train.get("lr_scheduler_factor", 0.5),
            patience=cfg_train.get("lr_scheduler_patience", 4),
        )
        early_stopping = EarlyStopping(patience=cfg_train.get("patience", 8))

        epochs = cfg_train.get("epochs", 40)
        history = {"train_loss": [], "val_loss": [], "lr": []}
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            # Training Phase
            model.train()
            train_losses = []
            for sequences, targets in train_loader:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = float(np.mean(train_losses))

            # Validation Phase
            model.eval()
            val_losses = []
            with torch.no_grad():
                for sequences, targets in val_loader:
                    sequences = sequences.to(self.device)
                    targets = targets.to(self.device)
                    outputs = model(sequences)
                    val_loss = criterion(outputs, targets)
                    val_losses.append(val_loss.item())

            avg_val_loss = float(np.mean(val_losses))
            current_lr = optimizer.param_groups[0]["lr"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["lr"].append(current_lr)

            scheduler.step(avg_val_loss)

            if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
                logger.info(
                    f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {avg_train_loss:.6f} | "
                    f"Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.6f}"
                )

            early_stopping(avg_val_loss, model)
            if early_stopping.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {early_stopping.best_loss:.6f}")
                break

        # Load best model weights
        if early_stopping.best_model_state is not None:
            model.load_state_dict(early_stopping.best_model_state)

        elapsed_time = round(time.time() - start_time, 2)
        logger.info(f"Training completed in {elapsed_time}s.")

        # Evaluate train and test splits using shared helper
        train_metrics = self._evaluate_split(model, train_loader, y_train, preprocessor)
        metrics = self._evaluate_split(model, test_loader, y_test, preprocessor)
        logger.info(f"Train metrics for {symbol}: {train_metrics}")
        logger.info(f"Test  metrics for {symbol}: {metrics}")

        # Save model and preprocessor artifacts
        models_dir = ensure_dir(cfg_paths.get("models_dir", "models"))
        outputs_dir = ensure_dir(cfg_paths.get("outputs_dir", "outputs"))

        model_path = models_dir / f"{symbol.upper()}_lstm.pt"
        scaler_path = models_dir / f"{symbol.upper()}_scaler.pkl"

        extra_meta = {
            "symbol": symbol,
            "metrics": metrics,
            "training_history": history,
            "feature_cols": processed_data["feature_cols"],
            "lookback_window": preprocessor.lookback_window,
            "training_duration_seconds": elapsed_time,
            "last_train_timestamp": str(processed_data["test_dates"].max()),
        }
        model.save_checkpoint(model_path, extra_metadata=extra_meta)
        preprocessor.save_scaler(scaler_path)

        # Save test evaluation predictions dataframe
        y_test_actual = preprocessor.inverse_transform_target(y_test.ravel())
        test_preds_scaled = self._predict_loader(model, test_loader)
        y_test_pred = preprocessor.inverse_transform_target(test_preds_scaled)
        residuals = y_test_actual - y_test_pred

        test_dates = processed_data["test_dates"]
        if len(test_dates) != len(y_test_actual):
            test_dates = test_dates[-len(y_test_actual):]

        test_df_eval = pd.DataFrame({
            "timestamp": test_dates,
            "actual_close": y_test_actual,
            "predicted_close": y_test_pred,
            "residual": residuals,
        }).set_index("timestamp")

        test_df_eval.to_csv(outputs_dir / f"{symbol.upper()}_test_evaluation.csv")

        return {
            "model": model,
            "preprocessor": preprocessor,
            "history": history,
            "train_metrics": train_metrics,
            "metrics": metrics,
            "test_eval_df": test_df_eval,
            "model_path": str(model_path),
            "scaler_path": str(scaler_path),
            "training_time": elapsed_time,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _predict_loader(self, model: nn.Module, loader: DataLoader) -> np.ndarray:
        """Run inference on a DataLoader and return scaled predictions as a flat array."""
        model.eval()
        preds = []
        with torch.no_grad():
            for sequences, _ in loader:
                preds.extend(model(sequences.to(self.device)).cpu().numpy().ravel())
        return np.array(preds)

    def _evaluate_split(
        self,
        model: nn.Module,
        loader: DataLoader,
        y_true: np.ndarray,
        preprocessor: DataPreprocessor,
    ) -> Dict[str, Any]:
        """Predict on a split, inverse-transform, and return metrics dict."""
        y_actual = preprocessor.inverse_transform_target(y_true.ravel())
        y_pred = preprocessor.inverse_transform_target(self._predict_loader(model, loader))
        m = calculate_metrics(y_actual, y_pred)
        residuals = y_actual - y_pred
        m["residual_mean"] = round(float(np.mean(residuals)), 4)
        m["residual_std"] = round(float(np.std(residuals)), 4)
        return m

    # ------------------------------------------------------------------
    # Incremental fine-tuning on new data
    # ------------------------------------------------------------------

    def fine_tune(
        self,
        symbol: str,
        enriched_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Loads an existing checkpoint and fine-tunes on any rows that arrived
        after the original training cutoff. Saves back over the same checkpoint.

        Args:
            symbol:      Ticker symbol matching the saved checkpoint name.
            enriched_df: Full enriched DataFrame (all history + new rows).

        Returns:
            Dict with keys: model, preprocessor, new_rows, metrics, skipped.
            'skipped' is True when no new data was found.
        """
        cfg_paths = self.config["paths"]
        cfg_train = self.config["training"]

        models_dir = Path(cfg_paths.get("models_dir", "models"))
        model_path  = models_dir / f"{symbol.upper()}_lstm.pt"
        scaler_path = models_dir / f"{symbol.upper()}_scaler.pkl"

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                f"No saved model found for {symbol}. Run full training first.\n"
                f"  Expected: {model_path}\n           {scaler_path}"
            )

        # ── Load existing artifacts ──────────────────────────────────────────
        model, meta = StackedLSTM.load_checkpoint(model_path, self.device)
        preprocessor = DataPreprocessor.load_scaler(scaler_path)

        # Recover the last timestamp seen during original training
        last_train_ts = meta.get("last_train_timestamp")
        if last_train_ts is not None:
            last_train_ts = pd.Timestamp(last_train_ts)
            new_df = enriched_df[enriched_df.index > last_train_ts]
        else:
            # Fallback: use all data (same as a fresh train but with warm weights)
            new_df = enriched_df
            logger.warning(
                f"[{symbol}] No 'last_train_timestamp' in checkpoint metadata. "
                "Fine-tuning on the full dataset."
            )

        if len(new_df) <= preprocessor.lookback_window:
            logger.info(
                f"[{symbol}] Only {len(new_df)} new rows — not enough to form a sequence. Skipping."
            )
            return {"model": model, "preprocessor": preprocessor, "new_rows": len(new_df),
                    "metrics": {}, "skipped": True}

        logger.info(f"[{symbol}] Fine-tuning on {len(new_df)} new rows "
                    f"({new_df.index.min()} → {new_df.index.max()}).")

        # ── Build sequences from new data using the already-fitted scaler ────
        feature_cols = preprocessor.feature_cols
        available = [c for c in feature_cols if c in new_df.columns]
        new_scaled = preprocessor.scaler.transform(new_df[available].values)
        new_target = new_scaled[:, preprocessor.target_col_index]
        X_new, y_new = preprocessor.create_sequences(new_scaled, new_target)

        batch_size = cfg_train.get("batch_size", 64)
        loader = DataLoader(
            TimeSeriesDataset(X_new, y_new),
            batch_size=min(batch_size, len(X_new)),
            shuffle=False,
        )

        # ── Fine-tune with a conservative LR ────────────────────────────────
        ft_epochs  = cfg_train.get("finetune_epochs", 10)
        ft_lr      = cfg_train.get("finetune_lr", 1e-4)
        ft_patience = cfg_train.get("finetune_patience", 4)

        criterion  = nn.HuberLoss(delta=1.0)
        optimizer  = torch.optim.Adam(model.parameters(), lr=ft_lr)
        early_stop = EarlyStopping(patience=ft_patience)

        model.train()
        for epoch in range(1, ft_epochs + 1):
            epoch_losses = []
            for seqs, targets in loader:
                seqs, targets = seqs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(seqs), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = float(np.mean(epoch_losses))
            logger.info(f"  [FT {symbol}] Epoch {epoch:02d}/{ft_epochs} — Loss: {avg_loss:.6f}")

            early_stop(avg_loss, model)
            if early_stop.early_stop:
                logger.info(f"  [FT {symbol}] Early stopping at epoch {epoch}.")
                break

        if early_stop.best_model_state:
            model.load_state_dict(early_stop.best_model_state)

        # ── Evaluate on the new slice ────────────────────────────────────────
        metrics = self._evaluate_split(model, loader, y_new, preprocessor)
        logger.info(f"[{symbol}] Fine-tune metrics on new data: {metrics}")

        # ── Save back over the original checkpoint ───────────────────────────
        meta.update({
            "last_train_timestamp": str(enriched_df.index.max()),
            "finetune_metrics": metrics,
            "new_rows_added": len(new_df),
        })
        model.save_checkpoint(model_path, extra_metadata=meta)
        preprocessor.save_scaler(scaler_path)

        logger.info(f"[{symbol}] Fine-tuned checkpoint saved to {model_path}")
        return {
            "model": model,
            "preprocessor": preprocessor,
            "new_rows": len(new_df),
            "metrics": metrics,
            "skipped": False,
        }

