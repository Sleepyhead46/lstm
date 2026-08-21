"""
PyTorch Deep Learning Model Architectures for Stock Price Time Series Forecasting.
Provides Stacked LSTM with Dropout, optional Bidirectional support, and Dense projection heads.
"""

from typing import List, Optional, Dict, Any, Union, Tuple
from pathlib import Path
import torch
import torch.nn as nn

from src.utils import get_logger

logger = get_logger("Model")


class StackedLSTM(nn.Module):
    """
    Stacked LSTM neural network architecture for univariate & multivariate time series forecasting.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        dense_units: Optional[List[int]] = None,
        output_dim: int = 1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Multi-layer LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_output_dim = hidden_dim * self.num_directions

        # Dense projection layers
        self.dense_units = dense_units
        layers: List[nn.Module] = []
        in_features = lstm_output_dim
        if dense_units:
            for u in dense_units:
                layers.append(nn.Linear(in_features, u))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                in_features = u

        layers.append(nn.Linear(in_features, output_dim))
        self.regressor = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            
        Returns:
            Tensor of shape (batch_size, output_dim)
        """
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        out = self.regressor(last_step)
        return out

    def count_parameters(self) -> int:
        """Returns the total number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(
        self,
        file_path: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Saves model weights and architecture configuration."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dense_units": self.dense_units,
            "extra_metadata": extra_metadata or {},
        }
        torch.save(payload, p)
        logger.info(f"Saved model checkpoint to {p}")

    @classmethod
    def load_checkpoint(
        cls, file_path: Union[str, Path], device: torch.device
    ) -> Tuple["StackedLSTM", Dict[str, Any]]:
        """Loads a model from a checkpoint file."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Model checkpoint not found at: {p}")

        checkpoint = torch.load(p, map_location=device)
        model = cls(
            input_dim=checkpoint["input_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            num_layers=checkpoint["num_layers"],
            bidirectional=checkpoint.get("bidirectional", False),
            dense_units=checkpoint.get("dense_units", [32]),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model, checkpoint.get("extra_metadata", {})
