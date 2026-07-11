"""Transformer baseline for 1D vibration windows."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("PyTorch is required for models. Install requirements.txt.") from exc


class Transformer1D(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
    ):
        super().__init__()
        self.projection = nn.Conv1d(in_channels, d_model, kernel_size=7, stride=2, padding=3)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x).transpose(1, 2)
        x = self.encoder(x)
        return self.classifier(x.mean(dim=1))
