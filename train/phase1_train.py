"""Minimal training loop for phase-1 experts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def train_model(model, train_loader, val_loader, device, epochs: int, learning_rate: float, log_path: Path) -> None:
    import torch
    from torch import nn

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "validation_accuracy"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            val_acc = validation_accuracy(model, val_loader, device)
            writer.writerow({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_accuracy": val_acc})


def validation_accuracy(model, loader, device) -> float:
    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(dim=1).cpu()
            correct += int((pred == y).sum())
            total += int(y.numel())
    return correct / total if total else 0.0
