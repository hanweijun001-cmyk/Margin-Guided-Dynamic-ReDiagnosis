"""Rule-based dynamic router controlled by YAML thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class DifficultyAwareRouter:
    threshold1: float
    threshold2: float
    low_model: str = "cnn"
    medium_model: str = "resnet1d"
    high_model: str = "transformer1d"

    def __post_init__(self) -> None:
        if not (0.0 <= self.threshold1 <= self.threshold2 <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= threshold1 <= threshold2 <= 1.")

    def select(self, difficulty: float) -> str:
        if not (0.0 <= difficulty <= 1.0):
            raise ValueError("difficulty must be in [0, 1].")
        if difficulty < self.threshold1:
            return self.low_model
        if difficulty < self.threshold2:
            return self.medium_model
        return self.high_model

    def route(self, difficulty: float) -> Dict[str, Any]:
        return {"difficulty": float(difficulty), "model": self.select(float(difficulty))}


@dataclass(frozen=True)
class TwoExpertRouter:
    threshold: float
    low_model: str = "cnn"
    high_model: str = "transformer1d"

    def __post_init__(self) -> None:
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold must be in [0, 1].")

    def select(self, difficulty: float) -> str:
        if not (0.0 <= difficulty <= 1.0):
            raise ValueError("difficulty must be in [0, 1].")
        return self.low_model if difficulty < self.threshold else self.high_model

    def route(self, difficulty: float) -> Dict[str, Any]:
        return {"difficulty": float(difficulty), "model": self.select(float(difficulty))}


def load_router(config_path: str | Path = "configs/router.yaml") -> DifficultyAwareRouter:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyYAML is required to load router config. Install requirements.txt.") from exc

    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    thresholds = config.get("thresholds", {})
    models = config.get("models", {})
    return DifficultyAwareRouter(
        threshold1=float(thresholds["threshold1"]),
        threshold2=float(thresholds["threshold2"]),
        low_model=models.get("low", "cnn"),
        medium_model=models.get("medium", "resnet1d"),
        high_model=models.get("high", "transformer1d"),
    )


def load_two_expert_router(config_path: str | Path = "configs/phase1.yaml") -> TwoExpertRouter:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyYAML is required to load router config. Install requirements.txt.") from exc

    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    router = config.get("router", {})
    return TwoExpertRouter(
        threshold=float(router["threshold"]),
        low_model=router.get("low_model", "cnn"),
        high_model=router.get("high_model", "transformer1d"),
    )
