"""Identify known board layouts independently of their anomaly scores."""

import time
from pathlib import Path

import numpy as np
import torch

from inspectai_ml.dataset import CATEGORIES, _read_image
from inspectai_ml.inference import InferenceEngine, Prediction
from inspectai_ml.layout import Keypoints
from inspectai_ml.model_config import BoardNotFound
from inspectai_ml.model_input import ModelInput, prepare_board


class BoardRouter:
    """Require exactly one geometrically verified view before scoring."""

    def __init__(self, primary: InferenceEngine, directory: Path, device: str) -> None:
        if primary.model.config.preprocessing not in {"pcb1-v1", "pcb1-v2"}:
            raise ValueError("Routing requires an aligned pcb1 primary artifact")
        self.engines = {"pcb1": primary}
        for category in CATEGORIES[1:]:
            engine = InferenceEngine(directory / category, device)
            if engine.model.config.preprocessing != f"{category}-v1":
                raise ValueError(f"Incorrect profile for {category}")
            self.engines[category] = engine

    def identify(self, rgb: np.ndarray) -> tuple[str, ModelInput]:
        """Match component layout and reuse the resulting registration."""
        query = Keypoints.detect(rgb)
        candidates = []
        for category, engine in self.engines.items():
            config = engine.model.config
            try:
                if category == "pcb1":
                    prepared = prepare_board(rgb, config)
                else:
                    reference = engine.model.reference
                    registration = reference.register(query, rgb.shape[:2])
                    prepared = prepare_board(rgb, config, reference, registration)
            except BoardNotFound:
                continue
            candidates.append((category, prepared))
        if len(candidates) != 1:
            raise BoardNotFound("No unique supported board layout")
        return candidates[0]

    def predict(self, image: Path) -> tuple[str, Prediction]:
        """Include decoding and routing in measured prediction latency."""
        if self.engines["pcb1"].model.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        category, prepared = self.identify(_read_image(image))
        return category, self.engines[category].predict_prepared(prepared, started)
