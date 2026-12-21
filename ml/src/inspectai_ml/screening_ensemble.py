"""Fuse the board and tiled solder reviewers without fitting to a target design."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from inspectai_ml.dataset import _read_image
from inspectai_ml.inference import Prediction
from inspectai_ml.screening import MIXED, ScreeningEngine
from inspectai_ml.screening_tiles import DINO

PROFILE = "board-solder-ensemble-v1"
# Selected by peak-in-box count on the supplemental validation split.
BOARD_WEIGHT = 0.10


def blend(
    board: float | np.ndarray,
    solder: float | np.ndarray,
    board_cutoff: float,
    solder_cutoff: float,
    board_weight: float,
) -> float | np.ndarray:
    """Map each positive reference cutoff to one and bound each response below two."""
    if not 0 < board_weight < 1 or not all(
        np.isfinite(v) and v > 0 for v in (board_cutoff, solder_cutoff)
    ):
        raise ValueError("Invalid ensemble references or weight")
    if np.shape(board) != np.shape(solder):
        raise ValueError("Ensemble inputs must share coordinates")
    for value in (board, solder):
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError("Invalid model response")
    return (
        board_weight * (board / (board + board_cutoff))
        + (1 - board_weight) * (solder / (solder + solder_cutoff))
    ) * 2


class ScreeningEnsemble:
    """Apply a fixed fusion recipe to a matched pair of frozen screening models."""

    def __init__(
        self,
        board: ScreeningEngine,
        solder: ScreeningEngine,
        board_weight: float = BOARD_WEIGHT,
    ) -> None:
        a, b = board.metadata, solder.metadata
        if (
            a["config"]["profile"] != MIXED
            or b["config"]["profile"] != DINO
            or b["config"].get("variant") != "tiles"
            or a["config"]["sources"] != b["config"]["sources"]
            or a["dataset_fingerprint"] != b["dataset_fingerprint"]
            or a["validation_images"] != b["validation_images"]
            or a["config"]["solder_sha256"] != b["config"]["solder_sha256"]
            or board.model.device != solder.model.device
            or not 0 < board_weight < 1
        ):
            raise ValueError("Expected matched V2 and tiled V4 screening artifacts")
        self.board = board
        self.solder = solder
        self.board_weight = board_weight
        self.config = {
            "profile": PROFILE,
            "board_id": a["model_id"],
            "solder_id": b["model_id"],
            "board_weight": board_weight,
            "sources": a["config"]["sources"],
            "normalization": "2x/(x+cutoff)",
            "reference": 1.0,
        }
        self.model_id = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()
        ).hexdigest()[:16]

    def combine(
        self, board: Prediction, solder: Prediction, started: float
    ) -> Prediction:
        """Blend image scores and pixel maps independently for offline diagnostics."""
        if (board.model_id, solder.model_id) != (
            self.config["board_id"],
            self.config["solder_id"],
        ):
            raise ValueError("Unexpected ensemble member identity")
        score = float(
            blend(
                board.anomaly_score,
                solder.anomaly_score,
                board.image_threshold,
                solder.image_threshold,
                self.board_weight,
            )
        )
        evidence = np.asarray(
            blend(
                board.anomaly_map,
                solder.anomaly_map,
                board.pixel_threshold,
                solder.pixel_threshold,
                self.board_weight,
            )
        )
        return Prediction(
            model_id=self.model_id,
            anomaly_score=score,
            image_threshold=1.0,
            pixel_threshold=1.0,
            classification="anomalous" if score > 1 else "normal",
            anomaly_map=evidence,
            mask=evidence > 1,
            latency_ms=(time.perf_counter() - started) * 1000,
            score_semantics="Weighted visual response relative to member cutoffs",
        )

    def review(
        self, rgb: np.ndarray, started: float | None = None
    ) -> tuple[Prediction, Prediction, Prediction]:
        """Return the combined response and both original predictions in one pass."""
        if started is None:
            started = time.perf_counter()
        board = self.board.predict_rgb(rgb)
        solder = self.solder.predict_rgb(rgb)
        return self.combine(board, solder, started), board, solder

    def predict(self, image_path: Path) -> Prediction:
        """Include decoding in the standalone evaluation time."""
        started = time.perf_counter()
        return self.review(_read_image(image_path), started)[0]
