"""Verify fusion on matched, frozen visual reviewers without training data."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cv2")

from inspectai_ml.inference import Prediction  # noqa: E402
from inspectai_ml.screening import MIXED  # noqa: E402
from inspectai_ml.screening_ensemble import ScreeningEnsemble, blend  # noqa: E402
from inspectai_ml.screening_tiles import DINO  # noqa: E402


def reviewer(profile: str) -> SimpleNamespace:
    return SimpleNamespace(
        metadata={
            "model_id": profile,
            "config": {
                "profile": profile,
                "sources": ["pcb3", "pcb4"],
                "variant": "tiles" if profile == DINO else None,
                "solder_sha256": "dataset",
            },
            "dataset_fingerprint": "abc",
            "validation_images": ["photo.jpg"],
        },
        model=SimpleNamespace(device="cpu"),
    )


def test_blend_reference_and_scale_invariance() -> None:
    a = np.array([[0, 1, 1, 0], [30, 0, 1, 2]], dtype=np.float32)
    b = np.array([[0, 0, 1, 1], [0, 3, 1, 2]], dtype=np.float32)
    result = blend(a, b, 1, 1, 0.1)
    assert np.allclose(result, blend(a * 10, b * 30, 10, 30, 0.1))
    assert np.allclose(result[0], [0, 0.1, 1.0, 0.9])
    assert result[1, 0] < 0.2 and result[1, 1] > 1
    assert np.all((result >= 0) & (result < 2))


@pytest.mark.parametrize(
    "params",
    [
        (np.zeros((1, 2)), np.zeros((2, 1)), 1, 1, 0.1),
        (0, np.nan, 1, 1, 0.1),
        (-1, 1, 1, 1, 0.1),
        (1, 1, 0, 1, 0.1),
        (1, 1, 1, np.inf, 0.1),
        (1, 1, 1, 1, 1.0),
    ],
)
def test_blend_rejects_invalid_evidence(params: tuple) -> None:
    with pytest.raises(ValueError):
        blend(*params)


def test_ensemble_identity_and_fold_separation() -> None:
    a, b = reviewer(MIXED), reviewer(DINO)
    normal = ScreeningEnsemble(a, b)
    assert normal.model_id == ScreeningEnsemble(a, b).model_id
    assert normal.model_id != ScreeningEnsemble(a, b, 0.5).model_id
    with pytest.raises(ValueError):
        ScreeningEnsemble(b, a)
    for key, value in (
        ("dataset_fingerprint", "other"),
        ("validation_images", ["other"]),
    ):
        wrong = reviewer(DINO)
        wrong.metadata[key] = value
        with pytest.raises(ValueError):
            ScreeningEnsemble(a, wrong)
    b.metadata["config"]["variant"] = "tiles-masked"
    with pytest.raises(ValueError):
        ScreeningEnsemble(a, b)


def test_review_decodes_once_and_distinguishes_agreement_from_fusion() -> None:
    a, b = reviewer(MIXED), reviewer(DINO)
    photo = np.zeros((2, 3, 3), dtype=np.uint8)
    calls = []

    def predict(rgb, profile, evidence):
        assert rgb is photo
        calls.append(profile)
        return Prediction(profile, 2, 2, 1, "normal", evidence, evidence > 1, 1)

    a.predict_rgb = lambda rgb: predict(rgb, MIXED, np.array([[2, 0, 2], [0, 1, 0]]))
    b.predict_rgb = lambda rgb: predict(rgb, DINO, np.array([[2, 2, 0], [0, 1, 0]]))
    engine = ScreeningEnsemble(a, b)
    combined, board, solder = engine.review(photo)
    assert calls == [MIXED, DINO]
    assert combined.anomaly_score == 1 and combined.classification == "normal"
    assert combined.mask.sum() == 2 and (board.mask & solder.mask).sum() == 1
    assert np.array_equal(combined.mask, combined.anomaly_map > 1)
    with pytest.raises(ValueError):
        engine.combine(solder, board, time.perf_counter())
