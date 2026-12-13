"""Protect the frozen cohort and the declared deployment selection rule."""

import json

import pytest

from inspectai_ml.comparison import compare_reports


def test_comparison_uses_f1_then_localization_and_rejects_incompatible_runs(tmp_path):
    paths = []
    for model, f1, aupro, p95 in [
        ("feature_distance", 0.5, 0.9, 10),
        ("patchcore", 0.8, 0.7, 30),
        ("efficient_ad", 0.8, 0.6, 20),
    ]:
        path = tmp_path / f"{model}.json"
        path.write_text(
            json.dumps(
                {
                    "algorithm": model,
                    "model_id": model,
                    "sample_count": 200,
                    "device": "cuda",
                    "dataset_fingerprint": "fixture",
                    "hardware": "fixture",
                    "torch": "fixture",
                    "platform": "fixture",
                    "image": {"f1": f1},
                    "pixel": {"aupro_at_30_fpr": aupro},
                    "benchmark": {"p95_ms": p95, "peak_cuda_allocated_bytes": 10},
                }
            ),
            encoding="utf-8",
        )
        paths.append(path)
    assert compare_reports(paths)["candidate"] == "patchcore"
    with pytest.raises(ValueError, match="each of the three"):
        compare_reports(paths[:2])
    changed = json.loads(paths[1].read_text(encoding="utf-8"))
    changed["dataset_fingerprint"] = "other"
    paths[1].write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        compare_reports(paths)
