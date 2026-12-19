"""Compare frozen pcb1 models under fixed camera changes and on unlabeled photos."""

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from inspectai_ml.dataset import _read_image
from inspectai_ml.inference import InferenceEngine
from inspectai_ml.model_config import BoardNotFound
from inspectai_ml.model_data import checked_image, partition, read_manifest
from inspectai_ml.model_input import prepare_board


def conditions(rgb: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """Perturb the whole capture before localization, independently of training."""
    yield "original", rgb
    yield "dark", cv2.convertScaleAbs(rgb, alpha=0.62)
    small = cv2.resize(rgb, (516, 393), interpolation=cv2.INTER_AREA)
    yield "small", small
    levels = np.arange(256)[:, None] / 255.0
    lut = 255 * levels**1.15 * np.array([0.78, 0.71, 0.67])
    yield "small_warm_dim", cv2.LUT(small, lut.round().astype(np.uint8)[None])


def score(engine: InferenceEngine, rgb: np.ndarray) -> dict:
    """Score the registered tensor at the saved image threshold."""
    try:
        item = prepare_board(rgb, engine.model.config)
    except BoardNotFound:
        return {"score": None, "decision": "rejected"}
    scores, _ = engine.model.predict_raw(torch.from_numpy(item.pixels)[None])
    value = float(scores[0].item())
    threshold = engine.metadata["image_calibration"]["threshold"]
    return {"score": value, "decision": "anomalous" if value > threshold else "normal"}


def main() -> None:
    """Report counts by source split, true label, camera condition and model."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "baseline", "candidate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--photo", action="append", default=[], type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if (
        args.output.resolve().is_relative_to(args.root.resolve())
        or args.output.exists()
    ):
        raise ValueError("Use a new output file outside the raw dataset")
    manifest = read_manifest(args.manifest)
    engines = {
        name: InferenceEngine(directory, args.device)
        for name, directory in (("v1", args.baseline), ("v2", args.candidate))
    }
    for version, engine in engines.items():
        if engine.model.config.preprocessing != f"pcb1-{version}":
            raise ValueError("Expected the aligned v1 and v2 profiles respectively")
        if engine.metadata["dataset_fingerprint"] != manifest["fingerprint_sha256"]:
            raise ValueError("Dataset mismatch")
    counts = {}
    rows = []
    for split in ("validation", "test"):
        for sample in partition(manifest, split):
            rgb = _read_image(checked_image(args.root, sample))
            for condition, variant in conditions(rgb):
                key = f"{split}/{sample['label']}/{condition}"
                for name, engine in engines.items():
                    result = score(engine, variant)
                    group = counts.setdefault(key, {}).setdefault(
                        name, {"normal": 0, "anomalous": 0, "rejected": 0}
                    )
                    group[result["decision"]] += 1
                    rows.append(
                        dict(
                            image=sample["image"],
                            condition=condition,
                            model=name,
                            **result,
                        )
                    )
        print(split, "complete", flush=True)
    photos = {}
    for path in args.photo:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        photos[digest] = {}
        for name, engine in engines.items():
            try:
                photos[digest][name] = engine.predict(path).summary()
            except BoardNotFound:
                photos[digest][name] = {"classification": "rejected"}
    report = {
        "models": {k: e.metadata["model_id"] for k, e in engines.items()},
        "counts": counts,
        "unlabeled": photos,
        "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
