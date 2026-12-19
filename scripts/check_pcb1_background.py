"""Compare two frozen models on paired perturbations of validation normals."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from inspectai_ml.dataset import _read_image
from inspectai_ml.inference import InferenceEngine
from inspectai_ml.model_config import BoardNotFound
from inspectai_ml.model_data import checked_image, partition, read_manifest


def variants(rgb: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """Change the outer scene independently of the model's estimated outline."""
    height, width = rgb.shape[:2]
    if (height, width) != (1070, 1404):
        raise ValueError("Expected original VisA pcb1 image dimensions")
    # Fixed conservative envelope from training photos, including both pin
    # orientations. This does not simulate replacing the surface between pins.
    y, x = np.ogrid[:height, :width]
    body = (x >= 70) & (x < 1250) & (y >= 240) & (y < 810)
    pins = (x >= 430) & (x < 900) & (y >= 100) & (y < 955)
    keep = (body | pins)[..., None]
    yield "original", rgb
    yield "white", np.where(keep, rgb, 245)
    checks = np.where((x // 48 + y // 48) % 2, 40, 205).astype(np.uint8)
    yield "checker", np.where(keep, rgb, checks[..., None])
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 17, 0.83)
    yield "rotated_scaled", cv2.warpAffine(rgb, matrix, (width, height))


def main() -> None:
    """Write paired scores, rejections and classification changes for review."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "baseline", "aligned", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Keep results outside the raw data")
    manifest = read_manifest(args.manifest)
    models = {
        name: InferenceEngine(directory, args.device)
        for name, directory in (("baseline", args.baseline), ("aligned", args.aligned))
    }
    for engine in models.values():
        if engine.metadata["dataset_fingerprint"] != manifest["fingerprint_sha256"]:
            raise ValueError("Dataset mismatch")
    samples = partition(manifest, "validation")[::4]
    rows = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "variant.png"
        for sample in samples:
            image = _read_image(checked_image(args.root, sample))
            reference = {}
            for variant, rgb in variants(image):
                Image.fromarray(rgb).save(path, compress_level=0)
                for name, engine in models.items():
                    try:
                        prediction = engine.predict(path)
                        label = prediction.classification
                        score = prediction.anomaly_score
                    except BoardNotFound:
                        label, score = "rejected", None
                    if variant == "original":
                        reference[name] = label
                    rows.append(
                        dict(
                            image=sample["image"],
                            model=name,
                            variant=variant,
                            label=label,
                            score=score,
                            changed=reference[name] != label,
                        )
                    )
    summary = {}
    for model, variant in sorted({(r["model"], r["variant"]) for r in rows}):
        group = [r for r in rows if r["model"] == model and r["variant"] == variant]
        summary[f"{model}/{variant}"] = {
            "samples": len(group),
            "flagged": sum(row["label"] == "anomalous" for row in group),
            "rejected": sum(row["label"] == "rejected" for row in group),
            "changed": sum(row["changed"] for row in group),
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ids = {name: engine.metadata["model_id"] for name, engine in models.items()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(models=ids, summary=summary, rows=rows), stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
