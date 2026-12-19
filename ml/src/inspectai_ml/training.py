"""Normal-only fitting, explicit calibration and reproducible model artifacts."""

import hashlib
import json
import random
import time
from collections.abc import Iterator
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from inspectai_ml.calibration import calibrate_threshold
from inspectai_ml.feature_models import FeatureModel
from inspectai_ml.model_config import ModelConfig, model_identity
from inspectai_ml.model_data import checked_image, partition, read_manifest
from inspectai_ml.model_input import ModelInput, prepare_input

if TYPE_CHECKING:
    from inspectai_ml.efficient_ad import EfficientAdScorer
    from inspectai_ml.layout import Reference


def image_batches(
    root: Path,
    samples: list[dict],
    config: ModelConfig,
    reference: "Reference | None" = None,
) -> Iterator[tuple[torch.Tensor, list[tuple[dict, ModelInput]]]]:
    """Read and checksum only selected images; do not read masks during fitting."""
    for start in range(0, len(samples), config.batch_size):
        selected = samples[start : start + config.batch_size]
        inputs = [
            (sample, prepare_input(checked_image(root, sample), config, reference))
            for sample in selected
        ]
        yield torch.from_numpy(np.stack([item.pixels for _, item in inputs])), inputs


def fit_model(
    *,
    root: Path,
    manifest_path: Path,
    weights_path: Path,
    output: Path,
    config: ModelConfig,
    device: str = "auto",
) -> dict:
    """Fit and calibrate on separate normal partitions, without test images."""
    if config.algorithm not in {"feature_distance", "patchcore"}:
        raise ValueError("This trainer fits feature distance and PatchCore only")
    if output.exists():
        raise ValueError("Model output exists; use a new version directory")
    manifest = read_manifest(manifest_path)
    if (
        config.preprocessing != "full"
        and config.preprocessing.split("-")[0] != manifest["category"]
    ):
        raise ValueError("Preprocessing profile does not match the dataset category")
    train = partition(manifest, "train")
    validation = partition(manifest, "validation")
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Model artifacts must stay outside the raw dataset root")
    weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if (
        weights_sha
        != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    ):
        raise ValueError("Expected official ResNet-18 IMAGENET1K_V1 weights")
    # Validate calibration sample sufficiency before expensive feature extraction.
    calibrate_threshold([0.0] * len(validation), alpha=config.alpha)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model = FeatureModel(config, device)
    model.load_pretrained(weights_path)
    if config.uses_reference:
        from inspectai_ml.dataset import _read_image
        from inspectai_ml.layout import LAYOUTS, Reference

        digest = LAYOUTS[config.preprocessing].anchor_sha256
        anchor = next((s for s in train if s["image_sha256"] == digest), None)
        if anchor is None:
            raise ValueError(
                "The pinned layout reference must be in the training split"
            )
        model.reference = Reference.fit(
            config.preprocessing, _read_image(checked_image(root, anchor))
        )
    output.mkdir(parents=True, exist_ok=False)
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    seen = 0
    for batch, selected in image_batches(root, train, config, model.reference):
        model.add_training_batch(batch)
        if config.preprocessing == "pcb1-v2":
            from inspectai_ml.augmentation import camera_batch

            samples = [sample for sample, _ in selected]
            model.add_training_batch(camera_batch(root, samples, config))
        seen += len(selected)
        if seen % (config.batch_size * 10) == 0 or seen == len(train):
            print(f"Training features: {seen}/{len(train)}", flush=True)
    model.finish_fit()
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    return save_calibrated_model(
        model,
        root,
        manifest,
        output,
        details={
            "pretrained_weights_sha256": weights_sha,
            "backbone": "resnet18",
            "layers": ["layer2", "layer3"],
            "fit_seconds": fit_seconds,
            "memory_bank_shape": list(model.model.memory_bank.shape),
        },
    )


def save_calibrated_model(
    model: "FeatureModel | EfficientAdScorer",
    root: Path,
    manifest: dict,
    output: Path,
    *,
    details: dict,
) -> dict:
    """Calibrate a frozen scorer on validation normals and publish its artifact."""
    config = model.config
    train = partition(manifest, "train")
    validation = partition(manifest, "validation")
    calibration = []
    started = time.perf_counter()
    for batch, selected in image_batches(
        root, validation, config, getattr(model, "reference", None)
    ):
        scores, maps = model.predict_raw(batch)
        for index, (sample, prepared) in enumerate(selected):
            restored, _ = prepared.restore(maps[index : index + 1])
            calibration.append(
                {
                    "image": sample["image"],
                    "image_sha256": sample["image_sha256"],
                    "score": float(scores[index].item()),
                    "map_max": float(restored.max().item()),
                }
            )
    image_threshold = calibrate_threshold(
        [item["score"] for item in calibration], alpha=config.alpha
    )
    pixel_threshold = calibrate_threshold(
        [item["map_max"] for item in calibration], alpha=config.alpha
    )
    pixel_threshold["target"] = (
        "probability of any above-threshold pixel in a normal image; not per-pixel FPR"
    )
    calibration_seconds = time.perf_counter() - started
    torch.save(model.checkpoint(), output / "model.pt")
    checkpoint_hash = hashlib.sha256((output / "model.pt").read_bytes()).hexdigest()
    metadata = {
        "schema_version": 1,
        "status": "calibrated",
        "algorithm": config.algorithm,
        "category": manifest["category"],
        "config": asdict(config),
        "transforms": config.transform_metadata(),
        "checkpoint_sha256": checkpoint_hash,
        **details,
        "dataset_fingerprint": manifest["fingerprint_sha256"],
        "training_images": [item["image"] for item in train],
        "validation_images": [item["image"] for item in validation],
        "image_calibration": image_threshold,
        "pixel_calibration": pixel_threshold,
        "calibration_seconds": calibration_seconds,
        "device": str(model.device),
        "hardware": torch.cuda.get_device_name()
        if model.device.type == "cuda"
        else "CPU",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if model.device.type == "cuda"
        else None,
        "versions": {
            name: version(name)
            for name in ("torch", "torchvision", "anomalib", "timm", "numpy", "pillow")
        },
    }
    if config.preprocessing != "full":
        import cv2

        metadata["versions"]["opencv"] = cv2.__version__
    if config.preprocessing == "pcb1-v2":
        from inspectai_ml.augmentation import CAMERA_RECIPE

        metadata["augmentation"] = {
            **CAMERA_RECIPE,
            "seed_source": "config seed and first 64 bits of image SHA-256",
            "additional_training_views": len(train),
        }
    metadata["model_id"] = model_identity(metadata)
    (output / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )
    # Metadata is the final completion marker; interrupted runs are not loadable.
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "model_id": metadata["model_id"],
                "output": str(output),
                "fit_seconds": metadata["fit_seconds"],
            }
        ),
        flush=True,
    )
    return metadata
