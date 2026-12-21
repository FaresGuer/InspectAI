"""Fit local detectors with synthetic targets and optional assembly boxes."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from inspectai_ml.calibration import calibrate_threshold
from inspectai_ml.dataset import _read_image
from inspectai_ml.model_config import model_identity
from inspectai_ml.screening import (
    LONG_SIDE,
    MIXED,
    PROFILE,
    DinoDetector,
    FrameDetector,
    LocalDetector,
    score_photo,
)
from inspectai_ml.solder import ARCHIVE_HASH, REVISION

CROP = 160
BATCH = 16
EPOCHS = 20
SEED = 42
PER_VIEW = 128


def training_pair(
    image: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return a transformed crop and a mask covering only its simulated edits."""
    height, width = image.shape[:2]
    x = rng.integers(width - CROP + 1)
    y = rng.integers(height - CROP + 1)
    crop = np.rot90(image[y : y + CROP, x : x + CROP], int(rng.integers(4)))
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    crop = cv2.convertScaleAbs(
        crop, alpha=rng.uniform(0.75, 1.2), beta=rng.uniform(0, 12)
    )
    target = np.zeros((CROP, CROP), np.uint8)
    if rng.random() < 0.2:
        return crop, target
    for _ in range(int(rng.integers(1, 4))):
        center = rng.integers(20, CROP - 20, 2)
        shape = np.zeros_like(target)
        if rng.random() < 0.5:
            end = center + rng.integers(-34, 35, 2)
            middle = (center + end) // 2 + rng.integers(-5, 6, 2)
            cv2.polylines(
                shape,
                [np.int32([center, middle, end])],
                False,
                255,
                int(rng.integers(1, 5)),
            )
        else:
            points = rng.integers(-1, 2, (9, 2)) * rng.integers(3, 19, (9, 2))
            cv2.fillConvexPoly(shape, cv2.convexHull(np.int32(points + center)), 255)
        if rng.random() < 0.45:
            patch = np.roll(crop, rng.integers(12, 100, 2), axis=(0, 1))
        else:
            color = rng.integers(0, 256, 3) if rng.random() < 0.5 else rng.integers(256)
            patch = np.full_like(crop, color)
        alpha = cv2.GaussianBlur(shape, (5, 5), rng.uniform(0.4, 1.4))
        mix = alpha.astype(np.float32)[:, :, None] * (rng.uniform(0.55, 1) / 255)
        edited = (crop * (1 - mix) + patch * mix).astype(np.uint8)
        change = cv2.absdiff(edited, crop).max(axis=2) > 10
        target[change & (shape > 0)] = 1
        crop = edited
    return crop, target


def vary_camera(
    pair: tuple[np.ndarray, np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Vary the capture after labeling so synthetic edges share camera blur."""
    photo, mask = pair
    turns = int(rng.integers(4))
    photo = np.rot90(photo, turns)
    mask = np.rot90(mask, turns)
    if rng.random() < 0.5:
        photo, mask = photo[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.25:
        photo = cv2.cvtColor(
            cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB
        )
    gain = rng.uniform(0.8, 1.2, 3)
    if rng.random() < 0.35:
        photo = photo[:, :, rng.permutation(3)]
    photo = np.clip(photo * gain + rng.uniform(-10, 10), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        photo = cv2.GaussianBlur(photo, (3, 3), rng.uniform(0.4, 1.1))
    return photo, mask


def fit(
    train: dict[str, np.ndarray],
    validation: dict[str, Path],
    fingerprints: dict[str, str],
    output: Path,
    device: str,
    supplemental: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """Fit a fixed recipe and calibrate on disjoint, untouched source normals."""
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    profile = MIXED if supplemental else PROFILE
    model = LocalDetector(device, profile)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    weight = torch.tensor(5.0 if supplemental else 10.0, device=model.device)
    images = list(train.values())
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(images))
        source_batch = BATCH // 2 if supplemental else BATCH
        for start in range(0, len(images), source_batch):
            pairs = [
                training_pair(images[i], rng)
                for i in order[start : start + source_batch]
            ]
            if supplemental:
                pairs.extend(
                    supplemental[i]
                    for i in rng.integers(len(supplemental), size=len(pairs))
                )
                pairs = [vary_camera(pair, rng) for pair in pairs]
            rgb, masks = (
                torch.from_numpy(np.stack(group)).to(model.device)
                for group in zip(*pairs, strict=True)
            )
            target = F.max_pool2d(masks.float(), 2)
            optimizer.zero_grad(set_to_none=True)
            errors = F.binary_cross_entropy_with_logits(
                model(rgb), target, pos_weight=weight, reduction="none"
            )
            if supplemental:
                # Boxes include healthy pixels. Give their weak targets less weight.
                synthetic, boxes = errors.chunk(2)
                loss = synthetic.mean() + 0.25 * boxes.mean()
            else:
                loss = errors.mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        if (epoch + 1) % 5 == 0:
            print(
                output.name,
                "epoch",
                epoch + 1,
                "last batch loss",
                loss.item(),
                flush=True,
            )
    fit_seconds = time.perf_counter() - started
    model.eval()
    scores, peaks = [], []
    started = time.perf_counter()
    for path in validation.values():
        score, evidence = score_photo(model, _read_image(path))
        scores.append(score)
        peaks.append(float(evidence.max()))
    config = {
        "profile": profile,
        "sources": sorted(fingerprints),
        "seed": SEED,
        "epochs": EPOCHS,
        "per_view": PER_VIEW,
        "batch_size": BATCH,
        "long_side": LONG_SIDE,
        "crop": CROP,
        "optimizer": "AdamW-cosine",
        "learning_rate": 0.002,
        "positive_weight": int(weight.item()),
        **(
            {
                "solder_revision": REVISION,
                "solder_sha256": ARCHIVE_HASH,
                "solder_training_crops": len(supplemental),
                "box_loss_weight": 0.25,
                "normalization": "group-4",
                "flip_average": True,
            }
            if supplemental
            else {}
        ),
    }
    save_screening(
        output,
        model,
        config,
        fingerprints,
        list(train),
        list(validation),
        scores,
        peaks,
        fit_seconds,
        time.perf_counter() - started,
    )


def save_screening(
    output: Path,
    model: LocalDetector | FrameDetector | DinoDetector,
    config: dict,
    fingerprints: dict[str, str],
    train: list[str],
    validation: list[str],
    scores: list[float],
    peaks: list[float],
    fit_seconds: float,
    calibration_seconds: float,
) -> None:
    """Store the exact model, preprocessing, source evidence and thresholds."""
    checkpoint = output / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    meta = {
        "algorithm": config["profile"],
        "config": config,
        "training_images": train,
        "validation_images": validation,
        "dataset_fingerprint": hashlib.sha256(
            json.dumps(fingerprints, sort_keys=True).encode()
        ).hexdigest(),
        "source_fingerprints": fingerprints,
        "fit_seconds": fit_seconds,
        "calibration_seconds": calibration_seconds,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "image_calibration": calibrate_threshold(scores),
        "pixel_calibration": calibrate_threshold(peaks),
    }
    meta["model_id"] = model_identity(meta)
    for filename, payload in (
        ("metadata.json", meta),
        ("calibration.json", {"scores": scores, "peaks": peaks}),
    ):
        (output / filename).write_text(
            json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
        )
