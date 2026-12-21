"""Whole-frame supervision on the labeled solder training split."""

import hashlib
import itertools
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from inspectai_ml.dataset import _read_image
from inspectai_ml.screening import (
    FRAME,
    FRAME_SIDE,
    LONG_SIDE,
    DinoDetector,
    FrameDetector,
    resize_photo,
    score_photo,
)
from inspectai_ml.screening_fit import SEED, save_screening
from inspectai_ml.screening_tiles import DINO, DINO_SIDE, VARIANTS, score_tiles
from inspectai_ml.solder import (
    ARCHIVE_HASH,
    REVISION,
    SPLIT_COUNTS,
    Box,
    training_samples,
)

WEIGHTS = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
DINO_HASH = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
GRID = FRAME_SIDE // 8
BATCH = 24


def box_grid(boxes: list[Box], grid: int = GRID) -> np.ndarray:
    """Keep every cell intersecting an annotated box, including small marks."""
    mask = np.zeros((grid, grid), dtype=np.uint8)
    for x, y, w, h in boxes:
        left = max(0, math.floor((x - w / 2) * grid))
        top = max(0, math.floor((y - h / 2) * grid))
        mask[
            top : math.ceil((y + h / 2) * grid), left : math.ceil((x + w / 2) * grid)
        ] = 1
    return mask


def _load_dino(weights: Path, device: str) -> DinoDetector:
    """Convert the pinned Transformers checkpoint to timm's fused QKV layout."""
    from safetensors.torch import load_file
    from timm.layers import resample_abs_pos_embed

    original = load_file(str(weights))
    grid = DINO_SIDE // 14
    converted = {
        "cls_token": original.pop("embeddings.cls_token"),
        "pos_embed": resample_abs_pos_embed(
            original.pop("embeddings.position_embeddings"), [grid, grid]
        ),
    }
    original.pop("embeddings.mask_token")  # No masked pretraining at inference.
    for i in range(12):
        for suffix in ("weight", "bias"):
            converted[f"blocks.{i}.attn.qkv.{suffix}"] = torch.cat(
                [
                    original.pop(
                        f"encoder.layer.{i}.attention.attention.{key}.{suffix}"
                    )
                    for key in ("query", "key", "value")
                ]
            )
    for name, value in original.items():
        key = (
            name.replace("embeddings.patch_embeddings.projection", "patch_embed.proj")
            .replace("encoder.layer.", "blocks.")
            .replace("attention.output.dense", "attn.proj")
            .replace("layer_scale1.lambda1", "ls1.gamma")
            .replace("layer_scale2.lambda1", "ls2.gamma")
            .replace("layernorm.", "norm.")
        )
        converted[key] = value
    model = DinoDetector(device, "tiles-masked")
    model.backbone.load_state_dict(converted, strict=True)
    return model


def train_frame(
    archive: Path,
    weights: Path,
    forbidden: set[str],
    device: str,
    epochs: int,
    dino: bool = False,
) -> tuple[FrameDetector | DinoDetector, list[str]]:
    """Cache frozen features once, then optimize only the localization head."""
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != (
            DINO_HASH if dino else WEIGHTS
        ):
            raise ValueError("Unexpected backbone weights")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = (
        _load_dino(weights, device)
        if dino
        else FrameDetector(
            device, torch.load(weights, map_location="cpu", weights_only=True)
        )
    )
    model.eval()
    count = SPLIT_COUNTS["train"]
    side = DINO_SIDE if dino else FRAME_SIDE
    grid = side // 14 if dino else GRID
    cache: list[torch.Tensor] = []
    labels = torch.empty(count, grid, grid, dtype=torch.uint8)
    names = []
    stream = training_samples(archive, forbidden)
    for start in range(0, count, BATCH):
        images = []
        for name, rgb, boxes in itertools.islice(stream, BATCH):
            labels[len(names)] = torch.from_numpy(box_grid(boxes, grid))
            names.append(name)
            images.append(cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA))
        if len(names) != min(start + BATCH, count):
            raise ValueError("Missing training images")
        batch = torch.from_numpy(np.stack(images)).to(model.device)
        features = model.features(batch)
        if not cache:
            cache = [
                torch.empty(count, *t.shape[1:], dtype=torch.float16) for t in features
            ]
        for dest, feature in zip(cache, features, strict=True):
            dest[start : start + BATCH].copy_(feature)
        if start % (BATCH * 32) == 0:
            print("Encoded", len(names), "/", count, flush=True)
    print("Encoded labeled training frames", len(names), flush=True)
    model.head.train()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        total = torch.zeros((), device=model.device)
        for indices in torch.randperm(count).split(BATCH):
            *inputs, target = (
                tensor.index_select(0, indices).to(model.device, dtype=torch.float32)
                for tensor in (*cache, labels)
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model.classify(*inputs)
            error = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            loss = (error * (1 - torch.exp(-error)).square() * (1 + 4 * target)).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite head loss")
        print("Head epoch", epoch + 1, "mean loss", total.item() / count, flush=True)
        scheduler.step()
    return model.eval(), names


def fit_frame(
    archive: Path,
    weights: Path,
    forbidden: set[str],
    device: str,
    output: Path,
    manifests: dict,
    validation: dict[str, dict[str, Path]],
    folds: dict[str, tuple[str, ...]],
    epochs: int,
    dino: bool = False,
) -> None:
    """Reuse a single external-only fit with separately calibrated VisA folds."""
    started = time.perf_counter()
    model, names = train_frame(archive, weights, forbidden, device, epochs, dino)
    fit_seconds = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    variants = list(VARIANTS) if dino else [FRAME]
    calibration = {key: {} for key in variants}
    for view, files in validation.items():
        for name, path in files.items():
            rgb = _read_image(path)
            results = (
                score_tiles(model, rgb, resize_photo(rgb), variants)
                if isinstance(model, DinoDetector)
                else {FRAME: score_photo(model, rgb)}
            )
            for key, (score, evidence) in results.items():
                calibration[key][name] = score, float(evidence.max())
        print("Scored source validation", view, flush=True)
    calibration_seconds = time.perf_counter() - started
    for fold, held in folds.items():
        sources = [name for name in manifests if name not in held]
        paths = {k: v for name in sources for k, v in validation[name].items()}
        config = {
            "profile": model.profile,
            "sources": sources,
            "seed": SEED,
            "epochs": epochs,
            "long_side": LONG_SIDE,
            "frame_side": DINO_SIDE if dino else FRAME_SIDE,
            "batch_size": BATCH,
            "backbone": "dinov2-small-patch14" if dino else "resnet18-layer2-layer3",
            "weights_sha256": DINO_HASH if dino else WEIGHTS,
            "optimizer": "AdamW-cosine",
            "learning_rate": 0.002,
            "positive_weight": 5,
            "focal_gamma": 2,
            "solder_revision": REVISION,
            "solder_sha256": ARCHIVE_HASH,
        }
        for variant, records in calibration.items():
            dest = output / variant / fold if dino else output / fold
            dest.mkdir(parents=True)
            if model.profile == DINO:
                config["variant"] = variant
            save_screening(
                dest,
                model,
                config,
                {name: manifests[name]["fingerprint_sha256"] for name in sources},
                names,
                list(paths),
                [records[name][0] for name in paths],
                [records[name][1] for name in paths],
                fit_seconds,
                calibration_seconds,
            )
        print("Calibrated", fold, flush=True)
