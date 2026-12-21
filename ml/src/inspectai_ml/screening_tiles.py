"""Bounded multi-scale scoring and conservative foreground masking for V4."""

from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from inspectai_ml.screening import DinoDetector

DINO = "assembly-dinov2-v4"
DINO_SIDE = 336
GRID = DINO_SIDE // 14
# (number of tiles along each axis, suppress estimated background)
VARIANTS = {
    "frame": ((1,), False),
    "frame-masked": ((1,), True),
    "tiles": ((1, 2, 4), False),
    "tiles-masked": ((1, 2, 4), True),
}


def foreground(small: np.ndarray) -> np.ndarray | None:
    """Keep one prominent enclosed object, falling back to the full photo on doubt."""
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    rim = np.concatenate(
        (
            lab[:4],
            lab[-4:],
            lab[:, :4].transpose(1, 0, 2),
            lab[:, -4:].transpose(1, 0, 2),
        ),
        axis=1,
    ).reshape(-1, 3)
    center = np.median(rim, axis=0)
    spread = np.percentile(np.linalg.norm(rim - center, axis=1), 90)
    if spread > 45:
        return None
    distance = np.linalg.norm(lab - center, axis=2)
    binary = (distance > max(20, spread + 10)).astype(np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) > binary.size * 0.04]
    if len(candidates) != 1:
        return None
    hull = cv2.convexHull(candidates[0])
    x, y, w, h = cv2.boundingRect(hull)
    area = cv2.contourArea(hull)
    if (
        min(x, y, binary.shape[1] - x - w, binary.shape[0] - y - h) < 3
        or not 0.12 < area / binary.size < 0.85
        or cv2.contourArea(candidates[0]) < 0.60 * area
    ):
        return None
    # Keep cutouts, mounting holes and a margin around protruding pins.
    mask = cv2.fillConvexPoly(np.zeros_like(binary), hull, 1)
    return cv2.dilate(mask, np.ones((21, 21), np.uint8))


def windows(height: int, width: int, scale: int) -> list[tuple[slice, slice]]:
    """Cover each edge with overlapping tiles even for odd image sizes."""
    if scale not in (1, 2, 4):
        raise ValueError("Unsupported tile scale")

    def spans(length: int) -> list[slice]:
        extent = min(length, round(length * 1.2 / scale))
        return [
            slice(i, i + extent)
            for i in np.linspace(0, length - extent, scale).round().astype(int)
        ]

    return [(y, x) for y in spans(height) for x in spans(width)]


def stitch(maps: np.ndarray, scale: int) -> np.ndarray:
    """Blend tile boundaries with positive, tapered weights on a fixed canvas."""
    side = GRID * 4
    total = np.zeros((side, side), np.float32)
    mass = np.zeros_like(total)
    for tile, region in zip(maps, windows(side, side, scale), strict=True):
        length = total[region].shape[0]
        taper = np.hanning(length).astype(np.float32) + 0.1
        weight = np.outer(taper, taper)
        total[region] += weight * cv2.resize(tile, (length, length))
        mass[region] += weight
    return total / mass


@torch.inference_mode()
def score_tiles(
    model: "DinoDetector", rgb: np.ndarray, small: np.ndarray, variants: list[str]
) -> dict[str, tuple[float, np.ndarray]]:
    """Share a single forward pass when calibrating several inference recipes."""
    scales = sorted({scale for key in variants for scale in VARIANTS[key][0]})
    crops = [
        cv2.resize(rgb[region], (DINO_SIDE, DINO_SIDE), interpolation=cv2.INTER_AREA)
        for scale in scales
        for region in windows(*rgb.shape[:2], scale)
    ]
    batch = torch.from_numpy(np.stack(crops)).to(model.device)
    responses = F.softplus(model(batch)).cpu().numpy()
    if not np.isfinite(responses).all():
        raise ValueError("Invalid screening output")
    maps = {}
    start = 0
    for scale in scales:
        stop = start + scale**2
        tiles = [cv2.GaussianBlur(m, (5, 5), 1.0) for m in responses[start:stop]]
        maps[scale] = stitch(np.stack(tiles), scale)
        start = stop
    mask = foreground(small) if any(VARIANTS[k][1] for k in variants) else None
    results = {}
    for key in variants:
        levels, suppress = VARIANTS[key]
        merged = np.mean([maps[level] for level in levels], axis=0)
        evidence = cv2.resize(merged, rgb.shape[1::-1])
        if suppress and mask is not None:
            merged *= cv2.resize(
                mask, merged.shape[::-1], interpolation=cv2.INTER_NEAREST
            )
            evidence *= cv2.resize(
                mask, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST
            )
        score = float(np.partition(merged.ravel(), -4)[-4:].mean())
        results[key] = score, evidence
    return results
