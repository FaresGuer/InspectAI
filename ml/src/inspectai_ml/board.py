"""Locate the blue VisA pcb1 module and register its face and header."""

from dataclasses import dataclass

import cv2
import numpy as np

from inspectai_ml.model_config import BoardNotFound

# Board corners in the 256 x 256 model frame, with the four pins pointing down.
_FACE = np.float32([[0, 0], [255, 0], [255, 179], [0, 179]])
_HEADER = np.float32([[96, 180], [159, 180], [159, 247], [96, 247]])


def board_region() -> np.ndarray:
    """Return the fixed scoring footprint including room for damaged pins."""
    region = np.zeros((256, 256), dtype=np.uint8)
    cv2.fillConvexPoly(region, _FACE.astype(np.int32), 1)
    cv2.fillConvexPoly(region, _HEADER.astype(np.int32), 1)
    return region


@dataclass(frozen=True)
class Registration:
    """Keep the inverse projection for calibration and source-space display."""

    inverse: np.ndarray
    shape: tuple[int, int]
    region: np.ndarray | None = None

    def restore(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return source pixel scores and a hard boundary for the overlay."""
        height, width = self.shape
        region = cv2.warpPerspective(
            board_region() if self.region is None else self.region,
            self.inverse,
            (width, height),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)
        result = cv2.warpPerspective(scores, self.inverse, (width, height))
        result[~region] = 0
        return result, region


def _outline(hull: np.ndarray) -> np.ndarray:
    """Fit an oriented rectangle when glare obscures a solder-mask corner."""
    quad = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
    if len(quad) == 4:
        points = quad[:, 0].astype(np.float32)
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        if (lengths / np.roll(lengths, 2)).max() <= 1.3:
            return points
    return cv2.boxPoints(cv2.minAreaRect(hull))


def _corners(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    if min(height, width) < 96 or max(height, width) >= 32767:
        raise BoardNotFound("Unsupported board image dimensions")
    scale = min(1.0, 800 / max(height, width))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (85, 70, 35), (125, 255, 255))
    # Bridge breaks in the solder mask around the two metal transducers.
    closed = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < 0.06 * blue.size:
            continue
        points = _outline(hull)
        if cv2.contourArea(hull) < 0.78 * cv2.contourArea(points):
            continue
        if (points < 2).any() or (points >= np.array(blue.shape[::-1]) - 2).any():
            continue
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        if lengths.min() < 48:
            continue
        points = np.roll(points, -int(lengths.argmax()), axis=0)
        ratio = max(lengths[::2].sum(), lengths[1::2].sum()) / min(
            lengths[::2].sum(), lengths[1::2].sum()
        )
        if not 1.7 < ratio < 2.95:
            continue
        # The two silver transducers flank a blue bridge. The metal can is
        # opposite the pins, so orientation does not rely on intact pins.
        face = cv2.warpPerspective(
            blue, cv2.getPerspectiveTransform(points, _FACE), (256, 180)
        )
        if any(face[54:126, x : x + 54].mean() > 65 for x in (27, 175)):
            continue
        if face[62:118, 108:148].mean() < 65:
            continue
        top = face[12:40, 108:148].mean()
        bottom = face[140:168, 108:148].mean()
        if abs(top - bottom) < 30:
            continue
        if top > bottom:
            points = np.roll(points, 2, axis=0)
        candidates.append(
            (points + 0.5) * (np.float32([width, height]) / blue.shape[::-1]) - 0.5
        )
    if len(candidates) != 1:
        raise BoardNotFound("Expected a single visible pcb1 module")
    return candidates[0].astype(np.float32)


def normalize_lighting(
    aligned: np.ndarray, face: np.ndarray | None = None
) -> np.ndarray:
    """Correct global channel offsets and gains from the board face alone.

    A single affine transform per channel preserves spatial contrast. The
    connector and exterior must not influence estimates of camera exposure.
    """
    mean, std = cv2.meanStdDev(aligned[:180] if face is None else face)
    gain = 50.0 / np.maximum(std.ravel(), 16.0)
    # The same mapping applies to the connector, before suppressing its gaps.
    lut = (np.arange(256)[:, None] - mean.ravel()) * gain + 145.0
    return cv2.LUT(aligned, np.clip(lut.round(), 0, 255).astype(np.uint8)[None])


def align_board(
    rgb: np.ndarray, *, correct_lighting: bool = False
) -> tuple[np.ndarray, Registration]:
    """Rectify the pcb1 board and neutralize the surrounding scene."""
    points = _corners(rgb)
    inverse = cv2.getPerspectiveTransform(_FACE, points)
    header = cv2.perspectiveTransform(_HEADER[None], inverse)[0]
    if (header < 0).any() or (header >= rgb.shape[1::-1]).any():
        raise BoardNotFound("Include the entire connector in the image")
    # Supersample before area downsampling to reduce aliasing on the metal mesh.
    matrix = cv2.getPerspectiveTransform(points, _FACE * 3 + 1)
    aligned = cv2.warpPerspective(rgb, matrix, (768, 768))
    aligned = cv2.resize(aligned, (256, 256), interpolation=cv2.INTER_AREA)
    if correct_lighting:
        aligned = normalize_lighting(aligned)
    aligned[board_region() == 0] = 127
    # Suppress the surface between pins using the local row background.
    strip = aligned[183:248, 96:160]
    background = np.median(strip, axis=1, keepdims=True)
    strip[np.max(np.abs(strip - background), axis=2) < 45] = 127
    return aligned, Registration(inverse, rgb.shape[:2])
