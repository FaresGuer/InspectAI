"""Geometric verification of the three additional VisA PCB views."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from inspectai_ml.board import Registration, normalize_lighting
from inspectai_ml.model_config import BoardNotFound


@dataclass(frozen=True)
class Layout:
    """Bounds measured on one pinned training normal at a reference width of 330."""

    anchor_sha256: str
    bounds: tuple[int, int, int, int]
    # Inclusive rectangles in the aligned 256 square for the face and protrusions.
    regions: tuple[tuple[int, int, int, int], ...]


LAYOUTS = {
    "pcb2-v1": Layout(
        "b3f01fc1c1bd43df2c5a1afa63348097f7ecbcc9ebe2fd43bed6f2d074531a37",
        (37, 39, 270, 179),
        ((0, 58, 255, 255), (94, 0, 163, 58)),
    ),
    "pcb3-v1": Layout(
        "3ef00fac233ee2a9dbe3b9b229ac3801847d5365c8063fa3052056adf2f065f9",
        (46, 64, 285, 141),
        ((34, 0, 202, 255), (0, 60, 34, 195), (202, 16, 255, 239)),
    ),
    "pcb4-v1": Layout(
        "a7ac6b0306a280770c2f2c135fde8d535598d935ebf493ba40ffd5c04304042e",
        (82, 54, 275, 197),
        ((15, 0, 255, 255), (0, 55, 15, 193)),
    ),
}


def footprint(profile: str) -> np.ndarray:
    """Return the face and connector windows shared by registration and scoring."""
    mask = np.zeros((256, 256), np.uint8)
    for x0, y0, x1, y1 in LAYOUTS[profile].regions:
        mask[y0 : y1 + 1, x0 : x1 + 1] = 1
    return mask


@dataclass(frozen=True)
class Keypoints:
    """Bounded ORB features in the resized image's pixel coordinates."""

    xy: np.ndarray
    descriptors: np.ndarray
    scale: float

    @classmethod
    def detect(cls, rgb: np.ndarray) -> "Keypoints":
        """Extract rotation-aware descriptors without fitting on the query."""
        h, w = rgb.shape[:2]
        if min(h, w) < 96 or max(h, w) >= 32767 or max(h, w) > 10 * min(h, w):
            raise BoardNotFound("Unsupported board image dimensions")
        scale = 640 / max(h, w)
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        points, descriptors = cv2.ORB_create(nfeatures=800).detectAndCompute(gray, None)
        if descriptors is None or len(points) < 16:
            raise BoardNotFound("Insufficient visible board features")
        return cls(np.float32([p.pt for p in points]), descriptors, scale)


@dataclass(frozen=True)
class Reference:
    """Training-only keypoints, stored alongside the memory bank in the checkpoint."""

    profile: str
    xy: np.ndarray
    descriptors: np.ndarray

    @classmethod
    def fit(cls, profile: str, rgb: np.ndarray) -> "Reference":
        """Exclude background features from the routing reference."""
        points = Keypoints.detect(rgb)
        xy = points.xy * (330 / (points.scale * rgb.shape[1]))
        x0, y0, x1, y1 = LAYOUTS[profile].bounds
        uv = ((xy - [x0, y0]) * [255 / (x1 - x0), 255 / (y1 - y0)]).round().astype(int)
        u, v = uv.clip(0, 255).T
        keep = ((uv >= 0) & (uv < 256)).all(axis=1) & (footprint(profile)[v, u] > 0)
        if keep.sum() < 16:
            raise ValueError("Too few reference keypoints")
        return cls(profile, xy[keep], points.descriptors[keep])

    def state(self) -> dict[str, torch.Tensor]:
        """Serialize only numeric tensors for weights-only checkpoint loading."""
        return {
            "xy": torch.from_numpy(self.xy),
            "descriptors": torch.from_numpy(self.descriptors),
        }

    @classmethod
    def restore(cls, profile: str, state: dict) -> "Reference":
        """Validate descriptor dimensions and reference geometry on load."""
        xy = state["xy"].numpy()
        descriptors = state["descriptors"].numpy()
        if (
            xy.ndim != 2
            or xy.shape != (len(xy), 2)
            or xy.dtype != np.float32
            or not 16 <= len(xy) <= 800
            or not np.isfinite(xy).all()
            or descriptors.dtype != np.uint8
            or descriptors.shape != (len(xy), 32)
        ):
            raise ValueError("Invalid board reference")
        return cls(profile, xy, descriptors)

    def register(self, query: Keypoints, shape: tuple[int, int]) -> Registration:
        """Require a consensus on rotation, translation and scale across the board."""
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
            self.descriptors, query.descriptors, k=2
        )
        matches = [
            a for a, b in pairs if a.distance < 0.76 * b.distance and a.distance < 60
        ]
        if len(matches) < 14:
            raise BoardNotFound("Too few matching features")
        src = self.xy[[m.queryIdx for m in matches]]
        dst = query.xy[[m.trainIdx for m in matches]]
        transform, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0
        )
        if transform is None or inliers.sum() < max(14, len(matches) * 0.5):
            raise BoardNotFound("Inconsistent PCB geometry")
        x0, y0, x1, y1 = LAYOUTS[self.profile].bounds
        support = cv2.convexHull(src[inliers.ravel().astype(bool)])
        if cv2.contourArea(support) < (x1 - x0) * (y1 - y0) * 0.10:
            raise BoardNotFound("Matches concentrated in one component")
        corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        projected = cv2.transform(corners[None], transform)[0] / query.scale
        if (
            not np.isfinite(projected).all()
            or (projected < 0).any()
            or (projected >= shape[::-1]).any()
            or cv2.contourArea(projected) < 0.06 * shape[0] * shape[1]
        ):
            raise BoardNotFound("PCB is cropped or too small")
        frame = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
        return Registration(
            cv2.getPerspectiveTransform(frame, projected),
            shape,
            footprint(self.profile),
        )

    def align(
        self, rgb: np.ndarray, registration: Registration | None = None
    ) -> tuple[np.ndarray, Registration]:
        """Warp into the training frame, normalize the face and mask the exterior."""
        if registration is None:
            registration = self.register(Keypoints.detect(rgb), rgb.shape[:2])
        matrix = registration.inverse @ np.array(
            [[1 / 3, 0, -1 / 3], [0, 1 / 3, -1 / 3], [0, 0, 1]]
        )
        warped = cv2.warpPerspective(
            rgb, matrix, (768, 768), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        aligned = cv2.resize(warped, (256, 256), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = LAYOUTS[self.profile].regions[0]
        aligned = normalize_lighting(aligned, aligned[y0 : y1 + 1, x0 : x1 + 1])
        aligned[registration.region == 0] = 127
        return aligned, registration
