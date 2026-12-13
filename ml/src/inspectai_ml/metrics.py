"""Image classification and bounded-memory source-pixel evaluation."""

import numpy as np
from scipy import ndimage
from sklearn.metrics import confusion_matrix, roc_auc_score


def image_metrics(labels: list[bool], scores: list[float], threshold: float) -> dict:
    """Compute image ranking and decisions at the saved validation threshold."""
    decisions = np.asarray(scores) > threshold
    tn, fp, fn, tp = map(
        int, confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    )
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (fp + tn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


class PixelMetrics:
    """Accumulate pooled ROC and equal-region PRO curves without retaining maps."""

    def __init__(self, scale: float, bins: int = 65_536) -> None:
        if not np.isfinite(scale) or scale < 0 or bins < 2:
            raise ValueError(
                "Expected a finite nonnegative scale and at least two bins"
            )
        self.scale = max(scale, float(np.finfo(np.float32).eps))
        self.bins = bins
        self.background = np.zeros(bins, dtype=np.int64)
        self.foreground = np.zeros(bins, dtype=np.int64)
        self.region_mass = np.zeros(bins, dtype=np.float64)
        self.regions = 0

    def update(self, scores: np.ndarray, mask: np.ndarray) -> None:
        """Add a source-resolution map and binary ground truth for one image."""
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape != scores.shape:
            raise ValueError("Pixel scores and binary ground truth must share HW shape")
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("Pixel scores must be finite and nonnegative")
        dist = scores.astype(np.float64)
        indices = np.minimum(
            (self.bins * (dist / (dist + self.scale))).astype(np.int32),
            self.bins - 1,
        )
        self.background += np.bincount(indices[~mask], minlength=self.bins)
        if not mask.any():
            return
        components, count = ndimage.label(mask, structure=np.ones((3, 3)))
        positives = indices[mask]
        region_ids = components[mask]
        sizes = np.bincount(region_ids)
        self.foreground += np.bincount(positives, minlength=self.bins)
        self.region_mass += np.bincount(
            positives, weights=1.0 / sizes[region_ids], minlength=self.bins
        )
        self.regions += count

    def result(self) -> dict:
        """Integrate ROC and PRO, with PRO normalized over background FPR <= 0.30."""
        background = self.background.sum()
        foreground = self.foreground.sum()
        if not background or not foreground or not self.regions:
            raise ValueError("Pixel evaluation requires background and defect regions")
        fpr = np.r_[0.0, np.cumsum(self.background[::-1]) / background]
        tpr = np.r_[0.0, np.cumsum(self.foreground[::-1]) / foreground]
        pro = np.clip(
            np.r_[0.0, np.cumsum(self.region_mass[::-1]) / self.regions], 0, 1
        )
        limit = 0.30
        stop = int(np.searchsorted(fpr, limit, side="right"))
        boundary = np.interp(limit, fpr[stop - 1 : stop + 1], pro[stop - 1 : stop + 1])
        area = np.trapezoid(np.r_[pro[:stop], boundary], np.r_[fpr[:stop], limit])
        return {
            "auroc": float(np.trapezoid(tpr, fpr)),
            "aupro_at_30_fpr": float(area / limit),
            "defect_regions": self.regions,
            "foreground_pixels": int(foreground),
            "background_pixels": int(background),
            "histogram_bins": self.bins,
            "histogram_scale": self.scale,
        }
