"""Compare frozen artifacts on an official VisA PCB split."""

import hashlib
import platform
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import psutil
import torch

from inspectai_ml.dataset import _read_image, safe_path
from inspectai_ml.inference import InferenceEngine
from inspectai_ml.metrics import PixelMetrics, image_metrics
from inspectai_ml.model_data import checked_image, partition, read_manifest

if TYPE_CHECKING:
    from inspectai_ml.screening import ScreeningEngine
    from inspectai_ml.screening_ensemble import ScreeningEnsemble


def checked_mask(root: Path, sample: dict) -> np.ndarray:
    """Load the original binary mask and verify the manifest annotation digest."""
    shape = (sample["height"], sample["width"])
    if sample["label"] == "normal":
        return np.zeros(shape, dtype=bool)
    path = safe_path(root, sample["mask"], sample["image"].split("/")[0])
    if hashlib.sha256(path.read_bytes()).hexdigest() != sample["mask_sha256"]:
        raise ValueError(f"Source mask changed since M1: {sample['mask']}")
    mask = _read_image(path, mask=True) > 0
    if mask.shape != shape or not mask.any():
        raise ValueError(f"Invalid ground-truth mask: {sample['mask']}")
    return mask


def benchmark(
    engine: "InferenceEngine | ScreeningEngine | ScreeningEnsemble", images: list[Path]
) -> dict:
    """Warm up on five validation images and measure the remaining images once."""
    if len(images) < 6:
        raise ValueError("At least six benchmark images required")
    process = psutil.Process()
    from inspectai_ml.screening_ensemble import ScreeningEnsemble

    device = (
        engine.board.model.device
        if isinstance(engine, ScreeningEnsemble)
        else engine.model.device
    )
    gpu = device.type == "cuda"
    for path in images[:5]:
        engine.predict(path)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    peak_rss = process.memory_info().rss
    stop = threading.Event()

    def poll() -> None:
        nonlocal peak_rss
        while not stop.wait(0.005):
            peak_rss = max(peak_rss, process.memory_info().rss)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    try:
        latencies = [engine.predict(path).latency_ms for path in images[5:]]
    finally:
        stop.set()
        sampler.join()
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return {
        "warmup_images": 5,
        "timed_images": len(latencies),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "peak_process_rss_bytes_sampled": max(peak_rss, process.memory_info().rss),
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if gpu else None
        ),
        "latencies_ms": latencies,
    }


def evaluate(
    root: Path, manifest_path: Path, model_dir: Path, device: str
) -> tuple[dict, list[dict]]:
    """Evaluate saved thresholds and maps without changing model or data."""
    manifest = read_manifest(manifest_path)
    samples = partition(manifest, "test")
    validation = partition(manifest, "validation")
    started = time.perf_counter()
    engine = InferenceEngine(model_dir, device)
    load_seconds = time.perf_counter() - started
    metadata = engine.metadata
    if metadata["dataset_fingerprint"] != manifest["fingerprint_sha256"]:
        raise ValueError(
            "Artifact dataset fingerprint differs from evaluation manifest"
        )
    for field, split in [
        ("training_images", "train"),
        ("validation_images", "validation"),
    ]:
        expected = sorted(item["image"] for item in partition(manifest, split))
        if sorted(metadata[field]) != expected:
            raise ValueError(f"Artifact does not use the official {split} partition")
    bench = benchmark(engine, [checked_image(root, item) for item in validation[:45]])
    pixel = PixelMetrics(scale=metadata["pixel_calibration"]["threshold"])
    predicted = []
    for index, sample in enumerate(samples, 1):
        prediction = engine.predict(checked_image(root, sample))
        pixel.update(prediction.anomaly_map, checked_mask(root, sample))
        predicted.append(
            {"image": sample["image"], "label": sample["label"], **prediction.summary()}
        )
        if index % 50 == 0:
            print(f"Scored {index}/{len(samples)} official test images", flush=True)
    report = {
        "schema_version": 1,
        "model_id": metadata["model_id"],
        "algorithm": metadata["algorithm"],
        "category": manifest["category"],
        "dataset_fingerprint": manifest["fingerprint_sha256"],
        "sample_count": len(samples),
        "image_threshold": metadata["image_calibration"]["threshold"],
        "pixel_threshold": metadata["pixel_calibration"]["threshold"],
        "image": image_metrics(
            [row["label"] == "anomaly" for row in predicted],
            [row["anomaly_score"] for row in predicted],
            metadata["image_calibration"]["threshold"],
        ),
        "pixel": pixel.result(),
        "benchmark": bench,
        "device": str(engine.model.device),
        "hardware": (
            torch.cuda.get_device_name(engine.model.device)
            if engine.model.device.type == "cuda"
            else platform.processor()
        ),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "checkpoint_bytes": (model_dir / "model.pt").stat().st_size,
        "cold_model_load_seconds": load_seconds,
    }
    return report, predicted
