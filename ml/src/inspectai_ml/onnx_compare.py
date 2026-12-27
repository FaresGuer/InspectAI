"""Export a frozen PatchCore backbone and compare complete CPU predictions."""

import argparse
import hashlib
import json
import platform
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from inspectai_ml.evaluation import benchmark
from inspectai_ml.inference import InferenceEngine, Prediction
from inspectai_ml.model_data import checked_image, partition, read_manifest
from inspectai_ml.tracking import local_experiment

OPSET = 17
LAYERS = ("layer2", "layer3")
ABS_TOLERANCE = 1e-4


class OrtFeatures(torch.nn.Module):
    """Run the exported batch-one ResNet layers in the existing PatchCore pipeline."""

    def __init__(self, graph: Path, threads: int) -> None:
        super().__init__()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the same named feature maps as Anomalib's extractor."""
        outputs = self.session.run(list(LAYERS), {"rgb": inputs.numpy()})
        return {
            key: torch.from_numpy(value)
            for key, value in zip(LAYERS, outputs, strict=True)
        }


def export_features(extractor: torch.nn.Module, size: int, graph: Path) -> None:
    """Export normalized RGB to the two feature maps in fixed layer order."""
    example = torch.zeros(1, 3, size, size)
    extractor.eval()
    with torch.no_grad(), warnings.catch_warnings():
        outputs = extractor(example)
        if not isinstance(outputs, dict) or tuple(outputs) != LAYERS:
            raise ValueError("Unexpected PatchCore feature layers or order")
        # The pinned torch exporter supports static CNNs without onnxscript.
        warnings.filterwarnings(
            "ignore", "You are using the legacy TorchScript", DeprecationWarning
        )
        warnings.filterwarnings(
            "ignore", "The feature will be removed", DeprecationWarning
        )
        torch.onnx.export(
            extractor,
            example,
            graph,
            input_names=["rgb"],
            output_names=list(LAYERS),
            opset_version=OPSET,
            dynamo=False,
        )
    onnx.checker.check_model(str(graph), full_check=True)


@dataclass
class Agreement:
    """Require identical decisions and bounded distance drift at source resolution."""

    images: int = 0
    changed_decisions: int = 0
    pixels: int = 0
    changed_pixels: int = 0
    max_score_error: float = 0.0
    max_map_error: float = 0.0

    def update(self, reference: Prediction, candidate: Prediction) -> None:
        """Compare one image without allowing broadcasting or calibration changes."""
        shape = reference.anomaly_map.shape
        for result in (reference, candidate):
            if (
                result.model_id != reference.model_id
                or result.image_threshold != reference.image_threshold
                or result.pixel_threshold != reference.pixel_threshold
                or result.anomaly_map.shape != shape
                or result.mask.shape != shape
                or not np.isfinite(result.anomaly_score)
                or not np.isfinite(result.anomaly_map).all()
            ):
                raise ValueError("Incompatible predictions")
        self.images += 1
        self.changed_decisions += int(
            reference.classification != candidate.classification
        )
        self.pixels += reference.mask.size
        self.changed_pixels += int(np.count_nonzero(reference.mask != candidate.mask))
        self.max_score_error = max(
            self.max_score_error, abs(reference.anomaly_score - candidate.anomaly_score)
        )
        self.max_map_error = max(
            self.max_map_error,
            float(np.abs(reference.anomaly_map - candidate.anomaly_map).max()),
        )

    @property
    def passed(self) -> bool:
        """Reject even a single changed image decision or binary mask pixel."""
        return (
            self.images > 0
            and self.changed_decisions == self.changed_pixels == 0
            and max(self.max_score_error, self.max_map_error) <= ABS_TOLERANCE
        )


def compare(root: Path, manifest_path: Path, model: Path, output: Path) -> dict:
    """Benchmark both paths and check the complete official test partition."""
    manifest = read_manifest(manifest_path)
    original = InferenceEngine(model, "cpu")
    metadata = original.metadata
    if metadata["algorithm"] != "patchcore":
        raise ValueError("Only PatchCore artifacts are supported")
    if metadata["dataset_fingerprint"] != manifest["fingerprint_sha256"]:
        raise ValueError("Model and manifest fingerprints differ")
    for field, split in (
        ("training_images", "train"),
        ("validation_images", "validation"),
    ):
        if sorted(metadata[field]) != [
            row["image"] for row in partition(manifest, split)
        ]:
            raise ValueError(f"Incorrect {split} partition")
    validation = partition(manifest, "validation")[:45]
    images = [checked_image(root, row) for row in validation]
    output.mkdir(parents=True, exist_ok=False)
    graph = output / "features.onnx"
    config = original.model.config
    baseline = benchmark(original, images)
    export_features(original.model.model.feature_extractor, config.image_size, graph)
    candidate = InferenceEngine(model, "cpu")
    candidate.model.model.feature_extractor = OrtFeatures(
        graph, config.cpu_threads
    ).eval()
    optimized = benchmark(candidate, images)
    agreement = Agreement()
    for row in partition(manifest, "test"):
        path = checked_image(root, row)
        agreement.update(original.predict(path), candidate.predict(path))
    report = {
        "parameters": {
            **metadata["config"],
            "model_id": metadata["model_id"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "dataset_fingerprint": manifest["fingerprint_sha256"],
            "dataset_release": manifest["source"]["release"],
            "image_threshold": metadata["image_calibration"]["threshold"],
            "pixel_threshold": metadata["pixel_calibration"]["threshold"],
            "strategy": "first 45 validation images for timing, full test for parity",
            "device": "cpu",
            "hardware": platform.processor(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "opset": OPSET,
            "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
            "absolute_tolerance": ABS_TOLERANCE,
        },
        "timing_images": [row["image"] for row in validation],
        "pytorch": baseline,
        "onnx_backbone": optimized,
        "agreement": {**asdict(agreement), "passed": agreement.passed},
    }
    (output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def main() -> None:
    """Write a new comparison and track the graph, provenance and metrics locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "manifest", "model", "output", "tracking"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.root, args.manifest, args.model, args.output)
    client, experiment = local_experiment(args.tracking, "InspectAI M7 CPU export")
    run = client.create_run(experiment, run_name=report["parameters"]["model_id"])
    run_id = run.info.run_id
    try:
        for key, value in report["parameters"].items():
            client.log_param(run_id, key, value)
        for group in ("pytorch", "onnx_backbone", "agreement"):
            for key, value in report[group].items():
                if isinstance(value, int | float):
                    client.log_metric(run_id, f"{group}.{key}", float(value))
        client.log_artifacts(run_id, str(args.output))
        client.log_artifact(run_id, str(args.model / "metadata.json"))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    print(f"MLflow run {run_id}", report["agreement"])
    if not report["agreement"]["passed"]:
        raise SystemExit("Parity check failed. Keep the original PyTorch pipeline.")


if __name__ == "__main__":
    main()
