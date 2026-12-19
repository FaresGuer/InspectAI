"""Evaluate automatic selection on intact official test splits without refitting."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from inspectai_ml.dataset import CATEGORIES
from inspectai_ml.inference import InferenceEngine
from inspectai_ml.model_config import BoardNotFound
from inspectai_ml.model_data import checked_image, partition, read_manifest
from inspectai_ml.routing import BoardRouter


def main() -> None:
    """Report routing, end-to-end decisions and prediction latency for each view."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "primary",
        "primary-manifest",
        "primary-root",
        "models",
        "root",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if args.output.exists() or any(
        args.output.resolve().is_relative_to(root.resolve())
        for root in (args.root, args.primary_root)
    ):
        parser.error("Choose a new report path outside the datasets")
    router = BoardRouter(
        InferenceEngine(args.primary, args.device), args.models, args.device
    )
    manifests = {}
    splits: dict[str, str] = {}
    for category, engine in router.engines.items():
        manifest = read_manifest(
            args.primary_manifest
            if category == "pcb1"
            else args.models / f"{category}.json"
        )
        if (
            manifest["category"] != category
            or manifest["fingerprint_sha256"] != engine.metadata["dataset_fingerprint"]
        ):
            raise ValueError(f"Wrong dataset for {category}")
        for row in manifest["samples"]:
            split = splits.setdefault(row["pixel_sha256"], row["split"])
            if split != row["split"]:
                raise ValueError("Duplicate pixels across partitions")
        manifests[category] = manifest

    report = {}
    latencies = []
    for category in CATEGORIES:
        root = args.primary_root if category == "pcb1" else args.root
        routes: Counter[str] = Counter()
        decisions: Counter[str] = Counter()
        for sample in partition(manifests[category], "test"):
            path = checked_image(root, sample)
            try:
                selected, result = router.predict(path)
            except BoardNotFound:
                routes["rejected"] += 1
                decisions[f"{sample['label']}/rejected"] += 1
                continue
            routes[selected] += 1
            decisions[f"{sample['label']}/{result.classification}"] += 1
            latencies.append(result.latency_ms)
        report[category] = {
            "model_id": router.engines[category].metadata["model_id"],
            "routes": routes,
            "label/decision": decisions,
        }
        print(category, report[category], flush=True)
    report["device"] = str(router.engines["pcb1"].model.device)
    if latencies:
        report["accepted_latency_ms_p50_p95"] = np.percentile(
            latencies, [50, 95]
        ).tolist()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
