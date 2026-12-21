"""Reproduce design-held-out visual screening experiments from local VisA data."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import torch

from inspectai_ml.dataset import CATEGORIES, _read_image
from inspectai_ml.model_data import checked_image, partition, read_manifest
from inspectai_ml.screening import FRAME, ScreeningEngine, resize_photo
from inspectai_ml.screening_ensemble import ScreeningEnsemble
from inspectai_ml.screening_fit import CROP, PER_VIEW, SEED, fit
from inspectai_ml.screening_tiles import DINO, VARIANTS
from inspectai_ml.solder import ARCHIVE_HASH, SPLIT_COUNTS, training_crops

HOLDOUTS = {"ultrasonic": ("pcb1", "pcb2"), "optical": ("pcb3",), "usb": ("pcb4",)}


def check_splits(manifests: dict[str, dict]) -> None:
    """Block duplicate content across views or across partitions."""
    seen = {}
    for name, manifest in manifests.items():
        if name != manifest["category"]:
            raise ValueError("Wrong manifest category")
        for row in manifest["samples"]:
            assignment = (name, row["split"])
            if seen.setdefault(row["pixel_sha256"], assignment) != assignment:
                raise ValueError("Duplicate image across views or partitions")


def source_rows(manifest: dict) -> list[dict]:
    """Draw a fixed, bounded subset of the official training normals per view."""
    rows = partition(manifest, "train")
    indices = np.random.default_rng(SEED).permutation(len(rows))[:PER_VIEW]
    if len(indices) != PER_VIEW:
        raise ValueError("Insufficient training data")
    return [rows[i] for i in indices]


def fit_all(
    manifests: dict,
    roots: dict,
    output: Path,
    device: str,
    solder: Path | None = None,
    weights: Path | None = None,
    epochs: int = 10,
    dino: bool = False,
) -> None:
    """Fit three independent folds plus the all-source review artifact."""
    if output.exists():
        raise FileExistsError("Choose a new model directory")
    supplemental = None
    if solder is not None:
        forbidden = {
            row["pixel_sha256"]
            for manifest in manifests.values()
            for row in manifest["samples"]
        }
        if weights is not None:
            from inspectai_ml.screening_frame import fit_frame

            validation = {
                k: {
                    r["image"]: checked_image(roots[k], r)
                    for r in partition(m, "validation")
                }
                for k, m in manifests.items()
            }
            fit_frame(
                solder,
                weights,
                forbidden,
                device,
                output,
                manifests,
                validation,
                {**HOLDOUTS, "all": ()},
                epochs,
                dino,
            )
            return
        supplemental = training_crops(solder, forbidden, CROP, SEED)
        print("Verified supplemental training crops", len(supplemental), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    photos, validation = {}, {}
    for name, manifest in manifests.items():
        photos[name] = {
            row["image"]: resize_photo(_read_image(checked_image(roots[name], row)))
            for row in source_rows(manifest)
        }
        validation[name] = {
            row["image"]: checked_image(roots[name], row)
            for row in partition(manifest, "validation")
        }
        print(name, "verified source normals", flush=True)
    for fold, held in {**HOLDOUTS, "all": ()}.items():
        sources = [name for name in CATEGORIES if name not in held]
        fit(
            {k: v for name in sources for k, v in photos[name].items()},
            {k: v for name in sources for k, v in validation[name].items()},
            {name: manifests[name]["fingerprint_sha256"] for name in sources},
            output / fold,
            device,
            supplemental,
        )


def verify_fold(metadata: dict, manifests: dict, held: tuple[str, ...]) -> None:
    """Reject any overlap between the held design and fitting or calibration."""
    sources = [k for k in CATEGORIES if k not in held]
    if metadata["config"]["sources"] != sources:
        raise ValueError("Invalid design-held-out split")
    fingerprints = {k: manifests[k]["fingerprint_sha256"] for k in sources}
    digest = hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True).encode()
    ).hexdigest()
    if metadata["config"].get("profile") in (FRAME, DINO):
        names = metadata["training_images"]
        valid_train = (
            len(names) == len(set(names)) == SPLIT_COUNTS["train"]
            and all(name.startswith("final_solder/images/train/") for name in names)
            and metadata["config"]["solder_sha256"] == ARCHIVE_HASH
        )
    else:
        valid_train = metadata["training_images"] == [
            row["image"] for k in sources for row in source_rows(manifests[k])
        ]
    if (
        metadata["source_fingerprints"] != fingerprints
        or metadata["dataset_fingerprint"] != digest
        or not valid_train
        or metadata["validation_images"]
        != [
            row["image"]
            for k in sources
            for row in partition(manifests[k], "validation")
        ]
    ):
        raise ValueError("Invalid design-held-out split")


def evaluate_folds(
    manifests: dict,
    roots: dict,
    models: Path,
    device: str,
    output: Path,
    ensemble_solder: Path | None = None,
) -> None:
    """Evaluate each official test image once with its design excluded."""
    from inspectai_ml.evaluation import benchmark, checked_mask
    from inspectai_ml.metrics import PixelMetrics, image_metrics
    from inspectai_ml.tracking import log_evaluation

    output.mkdir(parents=True, exist_ok=False)
    totals = dict.fromkeys(("tn", "fp", "fn", "tp"), 0)
    for fold, held in HOLDOUTS.items():
        directory = models / fold
        board = ScreeningEngine(directory, device)
        meta = board.metadata
        verify_fold(meta, manifests, held)
        engine: ScreeningEngine | ScreeningEnsemble = board
        member_dirs = None
        if ensemble_solder is not None:
            solder = ScreeningEngine(ensemble_solder / fold, device)
            verify_fold(solder.metadata, manifests, held)
            engine = ScreeningEnsemble(board, solder)
            member_dirs = {"board": directory, "solder": ensemble_solder / fold}
            meta = {
                "config": engine.config,
                "model_id": engine.model_id,
                "algorithm": engine.config["profile"],
                "source_fingerprints": board.metadata["source_fingerprints"],
                "dataset_fingerprint": board.metadata["dataset_fingerprint"],
                "image_calibration": {"threshold": 1.0},
                "pixel_calibration": {"threshold": 1.0},
                "member_checksums": {
                    "board": board.metadata["checkpoint_sha256"],
                    "solder": solder.metadata["checkpoint_sha256"],
                },
            }
        threshold = meta["image_calibration"]["threshold"]
        pixel_threshold = meta["pixel_calibration"]["threshold"]
        pixels = PixelMetrics(pixel_threshold)
        source = meta["config"]["sources"][0]
        bench = benchmark(
            engine,
            [
                checked_image(roots[source], row)
                for row in partition(manifests[source], "validation")[:45]
            ],
        )
        rows = []
        masked_images = excluded_pixels = fully_excluded = 0
        uses_mask = (
            meta["config"]["profile"] == DINO and VARIANTS[meta["config"]["variant"]][1]
        )
        for name in held:
            for row in partition(manifests[name], "test"):
                result = engine.predict(checked_image(roots[name], row))
                truth = checked_mask(roots[name], row)
                pixels.update(result.anomaly_map, truth)
                if uses_mask:
                    # Positive softplus maps are set to zero outside the estimated hull.
                    excluded = result.anomaly_map == 0
                    masked_images += int(excluded.any())
                    excluded_pixels += int(np.count_nonzero(excluded & truth))
                    fully_excluded += int(truth.any() and excluded[truth].all())
                rows.append(
                    {"image": row["image"], "label": row["label"], **result.summary()}
                )
        image = image_metrics(
            [row["label"] == "anomaly" for row in rows],
            [row["anomaly_score"] for row in rows],
            threshold,
        )
        for key in totals:
            totals[key] += image[key]
        gpu = board.model.device.type == "cuda"
        report = {
            "model_id": meta["model_id"],
            "algorithm": meta["algorithm"],
            "dataset_fingerprint": meta["dataset_fingerprint"],
            "held_out_views": {k: manifests[k]["fingerprint_sha256"] for k in held},
            "sample_count": len(rows),
            "image_threshold": threshold,
            "pixel_threshold": pixel_threshold,
            "image": image,
            "pixel": pixels.result(),
            "benchmark": bench,
            "device": str(board.model.device),
            "hardware": torch.cuda.get_device_name() if gpu else platform.processor(),
            "torch": torch.__version__,
            "checkpoint_bytes": sum(
                (path / "model.pt").stat().st_size
                for path in (member_dirs.values() if member_dirs else [directory])
            ),
        }
        if uses_mask:
            report["pixel"].update(
                masked_images=masked_images,
                excluded_defect_pixels=excluded_pixels,
                fully_excluded_positive_images=fully_excluded,
            )
        dest = output / fold
        dest.mkdir()
        for filename, payload in (("metrics.json", report), ("predictions.json", rows)):
            (dest / filename).write_text(
                json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
            )
        print(fold, image, flush=True)
        if member_dirs:
            (dest / "metadata.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        run_id = log_evaluation(
            output / "mlflow",
            dest if member_dirs else directory,
            dest,
            report,
            members=member_dirs,
        )
        (dest / "mlflow_run_id.txt").write_text(run_id + "\n", encoding="utf-8")
    (output / "totals.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    print(totals)


def main() -> None:
    """Run fitting or a read-only evaluation of frozen held-out models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate"))
    for name in ("primary-root", "primary-manifest", "root", "manifests", "models"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--ensemble-solder", type=Path, help="Evaluate V2 with matching tiled V4 folds"
    )
    parser.add_argument("--solder", type=Path, help="Pinned training ZIP for v2 to v4")
    parser.add_argument(
        "--frame-epochs", type=int, choices=range(1, 101), metavar="1..100"
    )
    backbone = parser.add_mutually_exclusive_group()
    backbone.add_argument(
        "--frame-weights", type=Path, help="Enable v3 with local ResNet-18 weights"
    )
    backbone.add_argument("--dino-weights", type=Path, help="Fit all four V4 variants")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    weights = args.frame_weights or args.dino_weights
    if args.frame_epochs and not weights:
        parser.error("--frame-epochs requires backbone weights")
    roots = {k: args.primary_root if k == "pcb1" else args.root for k in CATEGORIES}
    if any(
        path.resolve().is_relative_to(root.resolve())
        for path in (args.models, args.output)
        if path
        for root in roots.values()
    ):
        parser.error("Keep outputs outside raw data")
    manifests = {
        k: read_manifest(
            args.primary_manifest if k == "pcb1" else args.manifests / f"{k}.json"
        )
        for k in CATEGORIES
    }
    check_splits(manifests)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.action == "fit":
        if args.ensemble_solder:
            parser.error("The ensemble uses existing frozen models. Choose evaluate.")
        if weights and not args.solder:
            parser.error("Backbone training requires --solder")
        fit_all(
            manifests,
            roots,
            args.models,
            args.device,
            args.solder,
            weights,
            args.frame_epochs or 10,
            bool(args.dino_weights),
        )
    else:
        if args.solder or weights:
            parser.error("Supplemental data is only used during fitting")
        if args.output is None:
            parser.error("Evaluation requires --output")
        evaluate_folds(
            manifests,
            roots,
            args.models,
            args.device,
            args.output,
            args.ensemble_solder,
        )


if __name__ == "__main__":
    main()
