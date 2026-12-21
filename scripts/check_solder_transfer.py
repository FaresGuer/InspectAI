"""Compare frozen all-view screening artifacts on supplemental evaluation data."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from inspectai_ml.metrics import image_metrics
from inspectai_ml.screening import (
    DinoDetector,
    ScreeningEngine,
    UnusablePhoto,
    resize_photo,
    score_photo,
)
from inspectai_ml.screening_ensemble import BOARD_WEIGHT, PROFILE, ScreeningEnsemble
from inspectai_ml.screening_tiles import score_tiles
from inspectai_ml.solder import ARCHIVE_HASH, Box, samples


def peak_in_box(evidence: np.ndarray, boxes: list[Box]) -> bool:
    """Check the strongest response against annotated boxes, without mask claims."""
    y, x = np.unravel_index(evidence.argmax(), evidence.shape)
    u = (x + 0.5) / evidence.shape[1]
    v = (y + 0.5) / evidence.shape[0]
    return any(abs(u - cx) <= w / 2 and abs(v - cy) <= h / 2 for cx, cy, w, h in boxes)


def compare(engines: list[ScreeningEngine], rgb: np.ndarray, boxes: list[Box]) -> dict:
    """Reuse DINOv2 responses only when the complete checkpoint is identical."""
    results = {}
    shared = {}
    for engine in engines:
        model = engine.model
        key = engine.metadata["model_id"]
        try:
            if isinstance(model, DinoDetector):
                digest = engine.metadata["checkpoint_sha256"]
                if digest not in shared:
                    variants = [
                        other.model.variant
                        for other in engines
                        if isinstance(other.model, DinoDetector)
                        and other.metadata["checkpoint_sha256"] == digest
                    ]
                    shared[digest] = score_tiles(
                        model, rgb, resize_photo(rgb), variants
                    )
                score, evidence = shared[digest][model.variant]
            else:
                score, evidence = score_photo(model, rgb)
        except UnusablePhoto:
            results[key] = None
        else:
            results[key] = {
                "score": score,
                "peak_in_box": peak_in_box(evidence, boxes),
            }
    return results


def compare_ensemble(
    blends: list[ScreeningEnsemble], rgb: np.ndarray, boxes: list[Box]
) -> dict:
    """Compare both members and fixed candidate blends without repeated inference."""
    first = blends[0]
    started = time.perf_counter()
    try:
        a = first.board.predict_rgb(rgb)
        b = first.solder.predict_rgb(rgb)
    except UnusablePhoto:
        return dict.fromkeys(
            [
                first.config["board_id"],
                first.config["solder_id"],
                *(item.model_id for item in blends),
            ]
        )
    return {
        pred.model_id: {
            "score": pred.anomaly_score,
            "peak_in_box": peak_in_box(pred.anomaly_map, boxes),
        }
        for pred in (a, b, *(item.combine(a, b, started) for item in blends))
    }


def main() -> None:
    """Apply unchanged VisA thresholds and count rejected images separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--ensemble", action="store_true", help="Supply V2 and tiled V4, in that order"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    engines = [ScreeningEngine(path, args.device) for path in args.models]
    if any(len(engine.metadata["config"]["sources"]) != 4 for engine in engines):
        parser.error("Use all-view models")
    blends = []
    metadata = [engine.metadata for engine in engines]
    if args.ensemble:
        if len(engines) != 2:
            parser.error("Expected V2 and tiled V4")
        weights = (0.1, 0.25, 0.5) if args.split == "val" else (BOARD_WEIGHT,)
        for weight in weights:
            item = ScreeningEnsemble(engines[0], engines[1], weight)
            blends.append(item)
            metadata.append(
                {
                    "model_id": item.model_id,
                    "config": item.config,
                    "image_calibration": {"threshold": 1.0},
                }
            )
    rows = []
    for name, rgb, boxes in samples(args.archive, args.split):
        results = (
            compare_ensemble(blends, rgb, boxes)
            if blends
            else compare(engines, rgb, boxes)
        )
        rows.append({"image": name, "positive": bool(boxes), "results": results})
    summary = {}
    for meta in metadata:
        key = meta["model_id"]
        accepted = [row for row in rows if row["results"][key] is not None]
        threshold = meta["image_calibration"]["threshold"]
        summary[key] = {
            "profile": meta["config"]["profile"],
            "variant": meta["config"].get("variant"),
            **(
                {"fusion": meta["config"]}
                if meta["config"]["profile"] == PROFILE
                else {}
            ),
            "scored": len(accepted),
            "rejected": len(rows) - len(accepted),
            "positives": sum(row["positive"] for row in accepted),
            "peak_in_box": sum(row["results"][key]["peak_in_box"] for row in accepted),
            "threshold": threshold,
            "image": image_metrics(
                [row["positive"] for row in accepted],
                [row["results"][key]["score"] for row in accepted],
                threshold,
            ),
        }
    print(json.dumps(summary, indent=2))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "archive_sha256": ARCHIVE_HASH,
                "split": args.split,
                "summary": summary,
                "rows": rows,
            },
            file,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
