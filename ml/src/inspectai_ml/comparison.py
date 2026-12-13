"""Select a deployment candidate from comparable, complete M3 reports."""

import json
from pathlib import Path

ALGORITHMS = {"feature_distance", "patchcore", "efficient_ad"}


def compare_reports(paths: list[Path]) -> dict:
    """Rank by image F1, pixel AUPRO, p95 latency and peak device memory."""
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if (
        len(reports) != len(ALGORITHMS)
        or {r["algorithm"] for r in reports} != ALGORITHMS
    ):
        raise ValueError("Comparison requires one report for each of the three models")
    for field in ("dataset_fingerprint", "device", "hardware", "torch", "platform"):
        if len({report[field] for report in reports}) != 1:
            raise ValueError(f"Reports must use the same {field}")
    if any(report["sample_count"] != 200 for report in reports):
        raise ValueError("Every report must cover the full held-out pcb1 split")

    def rank(report: dict) -> tuple:
        bench = report["benchmark"]
        memory = bench["peak_cuda_allocated_bytes"]
        if memory is None:
            memory = bench["peak_process_rss_bytes_sampled"]
        return (
            -report["image"]["f1"],
            -report["pixel"]["aupro_at_30_fpr"],
            bench["p95_ms"],
            memory,
            report["algorithm"],
        )

    ranked = sorted(reports, key=rank)
    return {
        "dataset_fingerprint": ranked[0]["dataset_fingerprint"],
        "device": ranked[0]["device"],
        "candidate": ranked[0]["algorithm"],
        "model_id": ranked[0]["model_id"],
        "selection_rule": "highest image F1, highest AUPRO, lowest p95, lowest memory",
        "ranking": [
            {
                key: report[key]
                for key in ("algorithm", "model_id", "image", "pixel", "benchmark")
            }
            for report in ranked
        ],
    }
