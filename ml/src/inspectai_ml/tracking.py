"""Record local model experiments and linked artifacts in MLflow."""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlflow import MlflowClient


def local_experiment(tracking_root: Path, name: str) -> tuple["MlflowClient", str]:
    """Find or create an experiment with local SQLite and filesystem storage."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient

    root = tracking_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'tracking.db').as_posix()}")
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(name, artifact_location=(root / "runs").as_uri())
    )
    return client, experiment_id


def log_evaluation(
    tracking_root: Path,
    model: Path,
    output: Path,
    report: dict,
    *,
    members: dict[str, Path] | None = None,
) -> str:
    """Log one completed comparison run without starting a server."""
    name = f"InspectAI VisA {report.get('category', 'pcb1')} M3"
    if "held_out_views" in report:
        name = "InspectAI VisA design-held-out screening"
    client, experiment_id = local_experiment(tracking_root, name)
    run = client.create_run(
        experiment_id, run_name=f"{report['algorithm']}-{report['device']}"
    )
    run_id = run.info.run_id
    try:
        metadata = json.loads((model / "metadata.json").read_text(encoding="utf-8"))
        params = {
            **metadata["config"],
            **{
                key: report[key]
                for key in (
                    "model_id",
                    "dataset_fingerprint",
                    "device",
                    "hardware",
                    "sample_count",
                    "image_threshold",
                    "pixel_threshold",
                    "torch",
                    "checkpoint_bytes",
                )
            },
        }
        if members:
            params.update(
                {
                    f"{key}_sha256": digest
                    for key, digest in metadata["member_checksums"].items()
                }
            )
            client.log_artifact(
                run_id, str(model / "metadata.json"), artifact_path="model"
            )
        else:
            params["checkpoint_sha256"] = metadata["checkpoint_sha256"]
        for field in (
            "source_fingerprints",
            "epochs",
            "optimizer",
            "learning_rate",
            "penalty_archive_sha256",
            "teacher_archive_sha256",
            "fit_seconds",
            "calibration_seconds",
        ):
            if field in metadata:
                params[field] = metadata[field]
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for group in ("image", "pixel", "benchmark"):
            for key, value in report[group].items():
                if isinstance(value, (float, int)):
                    client.log_metric(run_id, f"{group}.{key}", value)
        for path in (output / "metrics.json", output / "predictions.json"):
            client.log_artifact(run_id, str(path))
        for name, directory in (members or {"": model}).items():
            for filename in ("model.pt", "metadata.json", "calibration.json"):
                client.log_artifact(
                    run_id,
                    str(directory / filename),
                    artifact_path=f"model/{name}" if name else "model",
                )
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id
