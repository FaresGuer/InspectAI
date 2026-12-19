"""Record local model experiments and linked artifacts in MLflow."""

import json
import os
from pathlib import Path


def log_evaluation(tracking_root: Path, model: Path, output: Path, report: dict) -> str:
    """Log one completed comparison run without starting a server."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient

    root = tracking_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'tracking.db').as_posix()}")
    name = f"InspectAI VisA {report.get('category', 'pcb1')} M3"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(name, artifact_location=(root / "runs").as_uri())
    )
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
            "checkpoint_sha256": metadata["checkpoint_sha256"],
        }
        for field in (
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
        for filename in ("model.pt", "metadata.json", "calibration.json"):
            client.log_artifact(run_id, str(model / filename), artifact_path="model")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id
