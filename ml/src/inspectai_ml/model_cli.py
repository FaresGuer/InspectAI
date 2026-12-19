"""Local model fitting, inference and evaluation without implicit downloads."""

import argparse
import json
import sys
from pathlib import Path

from inspectai_ml.model_config import PREPROCESSING, ModelConfig


def main(argv: list[str] | None = None) -> int:
    """Run an explicitly selected fit or inference operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "fit", help="Fit on train normals and calibrate on validation normals"
    )
    fit.add_argument("--root", type=Path, required=True)
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--weights", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument(
        "--algorithm",
        choices=["feature_distance", "patchcore", "efficient_ad"],
        required=True,
    )
    fit.add_argument("--image-size", type=int, default=256)
    fit.add_argument("--preprocessing", choices=PREPROCESSING, default="full")
    fit.add_argument("--coreset-ratio", type=float, default=0.001)
    fit.add_argument("--neighbors", type=int, default=9)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--batch-size", type=int)
    fit.add_argument(
        "--penalty-archive", type=Path, help="Local Imagenette 160px archive"
    )
    fit.add_argument(
        "--epochs", type=int, help="EfficientAD training epochs (default 10)"
    )
    fit.add_argument("--cpu-threads", type=int, default=4)
    fit.add_argument("--alpha", type=float, default=0.05)
    fit.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    predict = commands.add_parser(
        "predict", help="Load a completed artifact and inspect one image"
    )
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluate = commands.add_parser(
        "evaluate", help="Score a saved artifact on the official held-out split"
    )
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--root", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluate.add_argument("--tracking-root", type=Path, required=True)
    compare = commands.add_parser(
        "compare", help="Rank the three comparable full-test evaluation reports"
    )
    compare.add_argument("--reports", nargs=3, type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            efficient_ad = args.algorithm == "efficient_ad"
            config = ModelConfig(
                algorithm=args.algorithm,
                preprocessing=args.preprocessing,
                image_size=args.image_size,
                coreset_ratio=args.coreset_ratio,
                num_neighbors=args.neighbors,
                seed=args.seed,
                batch_size=(
                    (1 if efficient_ad else 8)
                    if args.batch_size is None
                    else args.batch_size
                ),
                cpu_threads=args.cpu_threads,
                alpha=args.alpha,
            )
            settings = dict(
                root=args.root,
                manifest_path=args.manifest,
                weights_path=args.weights,
                output=args.output,
                config=config,
                device=args.device,
            )
            if efficient_ad:
                from inspectai_ml.efficient_ad_training import fit_efficient_ad

                if args.penalty_archive is None:
                    raise ValueError("EfficientAD requires a local --penalty-archive")
                fit_efficient_ad(
                    **settings,
                    penalty_archive=args.penalty_archive,
                    epochs=10 if args.epochs is None else args.epochs,
                )
            else:
                from inspectai_ml.training import fit_model

                if args.penalty_archive is not None or args.epochs is not None:
                    raise ValueError(
                        "--penalty-archive and --epochs apply to EfficientAD"
                    )
                fit_model(**settings)
        elif args.command == "predict":
            from inspectai_ml.inference import InferenceEngine, save_prediction

            engine = InferenceEngine(args.model, args.device)
            prediction = engine.predict(args.image)
            print(json.dumps(save_prediction(prediction, args.image, args.output)))
        elif args.command == "evaluate":
            from inspectai_ml.evaluation import evaluate
            from inspectai_ml.tracking import log_evaluation

            for directory in (args.output, args.tracking_root):
                if directory.resolve().is_relative_to(args.root.resolve()):
                    raise ValueError(
                        "Evaluation outputs must stay outside the raw data"
                    )
            args.output.mkdir(parents=True, exist_ok=False)
            report, rows = evaluate(args.root, args.manifest, args.model, args.device)
            for filename, payload in (
                ("metrics.json", report),
                ("predictions.json", rows),
            ):
                (args.output / filename).write_text(
                    json.dumps(payload, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            run_id = log_evaluation(args.tracking_root, args.model, args.output, report)
            (args.output / "mlflow_run_id.txt").write_text(
                run_id + "\n", encoding="utf-8"
            )
            print(json.dumps({"model_id": report["model_id"], "mlflow_run_id": run_id}))
        else:
            from inspectai_ml.comparison import compare_reports

            result = compare_reports(args.reports)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(
                json.dumps(
                    {"candidate": result["candidate"], "model_id": result["model_id"]}
                )
            )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
    ) as error:
        print(f"Model error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
