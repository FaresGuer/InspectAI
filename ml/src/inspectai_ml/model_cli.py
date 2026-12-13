"""M2 model fitting and inference commands, with no implicit downloads."""

import argparse
import json
import sys
from pathlib import Path

from inspectai_ml.model_config import ModelConfig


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
        "--algorithm", choices=["feature_distance", "patchcore"], required=True
    )
    fit.add_argument("--image-size", type=int, default=256)
    fit.add_argument("--coreset-ratio", type=float, default=0.001)
    fit.add_argument("--neighbors", type=int, default=9)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--batch-size", type=int, default=8)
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
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            from inspectai_ml.training import fit_model

            config = ModelConfig(
                algorithm=args.algorithm,
                image_size=args.image_size,
                coreset_ratio=args.coreset_ratio,
                num_neighbors=args.neighbors,
                seed=args.seed,
                batch_size=args.batch_size,
                cpu_threads=args.cpu_threads,
                alpha=args.alpha,
            )
            fit_model(
                root=args.root,
                manifest_path=args.manifest,
                weights_path=args.weights,
                output=args.output,
                config=config,
                device=args.device,
            )
        else:
            from inspectai_ml.inference import InferenceEngine, save_prediction

            engine = InferenceEngine(args.model, args.device)
            prediction = engine.predict(args.image)
            print(json.dumps(save_prediction(prediction, args.image, args.output)))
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
