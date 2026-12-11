"""Explicit local commands for M1 acquisition and reproducible validation."""

import argparse
import json
import sys
import tarfile
import urllib.error
from pathlib import Path

from inspectai_ml.acquisition import download_archive, extract_pcb1
from inspectai_ml.dataset import DatasetError, build_manifest


def main(argv: list[str] | None = None) -> int:
    """Run a data command; failures return a nonzero code without partial success."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "download", help="Download the official 1.93 GB archive"
    )
    download.add_argument("--archive", type=Path, required=True)
    download.add_argument("--allow-download", action="store_true")
    extract = commands.add_parser("extract", help="Extract only official pcb1 files")
    extract.add_argument("--archive", type=Path, required=True)
    extract.add_argument("--root", type=Path, required=True)
    prepare = commands.add_parser(
        "prepare", help="Validate and create a split manifest"
    )
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            print(
                json.dumps(
                    download_archive(args.archive, allow_download=args.allow_download)
                )
            )
        elif args.command == "extract":
            print(
                json.dumps({"extracted_files": extract_pcb1(args.archive, args.root)})
            )
        else:
            if args.manifest.exists():
                raise DatasetError("Manifest already exists; choose a new output path")
            if args.manifest.resolve().is_relative_to(args.root.resolve()):
                raise DatasetError(
                    "Keep derived manifests outside the immutable dataset root"
                )
            manifest = build_manifest(
                args.root, fraction=args.validation_fraction, seed=args.seed
            )
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            with args.manifest.open("x", encoding="utf-8") as output:
                json.dump(manifest, output, indent=2)
                output.write("\n")
            print(
                json.dumps(
                    {
                        "counts": manifest["counts"],
                        "fingerprint_sha256": manifest["fingerprint_sha256"],
                    }
                )
            )
    except (DatasetError, OSError, tarfile.TarError, urllib.error.URLError) as error:
        print(f"Dataset error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
