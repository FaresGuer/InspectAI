"""Execute an exploration notebook using this interpreter's isolated kernel."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def main() -> None:
    """Save executed outputs under artifacts without modifying the source notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Original VisA dataset root"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/m1/pcb1_executed.ipynb")
    )
    project = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--notebook",
        type=Path,
        default=project / "notebooks/01_visa_pcb1_exploration.ipynb",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path to preserve previous results")
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error("Notebook outputs must stay outside the source dataset root")
    notebook = nbformat.read(args.notebook, as_version=4)
    environment = dict(os.environ, VISA_ROOT=str(args.root.resolve()))
    with tempfile.TemporaryDirectory(prefix="inspectai-kernel-") as temporary:
        directory = Path(temporary).resolve()
        assert directory.is_relative_to(Path(tempfile.gettempdir()).resolve())
        kernel = directory / "inspectai"
        kernel.mkdir()
        specification = {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "InspectAI project environment",
            "language": "python",
        }
        (kernel / "kernel.json").write_text(json.dumps(specification), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[str(directory)])
        client = NotebookClient(
            notebook,
            km=AsyncKernelManager(kernel_name="inspectai", kernel_spec_manager=manager),
            timeout=300,
            kernel_name="inspectai",
            resources={"metadata": {"path": str(project)}},
        )
        client.execute(cleanup_kc=True, env=environment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        nbformat.write(notebook, output)
    print(f"Executed notebook: {args.output}")


if __name__ == "__main__":
    main()
