"""Check notebook structure and execute the runner with the project interpreter."""

import os
import subprocess
import sys
from pathlib import Path

import nbformat


def test_exploration_notebook_schema_and_python(pytestconfig) -> None:
    path = pytestconfig.rootpath / "notebooks/01_visa_pcb1_exploration.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(path), "exec")
            assert not cell.outputs
            assert cell.execution_count is None


def test_notebook_runner_uses_project_kernel(tmp_path: Path, pytestconfig) -> None:
    root = tmp_path / "manual_data"
    source = tmp_path / "smoke.ipynb"
    output = tmp_path / "executed.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                "import os, sys\nfrom inspectai_ml.dataset import official_records\n"
                f"assert sys.executable.lower() == {sys.executable.lower()!r}\n"
                f"assert os.environ['VISA_ROOT'] == {str(root.resolve())!r}\n"
                "assert len(official_records()) == 1104\nprint('PROJECT_KERNEL_OK')"
            )
        ]
    )
    nbformat.write(notebook, source)
    command = [
        sys.executable,
        str(pytestconfig.rootpath / "scripts/run_notebook.py"),
        "--notebook",
        str(source),
        "--root",
        str(root),
        "--output",
        str(output),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    executed = nbformat.read(output, as_version=4)
    assert executed.cells[0].outputs[0].text.strip() == "PROJECT_KERNEL_OK"
    original = output.read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert repeated.returncode != 0
    assert output.read_bytes() == original
