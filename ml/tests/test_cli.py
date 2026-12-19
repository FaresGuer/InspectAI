"""Run data commands against actual small fixture files with local metadata."""

import json
from pathlib import Path

import pytest

from inspectai_ml import dataset
from inspectai_ml.cli import main


def test_prepare_command(tiny_dataset, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    root, records = tiny_dataset
    monkeypatch.setattr(dataset, "official_records", lambda category: records)
    output = root.parent / "manifest.json"
    assert main(["prepare", "--root", str(root), "--manifest", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["counts"] == {
        "train/normal": 8,
        "validation/normal": 2,
        "test/normal": 2,
        "test/anomaly": 2,
    }
    assert json.loads(capsys.readouterr().out)["counts"] == result["counts"]
    original = output.read_bytes()
    assert main(["prepare", "--root", str(root), "--manifest", str(output)]) == 1
    assert output.read_bytes() == original


def test_prepare_failure_does_not_create_manifest(tmp_path: Path, capsys) -> None:
    output = tmp_path / "manifest.json"
    assert (
        main(
            ["prepare", "--root", str(tmp_path / "missing"), "--manifest", str(output)]
        )
        == 1
    )
    assert not output.exists()
    assert "Dataset error:" in capsys.readouterr().err


def test_manifest_must_be_outside_source_root(tmp_path: Path, capsys) -> None:
    output = tmp_path / "manifest.json"
    assert main(["prepare", "--root", str(tmp_path), "--manifest", str(output)]) == 1
    assert "immutable" in capsys.readouterr().err
    assert not output.exists()
