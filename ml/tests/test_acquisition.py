"""Exercise archive safety and downloader limits without network downloads."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from inspectai_ml import acquisition
from inspectai_ml.acquisition import download_archive, extract_pcb1
from inspectai_ml.dataset import DatasetError

IMAGE = "pcb1/Data/Images/Normal/000.png"


def archive_with(tmp_path: Path, members: list[tuple[str, bytes, bytes]]) -> Path:
    archive = tmp_path / "fixture.tar"
    with tarfile.open(archive, "w") as output:
        for name, data, kind in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(data)
            if kind == tarfile.SYMTYPE:
                member.linkname = "../../outside"
                member.size = 0
            output.addfile(member, io.BytesIO(data))
    return archive


def test_extract_selects_only_referenced_pcb1(tmp_path: Path) -> None:
    archive = archive_with(
        tmp_path,
        [
            (f"VisA/{IMAGE}", b"bytes", tarfile.REGTYPE),
            ("pcb2/unneeded.txt", b"ignore", tarfile.REGTYPE),
        ],
    )
    root = tmp_path / "VisA"
    assert extract_pcb1(archive, root, expected_paths={IMAGE}) == 1
    assert (root / IMAGE).read_bytes() == b"bytes"
    assert not (root / "pcb2").exists()
    with pytest.raises(DatasetError, match="existing"):
        extract_pcb1(archive, root, expected_paths={IMAGE})


def test_extract_selected_views(tmp_path: Path) -> None:
    selected = {IMAGE.replace("pcb1", name) for name in ("pcb2", "pcb4")}
    archive = archive_with(
        tmp_path, [(name, b"photo", tarfile.REGTYPE) for name in selected | {IMAGE}]
    )
    root = tmp_path / "views"
    with pytest.raises(DatasetError, match="category"):
        acquisition.extract_boards(archive, root, ("pcb2",), expected_paths=selected)
    assert (
        acquisition.extract_boards(
            archive, root, ("pcb2", "pcb4"), expected_paths=selected
        )
        == 2
    )
    assert all((root / path).is_file() for path in selected)
    assert not (root / IMAGE).exists()


@pytest.mark.parametrize(
    "kind", ["traversal", "absolute", "symlink", "duplicate", "missing"]
)
def test_unsafe_or_incomplete_archive(tmp_path: Path, kind: str) -> None:
    members = [(IMAGE, b"sample", tarfile.REGTYPE)]
    if kind == "traversal":
        members.append(("pcb1/../../outside", b"bad", tarfile.REGTYPE))
    elif kind == "absolute":
        members.append(("/outside", b"bad", tarfile.REGTYPE))
    elif kind == "symlink":
        members = [(IMAGE, b"", tarfile.SYMTYPE)]
    elif kind == "duplicate":
        members *= 2
    else:
        members = []
    archive = archive_with(tmp_path, members)
    root = tmp_path / "VisA"
    with pytest.raises(DatasetError):
        extract_pcb1(archive, root, expected_paths={IMAGE})
    assert not root.exists()
    assert not (tmp_path / "outside").exists()


def test_download_requires_explicit_opt_in(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="approval"):
        download_archive(tmp_path / "archive.tar")
    assert not (tmp_path / "archive.tar").exists()


@pytest.mark.parametrize("failure", [None, "range", "etag", "short", "oversized"])
def test_bounded_download_and_integrity_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    metadata = {
        "archive_bytes": 6,
        "archive_etag": '"release"',
        "archive_url": "https://example.invalid/data.tar",
    }
    monkeypatch.setattr(acquisition, "provenance", lambda: metadata)
    monkeypatch.setattr(acquisition, "DOWNLOAD_CHUNK_BYTES", 2)

    class Response(io.BytesIO):
        status = 206

        def __init__(self, start: int, end: int) -> None:
            data = b"abcdef"[start : end + 1]
            if failure == "short":
                data = data[:-1]
            elif failure == "oversized":
                data += b"X"
            super().__init__(data)
            self.headers = {
                "Content-Range": f"bytes {start}-{end}/6",
                "ETag": '"release"',
            }
            if failure == "range":
                self.headers["Content-Range"] = "wrong"
            if failure == "etag":
                self.headers["ETag"] = '"other-release"'

    def fake_open(request, timeout):
        assert request.get_header("If-match") == '"release"'
        assert timeout == 30
        start, end = map(
            int, request.get_header("Range").removeprefix("bytes=").split("-")
        )
        return Response(start, end)

    monkeypatch.setattr(acquisition.urllib.request, "urlopen", fake_open)
    destination = tmp_path / "archive.tar"
    if failure:
        with pytest.raises(DatasetError):
            download_archive(destination, allow_download=True)
        assert not destination.exists()
        assert not destination.with_name(destination.name + ".provenance.json").exists()
    else:
        record = download_archive(destination, allow_download=True)
        assert destination.read_bytes() == b"abcdef"
        assert record["sha256"] == hashlib.sha256(b"abcdef").hexdigest()
        assert (
            json.loads(
                destination.with_name(destination.name + ".provenance.json").read_text()
            )
            == record
        )
        with pytest.raises(DatasetError, match="overwrite"):
            download_archive(destination, allow_download=True)
