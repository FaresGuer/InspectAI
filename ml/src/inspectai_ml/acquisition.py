"""Explicit download and safe PCB extraction of the official release."""

import hashlib
import http.client
import json
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

from inspectai_ml.dataset import (
    CATEGORIES,
    DatasetError,
    official_records,
    provenance,
    safe_path,
)

MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_EXTRACTED_BYTES = 2 * 1024**3
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024


def _download_range(source: dict, start: int, end: int) -> bytes:
    request = urllib.request.Request(
        source["archive_url"],
        headers={"Range": f"bytes={start}-{end}", "If-Match": source["archive_etag"]},
    )
    expected_range = f"bytes {start}-{end}/{source['archive_bytes']}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != expected_range
                    or response.headers.get("ETag") != source["archive_etag"]
                ):
                    raise DatasetError("Official archive range or ETag mismatch")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise DatasetError("Incomplete or oversized archive range")
                return data
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("Unreachable retry state")


def download_archive(destination: Path, *, allow_download: bool = False) -> dict:
    """Download only on explicit opt-in; never overwrite existing local data.

    The returned SHA-256 is locally measured, not an upstream authenticity
    checksum. Failed downloads retain a .part file for inspection.
    """
    if not allow_download:
        raise DatasetError("Large download requires explicit --allow-download approval")
    source = provenance()
    expected = source["archive_bytes"]
    partial = destination.with_name(destination.name + ".part")
    record_path = destination.with_name(destination.name + ".provenance.json")
    if any(path.exists() for path in (destination, partial, record_path)):
        raise DatasetError(
            "Refusing to overwrite archive, partial download or provenance"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < expected * 2:
        raise DatasetError("Insufficient space for the archive plus extraction")
    pool = ThreadPoolExecutor(max_workers=4)
    futures = {}
    try:
        for start in range(0, expected, DOWNLOAD_CHUNK_BYTES):
            end = min(expected, start + DOWNLOAD_CHUNK_BYTES) - 1
            futures[pool.submit(_download_range, source, start, end)] = start
        completed_bytes = 0
        with partial.open("xb") as output:
            for future in as_completed(futures):
                start = futures.pop(future)
                chunk = future.result()
                output.seek(start)
                output.write(chunk)
                completed_bytes += len(chunk)
                if completed_bytes // (128 * 1024**2) != (
                    completed_bytes - len(chunk)
                ) // (128 * 1024**2):
                    print(f"Downloaded {completed_bytes / 1024**2:.0f} MiB", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    digest = hashlib.sha256()
    with partial.open("rb") as downloaded:
        while chunk := downloaded.read(8 * 1024 * 1024):
            digest.update(chunk)
    partial.rename(destination)
    record = {
        "url": source["archive_url"],
        "bytes": expected,
        "sha256": digest.hexdigest(),
        "etag": source["archive_etag"],
        "checksum_status": "Locally measured; no upstream SHA-256 provided",
    }
    with record_path.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    return record


def _archive_relative(name: str) -> str | None:
    if name.startswith("./"):
        name = name[2:]
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or ".." in path.parts
    ):
        raise DatasetError(f"Unsafe archive member: {name!r}")
    parts = path.parts
    if parts and parts[0] == "VisA":
        parts = parts[1:]
    return "/".join(parts) if parts and parts[0] in CATEGORIES else None


def extract_pcb1(
    archive: Path, destination: Path, *, expected_paths: set[str] | None = None
) -> int:
    """Keep the original pcb1 extraction entry point."""
    return extract_boards(
        archive, destination, ("pcb1",), expected_paths=expected_paths
    )


def extract_boards(
    archive: Path,
    destination: Path,
    categories: tuple[str, ...],
    *,
    expected_paths: set[str] | None = None,
) -> int:
    """Extract only selected PCB regular files into a new dataset root.

    Reject links, traversal, duplicate entries, oversized data and incomplete
    releases. No tar extraction API writes paths. On failure the .partial
    directory remains available for inspection; it is never declared complete.
    ``expected_paths`` is reserved for synthetic fixture tests.
    """
    if not categories or not set(categories) <= set(CATEGORIES):
        raise DatasetError("Select supported VisA PCB categories")
    if expected_paths is None:
        expected_paths = {
            row[key]
            for category in categories
            for row in official_records(category)
            for key in ("image", "mask")
            if row[key]
        }
    staging = destination.with_name(destination.name + ".partial")
    if destination.exists() or staging.exists():
        raise DatasetError(
            "Extraction needs a new destination; existing data is preserved"
        )
    for relative in expected_paths:
        category = relative.split("/")[0]
        if category not in categories:
            raise DatasetError("Unexpected extraction category")
        safe_path(staging, relative, category)
    staging.mkdir(parents=True, exist_ok=False)
    extracted: set[str] = set()
    total = 0
    with tarfile.open(archive, mode="r:*") as source:
        for member in source:
            relative = _archive_relative(member.name)
            if relative is None or relative.split("/")[0] not in categories:
                continue
            if member.issym() or member.islnk():
                raise DatasetError(f"Archive links are forbidden: {member.name}")
            if relative not in expected_paths:
                continue
            if not member.isfile() or not 0 < member.size <= MAX_MEMBER_BYTES:
                raise DatasetError(f"Invalid archive file or size: {member.name}")
            if relative in extracted:
                raise DatasetError(f"Duplicate archive entry: {relative}")
            total += member.size
            if total > MAX_EXTRACTED_BYTES:
                raise DatasetError("Extracted PCB data exceeds the size limit")
            target = safe_path(staging, relative, relative.split("/")[0])
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = source.extractfile(member)
            if stream is None:
                raise DatasetError(f"Cannot read archive member: {member.name}")
            with stream, target.open("xb") as output:
                shutil.copyfileobj(stream, output, length=1024 * 1024)
            if target.stat().st_size != member.size:
                raise DatasetError(f"Incomplete extraction: {relative}")
            extracted.add(relative)
    if missing := expected_paths - extracted:
        raise DatasetError(
            f"Archive missing {len(missing)} required files: {min(missing)}"
        )
    staging.rename(destination)
    return len(extracted)
