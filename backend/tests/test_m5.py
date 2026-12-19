"""Verify the exported schema and M5 API behavior."""

import os
import re
from io import BytesIO, StringIO
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image

from inspectai_backend.config import Settings
from inspectai_backend.contracts import ModelInfo
from inspectai_backend.main import create_app

API = "/api/v1"


def png(size: tuple[int, int] = (8, 8)) -> bytes:
    """Build a small valid PNG for upload checks."""
    output = BytesIO()
    Image.new("RGB", size, (30, 50, 70)).save(output, format="PNG")
    return output.getvalue()


@pytest.mark.parametrize(
    ("filename", "contents", "mime", "status", "code"),
    [
        ("../escape.png", png(), "image/png", 422, "invalid_filename"),
        ("NUL.png", png(), "image/png", 422, "invalid_filename"),
        ("image.svg", png(), "image/png", 415, "unsupported_file_type"),
        ("image.png", png(), "image/jpeg", 415, "unsupported_file_type"),
        ("image.jpg", png(), "image/jpeg", 422, "invalid_image"),
        ("image.png", b"not a PNG", "image/png", 422, "invalid_image"),
        ("image.png", b"", "image/png", 422, "empty_file"),
        ("image.png", png((9, 8)), "image/png", 413, "upload_too_large"),
        ("image.png", b"0" * 1_048_577, "image/png", 413, "upload_too_large"),
    ],
)
def test_upload_validation(filename, contents, mime, status, code, tmp_path) -> None:
    storage = tmp_path / "uploads"
    settings = Settings(upload_dir=storage, max_upload_size_mb=1, max_image_pixels=64)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            f"{API}/inspections", files={"file": (filename, contents, mime)}
        )
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    assert list(storage.rglob("*.png")) == []


@pytest.mark.parametrize("multi", [False, True])
def test_failed_board_alignment_requests_retake(
    monkeypatch, tmp_path: Path, multi: bool
) -> None:
    pytest.importorskip("torch")
    from inspectai_ml.model_config import BoardNotFound

    class Unregistered:
        def predict(self, path: Path) -> None:
            raise BoardNotFound("No board")

    app = create_app(
        Settings(upload_dir=tmp_path, ml_board_models_dir=tmp_path if multi else None)
    )
    vision = app.state.workflows.vision
    monkeypatch.setattr(vision, "models", lambda: [])
    monkeypatch.setattr(vision, "router" if multi else "engine", Unregistered)
    with TestClient(app) as client:
        response = client.post(
            f"{API}/inspections", files={"file": ("blank.png", png(), "image/png")}
        )
    assert response.status_code == 422
    expected = "unsupported_board" if multi else "board_not_found"
    assert response.json()["detail"]["code"] == expected
    assert list(tmp_path.rglob("*.png")) == []


def test_large_json_body(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(upload_dir=tmp_path))) as client:
        response = client.post(f"{API}/copilot/chat", json={"question": "x" * 65_536})
    assert response.status_code == 413


def test_streamed_multipart_total_limit(tmp_path: Path) -> None:
    def body():
        yield (
            b"--sample\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.png"\r\n'
        )
        yield b"Content-Type: image/png\r\n\r\n"
        for _ in range(18):
            yield b"0" * 65_536
        yield b"\r\n--sample--\r\n"

    with TestClient(
        create_app(Settings(upload_dir=tmp_path, max_upload_size_mb=1))
    ) as client:
        response = client.post(
            f"{API}/inspections",
            headers={"Content-Type": "multipart/form-data; boundary=sample"},
            content=body(),
        )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "upload_too_large"


def test_postgresql_sql_matches_alembic(pytestconfig: pytest.Config) -> None:
    root = pytestconfig.rootpath
    output = StringIO()
    command.upgrade(
        Config(str(root / "backend/alembic.ini"), output_buffer=output),
        "head",
        sql=True,
    )
    exported = (root / "backend/sql/inspectai_m5.sql").read_text(encoding="utf-8")
    assert exported.splitlines() == [
        line.rstrip() for line in output.getvalue().splitlines()
    ]


@pytest.mark.skipif(
    os.environ.get("INSPECTAI_TEST_POSTGRES") != "1",
    reason="requires an isolated migrated PostgreSQL test database",
)
def test_postgres_workflow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("qdrant_client")
    from inspectai_rag.answer import OllamaProvider
    from inspectai_rag.index import DocumentIndex

    class TestEmbedder:
        identity = "api-integration-test"
        dimension = 3
        sequence_limit = 512
        special_tokens = 2

        def offsets(self, text):
            return [match.span() for match in re.finditer(r"\S+", text)]

        def token_count(self, text):
            return len(self.offsets(text))

        def passages(self, texts):
            return [self.query(text) for text in texts]

        def query(self, text):
            return [1.0, 0.0, 0.0]

    settings = Settings(
        upload_dir=tmp_path / "uploads",
        ml_board_models_dir=None,
        api_qdrant_path=tmp_path / "qdrant",
    )
    assert settings.postgres_db.endswith("_test")
    assert settings.postgres_host in {"127.0.0.1", "localhost", "::1"}
    app = create_app(settings)
    services = app.state.workflows
    model = ModelInfo(
        id="api-integration-model",
        board_category="pcb3",
        algorithm="patchcore",
        checkpoint_sha256="a" * 64,
        image_threshold=0.5,
        pixel_threshold=0.6,
        score_semantics="feature distance, not a probability",
    )

    def predict(image, output):
        output.mkdir()
        for name in ("overlay", "mask", "heatmap"):
            (output / f"{name}.png").write_bytes(image.read_bytes())
        return {
            "model_id": model.id,
            "classification": "anomalous",
            "anomaly_score": 0.7,
            "image_threshold": model.image_threshold,
            "pixel_threshold": model.pixel_threshold,
            "score_semantics": model.score_semantics,
            "latency_ms": 2.0,
            "width": 8,
            "height": 8,
            "above_threshold_pixels": 12,
        }

    def unavailable(*args, **kwargs):
        raise RuntimeError("Local service failed")

    monkeypatch.setattr(services.vision, "model", lambda: model)
    monkeypatch.setattr(services.vision, "predict", predict)
    monkeypatch.setattr(services.rag, "_embedder", TestEmbedder())
    monkeypatch.setenv("RAG_RERANK_POOL", "0")
    monkeypatch.setenv("RAG_SENTENCE_LIMIT", "0")
    monkeypatch.setenv("RAG_VERIFIER_MODEL", "")
    monkeypatch.setenv("RAG_MIN_QUESTION_COVERAGE", "0")
    monkeypatch.setattr(OllamaProvider, "select", lambda *args: '{"selections":[1]}')

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 40), "Table of contents")
        for y, name, number in (
            (70, "Board overview", "2"),
            (90, "Test connector setup", "4"),
            (110, "Service procedure", "7"),
        ):
            page.insert_text((40, y), name)
            page.insert_text((500, y), number)
        page.insert_text(
            (40, 150), f"The test connector is J17. Integration {uuid4()}."
        )
        document = pdf.tobytes()

    question = "Which connector is the test connector?"
    doc_metadata = {"provenance": "Generated test PDF", "source_kind": "synthetic"}
    with TestClient(app) as client:
        before = client.get(f"{API}/analytics/summary").json()
        before_activity = client.get(f"{API}/analytics/activity?days=7").json()
        assert len(before_activity) == 7
        assert client.get(f"{API}/analytics/activity?days=31").status_code == 422
        assert client.get(f"{API}/models").json()[0]["id"] == model.id
        response = client.post(
            f"{API}/inspections", files={"file": ("pcb.png", png(), "image/png")}
        )
        assert response.status_code == 201, response.text
        inspection = response.json()
        assert inspection["board_category"] == "pcb3"
        path = f"{API}/inspections/{inspection['id']}"
        assert client.get(inspection["files"]["overlay"]).content == png()
        assert client.get(f"{API}/inspections?limit=1").json() == [inspection]
        assert (
            client.post(f"{path}/report").json()["evidence_status"] == "inspection_only"
        )

        invalid = client.post(
            f"{API}/documents",
            data=doc_metadata,
            files={"file": ("fake.pdf", b"Not a PDF", "application/pdf")},
        )
        assert invalid.status_code == 422
        response = client.post(
            f"{API}/documents",
            data=doc_metadata,
            files={"file": ("manual.pdf", document, "application/pdf")},
        )
        assert response.status_code == 201, response.text
        doc = response.json()
        doc_id = doc["id"]
        duplicate = client.post(
            f"{API}/documents",
            data=doc_metadata,
            files={"file": ("renamed.pdf", document, "application/pdf")},
        )
        assert (duplicate.status_code, duplicate.json()) == (200, doc)
        chat = {
            "question": question,
            "inspection_id": inspection["id"],
            "document_ids": [doc_id],
            "source_kind": "synthetic",
        }
        response = client.post(f"{API}/copilot/chat", json=chat)
        assert response.status_code == 200, response.text
        answer = response.json()
        assert answer["citations"][0]["document_id"] == doc_id
        assert answer["citations"][0]["document_name"] == "manual.pdf"
        assert answer["citations"][0]["page"] == 1
        assert answer["answer"] == "The test connector is J17."
        assert "anomalous" in answer["observations"][0]

        grounded = client.post(
            f"{path}/report", json={"question": question, "source_kind": "synthetic"}
        ).json()
        assert grounded["evidence_status"] == "grounded"
        with monkeypatch.context() as failures:
            failures.setattr(OllamaProvider, "select", unavailable)
            offline = client.post(
                f"{path}/report",
                json={"question": question, "source_kind": "synthetic"},
            )
            assert offline.status_code == 201
            assert offline.json()["evidence_status"] == "unavailable"
            assert client.post(f"{API}/copilot/chat", json=chat).status_code == 503
        assert client.get(path).json()["latest_report"] == offline.json()

        doc_path = f"{API}/documents/{doc_id}"
        with monkeypatch.context() as failures:
            failures.setattr(DocumentIndex, "delete", unavailable)
            assert client.delete(doc_path).status_code == 503
            assert client.post(f"{API}/copilot/chat", json=chat).status_code == 404
            assert doc not in client.get(f"{API}/documents").json()
        assert client.delete(doc_path).status_code == 204
        assert client.delete(doc_path).status_code == 404
        summary = client.get(f"{API}/analytics/summary").json()
        activity = client.get(f"{API}/analytics/activity?days=7").json()
        assert activity[-1]["date"] == before_activity[-1]["date"]
        assert activity[-1]["anomalous"] == before_activity[-1]["anomalous"] + 1
        assert activity[:-1] == before_activity[:-1]
        assert summary["total_inspections"] == before["total_inspections"] + 1
        assert summary["anomalous_inspections"] == before["anomalous_inspections"] + 1
        assert summary["total_reports"] == before["total_reports"] + 3
        assert summary["total_documents"] == before["total_documents"]


@pytest.mark.skipif(
    os.environ.get("INSPECTAI_TEST_POSTGRES") != "1"
    or os.environ.get("INSPECTAI_TEST_BOARDS") != "1",
    reason="requires isolated PostgreSQL and four fitted local VisA artifacts",
)
def test_board_uploads_cpu(tmp_path: Path, pytestconfig: pytest.Config) -> None:
    """Exercise automatic selection, saved evidence and rejection on CPU."""
    from inspectai_ml.dataset import CATEGORIES
    from inspectai_ml.model_data import checked_image, partition, read_manifest

    root = pytestconfig.rootpath
    boards = root / "artifacts/boards"
    settings = Settings(
        upload_dir=tmp_path,
        ml_artifact_dir=root / "artifacts/pcb1-aligned/v2",
        ml_board_models_dir=boards,
        ml_device="cpu",
    )
    assert settings.postgres_db.endswith("_test")
    assert settings.postgres_host in {"127.0.0.1", "localhost", "::1"}
    with TestClient(create_app(settings)) as client:
        response = client.get(f"{API}/models")
        assert response.status_code == 200, response.text
        ids = {row["board_category"]: row["id"] for row in response.json()}
        assert set(ids) == set(CATEGORIES)
        assert len(set(ids.values())) == len(CATEGORIES)
        summary = f"{API}/analytics/summary"
        before = client.get(summary).json()["total_inspections"]
        response = client.post(
            f"{API}/inspections",
            files={"file": ("blank.png", png((512, 512)), "image/png")},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "unsupported_board"
        assert not list(tmp_path.rglob("*.png"))
        assert client.get(summary).json()["total_inspections"] == before
        for category in CATEGORIES:
            primary = category == "pcb1"
            manifest = read_manifest(
                root / "artifacts/m1/pcb1_manifest.json"
                if primary
                else boards / f"{category}.json"
            )
            dataset = root / ("data/raw/VisA" if primary else "data/raw/VisA-extra")
            sample = partition(manifest, "test")[0]
            source = checked_image(dataset, sample).read_bytes()
            response = client.post(
                f"{API}/inspections",
                files={"file": ("unknown.jpg", source, "image/jpeg")},
            )
            assert response.status_code == 201, response.text
            record = response.json()
            assert record["model_id"] == ids[category]
            assert record["board_category"] == category
            detail = client.get(f"{API}/inspections/{record['id']}").json()
            assert detail["board_category"] == category
            assert client.get(f"{API}/inspections?limit=1").json() == [record]
            for url in record["files"].values():
                with Image.open(BytesIO(client.get(url).content)) as image:
                    assert image.size == (sample["width"], sample["height"])
        assert client.get(summary).json()["total_inspections"] == before + 4
