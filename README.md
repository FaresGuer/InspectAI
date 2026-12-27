# InspectAI

**Local PCB inspection and document copilot** built with PyTorch, FastAPI,
PostgreSQL, React and TypeScript.

InspectAI asks two separate questions. Does the photo match a known board
layout? If it does, how far does it depart from normal examples of that view?
An inspector can compare the original, heatmap and binary mask, save a report,
and look up a procedure in a PDF with a page citation.

[Portfolio and demo](docs/portfolio.md) · [Evaluation report](docs/evaluation_report.md) · [Model card](docs/model_card.md) · [Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md)

## What the system can do

| Workflow | Result |
| --- | --- |
| Supported boards | OpenCV checks four VisA views. Exactly one match selects its calibrated PatchCore model. Ambiguous photos prompt a retake. |
| Unsupported boards | One upload runs V2 and tiled DINOv2 V4. Compare the combined heatmap, individual layers and agreement mask. Manual review only, with no history entry. |
| Inspection history | PostgreSQL stores model identity, thresholds, decisions and reports. The dashboard aggregates saved inspections. |
| Knowledge base and copilot | PyMuPDF extracts page text. BGE embeddings and Qdrant retrieve passages. A local Ollama model selects excerpts, and the application checks citations or abstains. |

## Measured results

**734 of 802 official VisA test photos classified correctly (91.5%).**
All 802 matched the correct supported view. PatchCore detected 360 of 400
anomalies and flagged 28 of 402 normal images. Median inference including
routing was 45.09 ms on an RTX 3050. [Per-view results and reproduction](docs/boards.md)

The test set covers controlled captures of four layouts. It does not establish
accuracy on arbitrary boards, phones or factory lines. Visual heatmaps cannot
measure temperature or electrical function. This project is an engineering
prototype for human review.

- **Unfamiliar designs** — the ensemble missed 252 of 400 anomalies in the
  design-held-out experiment. The UI deliberately withholds a verdict.
  [Screening study](docs/screening.md)
- **Manual questions** — the default profile answered 2 of 8 supported
  Arduino GIGA questions with the expected citation. An experimental
  selector and verifier reached 5 of 8. Both abstained on 4 of 4 unsupported
  questions. The sample is small. [RAG evidence](docs/rag.md)
- **Runtime choice** — ONNX matched 200 of 200 PCB1 image decisions but
  changed four binary mask pixels. PyTorch remains active.
  [CPU comparison](docs/deployment.md#reproduce-the-onnx-experiment)

## Run locally

### Full application

Use Linux containers with Docker Compose. First follow the
[deployment guide](docs/deployment.md) to provision the read-only vision
and embedding directories and set a dedicated `INSPECTAI_DB_PASSWORD`
in the ignored root `.env`. A fresh checkout excludes datasets, weights,
private documents and generated media. The build does not fetch models.

```powershell
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 180
Invoke-RestMethod http://127.0.0.1:8080/api/v1/models -TimeoutSec 180
```

Open [the web interface](http://127.0.0.1:8080). Only the loopback web
port is published. The database and uploads use dedicated volumes. Stop with
`docker compose stop`. Inspection works without Ollama. The deployment
guide covers optional generation, NVIDIA support and persistence.

### Explore without model downloads

Use Python 3.11 and Node.js 22.13+ on the 22.x line. From the repository
root on Windows, run the API smoke checks and frontend tests independently.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest backend/tests/test_config.py backend/tests/test_health.py
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
```

For native development see [environment setup](docs/development.md),
[backend and migrations](docs/backend.md), [frontend](docs/frontend.md)
and [local retrieval](docs/rag.md). The native API uses `/api/v1` on
port 8000 and Vite defaults to 5173. Configure the four-view paths explicitly
for native runs. The basic environment defaults to a single PCB1 model.

## Reproduce the experiments

1. [Prepare Amazon VisA](docs/dataset.md) and reproduce the official split
   with a normal-only calibration partition. VisA is attributed to Zou,
   Jeong, Pemula, Zhang and Dabeer, ECCV 2022, under CC BY 4.0.
2. [Fit the feature baseline and PatchCore](docs/models.md), then
   [compare EfficientAD and record MLflow runs](docs/evaluation.md).
3. [Fit and verify four supported views](docs/boards.md) and optionally
   [reproduce the experimental review ensemble](docs/screening.md).
4. [Evaluate retrieval and citations](docs/rag.md) or inspect the
   [optional LoRA study](docs/rag_adapter.md).

The [final audit](docs/portfolio.md) records **280 Python tests, 5 Vitest
tests and 9 Playwright workflows** passing locally. [GitHub Actions](.github/workflows/ci.yml)
covers CPU checks, frontend fixtures and container smoke tests without
private weights. Hosted execution, the optional GPU container and the Ollama
container remain unverified. All eight implementation milestones and the M0
foundation are documented in the [roadmap](docs/roadmap.md).
