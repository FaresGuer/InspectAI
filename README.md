# InspectAI

### Intelligent Industrial Inspection & Maintenance Copilot

![Status](https://img.shields.io/badge/status-in_development-orange)
![Python](https://img.shields.io/badge/Python-ML-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![Docker](https://img.shields.io/badge/Docker-Deployment-blue)

## Overview

InspectAI is an end-to-end industrial AI inspection platform
designed to detect visual manufacturing anomalies and assist
technicians through evidence-grounded technical recommendations.

The project combines Computer Vision, Deep Learning,
Retrieval-Augmented Generation, Large Language Models,
Full-Stack Development and MLOps.

The initial use case focuses on printed circuit board inspection.

## Problem statement

Manual industrial inspection can be time-consuming, inconsistent
and difficult to scale.

Traditional supervised defect detection systems also require
representative examples of different defect types.

InspectAI explores anomaly detection approaches that learn from
normal product images and identify deviations from expected
visual patterns.

The system combines inspection results with technical documentation
through a RAG-powered maintenance assistant.

## Planned features

- PCB visual anomaly detection.
- Unsupervised anomaly detection using PatchCore.
- Comparative evaluation using EfficientAD.
- Anomaly maps and segmentation masks.
- Interactive inspection visualization.
- Technical PDF document ingestion.
- Semantic and hybrid document retrieval.
- LLM-powered maintenance assistant with source citations.
- Historical inspection analytics.
- Model benchmarking and experiment tracking.
- Containerized application deployment.
- Optional optimized edge inference.

## Technology stack

### AI and Machine Learning

- Python
- PyTorch
- Anomalib
- OpenCV
- scikit-learn
- PatchCore
- EfficientAD

### Generative AI

- Retrieval-Augmented Generation
- Large Language Models
- Sentence Transformers
- Qdrant
- Ollama
- PyMuPDF

### Backend

- FastAPI
- Pydantic
- SQLAlchemy
- PostgreSQL
- Alembic

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- Recharts

### MLOps and Infrastructure

- MLflow
- Docker
- Docker Compose
- GitHub Actions
- ONNX Runtime

## Planned architecture

The platform follows a modular architecture with independent
computer vision, knowledge retrieval, application and
presentation layers.

See [Architecture](docs/architecture.md).

## Dataset

The initial computer vision experiments use the Amazon
Visual Anomaly Dataset (VisA).

Dataset repository:
https://github.com/amazon-science/spot-diff

Initial category: pcb1.

Datasets and trained model artifacts are not committed
to the repository.

M1 adds original-layout pcb1 loading, safe archive extraction, integrity checks,
reproducible validation splits and RGB/mask preprocessing. See the
[dataset preparation guide](docs/dataset.md) for manual Downloads-folder import,
the opt-in downloader, exact commands, split methodology and the exploration
notebook. Raw data and generated manifests stay outside Git.

## Repository structure

    inspectai/
    ├── backend/
    ├── frontend/
    ├── ml/
    ├── rag/
    ├── notebooks/
    ├── docs/
    ├── scripts/
    ├── data/
    └── artifacts/

Directories will be introduced progressively during development.

## Development roadmap

See [Roadmap](docs/roadmap.md).

The implementation sequence is M0 foundation; M1 VisA pcb1 data preparation;
M2 baseline and PatchCore; M3 EfficientAD, evaluation and MLflow; M4 RAG and
local LLM; M5 persistence and API integration; M6 frontend; M7 deployment
and optimization; M8 final audit and portfolio. Each milestone requires
verification and review before proceeding.

## Installation

M0 targets **Python 3.11** on native Windows. Run these PowerShell commands
from the repository root; activation and execution-policy changes are unnecessary:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m inspectai_backend
```

In another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

Expected response: `{"status":"ok"}`. OpenAPI documentation is available at
http://127.0.0.1:8000/docs. Stop the server with Ctrl+C.
This endpoint reports API liveness, not model or database readiness.
All application endpoints use the `/api/v1` prefix.

The M0 quickstart uses the application settings at the top of `.env.example`.
For database setup and the integrated API, follow the [M5 backend guide](docs/backend.md)
and use the [PostgreSQL schema](backend/sql/inspectai_m5.sql).
For the web interface, follow the [M6 frontend guide](docs/frontend.md).
The [M4 RAG guide](docs/rag.md) covers the separate document CLI and local model
setup.

See [Development setup and environment assessment](docs/development.md) for
Linux commands, dependency maintenance, environment findings and limitations.

## Model performance

On the 200 held-out VisA pcb1 images, PatchCore reached 82.5% accuracy and
the highest image F1 (0.8000) at its saved threshold. EfficientAD-S reached
the highest image AUROC (0.9173) and AUPRO (0.8900). PatchCore is the deployment
candidate under the F1-first ranking. The [M3 evaluation guide](docs/evaluation.md)
records the comparison, inference benchmarks and reproduction commands.

## Future extensions

- Multimodal vision-language models.
- Agentic AI workflows.
- Real-time camera inspection.
- IoT sensor integration.
- Predictive maintenance.
- Embedded Edge AI deployment.
- NVIDIA Jetson integration.

## Project status

M0 complete: environment documented, minimal API running, 18 tests passing,
Ruff checks passing and clean installation verified. See the
[roadmap](docs/roadmap.md) for evidence and limitations. M1 is complete:
1,104 actual pcb1 images and 100 masks validated, 723 training / 181 validation /
200 held-out test images, all-image preprocessing and exploration notebook
execution verified, and 74 automated tests passing. M2 is complete. The feature
baseline and PatchCore were fitted on the RTX 3050, then reloaded on CPU and CUDA
for held-out image checks. All 120 automated tests passed. See
[M2 setup and results](docs/models.md). M3 is complete. All three models were
evaluated on the official test split and recorded in local MLflow. The roadmap
tracks the selected candidate and its measured limitations. M4 is complete.
The standalone RAG CLI indexes PDFs and returns grounded excerpts or abstains.
See the [RAG guide](docs/rag.md) for local setup and measured answer quality.
M5 integrates the inspection and RAG workflows into the local FastAPI backend,
with PostgreSQL persistence and an importable schema. See the
[backend guide](docs/backend.md) for setup and API usage.
M6 delivers the React web interface for inspections, reports, copilot,
documents, dashboard analytics and model performance. See the
[frontend guide](docs/frontend.md) for setup and browser verification.

## Disclaimer

InspectAI is an educational engineering project and research
prototype. It is not a certified industrial quality assurance
or maintenance system.
