# InspectAI · Portfolio and final audit

**27 December 2026** · [System architecture](architecture.md) · [Model card](model_card.md) · [Evaluation report](evaluation_report.md)

## Project summary

InspectAI is a local PCB inspection application for operators who need
to compare a board with known examples and check supporting documentation.
It combines four calibrated PatchCore models, a separate visual review
workflow and a document copilot with verifiable excerpts.

An operator can inspect a supported photo, adjust the heatmap, save a report
and ask a question about an indexed PDF. With an unfamiliar design the
operator gets a temporary visual review. That distinction matters because
the review ensemble missed 252 of 400 anomalies in design-held-out tests.

## CV descriptions

**Machine learning**

- Built a four-view PCB inspection pipeline with OpenCV registration and
  PyTorch PatchCore, achieving 91.5% accuracy and 90.0% anomaly recall on
  802 official VisA test photos.
- Compared a feature-distance baseline, PatchCore and EfficientAD-S on
  200 PCB1 images and tracked thresholds, image and pixel metrics,
  inference latency and memory in MLflow.

**Retrieval and applied AI**

- Built a local PDF copilot with PyMuPDF, BGE embeddings, Qdrant and
  Ollama. On a 12-question Arduino manual evaluation, improved correct
  cited answers from 2/8 to 5/8 with an experimental selector and verifier.
  Both profiles declined all four unsupported questions.

**Full-stack engineering**

- Delivered six React and TypeScript pages backed by FastAPI, PostgreSQL
  and Alembic. Verified 280 Python tests, five component and client tests,
  and nine browser workflows including real inference and local generation.
- Containerized the CPU application with Docker Compose and verified
  persistence of inspections, reports, image evidence and document vectors
  across a restart. Configured three GitHub Actions jobs.

## Walkthrough

The local bundle is `artifacts/m8/InspectAI-portfolio.zip`. Extract it and
open `index.html` in a WebM-capable browser. The local recording
`artifacts/m8/portfolio/inspectai.webm` is silent with English captions,
1440 × 1000 at 25 fps, 61.56 seconds. Six PNGs show the dashboard,
inspection, saved report, combined review, citation and active models.
Generated media stays outside Git under the project artifact policy.

The recording uses the built frontend, actual CPU inference, an isolated
PostgreSQL catalog, a one-page **synthetic** connector PDF, local BGE and
Ollama. The selected image is `pcb1/Data/Images/Anomaly/054.JPG`. It gives
a visible example of a strong response. The same photo is deliberately
reused in review mode to compare the interfaces. The dashboard displays
demo activity, separate from the evaluation set.

VisA images by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and
Onkar Dabeer, ECCV 2022, [Amazon Science VisA](https://github.com/amazon-science/spot-diff),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). InspectAI adds
visual overlays, masks, annotations and interface captures. No personal
photos, real customer documents, proprietary supplemental photos, database
files or weights are included.

## Audit findings

| Area | Evidence and disposition |
| --- | --- |
| Viewer error recovery | Reproduced a failed agreement graphic hiding the valid original. Tracked missing layers independently. The failing Edge assertion now passes for Original and Overlay. |
| Repository | Checked tracked filenames for private artifacts and credentials, reviewed upload controls and storage boundaries, and ran lint, formatting, dependency and whitespace checks. This is a scoped engineering review. |
| Model provenance | Verified checkpoint digests, partition membership, all 802 test image hashes and agreement between saved predictions and routing counts. Repeated CPU routing. See the [report](evaluation_report.md). |
| Documentation | Replaced planned components in the system diagram with deployed paths. Distinguished the active models from offline comparisons and documented exact calibration and evaluation limits. |
| Automated checks | Pytest 280/280, Vitest 5/5, Playwright 9/9 including six fixture and three live workflows. No skipped tests. Ruff, ESLint, production build and `pip check` passed. |
| Media | Checked all six PNGs and decoded all 1,539 video frames. Screenshots omit the video captions. |
| Remaining scope | Hosted CI, GPU containers and containerized Ollama were not run. M7 verified CPU Docker. M8 used native Edge and host Ollama. No public hosting or factory certification. |

## Reproduce local verification

Use the [native setup](development.md), [ML dependencies](models.md),
[tracking](evaluation.md), [RAG](rag.md), [adapter](rag_adapter.md) and
[ONNX packages](deployment.md). See the [CI workflow](../.github/workflows/ci.yml)
for the constrained Python 3.11 install. Full local tests require the fitted
[board models](boards.md), [V2 and tiled V4](screening.md), BGE directory
and Ollama with `qwen2.5:1.5b`. Use the local paths from the deployment guide.
The following PowerShell commands assume Docker Desktop, PostgreSQL 17
image, Edge, project venv and frontend dependencies already available.

### 1. Python tests against a separate database

Use fresh container names and unused local ports for repeat runs.
Run at the repository root. The generated password stays in this session.
Wait until PostgreSQL is accepting connections.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:POSTGRES_HOST='127.0.0.1'
$env:POSTGRES_PORT='15432'
$env:POSTGRES_USER='inspectai'
$env:POSTGRES_DB='inspectai_test'
$env:POSTGRES_PASSWORD=[guid]::NewGuid().ToString('N')
docker run -d --name inspectai-audit-db -e POSTGRES_DB -e POSTGRES_USER -e POSTGRES_PASSWORD -p 127.0.0.1:15432:5432 postgres:17-bookworm
docker exec inspectai-audit-db pg_isready -h 127.0.0.1 -U inspectai -d inspectai_test
& $py -m alembic -c backend/alembic.ini upgrade head
$env:INSPECTAI_TEST_POSTGRES='1'
$env:INSPECTAI_TEST_BOARDS='1'
$env:INSPECTAI_TEST_SCREENING='1'
$env:INSPECTAI_TEST_V4='1'
$env:INSPECTAI_TEST_ENSEMBLE='1'
& $py -m pytest -q -rs
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pip check
docker stop inspectai-audit-db
```

### 2. Launch a clean demo API

Continue in the same terminal to retain the loopback PostgreSQL host, user
and generated password. Pick fresh storage paths if repeating. An existing
personal database is unsuitable for recording.

```powershell
$env:POSTGRES_PORT='15438'
$env:POSTGRES_DB='inspectai_portfolio_test'
docker run -d --name inspectai-portfolio-db -e POSTGRES_DB -e POSTGRES_USER -e POSTGRES_PASSWORD -p 127.0.0.1:15438:5432 postgres:17-bookworm
docker exec inspectai-portfolio-db pg_isready -h 127.0.0.1 -U inspectai -d inspectai_portfolio_test
& $py -m alembic -c backend/alembic.ini upgrade head
$env:APP_HOST='127.0.0.1'
$env:APP_PORT='18088'
$env:ML_DEVICE='cpu'
$env:ML_ARTIFACT_DIR='artifacts/pcb1-aligned/v2'
$env:ML_BOARD_MODELS_DIR='artifacts/boards'
$env:ML_SCREENING_DIR='artifacts/screening/v2/all'
$env:ML_SOLDER_DIR='artifacts/screening/v4/tiles/all'
$env:UPLOAD_DIR='artifacts/m8/repeat/uploads'
$env:API_QDRANT_PATH='artifacts/m8/repeat/qdrant'
$env:OLLAMA_MODEL='qwen2.5:1.5b'
& $py -m inspectai_backend
```

### 3. Browser tests and capture

In a second PowerShell at the repository root, create the synthetic fixture.
Use the default native RAG settings. Leave `INSPECTAI_DEPLOYED_PORT` unset.
The live suite writes an inspection and report, indexes the generated
document and removes the fixture. The recorder accepts a fresh database
or that live-test state. It adds real demo records. It requires an unused
`artifacts/m8/portfolio` directory name to protect prior recordings.

```powershell
New-Item -ItemType Directory -Force artifacts/m8 | Out-Null
.\.venv\Scripts\python.exe -c "import pymupdf as p; d=p.open(); d.new_page().insert_text((60,75),'The test connector used for the bench continuity test is J17.'); d.save('artifacts/m8/Bench-test-demo.pdf'); d.close()"
$env:INSPECTAI_API_TARGET='http://127.0.0.1:18088'
$env:PLAYWRIGHT_CHANNEL='msedge'
$env:INSPECTAI_LIVE='1'
$env:INSPECTAI_TEST_IMAGE=(Resolve-Path data/raw/VisA/pcb1/Data/Images/Normal/0003.JPG).Path
$env:INSPECTAI_TEST_PDF=(Resolve-Path artifacts/m8/Bench-test-demo.pdf).Path
$env:INSPECTAI_TEST_SCREENING_ID='1c508b270c9747df'
$env:INSPECTAI_TEST_SOLDER_ID='ae43574d0c5bea55'
$env:INSPECTAI_TEST_ENSEMBLE_ID='bb3efc3f7043139c'
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run test:e2e
$env:INSPECTAI_DEMO='1'
$env:PLAYWRIGHT_BROWSERS_PATH=(Resolve-Path artifacts/m8).Path+'\playwright'
.\frontend\node_modules\.bin\playwright.cmd install ffmpeg
Set-Location frontend
node portfolio.mjs
Set-Location ..
Compress-Archive -Path artifacts/m8/portfolio/* -DestinationPath artifacts/m8/InspectAI-portfolio.zip
```

The recorder uses Vite preview on loopback port 5178 and writes the six
screenshots, silent WebM and offline HTML presentation. Use a fresh archive
filename when repeating. Stop the API with Ctrl+C, then `docker stop inspectai-portfolio-db`.
The [CPU replay command](evaluation_report.md#5-audit-and-reproduction) is
independent of the running web application.
