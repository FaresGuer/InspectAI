# InspectAI — Development Roadmap

## Current milestone

M1 — Dataset Preparation

M0 and M1 are complete. M1's actual-data audit was verified on 2026-12-10.
Stop here for user review. M2 remains unstarted and requires an explicit request.

## Project milestones

### M0 — Repository Foundation

Status: Complete — acceptance criteria verified on Windows, 2026-12-09.

- [x] Assess development environment.
- [x] Verify Python, Node.js and Git; assess Docker availability (unavailable).
- [x] Inspect GPU and CUDA availability (GPU detected; existing PyTorch CPU-only).
- [x] Establish dependency management.
- [x] Configure environment variables.
- [x] Create initial repository structure.
- [x] Configure linting and testing.
- [x] Implement FastAPI health endpoint.
- [x] Run automated smoke tests.

Acceptance criteria:

The development environment is documented and the minimal
application runs with passing smoke tests.

Result: satisfied. The documented locked installation was also validated in a
fresh temporary venv, including a live loopback HTTP request. Environment
limitations are recorded in [development.md](development.md); Docker and CUDA
execution are not prerequisites for this milestone.

### M1 — Dataset Preparation

Status: Complete — actual pcb1 audit and acceptance criteria verified, 2026-12-10.

- [x] Obtain Amazon VisA dataset.
- [x] Inspect pcb1 images and annotations.
- [x] Validate dataset integrity.
- [x] Preserve official test separation in the loader and derived manifest.
- [x] Define validation methodology.
- [x] Implement reusable preprocessing.
- [x] Create and execute exploration notebook against actual pcb1 data.
- [x] Implement dataset validation tests.

Acceptance criteria:

Dataset loading and preprocessing are reproducible,
documented and tested.

Result: satisfied. All 1,104 actual images and 100 anomaly masks passed validation.
The seeded split contains 723 training and 181 validation normal images; all 200
official test images remain held out. The notebook checked preprocessing for all
images, reproduced the manifest fingerprint, and completed without cell errors.
All source-file hashes remained unchanged. The 74 automated tests, lint,
formatting and dependency checks passed. See [dataset.md](dataset.md) for the
measured audit results, reproduction commands and remaining limitations.

### M2 — Computer Vision Pipeline

Status: Not started

- [ ] Implement feature-distance baseline.
- [ ] Implement PatchCore.
- [ ] Fit model on normal images.
- [ ] Calibrate thresholds.
- [ ] Implement inference pipeline.
- [ ] Generate anomaly maps and masks.
- [ ] Generate visual overlays.
- [ ] Save model artifacts.

Acceptance criteria:

A real fitted model produces anomaly predictions and
visualizations on unseen PCB images.

### M3 — Evaluation and MLOps

Status: Not started

- [ ] Implement EfficientAD.
- [ ] Implement evaluation metrics.
- [ ] Measure image-level AUROC.
- [ ] Measure pixel-level AUROC and AUPRO.
- [ ] Measure precision, recall and F1.
- [ ] Benchmark inference latency.
- [ ] Measure memory consumption.
- [ ] Integrate MLflow.
- [ ] Compare models.
- [ ] Select deployment candidate.

Acceptance criteria:

A reproducible comparison of actual model performance
is documented.

### M4 — RAG and LLM

Status: Not started

- [ ] Collect legally usable technical documents.
- [ ] Implement PDF parsing.
- [ ] Implement token-aware chunking.
- [ ] Configure embedding model.
- [ ] Configure Qdrant.
- [ ] Implement document indexing.
- [ ] Implement semantic retrieval.
- [ ] Integrate local LLM provider.
- [ ] Implement grounded generation.
- [ ] Validate source citations.
- [ ] Evaluate retrieval and answer quality.

Acceptance criteria:

The assistant retrieves relevant documents, generates grounded
answers and abstains when supporting evidence is unavailable.

### M5 — Backend Integration

Status: Not started

- [ ] Configure PostgreSQL.
- [ ] Implement database models.
- [ ] Configure Alembic migrations.
- [ ] Implement inspection endpoints.
- [ ] Implement document endpoints.
- [ ] Implement copilot endpoints.
- [ ] Implement analytics endpoints.
- [ ] Integrate ML and RAG components.
- [ ] Implement upload security.
- [ ] Run API integration tests.

Acceptance criteria:

The API supports the complete inspection and report
generation workflow.

### M6 — Frontend

Status: Not started

- [ ] Initialize React and TypeScript.
- [ ] Build dashboard.
- [ ] Build image inspection interface.
- [ ] Implement heatmap visualization.
- [ ] Build inspection history.
- [ ] Build AI copilot interface.
- [ ] Build knowledge base.
- [ ] Build model performance page.
- [ ] Integrate real backend endpoints.
- [ ] Run end-to-end tests.

Acceptance criteria:

The application supports complete user workflows
through a functional web interface.

### M7 — Deployment and Optimization

Status: Not started

- [ ] Create Dockerfiles.
- [ ] Configure Docker Compose.
- [ ] Configure persistent volumes.
- [ ] Configure GitHub Actions.
- [ ] Attempt compatible model export.
- [ ] Validate optimized inference.
- [ ] Benchmark performance.
- [ ] Document deployment commands.

Acceptance criteria:

The application can be deployed reproducibly and
verified through automated checks.

### M8 — Final Audit and Portfolio

Status: Not started

- [ ] Audit repository quality.
- [ ] Resolve verified bugs.
- [ ] Run complete test suite.
- [ ] Finalize architecture documentation.
- [ ] Create model card.
- [ ] Publish evaluation report.
- [ ] Update README with actual results.
- [ ] Capture application screenshots.
- [ ] Record demonstration video.
- [ ] Prepare quantified CV descriptions.

Acceptance criteria:

The project is reproducible, documented, tested
and ready for technical portfolio presentation.

## Future milestones

These are outside the initial MVP.

- V2: Multimodal vision-language models.
- V3: Agentic AI and tool calling.
- V4: Embedded Edge AI deployment.
- V5: Sensor-based predictive maintenance.

## Development log

For each completed milestone, record:

- Completion date
- Implemented functionality
- Files changed
- Tests executed
- Actual results
- Architectural decisions
- Known limitations
- Remaining blockers

### M0 completed — 2026-12-09

Implemented:

- Installable `inspectai_backend` package in `backend/src`, application factory,
  typed `GET /api/v1/health` liveness endpoint and local Uvicorn launcher.
- Pydantic Settings for active application environment variables, validated
  before socket binding; future service keys remain unused.
- Python 3.11 packaging, runtime/dev dependency declarations, exact pip snapshot,
  Pytest configuration and Ruff linting/formatting configuration.
- Health, HTTP failure, OpenAPI, environment loading/precedence, example config,
  invalid startup settings and boundary-value tests.
- Environment assessment, setup commands and architectural decision record.
  Existing Git exclusions were checked and retained: local environments, secrets,
  generated package metadata, datasets, artifacts and uploads are ignored.

Important files: `pyproject.toml`, `requirements-dev.lock`,
`backend/src/inspectai_backend/*.py`, `backend/tests/*.py`, `.env.example`,
`Agents.md`, `README.md`, `docs/architecture.md`, `docs/development.md` and this
roadmap. The detailed project specification is preserved.

Executed checks and actual results:

| Check | Result |
| --- | --- |
| Dependency metadata resolution before installation | Python 3.11 resolution succeeded. |
| `.venv\Scripts\python.exe -m pytest` | 18 passed, none skipped; warnings treated as errors. |
| `.venv\Scripts\python.exe -m ruff check .` | Passed. |
| `.venv\Scripts\python.exe -m ruff format --check .` | Passed; 14 files already formatted. |
| `.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| Fresh temporary venv: install snapshot, install project, `pip check`, `pytest -q` | Installation succeeded; no broken requirements; 18 passed. |
| Live launcher from outside the repository, using the installed package | HTTP 200 with `{"status":"ok"}` at `/api/v1/health`. |
| Live launcher with `APP_PORT=0` | Nonzero exit with validation error before binding. |
| `git -c safe.directory=D:/work/InspectAI diff --check` | Passed. |

The first test run failed during collection because the resolved Starlette 1.10
deprecates `httpx` in favor of `httpx2`. The dev dependency was corrected and
subsequent runs passed without suppressing warnings. One Ruff formatting issue
was also corrected. The temporary verification environment and its server were
removed/stopped after the checks.

Decisions: use a minimal installed source package, versioned API prefix, typed
liveness response, loopback-only environment-aware launcher and no speculative
future component scaffolding. See the [architecture record](architecture.md).

Limitations and remaining blockers:

- Windows/Python 3.11 validated; Linux, containers and other Python versions
  untested. The pip snapshot pins versions but does not include package hashes.
- Docker CLI unavailable; WSL reports default version 1, not a verified WSL 2
  backend. Provisioning remains outside M0 and requires permission.
- RTX 3050 detected, but the existing global PyTorch is CPU-only. CUDA-enabled
  PyTorch/Anomalib compatibility and GPU execution remain unverified. The M0
  venv intentionally contains no ML stack.
- No dataset, weights, model training, inference metrics, databases, RAG or
  frontend implemented or downloaded. No M0 acceptance blocker remains.
- No commit, push or deployment performed. Stop here; M1 requires user direction.

### M1 tooling implemented — 2026-12-10; real-data audit pending

Historical pre-audit snapshot; superseded by the completion entry below.

Implemented:

- Independent `inspectai_ml` package, registered with the backend in the root
  Python distribution. Optional NumPy/Pillow data and notebook dependency groups.
- Bundled official pcb1 one-class CSV at upstream commit
  `2a692ab575001cbde74d402d897a7286086c6199`, source and subset hashes, source
  provenance and the upstream dataset license. Official counts from this
  metadata: 904 normal train, 100 normal test and 100 anomalous test images.
- Explicit opt-in official downloader with bounded ranges, pinned ETag checks,
  local checksum recording and no overwrite of existing files.
- Safe pcb1-only archive extraction and direct manual original-layout import.
- Full decode, label/mask geometry, source-file hashes, decoded-content hashes,
  duplicate/conflicting-label checks and train/test leakage rejection.
- Deterministic seed/fraction validation partition from normal training content
  groups only, preserving every official test assignment. Portable manifests
  record source provenance, sample identity and preprocessing configuration.
- RGB float32 CHW preprocessing, binary HW masks, configurable resizing and
  source-file preservation. No learned normalization or model training.
- Exploration notebook and an isolated exact-interpreter notebook runner.
  Synthetic unit fixtures and a small kernel smoke notebook remain distinct
  from the still-pending actual pcb1 exploration.

Important files: `ml/src/inspectai_ml/`, `ml/tests/`,
`notebooks/01_visa_pcb1_exploration.ipynb`, `scripts/run_notebook.py`,
`pyproject.toml`, `requirements-dev.lock`, `docs/dataset.md`, `README.md`,
`docs/architecture.md`, `docs/development.md` and this roadmap.

Executed checks so far:

| Check | Actual result |
| --- | --- |
| Python 3.11 metadata resolution for data/dev/notebooks extras | Succeeded before installation. |
| Full `python -m pytest` | 74 passed, none skipped; includes all 18 M0 tests. |
| `python -m pip check` | No broken requirements found. |
| Ruff lint and format checks, including source notebook | Passed; 29 files already formatted. |
| Notebook schema/code validation and temporary exact-interpreter kernel smoke | Passed; source notebook retained without outputs. |
| Local wheel build | Succeeded; both packages and pinned data resources included. |
| Fresh temporary venv: locked dependencies, wheel installation, dependency check, full tests | Succeeded; no broken requirements; 74 passed against the installed wheel. |
| `git -c safe.directory=D:/work/InspectAI diff --check` | Passed. |

Acquisition status:

- The user explicitly approved the approximately 1.93 GB official archive
  download. Its source/size/ETag and small metadata requests were verified.
- The initial full transfer stalled; bounded range requests made progress but
  were stopped when the user chose a browser download into Downloads.
- Agent-created incomplete files remain under ignored `data/downloads/` for
  inspection. They are not complete archives and are not used for validation.
- A completed manually downloaded archive path is needed for the remaining
  audit. The archive can be read directly from Downloads and is not moved.

Limitations and next actions within M1:

- Run extraction, actual image/mask validation, manifest generation, and the full
  exploration notebook once the archive is ready. Record measured counts,
  fingerprints and observed characteristics before declaring M1 complete.
- Unit tests use clearly synthetic data, not a substitute for this audit.
- Normal-only validation cannot optimize supervised F1 or measure anomaly
  sensitivity. Exact hashing does not detect perceptual near-duplicates.
- Downloader interruption recovery is manual; no automatic resume is implemented.
  There is no upstream SHA-256 in the consulted source; local hashes do not
  constitute publisher-authenticated per-image checksums.
- Windows/Python 3.11 is the validated development target. Linux and GPU/model
  compatibility remain untested; no PyTorch, Anomalib or model weights installed.
- M2 is not started. No commit, push or deployment performed.

### M1 completed — actual pcb1 audit, 2026-12-10

The user supplied the completed archive in `data/downloads`. The archive matched
the pinned 1,929,840,640-byte release and was hashed locally. Safe extraction
wrote exactly 1,204 referenced pcb1 files into `data/raw/VisA`; no other category
was extracted. The original archive and interrupted download files were retained.

Actual results:

- 1,104 images and 100 masks decoded and validated; every source image is
  1404 x 1070 pixels, and anomaly masks match their image dimensions.
- All 1,104 decoded RGB images are distinct. No exact content overlaps train,
  validation or test. With seed 42 and fraction 0.2, training has 723 normal
  images and validation has 181; the official 100 normal and 100 anomalous test
  images remain unchanged and are not used for fitting or calibration.
- Raw annotation labels observed: 0, 1, 2, 3 and 4. Binary preprocessing maps
  nonzero labels to anomaly without claiming a particular defect type.
- The full exploration notebook executed and checked RGB/mask preprocessing on
  every image. Normal and anomaly/annotation previews were visually inspected.
  Original file hashes were rechecked afterward: all images and masks unchanged.
- The notebook independently rebuilt the manifest and reproduced fingerprint
  `108e9850ba468e228dbd81cb35b268f948c7bd3d575e6882070e5eb9cec3baaf`.
- Local archive SHA-256:
  `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`.
  This is a local reproducibility checksum, not a publisher-supplied checksum.

Executed checks:

| Check | Actual result |
| --- | --- |
| Official pcb1 archive extraction | 1,204 referenced files extracted; no other category. |
| `inspectai_ml.cli prepare`, seed 42 / fraction 0.2 | Passed full actual-data validation and wrote the manifest. |
| `scripts/run_notebook.py` with actual dataset | Completed; all 1,104 preprocessing checks passed, no cell errors. |
| Notebook fingerprint versus standalone manifest | Identical. |
| Post-notebook source image/mask checksum comparison | All 1,204 unchanged. |
| `python -m pytest` | 74 passed, none skipped, including all M0 tests. |
| `python -m pip check` | No broken requirements found. |
| Ruff lint / formatting | Passed; 29 files already formatted. |

Generated evidence under ignored `artifacts/m1/`: `archive_audit.json`,
`pcb1_manifest.json`, `pcb1_audit.json`, `pcb1_executed.ipynb`,
`pcb1_normal_preview.png` and `pcb1_annotation_preview.png`. Source documentation
updated: `README.md`, `docs/dataset.md` and this roadmap. Code changes were not
needed to pass the actual-data audit.

Limitations: normal-only validation cannot support supervised F1 threshold
selection, exact hashing does not detect near-duplicates, square resizing can
lose small annotations, and no upstream per-image hashes were supplied. The
notebook emitted Windows event-loop and kernel TCP-transport warnings but
completed successfully. Only Windows/Python 3.11 is validated; no GPU/model
compatibility or model performance is claimed. No M1 acceptance blocker remains.

M1 is complete. No model training, M2 implementation, commit, push or deployment
was performed. M2 requires an explicit request.
