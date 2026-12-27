# InspectAI — Development Roadmap

## Current milestone

M8 — Final Audit and Portfolio · Complete locally on 2026-12-27

M0–M8 are complete for the local MVP. See the [portfolio](portfolio.md),
[model card](model_card.md) and [evaluation report](evaluation_report.md).
The M8 CPU replay reproduced the four-view CUDA routing and confusion
counts. The active PyTorch configuration classified 734/802 VisA photos
correctly. The [deployment guide](deployment.md) covers setup and limits.

The [pcb1 alignment](evaluation.md#aligned-patchcore-follow-up),
[camera variation](evaluation.md#camera-variation-follow-up) and
[automatic selection for four PCB views](boards.md) follow-ups are complete.
New Inspection offers **Supported boards** for PatchCore and
**Unsupported boards** for [Phase 3 visual review](screening.md) with
V2 and tiled DINOv2 V4 together. Reliable automatic decisions on
unfamiliar designs remain unresolved. Phase 4
custom board onboarding remains unstarted.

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

Status: Complete. Actual fitting and unseen-image inference verified on 2026-12-13.

- [x] Implement feature-distance baseline.
- [x] Implement PatchCore.
- [x] Fit both models on normal images.
- [x] Calibrate thresholds on separate validation normals.
- [x] Implement inference pipeline.
- [x] Generate anomaly maps and masks.
- [x] Generate visual overlays.
- [x] Save model artifacts.

Acceptance criteria:

A real fitted model produces anomaly predictions and
visualizations on unseen PCB images.

Result: satisfied. Both models were fitted on 723 normal images on the RTX 3050
and calibrated on the 181 separate validation normals. Each restored artifact
produced scores and source-resolution maps, masks and overlays for two unseen
official test images. All 120 automated tests, Ruff checks and pip dependency
checks passed. See [models.md](models.md) for exact commands and results.

### M3 — Evaluation and MLOps

Status: Complete. See [measured results and reproduction commands](evaluation.md).

- [x] Implement EfficientAD and exercise its real network on synthetic inputs.
- [x] Implement evaluation metrics.
- [x] Measure image-level AUROC for all three models.
- [x] Measure pixel-level AUROC and AUPRO for all three models.
- [x] Measure precision, recall and F1 for all three models.
- [x] Benchmark inference latency and memory consumption for all three models.
- [x] Integrate MLflow and log all three completed runs.
- [x] Fit and evaluate EfficientAD, then compare all three models.
- [x] Select PatchCore as the deployment candidate.

Acceptance criteria:

A reproducible comparison of actual model performance
is documented.

On the full 200-image pcb1 test split, PatchCore had the highest image F1
(0.8000), followed by EfficientAD-S (0.7640) and the feature-distance baseline
(0.6228). EfficientAD-S had the highest image AUROC (0.9173) and AUPRO (0.8900).
PatchCore detected 70 of 100 anomalies and flagged 5 of 100 normal boards at
its saved threshold. The ranking is saved in `artifacts/m3/candidate.json`.

### M4 — RAG and LLM

Status: Complete. See [M4 RAG setup and evidence](rag.md).

- [x] Create clearly labeled synthetic technical documents and evaluation questions.
- [x] Implement validated PDF parsing and token-aware chunking.
- [x] Configure the local BGE embedding model and Qdrant.
- [x] Implement PDF indexing, deduplication and deletion.
- [x] Implement and evaluate semantic retrieval.
- [x] Implement the loopback Ollama provider, grounded generation and citation validation.
- [x] Run the actual Ollama evaluation and review answer quality and abstention.

Acceptance criteria:

The assistant retrieves relevant documents, generates grounded
answers and abstains when supporting evidence is unavailable.

On the separate ten-question synthetic holdout, the assistant found the
correct page first for all six answerable questions, returned all six desired
excerpts with verifiable citations, and abstained on all four unanswerable
questions. Selecting numbered sentences also resolved the two wrong excerpts
on the development set, which now has six correct answers and four abstentions.

### M5 — Backend Integration

Status: Complete

- [x] Configure PostgreSQL.
- [x] Implement database models.
- [x] Configure Alembic migrations.
- [x] Implement inspection endpoints.
- [x] Implement document endpoints.
- [x] Implement copilot endpoints.
- [x] Implement analytics endpoints.
- [x] Integrate ML and RAG components.
- [x] Implement upload security.
- [x] Run API integration tests.

Acceptance criteria:

The API supports the complete inspection and report
generation workflow.

The [backend guide](backend.md) covers the PostgreSQL setup and local workflow.
The [schema export](../backend/sql/inspectai_m5.sql) can be applied in pgAdmin.

### M6 — Frontend

Status: Complete

- [x] Initialize React and TypeScript.
- [x] Build dashboard.
- [x] Build image inspection interface.
- [x] Implement heatmap visualization.
- [x] Build inspection history.
- [x] Build AI copilot interface.
- [x] Build knowledge base.
- [x] Build model performance page.
- [x] Integrate real backend endpoints.
- [x] Run end-to-end tests.

Acceptance criteria:

The application supports complete user workflows
through a functional web interface.

See the [frontend guide](frontend.md) for local startup and verification.

### M7 — Deployment and Optimization

Status: Complete for local CPU deployment. PyTorch retained after validation.

- [x] Create Dockerfiles.
- [x] Configure Docker Compose.
- [x] Configure persistent volumes.
- [x] Configure GitHub Actions.
- [x] Attempt compatible model export.
- [x] Validate optimized inference. Four mask pixels differed, keeping PyTorch.
- [x] Benchmark performance.
- [x] Document deployment commands.

Acceptance criteria:

The application can be deployed reproducibly and
verified through automated checks.

See the [deployment guide](deployment.md) for the CPU stack, optional
GPU and Ollama configurations, verification and export results.

### M8 — Final Audit and Portfolio

Status: Complete for local portfolio presentation, 2026-12-27.

- [x] Audit repository quality.
- [x] Resolve verified bugs.
- [x] Run complete test suite.
- [x] Finalize [architecture documentation](architecture.md).
- [x] Create [model card](model_card.md).
- [x] Publish [evaluation report](evaluation_report.md) in the workspace.
- [x] Update [README](../README.md) with actual results.
- [x] Capture six application screenshots.
- [x] Record a captioned demonstration video.
- [x] Prepare [quantified CV descriptions](portfolio.md#cv-descriptions).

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

### M2 implementation started — 2026-12-13

Historical snapshot from before the verified ML installation and real-model run.

The user explicitly requested M2 and approved the approximately 45 MB ResNet-18
weight download. The official file was downloaded and its hash verified. The
user chose to download the large CUDA PyTorch wheel manually; the agent's
duplicate wheel download was stopped.

Implemented but not yet verified with an installed ML runtime:

- `feature_models.py`: a frozen ResNet-18 spatial mean-distance baseline and
  composition with pinned Anomalib PatchCore, including actual k-center coreset
  and distance/map APIs inspected from the published wheel.
- `training.py`: explicit normal-only fitting and separate normal validation
  calibration; checkpoint, metadata, model identity and calibration evidence.
- `inference.py`: artifact verification, tensor-only loading, raw distances,
  source-resolution maps/masks, fixed-scale heatmaps/overlays and latency.
- `model_cli.py`: separate fit and predict commands with explicit local weights.
- Optional ML dependencies declared in `pyproject.toml`. No transitive ML lock
  or completed dependency installation is claimed before actual resolution.

Implemented and tested without the optional ML runtime:

- `model_data.py`: verify pinned M1 provenance, sample fingerprint, official
  labels/test assignments, deterministic validation partition, counts and current
  source image checksums before consuming training/calibration images.
- `calibration.py`: normal-only upper order statistic with strict comparison,
  finite-value checks and rejection of insufficient calibration samples.
- `model_config.py`: validated configuration and calibrated artifact identity.

Actual checks:

| Check | Result |
| --- | --- |
| Full available automated suite | 108 passed; two ML modules skipped because PyTorch is unavailable. |
| Existing M0/M1 tests | All 74 remain passing. |
| Ruff lint / formatting | Passed; 42 files already formatted. |
| Model CLI help | Executed successfully without importing an ML runtime. |
| `pip check` | No broken requirements in the currently installed M0/M1 environment. |
| Official package metadata and Anomalib source API inspection | Completed; not a substitute for runtime tests. |

Skipped modules: `test_feature_models.py` and `test_inference.py`. They contain
actual tiny-tensor model and inference/export tests, with no weight downloads or
model-accuracy claims. They must be executed after the runtime is installed.

Files added: `ml/src/inspectai_ml/calibration.py`, `model_config.py`,
`model_data.py`, `feature_models.py`, `training.py`, `inference.py`,
`model_cli.py`, their test modules, and `docs/models.md`. Root packaging,
README, architecture and this roadmap were updated. M1 data/artifacts remain
unchanged.

Remaining M2 work: verify the manually obtained PyTorch wheel hash, resolve and
install compatible ML dependencies, record their actual versions, verify CUDA
and CPU operation, execute both skipped test modules, fit both models on real
training normals, calibrate on the separate validation set, and inspect saved
predictions on unseen images. M2 acceptance is not yet satisfied. M3 has not
started. No commit, push or deployment was performed.

### M2 completed on 2026-12-13

The manually supplied PyTorch wheel and the matching torchvision wheel verified
against the official SHA-256 values. PyTorch 2.10.0+cu126 and torchvision
0.25.0+cu126 installed with Anomalib 2.9.1 and timm 1.0.32 in the project
environment. CUDA 12.6 executed a matrix multiplication on the RTX 3050.
The installed ML versions are recorded in `requirements-ml.lock` with the wheel
builds specified in the model guide.

The initial runtime checks caught missing BatchNorm counters in the legacy
pretrained checkpoint and warnings from Anomalib 2.9.1. The compatibility
changes load the checkpoint through torchvision before copying tensors to timm,
scope the unrelated import warnings, and call Anomalib's k-center sampler
directly. The full suite subsequently passed 120 tests with no skips.

Both models used seed 42 and the same M1 manifest. The audit verified 723
training identities, 181 calibration identities, and no official test images in
either group. PatchCore retained 740 feature vectors of dimension 384. Saved
calibration scores reproduced both thresholds for each model.

The two deterministically selected held-out images produced the expected normal
and anomalous classifications from both models on CPU and CUDA. The CLI also
reproduced the CUDA PatchCore anomaly score and mask. The saved maps, masks and
overlays retained the source dimensions. CPU and CUDA differed slightly in
scores and mask pixel counts. See `artifacts/m2/m2_audit.json` for actual outputs,
fit durations and peak CUDA allocation. The smoke checks cover two images.
Full evaluation and benchmarking are M3 deliverables.

Updated `feature_models.py` and its regression tests, added
`requirements-ml.lock`, and recorded results in the README, architecture,
model guide and roadmap. The separate CPU-only build and other platforms remain
unverified. Square input resizing and normal-only validation remain limitations.

### M3 implementation started on 2026-12-13

The evaluator processed every official test image and recorded 304 annotated
defect regions at source resolution. Both CUDA evaluations have finished
MLflow runs with verified measurements, model identities and checkpoint files.
The comparison command and EfficientAD-S training and checkpoint paths were
implemented. The real EfficientAD fit awaited the pretrained teacher and
Imagenette training archive at this point.

The full test suite passed 127 tests with no skips. Ruff lint and formatting
checks passed, and `pip check` found no broken requirements. See
[M3 evaluation](evaluation.md) for the measurements, limitations and commands.

### M3 completed on 2026-12-13

The user supplied the two archives. The EfficientAD-S run verified the teacher
checksum, read the 9,469 Imagenette training images, and completed 10 epochs on
the 723 normal training boards. An audit reproduced both saved thresholds from
the separate 181 normal validation boards. Evaluation saved 200 official test
predictions and finished a third local MLflow run. The comparison selected
PatchCore (model `442f0a8bf132a51a`) under the prespecified F1-first ranking.

The final full test suite passed 127 tests with no skips. Ruff lint and format
checks passed, and `pip check` found no broken requirements. The EfficientAD
CPU smoke check matched CUDA decisions on 16 samples with small score
differences. The full evaluation and benchmarks were run on CUDA.

### M4 implementation started on 2026-12-14

The CLI indexes text PDFs into local Qdrant and validates Ollama selections
against retrieved excerpts. On the labeled synthetic corpus, the supplied
BGE model retrieved the correct page first for all six answerable questions.
Recall@5 and MRR@5 were both 1.00. A separate CLI audit indexed a two-page
PDF, recognized a duplicate upload, removed exactly two points, and abstained
after removal. The full suite passed 146 tests, including real BGE inference
and the structured provider contract. Real Ollama answer and abstention
evaluation awaited the local model.

Docker Desktop 4.102.0 responded on the `desktop-linux` context. Its Linux
engine reports Docker Engine 29.10.1 and a WSL 2 kernel
(`6.18.58.1-microsoft-standard-WSL2`). M4 runs its document index in Qdrant
local mode.

### M4 completed on 2026-12-14

The user supplied BGE and Qwen2.5 1.5B. The first Ollama GPU request timed out
on this workstation. CPU generation worked and is the default. The initial
development evaluation exposed irrelevant quotations on unsupported questions,
so the final configuration tightened the cutoff and limited selection to one
directly supporting excerpt. The final holdout achieved Recall@5 and MRR@5 of
1.00, verified six excerpts and their pages, and abstained on four unsupported
questions. Its mean retrieval and generation time was 2.82 seconds on CPU.
The revised development run returned the requested fact on four of six
answerable questions and abstained on all four unsupported questions.

The final full suite passed 148 tests with no skips. Ruff lint and formatting
checks passed and `pip check` found no broken requirements. The
[RAG guide](rag.md) records the model digest, evaluation cases, actual outputs
and the remaining limitations.

### M4 evidence selection verification on 2026-12-14

Ollama now selects among numbered sentences and InspectAI resolves the ID to
the original text. The revised workflow answered all six supported questions
and abstained on all four unsupported questions on each of the existing
synthetic sets. The same models, question sets and retrieval cutoff were
used. All 150 tests, Ruff checks and the dependency check passed.

### M4 real manual verification on 2026-12-14

On Raspberry Pi's 36-page Pico-series guide, the unchanged RAG pipeline
returned the expected answer on its designated page for one of eight covered
questions and correctly abstained on three of four out-of-scope questions.
The designated page appeared in the top five for seven questions before score
filtering and two after it. Some verbatim citations were irrelevant to the
question. The [RAG guide](rag.md#real-manual-verification) records the edition,
question set, reproducible checks and saved results.

### M4 retrieval and reranking experiment on 2026-12-14

On the same Pico development questions, the designated page appeared in the
top five for two of eight answerable questions with the saved cosine cutoff,
seven of eight with a 0.00 cutoff, and eight of eight when reranking 20 dense
candidates. All three variants produced one correct answer with the designated
page. The dense baseline abstained on three of four unsupported questions.
Both wider variants abstained on zero. Reranking remains opt-in. See the
[RAG guide](rag.md#retrieval-and-reranking-experiment) for the configuration
and run artifacts. The CLI smoke check returned both serial interfaces with
the correct page citation. All 151 tests, Ruff checks and `pip check` passed.

### M4 evidence-selection LoRA pilot on 2026-12-14

Qwen2.5-1.5B-Instruct was adapted on 96 examples from four manuals with a
separate validation manual. Only the 2,179,072 LoRA parameters were trained.
The matched Ollama replay on the excluded Pico manual improved from one to
four correct cited answers out of eight. Both models abstained on zero of
four unsupported questions. The adapter is an opt-in experimental model.
The [pilot report](rag_adapter.md) records training, export, and comparison
commands and measurements. All 154 tests passed, along with Ruff and the
dependency check.

### M4 shortlist and verification follow-up on 2026-12-14

The opt-in profile combines sentence reranking, the LoRA selector, a
question-coverage check and a separate span verifier. Its settings were
fixed on the Pico development replay. On the fresh Arduino GIGA manual it
improved correctly cited answers from two to five out of eight and preserved
the default's four out of four unsupported abstentions. It is a candidate
profile for M5 integration. The [evaluation report](rag.md#shortlist-and-verification-follow-up)
records the remaining misses, timing and reproduction commands. The standard
ask CLI was verified on a supported question and an unsupported question.
All 162 tests passed, along with Ruff and the dependency check.

### M5 backend integration on 2026-12-15

- The SQL export imported into a fresh PostgreSQL 18.4 database through
  `psql`. A separate fresh database was migrated with Alembic. Both passed
  `alembic check` and the export recorded revision `20261215_m5`.
- The API integration test used the SQL-imported database with real
  PostgreSQL, PyMuPDF, and embedded Qdrant. It covered inspection creation,
  persisted reports, scoped citations, duplicate PDF upload, retryable
  deletion, analytics, and report generation when Ollama was unavailable.
- The loopback launcher returned HTTP 200 for health and PostgreSQL-backed
  analytics. Real PatchCore artifact `442f0a8bf132a51a` processed VisA pcb1
  image `028.JPG` on CPU and saved its overlay and report. Its anomaly
  distance was 2.088652 at the saved threshold of 1.994199.
- The API indexed the 21-page Arduino GIGA R1 WiFi manual into 22 chunks
  using the existing local embedder. The opt-in Ollama profile returned the
  correct external flash capacity from page 11 and abstained on an
  unsupported USB error-rate question. It reproduced the M4 radio-module
  miss by citing page 1 without supplying the requested part number.
- All 175 tests passed with the isolated PostgreSQL integration enabled.
  Ruff lint and format checks and `pip check` passed. The working database
  can be created in pgAdmin using the published SQL export.

#### Copilot retrieval follow-up

- Preserved the default 0.75 cutoff for dense retrieval. When a dense search
  finds no passages, the API reranks a bounded set from the same document
  scope and requires topic overlap and exact-span verification. The fallback
  skips dotted contents entries and checks units for questions that
  explicitly request percentages or milliseconds.
- The indexed French report replay returned pytest with the page 31 citation
  for three phrasings, including a question in English. It abstained on three
  questions whose requested facts were absent from the report.
- The same default API retrieval profile produced five correctly cited
  answers among eight supported questions on the Arduino GIGA set and
  abstained on all four unsupported questions. The recorded dense baseline
  produced two correctly cited answers and four correct abstentions. Two
  answerable questions received incorrect citations and one was rejected.
- All 72 backend and RAG tests passed with the isolated PostgreSQL
  integration enabled. Ruff lint and format checks passed.
- The API also filters undotted contents rows by checking the stored PDF for
  a contents heading followed by aligned page numbers. Tests covered English
  and French headings, preservation of mixed-page prose and measurement rows,
  and an API citation from the original page after filtering. The existing
  indexed report still returned pytest on PDF page 31. All 74 backend and RAG
  tests passed with PostgreSQL integration enabled. Ruff checks passed.

### M6 frontend verification on 2026-12-16

- The Vite app connects all six pages to the local API. The dashboard uses
  persisted inspection counts and UTC daily activity. The model page labels
  the recorded M3 benchmark separately from active artifact metadata.
- Browser tests exercised the inspection upload, real visualization files,
  adjustable overlay and persisted report with PatchCore and PostgreSQL.
  A generated demonstration PDF was indexed, queried with the local Ollama
  model and removed through the interface. The citation expanded to its PDF
  page and verbatim excerpt.
- Five Vitest tests, five Playwright tests and 31 backend tests passed. Two
  Playwright tests used the real local services and three used fixture API
  responses. The production build, ESLint and Ruff checks passed.

### PCB background and alignment follow-up on 2026-12-19

- Added the versioned `pcb1-v1` PatchCore input and scoring profile. It
  registers the blue module, retains the pin window, limits feature selection
  to this footprint and returns source-space overlays. Unregistered photos
  receive HTTP 422 with retake guidance. Legacy artifacts remain loadable.
- Fitted 723 training normals and recalibrated on 181 validation normals.
  Model `6022691c0ff96e44` detected 93 of 100 anomalies with five false
  positives on 100 normal boards. All 200 official test photos registered.
  The model page includes the recorded follow-up alongside M3 results.
- All 92 synthetic outer-background changes preserved the aligned scores.
  Two of 46 rotated and rescaled validation normals triggered false alarms.
  Camera and surface changes in real photos remain unverified.
- All 192 Python tests passed with isolated PostgreSQL. A separate CPU API
  check verified normal and anomalous inspections, source-size files and
  rejection of a blank photo. Five Vitest and three fixture Playwright tests
  passed, along with ESLint, the production build and Ruff checks.
- [Fit and reproduce](models.md#aligned-pcb1-patchcore) and
  [review metrics and limitations](evaluation.md#aligned-patchcore-follow-up).

### Lighting normalization and camera variation on 2026-12-19

- Fitted `pcb1-v2` on the 723 training normals and one deterministic simulated
  camera view per image. Recalibrated with the original 181 validation normals.
  Preserved v1 and the original test split. The local API served v2 model
  `c5e4bbfff4d81ce6` through the Vite proxy.
- Both aligned models detected 93 of 100 original anomalies. V2 had eight
  false alarms versus five for v1. At 62% brightness v2 flagged seven of
  100 normal test photos and detected 92 of 100 anomalies. The three
  unlabeled external checks were flagged by both versions. Their true
  condition and the real-camera error rate are unknown.
- All 199 Python tests passed with isolated PostgreSQL. CPU API checks
  confirmed the model ID, two inspection results, source-sized outputs and
  rejection of a blank image. Five Vitest tests and three fixture Playwright
  workflows passed. Ruff checks, frontend build and ESLint passed.
- [Training commands](models.md#lighting-normalized-pcb1-patchcore) and
  [evaluation report](evaluation.md#camera-variation-follow-up).

### Four-view visual inspection on 2026-12-20

- Preserved the original PCB1 v2 model. Prepared separate VisA PCB2–4
  manifests, fitted PatchCore on training normals and calibrated each
  profile on 181 validation normals. Tracked individual evaluations in
  MLflow. See [commands, metrics and limitations](boards.md).
- Automatic selection identified all 802 supported test views correctly.
  Anomaly decisions were correct for 734/802 (91.5%), with 40 misses and
  28 false alarms. CUDA p95 including selection was 61.09 ms. All 40
  unrelated VisA control images were rejected. Performance on unfamiliar
  PCB designs and real camera uploads remains unverified.
- Updated the API and web interface to show the supported views and record
  the selected model and view. Unmatched or ambiguous uploads return 422.
  The additive PostgreSQL migration retained all 16 local inspections.
- All 212 Python tests passed with isolated PostgreSQL, including a real
  CPU upload for each view and a rejected blank image. All five Vitest
  tests and four fixture Playwright workflows passed. Ruff lint and format,
  ESLint, the production build and Git whitespace checks passed. The local
  Vite proxy returned all four active model IDs. The optional live browser
  suite was outside this run.

### Phase 3 visual review of unfamiliar boards on 2026-12-21

- Trained a local convolutional detector from synthetic edits to VisA training
  normals. Fitted separate models withholding each complete design and an
  all-view review model, `ac580dd240d93f5f`. The original test sets remained
  reserved for evaluation. [Commands and measurements](screening.md) include
  per-design image and pixel metrics, memory, latency and MLflow records.
- Thresholds from source designs transferred poorly. The withheld models
  detected 363/400 anomalies but flagged 367/402 normal photos. Automatic
  decisions were correct on 398/802 photos (49.6%). Independent accuracy of
  the all-view artifact on new designs is unknown.
- Added an opt-in temporary review endpoint and interface with the measured
  warning, image, adjustable overlay, heatmap and mask. Reviews produce no
  verdict and stay out of saved inspections, analytics and reports. Normal
  PatchCore routing and rejection behavior remain unchanged.
- All 229 Python tests passed with isolated PostgreSQL, real CPU model
  checks and an updated OpenAPI contract. Five Vitest tests, five fixture
  Playwright workflows and one live visual-review workflow passed. The
  live browser check verified unchanged analytics. Ruff lint and format,
  ESLint, production build and whitespace checks passed. The two unrelated
  live workflows that save inspections or index documents were not run.

### Phase 3 board and solder review follow-up on 2026-12-21

- Added labeled assembly photos to training and preserved the original
  artifacts. [Results and commands](screening.md) cover dataset provenance,
  split checks, experiment settings and reproducible comparisons.
- On 802 VisA images with designs withheld from fitting and calibration,
  v2 improved offline accuracy from 49.6% to 57.4%. False alarms decreased
  from 367 to 209 of 402 normal images. Misses increased from 37 to 133
  of 400 anomalies. Neither version supports automated verdicts.
- Selected 20 epochs for the v3 solder model. The heatmap peak landed in
  a labeled box on 161/250 positive validation images, up from 154/250
  at 10 epochs. On the supplemental test split, 401/686 images passed
  input checks. V3 localized 174/255 scored positives by this measure.
  It missed 356/400 VisA anomalies at the reference thresholds, so the
  interface keeps solder review separate from board review.
- Both reviews use temporary uploads. They neither save inspections nor
  retrain models. PatchCore remains unchanged for supported views.
- Passed 245 Python tests with isolated PostgreSQL, five Vitest tests,
  five fixture Playwright workflows and one live Playwright workflow
  checking both model IDs and unchanged inspection history. Ruff lint
  and format, ESLint, the production build and whitespace checks passed.
  Live workflows that save inspections or index documents were excluded.

### Phase 3 V4 multi-scale review on 2026-12-21

- Fitted a 20-epoch localization head over frozen DINOv2 Small features
  from the 3,836 supplemental training files. Compared full-frame and
  overlapping tiles with and without foreground masking. All 16 model
  artifacts reproduced their cutoffs from source validation normals.
  [Experiment methods, commands and results](screening.md#v4-dinov2-and-multi-scale-review)
  document the pinned weights and versioned outputs.
- Tiled V4 localized 197/250 validation positives versus 161/250 for V3.
  Masking tied on this measure. Selected unmasked tiles for solder review
  (`ae43574d0c5bea55`). On the supplemental test, 401/686 photos passed
  the quality gate. Localization rose from 174 to 189 of 255 positives.
  The reference cutoff missed 109 instead of 103. These remain manual
  review tools, with V2 and PatchCore unchanged.
- On the 802 held-out VisA photos, tiled V4 missed 252/400 anomalies and
  flagged 63/402 normal boards. Foreground suppression hid 3.3% of marked
  defect pixels on the optical design. Both findings limit general use.
  All 12 fold evaluations were recorded in local MLflow. Unmasked tiled
  CUDA p95 latency ranged from 244 to 266 ms across the three folds.
- The API identifies the active profile and variant. The viewer explains
  the tiled input and threshold limitations. No uploads enter training.
  Phase 4 onboarding and M7 remain unstarted.
- Passed 257 Python tests using isolated PostgreSQL and real CPU reviews,
  five Vitest tests, five Playwright fixture workflows and the live board
  and solder review workflow in Edge. The latter verified the configured
  IDs and unchanged analytics. Other live workflows that save inspections
  or index documents were excluded. Ruff lint and format, ESLint, production
  build and Git whitespace checks passed.

### Phase 3 automatic review and ensemble on 2026-12-21

- Added one-upload routing. The four-view router saves only matched
  PatchCore inspections. Unmatched photos get a temporary combined
  heatmap and an agreement overlay. Users can inspect both member
  results locally. Strict and individual modes remain in Advanced options.
- Selected 10% V2 and 90% tiled V4 by localization on the separate
  solder validation split. The ensemble localized 193/255 scored test
  positives versus 189/255 for V4. The reference cutoff missed 96/255
  and flagged 0/146 scored negatives. Quality checks rejected 285/686.
  [Results and reproduction](screening.md#v2-and-v4-ensemble) cover the
  limitations of the benchmark. No automatic verdict is issued.
- Evaluated 802 VisA photos in three matching design exclusions and
  logged the runs to local MLflow. The ensemble flagged 39/402 normal
  photos and missed 252/400 anomalies. CUDA p95 ranged from 278 to 317 ms.
- Passed all 278 Python tests with isolated PostgreSQL, real CPU routing
  and ensemble inference. Five Vitest tests, six Playwright fixtures
  and one live Edge workflow passed. The live review verified model IDs,
  the agreement preview and unchanged analytics. Live workflows that
  save inspections or index documents were excluded. Ruff lint and format,
  ESLint, production build and Git whitespace checks passed.
- Phase 4 and M7 remain unstarted.

### Phase 3 inspection mode selection on 2026-12-27

- Restored two visible mode buttons. Supported boards is the default and
  uses strict PatchCore matching. A failed match leaves the photo selected
  so the user can choose Unsupported boards without selecting it again.
- Unsupported boards requests one temporary V2 and V4 review. The combined
  heatmap, agreement overlay and individual layers share the same upload.
  Switching modes clears prior results and errors. The backend endpoints,
  model weights and fusion settings are unchanged.
- ESLint, production build, five Vitest tests, six Playwright fixture
  workflows and one live Edge review passed. The fixture checks cover
  both modes, a failed layout match, a failed review and a 360 px viewport.
  The live check verified both member IDs and the ensemble ID, a single
  upload, and unchanged analytics. Live inspection saves and document
  indexing were outside this frontend change.

### M7 deployment and optimization on 2026-12-27

- Built Linux CPU API and nginx images on Docker Desktop with WSL 2.
  Started an isolated Compose project with PostgreSQL 17, automatic
  migrations and separate volumes for PostgreSQL, uploads and Qdrant.
  Only the web port was published, on 127.0.0.1. The native database and
  local model files were unchanged.
- Loaded all four supported models. Two Edge workflows against the
  production web build passed, covering the V2 and V4 review and a
  saved PCB1 inspection with a report. Indexed a synthetic one-page PDF.
  After a stop and start, verified the report, original image, overlay,
  heatmap, mask, document record and its Qdrant vector. With Ollama off,
  the scoped copilot request returned 503 and inspections remained usable.
- All 280 Python tests passed with isolated PostgreSQL and real CPU models.
  Ruff lint and format, dependency checks, ESLint, production build,
  five Vitest tests and six Playwright fixture workflows passed.
  The GitHub Actions workflow covers Python, frontend and CPU deployment.
  Hosted execution is unverified. The GPU override and optional Ollama
  profile passed Compose configuration validation only.
- Exported the PCB1 ResNet feature extractor and logged the comparison to
  local MLflow. On the same 40 timed validation images, CPU medians were
  87.35 ms for PyTorch and 63.49 ms for the ONNX backbone. All 200 test
  decisions agreed. Four of 300,456,000 binary mask pixels differed.
  The comparison exited nonzero as designed. PyTorch remains active.
  See [deployment and benchmark instructions](deployment.md).
- M8 and custom board onboarding remain unstarted.

### M8 final audit and portfolio — 2026-12-27

- Updated `README.md`, `docs/architecture.md`, `docs/evaluation.md`,
  `docs/frontend.md` and the roadmap. Added `docs/model_card.md`,
  `docs/evaluation_report.md` and `docs/portfolio.md` with thresholds,
  measured results, limitations, test commands and CV descriptions.
- Reproduced the agreement overlay error in Edge. Updated
  `frontend/src/pages/inspection.tsx` to isolate failures by image layer.
  The regression in `frontend/e2e/workflows.spec.ts` confirms the original
  and heatmap remain available.
- All 280 Pytest tests passed with an isolated PostgreSQL instance and
  local CPU models. Five Vitest and nine Playwright tests passed, including
  three live workflows against a dedicated API and host Ollama. No skips.
  Ruff lint and format, dependency checks, ESLint, production build and
  Git whitespace checks passed.
- Verified four model identities, digests, manifests, partition boundaries
  and all 802 saved test predictions. Replayed all images on CPU. Correct
  routes 802/802, TP 360, TN 374, FP 28, FN 40. CPU latency including routing
  was 75.63 ms median and 90.30 ms p95. No models were retrained.
- Added `frontend/portfolio.mjs` and `frontend/portfolio.html`. Captured
  six PNGs and a 61.56-second silent captioned WebM using VisA images and a
  synthetic PDF. Verified 1,539 decoded frames, offline playback, 390 px
  and 1440 px layouts and all eight file digests in the ignored
  `artifacts/m8/InspectAI-portfolio.zip`.
- Local acceptance is complete. Hosted CI, GPU containers and the optional
  Ollama container remain unverified. Unfamiliar designs require manual
  review. No commit, push or external publication was performed.
