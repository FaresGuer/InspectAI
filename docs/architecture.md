# InspectAI — System Architecture

## 1. Architecture overview

InspectAI runs as a local modular monolith. The React client calls one
FastAPI process. Inference and retrieval run in that process using the
same Python packages as the offline tools. PostgreSQL, the filesystem
and embedded Qdrant have separate persistence responsibilities.

The application is divided into the following logical layers:

1. Presentation layer
2. Application and API layer
3. Computer vision engine
4. RAG and LLM engine
5. Persistence layer
6. MLOps and deployment infrastructure

## 2. System diagram

```mermaid
flowchart TD
    UI[React client] --> Proxy[nginx or Vite on loopback]
    Proxy --> API[FastAPI /api/v1]
    subgraph App[One API process]
        API --> Work[Workflows]
        Work --> Gate[Image validation]
        Gate -->|Supported| Match{Unique layout?}
        Match -->|Yes| PC[Selected PatchCore model]
        Match -->|No| Retake[422 retake]
        Gate -->|Unsupported| Pair[V2 and tiled V4]
        Pair --> Preview[Temporary manual review]
        Work --> Docs[PDF extraction and chunking]
        Docs --> BGE[BGE embeddings]
        Work --> Chat[Scoped retrieval]
        Chat --> Check[Citation validation or abstention]
        Work --> Repo[Repositories]
    end
    PC --> Repo
    PC --> Files[(Managed files)]
    Docs --> Files
    Docs --> Repo
    Repo --> DB[(PostgreSQL)]
    BGE --> Index[(Embedded Qdrant)]
    Chat --> Index
    Chat --> Ollama[Loopback Ollama]
    Ollama --> Check
    Check -->|Optional report evidence| Repo
    Fit[Offline fitting and evaluation] --> MLflow[(Local MLflow)]
    Fit --> Models[Read-only checkpoints]
    Models --> PC
    Models --> Pair
```

## 3. Computer vision engine

Responsibilities:

- Dataset loading and validation.
- Image preprocessing.
- Feature extraction.
- Anomaly detection.
- Anomaly map generation.
- Threshold-based decisions.
- Model evaluation.
- Inference benchmarking.

The diagram follows the two web buttons in the four-view configuration.
`POST /inspections` runs the strict router. `POST /visual-review?mode=ensemble`
returns temporary previews. The separate `POST /inspections/auto` API can
fall back to review on an unmatched layout. Native single-model mode
bypasses routing. The original feature-distance baseline and EfficientAD
are offline comparisons. See the [model card](model_card.md) for IDs,
thresholds and separate operating limits.

## 4. RAG engine

PyMuPDF extracts page text. The BGE tokenizer bounds overlapping chunks.
Embedded Qdrant stores vectors with document, page and chunk identifiers.
The catalog limits searches to active documents in the requested collection.
Retrieved text is untrusted. The provider selects numbered evidence, and
the application resolves the citation back to the retrieved text. Inspection
observations stay separate from the document answer. The default uses
dense retrieval. Sentence reranking, a LoRA selector and a second verifier
are an optional [experiment](rag.md#shortlist-and-verification-follow-up).

Missing support yields an abstention. An unavailable generator can produce
HTTP 503 for chat. Inspection-only reports remain available. Reports that
request documents preserve their evidence status and citation snapshots.

## 5. Backend

FastAPI exposes versioned REST endpoints.

Business logic belongs in application services.
Database operations belong in repositories.
Request and response contracts use Pydantic schemas.

M5 uses synchronous FastAPI handlers for database operations, inference, and
document processing. The API owns a lazy, checksum-verified model instance and
a cached document encoder. Separate admission limits serialize vision and
embedded Qdrant operations in the local API process.

| Boundary | Implementation | Failure handling |
| --- | --- | --- |
| HTTP | `backend/src/inspectai_backend/routes.py`, `uploads.py` | Bound request and file sizes, validate names, media types, decoding and pixel counts |
| Application | `services.py`, `runtime.py` in the backend | Separate nonblocking vision and RAG locks, temporary review cleanup, controlled dependency errors |
| Vision | `ml/src/inspectai_ml/inference.py`, `routing.py`, `screening_ensemble.py` | Verify checkpoint identity and profile, reject uncertain registration, keep reviews transient |
| Retrieval | `rag/src/inspectai_rag/index.py`, `answer.py` | Filter by active sources, validate selections, withhold unsupported answers |
| Persistence | `repositories.py`, `database.py`, `backend/migrations/` | Transactions, storage-relative filenames and migration history |

## 6. Frontend

React and TypeScript provide:

- Dashboard
- New Inspection
- Inspection History
- AI Copilot
- Knowledge Base
- Model Performance

The frontend communicates with the backend through REST APIs.
The local Vite server proxies API requests and inspection image URLs to
FastAPI. The dashboard reads aggregate outcomes and UTC daily activity from
PostgreSQL. The inspection viewer combines the original image and saved
heatmap in the browser so its opacity control uses the same stored evidence.

## 7. Persistence

PostgreSQL:

- Inspections
- Model versions
- Generated reports
- Document metadata

Qdrant:

- Document embeddings
- Text chunks
- Retrieval metadata

Filesystem:

- Uploaded images
- Uploaded documents
- Anomaly visualizations
- Model checkpoints
- Experiment artifacts

M5 records storage-relative paths in PostgreSQL and resolves file requests
within managed storage. PostgreSQL controls which PDFs are visible to retrieval.
New catalog entries become visible after indexing. Deletion hides an entry
before removing vectors and the PDF, so a cleanup failure can be retried.
Reports retain observations and citation snapshots independently of the
document catalog. The initial PostgreSQL schema and Alembic setup are described
in the [backend guide](backend.md).

## 8. Infrastructure

Development starts locally on Windows.

Docker Desktop with WSL 2 provides Linux container execution.

[Compose](deployment.md) publishes only the nginx web interface on host
loopback. nginx serves the built SPA and proxies same-origin API requests.
One non-root FastAPI process runs after Alembic upgrades an isolated
PostgreSQL 17 database. The database, uploads and embedded Qdrant use
separate named volumes. Fitted models are read-only host mounts.
The optional Ollama profile shares the API's network namespace to keep
generation on loopback. Inference runs on CPU by default. An override
builds CUDA wheels and requests the GPU for vision.

The M7 ONNX experiment replaces only the frozen ResNet feature extractor
in a separate comparison process. Deployment keeps the original PyTorch
pipeline. Training and local SQLite MLflow tracking stay outside the web stack.

## 9. Architectural constraints

- No microservices for the initial MVP.
- No Kubernetes for the initial MVP.
- No mandatory paid external services.
- No fabricated evaluation results.
- No unsupported diagnostic claims.
- No public deployment without authorization.

## 10. Future extensions

- Multimodal vision-language models.
- Tool-using AI assistants.
- Larger multilingual retrieval evaluations.
- Real-time camera inspection.
- Sensor-based anomaly detection.
- MQTT integration.
- Edge AI deployment.

## 11. Architectural decisions

### M8 system review — 2026-12-27

The local design keeps model access and Qdrant locking simple. It limits
concurrent throughput and requires a coordinated backup of all three data
stores. PostgreSQL transactions do not cover files or vectors. A crash
between writes may require reconciliation. The application has no user
authentication or per-record authorization and is intended for a trusted
local operator. The [deployment guide](deployment.md) lists requirements
for wider use. The [evaluation report](evaluation_report.md) explains why
the experimental review and ONNX paths have separate acceptance criteria.

### M0 foundation — 2026-12-09

- Decision: package the backend from `backend/src/inspectai_backend` using the
  root `pyproject.toml`, with an application factory, a health router, Pydantic
  Settings and an environment-aware Uvicorn launcher.
- Motivation: imports work through an installed package, configuration is
  validated, and tests can construct the app without external services.
- Alternatives considered: a flat import tree or eagerly scaffolding every
  planned component. The source layout avoids working-directory-dependent
  imports; future packages are added only when implemented.
- Trade-offs: the initial package targets Python 3.11 only. M0 validates the
  backend foundation rather than the compatibility of the full planned stack.
- API interpretation: endpoint names in the specification are relative to
  `/api/v1`; M0 provides `GET /api/v1/health`. It reports API liveness, not
  readiness of future models, databases or LLMs.
- The loopback-only launcher keeps development local. Database repositories,
  application services, training and retrieval are introduced at their assigned
  milestones; no placeholder implementations are added.

See [Development setup](development.md) for environment evidence, configuration,
dependency reproduction and outstanding hardware/tooling limitations.

### M1 dataset boundary — 2026-12-10

- Decision: add the independently importable `inspectai_ml` source package under
  `ml/src`, registered alongside the backend in the root Python distribution.
- Motivation: dataset loading, validation, splitting and preprocessing run
  without the HTTP application, GPU, model weights or future inference services.
- The original VisA release remains immutable. A pinned official pcb1 CSV
  selects files; derived manifests live under artifacts and contain portable
  paths, hashes, source provenance and explicit preprocessing configuration.
- Official test assignments remain fixed. Validation uses seeded content groups
  drawn only from normal official training data. Exact duplicates cannot cross
  train/validation, and cross-official-split duplicates are rejected.
- Alternative considered: let a model framework choose a validation/test split.
  Explicit preparation avoids implicit test leakage and can be audited before M2.
- Trade-offs: normal-only validation cannot support supervised F1 threshold
  selection; exact hashing does not detect near-duplicates. Default square
  resizing is a documented foundation, not a validated model resolution choice.
- NumPy/Pillow are optional data dependencies; notebook tooling is another extra.
  PyTorch and Anomalib installation and model behavior remain in M2.

See [Dataset preparation](dataset.md) for source/license details, protocol,
commands and limitations. M1 was explicitly authorized after the completed M0;
the original M0-only initial-task text is retained as historical specification.

### M2 explicit fitting and inference — 2026-12-13

- Decision: use Anomalib's pinned low-level PyTorch PatchCore model with explicit
  manifest-controlled fitting and normal-only calibration. Keep the HTTP backend
  independent of training and model initialization.
- Motivation: preserve the M1 official held-out test set and avoid framework
  defaults that calibrate F1 on a validation set derived from test data.
- A frozen ResNet-18 provides common features for a spatial mean-distance
  baseline and PatchCore. Local pretrained tensors are loaded explicitly;
  constructors and inference do not initiate downloads.
- Normal-only image and map-maximum thresholds use a documented upper order
  statistic. This supports a normal false-alarm target under exchangeability,
  not a calibrated anomaly probability or a recall/F1 guarantee.
- Fitted artifacts contain tensor-only checkpoints, identity/hashes, transform
  configuration and calibration evidence. Inference loads once, restores maps
  to source dimensions and returns scores, masks, visualizations and latency.
- The small backbone and coreset target workstation resource limits. Square
  resizing and normal-only calibration constrain localization and threshold
  selection. Both models were fitted and calibrated on CUDA, then reloaded on
  CPU and CUDA for held-out inference checks.

See [M2 models](models.md) for configuration, setup, commands and current evidence.

### PCB registration follow-up — 2026-12-19

The versioned `pcb1-v1` PatchCore profile registers the blue module in OpenCV.
Training, calibration and inference use the same input transform. Only patch
centres on the face or connector window participate in the memory bank and
image score. The inverse projection restores the map before calibration or
display. The profile is part of the model configuration and identity.
Existing artifacts without the field retain full-image preprocessing.
The API requests a retake when alignment fails. Scoring a raw photo with a
bank calibrated on aligned photos would invalidate the thresholds.

The `pcb1-v2` profile shares the same geometry and adds per-channel lighting
normalization derived from the face of each board. Only the fit path adds
simulated camera views. Calibration and inference share the deterministic
transform and source-space projection. Each profile has its own
memory bank, identity and thresholds. The frozen ResNet-18 weights are shared
across both experiments. See [camera checks](evaluation.md#camera-variation-follow-up).

### Automatic PCB selection — 2026-12-20

The optional [four-view configuration](boards.md) loads four independent
PatchCore artifacts in the existing API process. The router decodes once,
checks PCB1 geometry and shares one set of ORB features across PCB2–4
registrations. The selected engine reuses the registered input. Exactly one
view must match before any anomaly score is computed. Comparing raw distances
between models would mix different calibrations. A missing or invalid artifact
fails the configured set. Leaving the additional directory unset preserves
single-model operation. The service records the selected category on the
inspection alongside its model ID and thresholds.

### Experimental visual review — 2026-12-21

The [reference-free screening experiment](screening.md) separates a local
convolutional detector from the PatchCore router. The API loads it lazily on
an explicit review request, shares the existing vision lock and validates
the upload through the standard image pipeline. Reviews return bounded
previews and bypass PostgreSQL, reports and copilot observations. The
service removes its temporary directory on success or failure. The strict
inspection endpoint rejects unmatched or ambiguous layouts. The web
interface lets the user choose strict inspection or combined review before
uploading. The optional automatic API endpoint handles a failed layout match inside the same
lock and upload lifetime, before any database write. Model errors and
invalid uploads remain errors.

General board review can use the original synthetic detector or the v2
model trained with additional assembly boxes. Solder review loads a
separate dense head on frozen ResNet-18 or DINOv2 Small features. Each mode has its own
lazy model cache. Both share the
upload limits, inference lock and temporary file cleanup. User uploads
never update model weights or become a reference library.

V4 uses the existing timm dependency and a pinned local safetensors file.
Fitting converts and verifies the checkpoint once. Each saved model is
self-contained for offline CPU or CUDA inference. One shared training run
produces four separately calibrated scoring configurations. A bounded batch
of one full frame and up to 20 overlapping crops preserves detail. Optional
OpenCV masking suppresses scores outside a plausible foreground hull after
inference. The unmasked tiled variant is configured for solder review.
The API returns the active profile and variant alongside the model ID so
the viewer can distinguish older runs. Board routing is independent.

The [combined reviewer](screening.md#v2-and-v4-ensemble) composes the
two cached engines. It normalizes each response against its own reference,
then blends the aligned maps and image scores separately. Its identity
binds the two member IDs and the fusion settings. The response includes
bounded previews of each member and their exact mask intersection so that
switching layers needs neither another upload nor another inference call.
The ensemble never changes a calibrated PatchCore decision.

### M3 offline evaluation and tracking — 2026-12-13

The offline evaluator loads the same model artifacts through the inference
engine and checks their data identities against the M1 manifest. It evaluates
the official test split at source resolution and benchmarks the inference
path on fixed validation inputs. A local SQLite MLflow store captures the
configuration, scores and checkpoint without requiring a tracking server.
Pixel metrics use fixed-size histograms to bound memory at source resolution.
See [M3 evaluation](evaluation.md) for the metric definitions and trade-offs.

### M4 document retrieval and grounded excerpts — 2026-12-14

The `inspectai_rag` package runs as a standalone CLI around an explicit
PDF-to-answer pipeline. PyMuPDF preserves page text, the local BGE model
provides tokenization and vectors, and embedded Qdrant persists the index
with a single-process storage lock. This arrangement makes M4 independently
testable on Windows. A separately hosted Qdrant service can be evaluated
when the API integration needs concurrent consumers.

The application numbers sentences within retrieved chunks. The local Ollama
provider selects a sentence ID through a structured output schema. The
application resolves the ID to its original text and source and returns the
document evidence separately from inspection observations. See
[M4 RAG setup and evidence](rag.md).

The optional evidence profile reranks individual sentences and verifies the
selected excerpt with a separate local model call before releasing its
citation. It uses the existing model provider and index.
