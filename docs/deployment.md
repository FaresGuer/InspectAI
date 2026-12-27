# Local deployment and CPU export comparison

## Run the application

Use Docker Desktop in Linux container mode with WSL 2 on Windows x64, or
a Linux x86-64 Docker engine. Use a recent Compose v2 or newer with
`--wait` support. The first build needs network access to public image,
Python, PyTorch and npm registries and several GB of free space.
No training data, model weights or native PostgreSQL installation are
required to build the images.

For a **working inspection and document stack**, provision these ignored
directories before starting Compose. Each vision directory contains a
matching `metadata.json` and `model.pt`. Keep the embedding model's full
local directory. The containers do not train or fetch these models.

| Local directory under `artifacts/` | Purpose and setup |
| --- | --- |
| `pcb1-aligned/v2` | [Aligned PCB1 PatchCore](evaluation.md) |
| `boards/pcb2`, `boards/pcb3`, `boards/pcb4` | [Additional supported layouts](boards.md) |
| `screening/v2/all` and `screening/v4/tiles/all` | [Paired unsupported-board reviewers](screening.md) |
| `m4/models/bge-small-en-v1.5` | [Offline PDF embeddings](rag.md) |

From the repository root, set `INSPECTAI_DB_PASSWORD` once in the ignored
root `.env`. Choose a new random password for Compose. Keep it for subsequent
starts. It is independent of the native `POSTGRES_*` settings. The following
PowerShell creates a value only if there is no existing entry. If you copied
`.env.example`, fill its blank entry manually instead.

```powershell
if (!(Test-Path .env) -or !(Select-String -Path .env -Pattern '^INSPECTAI_DB_PASSWORD=' -Quiet)) {
    Add-Content -Path .env -Value ("`nINSPECTAI_DB_PASSWORD=" + [guid]::NewGuid().ToString("N")) -Encoding ascii
}
docker compose config --quiet
docker compose up --build -d --wait --wait-timeout 180
docker compose ps
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/api/v1/health"
Invoke-RestMethod "$base/api/v1/analytics/summary"
Invoke-RestMethod "$base/api/v1/models" -TimeoutSec 180
```

Open [InspectAI](http://127.0.0.1:8080). Use `INSPECTAI_WEB_PORT` to change
the host port if necessary. Adjust `$base` accordingly. Health verifies HTTP
liveness, analytics exercises the migrated database, and the first models
request loads and verifies the four supported checkpoints. Expect PCB1–PCB4.
The first model request can be slow. The two review models and embedding
model load separately on first use. Empty directories are only suitable for
infrastructure CI. Missing bind directories stop Compose startup.

## Operation and local data

- nginx is the only published service, on IPv4 loopback. It serves client
  routes and proxies `/api/`. The API applies its 20 MiB file limit and
  image validation. Run a single API worker for embedded Qdrant.
- The API waits for PostgreSQL 17, applies Alembic migrations, then starts
  Uvicorn. Docker volumes `postgres`, `uploads` and `qdrant` keep the
  database, evidence and document index. Compose prefixes names with the
  project name. Native inspection history and PDFs stay separate.
- Use `docker compose logs --tail 80 api web db` for diagnostics,
  `docker compose stop` to stop and `docker compose up -d --wait` to resume.
  Back up all three stores together before upgrades. PostgreSQL only uses
  the initialization password on a new volume. Changing the variable alone
  will not rotate a stored password. Avoid volume deletion.
- Model directories are read-only. The build contexts exclude datasets,
  local artifacts, credentials and uploads. Keep Docker access restricted.
  Avoid sharing rendered Compose output because it can contain passwords.
  Public use requires authentication, per-resource authorization, TLS,
  request rate limits, secret management and a data retention policy.

### Optional NVIDIA GPU for vision

Verify driver and Docker GPU support first. The override builds a separate
CUDA 12.6 image, which is a large additional download. Compose 2.30+ is
required for `gpus`. Use both files for subsequent GPU commands.

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait
docker compose -f compose.yaml -f compose.gpu.yaml exec api python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Return to CPU with `docker compose up -d --build --wait`. PDF embeddings
remain on CPU in both configurations.

### Optional local generation

The CPU stack supports inspections, inspection-only reports and PDF indexing
without Ollama. An answer that requires an unavailable generator returns
HTTP 503 with code `copilot_unavailable`. The optional profile
shares the API network namespace so retrieved passages are sent to loopback.
It uses a separate `ollama` volume. It cannot see a host Ollama model cache.
Starting the profile downloads the server image. The pull below is a separate
model download, only needed if you want generation and the tag is missing.

```powershell
docker compose --profile llm up -d --wait
docker compose --profile llm exec ollama ollama list
docker compose --profile llm exec ollama ollama pull qwen2.5:1.5b
docker compose --profile llm stop
```

Use the same tag in `OLLAMA_MODEL` and the pull command. After changing the
API container, start the profile together with the API again.

## Verification

[GitHub Actions](../.github/workflows/ci.yml) defines three checks on pushes
and pull requests. The Python job installs CPU wheels, runs Ruff and applies
migrations to an isolated test database before Pytest. The frontend job runs
ESLint, Vitest, the production build and Playwright fixtures. The container
job validates the optional configuration and builds and starts the CPU stack.
It uses empty mount directories, checks SPA routing, the proxy and database,
and stops the services. Private artifacts stay out of CI.

For live model verification, use a dedicated Compose project with its own
volumes. The second test saves an inspection and report. These commands
assume the installed frontend dependencies, Edge and local VisA PCB1 data.

```powershell
$env:INSPECTAI_WEB_PORT = '18080'
docker compose -p inspectai-check up -d --build --wait
$env:INSPECTAI_DEPLOYED_PORT = $env:INSPECTAI_WEB_PORT
$env:PLAYWRIGHT_CHANNEL = 'msedge'
$env:INSPECTAI_LIVE = '1'
$env:INSPECTAI_TEST_IMAGE = (Resolve-Path data/raw/VisA/pcb1/Data/Images/Normal/0003.JPG).Path
npm.cmd --prefix frontend run test:e2e -- e2e/live.spec.ts --grep 'temporary visual review|PatchCore inspection'
docker compose -p inspectai-check stop
```

Use a fresh terminal afterwards so fixture tests start Vite normally.
For live generation see [frontend verification](frontend.md).

## Reproduce the ONNX experiment

Use the existing [ML environment](models.md), the [M1 manifest](dataset.md)
and the fitted PCB1 v2 artifact. Each run requires a fresh output directory.
The default API has no dependency on ONNX Runtime.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -c requirements-tracking.lock -c requirements-onnx.lock -e ".[ml,tracking,onnx]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m inspectai_ml.onnx_compare --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest.json --model artifacts/pcb1-aligned/v2 --output artifacts/m7/pcb1-repeat --tracking artifacts/m7/mlflow
```

Only ResNet-18 layers through layer3 are exported (static batch one,
256 × 256 normalized RGB, opset 17). ONNX Runtime returns layer2 and layer3
to the original pipeline. Decoding, board alignment, pooling, nearest-neighbor
distances, restored maps and calibrated thresholds are unchanged.
The comparison checks the manifest fingerprint, split membership and input
hashes. It does not fit or recalibrate on test data.

### Measured Windows CPU results, 2026-12-27

PCB1 model `c5e4bbfff4d81ce6`, four CPU threads, PyTorch 2.10.0+cu126 in
CPU mode and ONNX Runtime 1.24.4 CPU. Each path processed the same 45 sorted
validation photos, five for warm-up and 40 timed. Latency includes decoding
through the source-resolution mask. It excludes model loading, multi-board
routing, HTTP, storage and rendering.

| Path | Median | p95 | p99 | Sampled peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| PyTorch | 87.35 ms | 100.83 ms | 141.31 ms | 939.7 MiB |
| ONNX backbone + PyTorch scoring | 63.49 ms | 73.90 ms | 75.77 ms | 999.4 MiB |

One sequential run on shared hardware cannot establish a deployment speedup.
RSS includes both engines during the second measurement and cannot isolate
model memory. These measurements do not cover V2, V4, CUDA or Linux.

**Exact parity failed.** All 200 held-out image decisions matched.
Maximum absolute score and map differences were 0.00000238 and 0.00000560,
both below 0.0001. Four of 300,456,000 binary mask pixels changed. This
compares outputs against PyTorch and does not measure ground-truth accuracy.
The command saves `features.onnx` and `comparison.json`, logs provenance,
metrics and artifacts in local MLflow, then exits nonzero on a failed check.
Run `375e74d9113e4941baa63b988ab1b6fb` records this result.
PyTorch remains the deployed implementation.
