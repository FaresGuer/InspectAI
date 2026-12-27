# M5 backend and PostgreSQL

## Apply the schema in pgAdmin

1. Connect to your PostgreSQL server in pgAdmin and create a database named
   `inspectai` under **Databases → Create → Database**. Use a dedicated login
   role that owns the database if you have permission to create one.
2. Select the new database and open **Query Tool**. Open
   [inspectai_m5.sql](../backend/sql/inspectai_m5.sql) and choose **Execute script**.
3. Refresh **Schemas → public → Tables**. Expect `model_versions`,
   `inspections`, `reports`, `documents`, and `alembic_version`. This query
   should return `20261219_board`.

   ```sql
   SELECT version_num FROM alembic_version;
   ```

The script applies the schema in a single transaction to the selected database.
It includes the current Alembic revision record, so future migrations can run
from that revision. Apply the script once to a fresh schema. If you prefer
Alembic for initial setup, configure the connection first and run
`python -m alembic -c backend/alembic.ini upgrade head` in place of the SQL
import. Generate the equivalent DDL with
`python -m alembic -c backend/alembic.ini upgrade head --sql`.

## Run the API

From the repository root, install the updated development lock and refresh the
editable installation in the existing Python 3.11 virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

Copy `.env.example` to `.env` for a new installation. In an existing `.env`,
fill in these keys with the connection details for the database you created.
Keep the file local. If your provider requires certificate verification, set
`POSTGRES_SSLMODE=verify-full` and configure `POSTGRES_SSLROOTCERT` as directed
by the provider.

```dotenv
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5432
POSTGRES_DB=inspectai
POSTGRES_USER=inspectai
POSTGRES_PASSWORD='your-local-role-password'
```

For an existing M5 database, leave the original SQL import in place and run
`python -m alembic -c backend/alembic.ini upgrade head` once in the project
environment. Revision `20261219_board` adds nullable `inspections.board_category`.
Historical scans retain their IDs and thresholds with an unassigned view.
Check the configured migration revision and start the API.

```powershell
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini current --check-heads
.\.venv\Scripts\python.exe -m inspectai_backend
```

Open http://127.0.0.1:8000/docs for the interactive OpenAPI page. The launcher
binds to loopback. `GET /api/v1/health` measures liveness independently of the
database, model artifacts, and Ollama.

## Inspect and generate a report

1. Prepare the [M2 dependencies and saved calibrated artifact](models.md).
   The API defaults to `ML_ARTIFACT_DIR=./artifacts/m2/patchcore-v1`. After
   [fitting the aligned profile](models.md#aligned-pcb1-patchcore), set
   `ML_ARTIFACT_DIR=./artifacts/pcb1-aligned/v1` and restart the API.
   Check `GET /api/v1/models` for the loaded model ID. Configure
   `ML_DEVICE=cpu` to force CPU execution.
   For the [lighting-normalized profile](models.md#lighting-normalized-pcb1-patchcore)
   use `ML_ARTIFACT_DIR=./artifacts/pcb1-aligned/v2` after fitting it.
   To enable [automatic board selection](boards.md), also set
   `ML_BOARD_MODELS_DIR=./artifacts/boards`. The models endpoint lists all
   four profiles. An incomplete configured set returns HTTP 503.
2. Send a JPEG or PNG as multipart field `file` to `POST /api/v1/inspections`.
   The result includes the model ID, decision thresholds, distance score,
   classification, and links to the source image, overlay, heatmap, and mask.
   The `board_category` field records the selected model's view. In automatic
   mode HTTP 422 `unsupported_board` means zero or multiple matches. The
   service discards that upload. With one aligned profile, HTTP 422 and
   `board_not_found` request a new
   photo. Show the entire face of one blue pcb1 module and its connector on a
   contrasting surface. Failed registration creates no inspection record.
3. Call `POST /api/v1/inspections/{id}/report` with an empty body or `{}`
   to save the measured inspection observation. Include a `question` and an
   optional `source_kind` to attach a document-grounded answer. Reports persist
   with an evidence status of `inspection_only`, `grounded`, `abstained`, or
   `unavailable`. Inspection detail returns the latest report.
4. Use `GET /api/v1/inspections` for history and `GET /api/v1/analytics/summary`
   for observed counts, anomaly rate, and average model inference latency.
   `GET /api/v1/analytics/activity` returns daily outcome counts in UTC.
   List endpoints support `limit` and `offset`. Analytics describes stored
   outcomes. The held-out evaluation measures model accuracy separately.

## Automatic inspection

The web interface uses `POST /api/v1/inspections` for **Supported boards**
and `POST /api/v1/visual-review?mode=ensemble` for **Unsupported boards**.
API clients can still submit a multipart `file` to `POST /api/v1/inspections/auto`.
With the four-view router enabled, a unique match returns HTTP 201 with the
same saved inspection as the strict endpoint. Zero or multiple matches
produce HTTP 200 with a temporary ensemble review. Without a configured
router the automatic endpoint only reviews photos. Use the original
`POST /api/v1/inspections` endpoint for strict single-model operation.

Routing and review share a single validation pass, temporary upload and
inference lock. Unmatched photos are discarded after review. Unavailable
models, invalid uploads or database errors cannot trigger a second attempt
at a different kind of inspection. Automatic fallback requires both
`ML_SCREENING_DIR=./artifacts/screening/v2/all` and
`ML_SOLDER_DIR=./artifacts/screening/v4/tiles/all`.

## Temporary visual review

After [fitting the screening model](screening.md), send a JPEG or PNG in
multipart field `file` to `POST /api/v1/visual-review`. Query parameter
`mode` accepts `board` (default), `solder` or `ensemble`. Paths are server-configured
through `ML_SCREENING_DIR` and `ML_SOLDER_DIR`. The V4 solder configuration
uses `./artifacts/screening/v4/tiles/all`. V3 remains the fallback setting
when the variable is absent. The response includes
the mode, `review_only: true`, model identity, `profile`, `variant` (null
for versions before V4), response, thresholds, number
of highlighted source pixels, dimensions, timing and base64 previews of
the original, heatmap and mask (up to 1024 pixels on the longest side).
The `ensemble` field is null for individual reviews. For combined reviews
it includes the board and solder layers, board weight, shared pixel count
and a PNG of the original mask intersection. Each layer contains its own
model ID, scores, references, timing, heatmap and mask. The original image
is shared. See [fusion and evaluation](screening.md#v2-and-v4-ensemble).
The response uses `Cache-Control: no-store`. There is no saved scan or
classification. Low-detail photos return 422 `unusable_photo`. Missing or
corrupt weights return 503 `screening_unavailable`. Inspecting supported
boards is independent of the screening artifact.

## Upload documents and ask questions

Follow the [M4 setup](rag.md) for the RAG dependencies, local embeddings, and
Ollama. The API reuses the M4 retrieval, reranking, and Ollama settings. Its
catalog starts in PostgreSQL and its embedded index defaults to
`API_QDRANT_PATH=./artifacts/m5/qdrant`. Upload the PDFs you want available
through the API, including PDFs previously indexed through the M4 CLI.

1. Send a text PDF to `POST /api/v1/documents` with multipart fields `file`,
   `provenance`, and `source_kind` (`technical` or `synthetic`). A duplicate
   file hash returns the existing entry with HTTP 200.
2. Call `POST /api/v1/copilot/chat` with `{"question":"…"}`. Optional
   `inspection_id` supplies saved observations and `document_ids` restricts
   retrieval to specific active PDFs. Set `source_kind` to `synthetic` to
   search the demonstration corpus. Successful answers preserve exact excerpts,
   document names, physical PDF page numbers, and chunk IDs.
3. Use `GET /api/v1/documents` to list active documents. Use
   `DELETE /api/v1/documents/{id}` to remove both the catalog entry and the
   indexed chunks. Retry deletion after a temporary storage failure. Existing
   reports retain the citation snapshots they had when generated.

The default API search applies `RAG_MIN_SCORE` to dense matches. When that
search yields no passages, it ranks up to 20 candidates from the same document
scope using dense and lexical signals. It selects from a bounded sentence
shortlist, skips dotted table-of-contents entries, and checks both question
overlap and an exact answer span before releasing a citation. The overlap
check handles common French question words and regular plurals. Fallback
questions that explicitly request percentages or milliseconds require a
value with the corresponding unit in the verified span. The verification
prompt uses `RAG_VERIFIER_MODEL` when configured and the active Ollama model
otherwise. Setting `RAG_RERANK_POOL` selects the explicit reranking profile
instead.

The API also reads the layout of retrieved pages from the stored PDF. On
pages with a recognized contents heading and at least three consecutive
titles with aligned, nondecreasing page numbers, it excludes those rows from
answer evidence even when they lack dots. Contiguous body text from the same
page remains available, with the original page and chunk identifiers. This
check works with existing API uploads and their current index.

## Operational scope

- Use a single API process with the embedded Qdrant index. The API admits one
  vision operation and one RAG operation at a time. A busy component returns
  HTTP 503 so callers can retry. Inspection-only reports remain available
  during Ollama outages.
- Store `UPLOAD_DIR`, `API_QDRANT_PATH`, and PostgreSQL data together when
  backing up the application. If the embedding or chunk configuration changes,
  remove and upload the affected PDFs again so they enter the active collection.
- The API checks upload byte limits, decoded file content, filenames, and
  image pixel limits. PDF ingestion retains the M4 parser's page, text and
  chunk limits. Plan authentication, endpoint and document authorization,
  transport security, and deployment resource limits before any public use.
- For the database integration test, apply the SQL to a separate local
  PostgreSQL database ending in `_test`, set its `POSTGRES_*` variables in the
  test process, set `INSPECTAI_TEST_POSTGRES=1`, and run `python -m pytest`.
