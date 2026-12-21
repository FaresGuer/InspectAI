# M6 frontend

The React and TypeScript app lives in `frontend/`. It uses Vite, Tailwind CSS,
and local shadcn-style components. The development server forwards `/api`
requests and inspection images to the local FastAPI process.

## Run locally

Use Node.js 22.13 or newer on the 22.x line and install the frontend packages
from the committed lockfile. Start the configured API in a separate terminal
from the repository root after completing the [database and backend setup](backend.md).

```powershell
.\.venv\Scripts\python.exe -m inspectai_backend
```

From the repository root in a second terminal, run the frontend.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The development proxy
defaults to `http://127.0.0.1:8000`. For another API port, set
`INSPECTAI_API_TARGET` in `frontend/.env.local` or in the shell before
starting Vite. On other platforms, run the same commands with `npm`.

## Workflows

- **Dashboard** shows lifetime counts, observed anomaly rate, average
  inference latency and seven UTC days of inspection activity from
  PostgreSQL. Recent inspections link to their saved evidence.
- **New Inspection** accepts JPEG and PNG images. It reads supported views
  from the API. In [automatic mode](boards.md) the result and history show
  the selected view. An unmatched or ambiguous upload stays on the form
  with a temporary combined heatmap and retake guidance. Results include the
  original, heatmap, mask, adjustable overlay, decision thresholds and
  measured inference latency. Generate a saved inspection report and
  optionally ask a document question with it. Anomalous results include
  guidance to review the image for capture or board differences.
- **Agreement** shows where the two models independently exceeded their
  pixel thresholds. **Compare model results** switches layers locally.
  **Advanced options** includes strict PatchCore, combined review and both
  [individual detectors](screening.md). The temporary result includes a heatmap,
  overlay and mask, with no verdict, report or saved history. V4 solder
  results identify the full-frame or tiled input and warn about background
  suppression when that variant is selected.
- **Inspection History** lists saved scans by creation time and opens the
  latest persisted report alongside each scan.
- **AI Copilot** scopes questions to a source type and optionally a document
  and inspection. Expand a citation to see its physical page, exact excerpt
  and provenance. The interface displays abstentions and inspection
  observations separately. Each request carries the current question and scope.
- **Knowledge Base** accepts PDFs with provenance, shows indexing progress and
  the indexed catalog, and confirms removal. Demonstration PDFs carry a
  visible source label.
- **Model Performance** reads active models and thresholds from the API.
  It separates recorded results by PCB view from the PCB1 model comparison.
  The table reports the evaluation
  hardware and dataset separately from current workspace outcomes.

## Verify

```powershell
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend test
npm.cmd --prefix frontend exec playwright install chromium
npm.cmd --prefix frontend run test:e2e
```

Set `PLAYWRIGHT_CHANNEL=msedge` to use an installed Microsoft Edge instead of
downloading Chromium. The standard browser tests use fixture API responses.
To run the live checks, point `INSPECTAI_API_TARGET` at an isolated API with
PostgreSQL, the local model artifacts and Ollama ready. Set `INSPECTAI_LIVE=1`
and `INSPECTAI_TEST_IMAGE` to an absolute path to a real PCB image. The live
test uploads the image and saves a report to that instance.

To check both temporary reviews without saving an inspection, use the
following filter with the live variables above. Set the model IDs from
your local all-view metadata. The IDs below refer to the recorded runs.

```powershell
$env:INSPECTAI_TEST_SCREENING_ID='1c508b270c9747df'
$env:INSPECTAI_TEST_SOLDER_ID='ae43574d0c5bea55'
$env:INSPECTAI_TEST_ENSEMBLE_ID='bb3efc3f7043139c'
$env:INSPECTAI_TEST_V4='1'
npm.cmd --prefix frontend run test:e2e -- e2e/live.spec.ts -g "real temporary visual review"
```

For the optional live document and copilot check, set `INSPECTAI_TEST_PDF` to
a fresh PDF fixture with the sentence “The test connector used for the bench
continuity test is J17.” The test indexes it as a demonstration, expands the
citation and removes the fixture once the workflow passes.
