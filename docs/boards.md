# Automatic selection for four VisA PCB views

Upload one clear, straight-on JPEG or PNG, with all edges and connectors
visible. The app checks the layout, selects one PatchCore model, then
highlights visual differences from that model's normal examples. The four
views cover the ultrasonic module's front and back, an optical sensor board
and a USB module. These names describe the VisA layouts. Other products with
the same function or connector may have different layouts.

## Results from the December 2026 experiments

The router selected the correct view for all 802 official test images,
including the 400 anomalies. None were rejected. End-to-end visual decisions
were correct for 734/802 (91.5%). Of 400 anomalous images, 360 were flagged
and 40 were missed. Of 402 normal images, 28 triggered false alarms.
The median CUDA time was 45.09 ms and p95 was 61.09 ms across the 802
predictions, including decoding and identification. These timings exclude
loading the models, HTTP, upload validation, file export and database writes.

As a separate rejection check, the CPU selector rejected 40/40 non-PCB
photos. The check took the first five normal test rows in original CSV
order for each of the eight non-PCB categories in the pinned upstream
`1cls.csv`. It decoded those archive members in memory and passed each
RGB image to `BoardRouter.identify`. The outcomes are in
`artifacts/boards/controls.json`. These unrelated objects do not measure
how often a visually similar, unsupported PCB is accepted.

| View | Profile | Fit normals | Validation normals | Test images | Detected / anomalies | False alarms / normals | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultrasonic front | pcb1-v2 | 723 | 181 | 200 | 93/100 | 8/100 | 92.5% |
| Ultrasonic back | pcb2-v1 | 720 | 181 | 200 | 85/100 | 5/100 | 90.0% |
| Optical sensor | pcb3-v1 | 724 | 181 | 201 | 84/100 | 9/101 | 87.6% |
| USB module | pcb4-v1 | 723 | 181 | 201 | 98/100 | 6/101 | 96.0% |

Individual model evaluations follow the [M3 protocol](evaluation.md).
Latency here measures each model in isolation on validation images.

| Profile | Model ID | Image AUROC | Image F1 | Pixel AUROC | AUPRO@30% | CUDA p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pcb1-v2 | `c5e4bbfff4d81ce6` | 0.9757 | 0.9254 | 0.9938 | 0.9079 | 42.45 ms |
| pcb2-v1 | `f7bce1e58bade749` | 0.9468 | 0.8947 | 0.9838 | 0.9144 | 37.94 ms |
| pcb3-v1 | `03b0125e1a03b9b1` | 0.9567 | 0.8705 | 0.9665 | 0.9157 | 33.46 ms |
| pcb4-v1 | `a954bfc1f72ca70d` | 0.9850 | 0.9608 | 0.9752 | 0.8897 | 40.51 ms |

The recorded reports live in `artifacts/pcb1-aligned/eval-v2` and
`artifacts/boards/eval-pcb{2,3,4}`. Each includes `metrics.json` with memory
measurements, `predictions.json` and `mlflow_run_id.txt`. The separate
`artifacts/boards/routing.json` groups automatic selections and decisions by
actual view. These local outputs and trained weights are excluded from Git.

## How the selector works

PCB1 uses the existing [blue module geometry](models.md#aligned-pcb1-patchcore)
and the v2 lighting transform. PCB2–4 use ORB features from one pinned
training normal per view. Each reference uses only points inside the defined
board and connector windows. A SHA-256 check ensures the reference belongs
to the normal training partition. The descriptor tensors travel with the
memory bank in the checkpoint.

On upload the router extracts features once and tests all views independently.
For PCB2–4 a match needs at least 14 geometrically consistent points, at least
half of the filtered matches, and support spanning at least 10% of the
reference rectangle. The projected board must fit inside the photo and cover
at least 6% of it. The transform accounts for rotation, translation and scale.
The matched view is aligned to 256 × 256, lighting-normalized and masked.
Each model has its own image and pixel thresholds from validation normals.
The router never chooses a model by the lowest anomaly score.

Zero or multiple matches produce HTTP 422 `unsupported_board` without a
saved inspection. A damaged, cropped or poorly lit supported board can also
fail registration. A similar-looking unknown board could match. The test
set measures performance under VisA capture conditions only. The user's
three external photos remain unlabeled and were excluded from fitting,
calibration and accuracy calculations. A heatmap represents visual feature
distances. It cannot establish electrical function or temperature.

## Reproduce from the local archive

Use the [M1 archive and PCB1 manifest](dataset.md), the [M2 environment and
local ResNet-18 weights](models.md), and the [M3 dependencies](evaluation.md).
The following PowerShell commands run from the repository root. The original
PCB1 v2 artifact can be reused. To reproduce it at the indicated path, run
the first fit only when that path is absent. For repeated experiments,
choose new output directories. Keep the original dataset untouched.

```powershell
$py = '.\.venv\Scripts\python.exe'
$weights = 'artifacts/m2/dependencies/resnet18-f37072fd.pth'
$primary = 'artifacts/pcb1-aligned/v2'
$manifest = 'artifacts/m1/pcb1_manifest.json'
$extra = 'data/raw/VisA-extra'
$models = 'artifacts/boards'
if (-not (Test-Path $primary)) {
    & $py -m inspectai_ml.model_cli fit --root data/raw/VisA --manifest $manifest --algorithm patchcore --weights $weights --preprocessing pcb1-v2 --output $primary
    if ($LASTEXITCODE) { throw 'PCB1 fit failed' }
}
& $py -m inspectai_ml.cli extract --archive data/downloads/VisA_20220922.tar --root $extra --categories pcb2 pcb3 pcb4
if ($LASTEXITCODE) { throw 'Extraction failed' }
foreach ($view in 'pcb2','pcb3','pcb4') {
    $dataArgs = @('--root', $extra, '--manifest', "$models/$view.json")
    & $py -m inspectai_ml.cli prepare @dataArgs --category $view --seed 42 --validation-fraction 0.2
    if ($LASTEXITCODE) { throw "Manifest failed for $view" }
    & $py -m inspectai_ml.model_cli fit @dataArgs --algorithm patchcore --weights $weights --preprocessing "$view-v1" --output "$models/$view" --device auto
    if ($LASTEXITCODE) { throw "Fit failed for $view" }
    & $py -m inspectai_ml.model_cli evaluate @dataArgs --model "$models/$view" --tracking-root "$models/mlflow" --output "$models/eval-$view" --device auto
    if ($LASTEXITCODE) { throw "Evaluation failed for $view" }
}
& $py scripts/check_board_routing.py --primary $primary --primary-manifest $manifest --primary-root data/raw/VisA --models $models --root $extra --device auto --output "$models/routing.json"
```

If the extra files are already extracted, reuse the root and skip extraction.
The run validated 3,312 additional photos and 300 masks from the original
archive. The pinned one-class CSV subsets preserve official test membership.
The routing check verifies model and manifest identities, checks for identical
decoded pixel hashes across partitions, and verifies each test file before
passing its image to the router. No test labels enter model selection.

## Enable the app

Apply the [existing database upgrade](backend.md) and configure the following
in the local `.env`. Restart the API and open [New Inspection](http://127.0.0.1:5173/new-inspection).

```dotenv
ML_ARTIFACT_DIR=./artifacts/pcb1-aligned/v2
ML_BOARD_MODELS_DIR=./artifacts/boards
ML_DEVICE=auto
```

Check `GET /api/v1/models` for four IDs. Unset `ML_BOARD_MODELS_DIR` to
return to a single model. To run the CPU integration check, point the
PostgreSQL settings at a migrated, isolated loopback database whose name
ends in `_test`. The check writes four test inspections there.

```powershell
$env:INSPECTAI_TEST_POSTGRES = '1'
$env:INSPECTAI_TEST_BOARDS = '1'
.\.venv\Scripts\python.exe -m pytest -q backend/tests/test_m5.py::test_board_uploads_cpu
```
