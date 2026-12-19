# M2: feature baseline and PatchCore

See [automatic PCB selection](boards.md) to combine the lighting-normalized
PCB1 model with the separately calibrated PCB2, PCB3 and PCB4 models.

## Lighting-normalized pcb1 PatchCore

The `pcb1-v2` profile uses the v1 board geometry below. After alignment it
computes each RGB channel's mean and standard deviation on the board face
alone. It subtracts that mean, multiplies by `50 / max(std, 16)`, adds 145
and clips to the 8-bit range. The connector receives the same correction.
The exterior is then reset to neutral gray. This reduces global light and
color differences. It can also attenuate board-wide discoloration. Glare,
lost detail and shadows remain possible causes of false alarms. The initial
blue-board detector still needs a usable exposure.

Fitting adds one simulated camera view of each normal training image before
registration. The simulation uses area downsampling (0.34–0.90 scale),
gamma (0.85–1.25), contrast (0.88–1.12), exposure (0.65–1.05), per-channel
gain (0.94–1.06) and JPEG quality 68–96. The random stream for each image
uses the configured seed and the first 64 bits of its file digest. The
recipe is saved in model metadata. Only the original 181 validation images
set thresholds. Test photos, masks and user uploads are excluded from fitting
and calibration. The original images on disk stay unchanged.

Use the same ML dependencies as v1. To repeat the fit and checks in PowerShell
from the repository root, use a fresh output directory. The paired comparison
also requires the original aligned v1 model.

```powershell
$py = '.\.venv\Scripts\python.exe'
$dataArgs = @('--root','data/raw/VisA','--manifest','artifacts/m1/pcb1_manifest.json','--device','auto')
$run = "artifacts/pcb1-aligned/repeat-v2-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m inspectai_ml.model_cli fit @dataArgs --algorithm patchcore --weights artifacts/m2/dependencies/resnet18-f37072fd.pth --preprocessing pcb1-v2 --output "$run/model"
& $py -m inspectai_ml.model_cli evaluate @dataArgs --model "$run/model" --tracking-root "$run/mlflow" --output "$run/eval"
& $py scripts/check_pcb1_camera.py @dataArgs --baseline artifacts/pcb1-aligned/v1 --candidate "$run/model" --output "$run/camera.json"
```

Append `--photo path/to/photo.jpg` once per optional unlabeled image. The
report stores their scores by digest separately from labeled performance.
The original experiment used `ML_ARTIFACT_DIR=./artifacts/pcb1-aligned/v2`.
Set this variable to the fitted directory and restart the API to change
versions. See [camera checks and limitations](evaluation.md#camera-variation-follow-up).

## Aligned pcb1 PatchCore

The follow-up profile `pcb1-v1` uses the existing M1 manifest, ResNet-18
weights and OpenCV from the ML lock. No new downloads or labels are needed.
Use a clear front view of one blue VisA pcb1 module with its entire connector
visible. Avoid blue backgrounds, heavy glare, occlusion and steep angles.

OpenCV segments blue solder mask in HSV, closes gaps and fits a quadrilateral
to the outline. A rotated rectangle can recover an obscured corner. Checks on
geometry, the transducer positions and the central component resolve orientation.
The perspective transform places the four pins at the bottom of a 256 × 256
frame. Threefold supersampling followed by area resizing reduces mesh aliasing.
The exterior is neutral gray. A per-row color comparison suppresses similar
background pixels inside the header window. That window includes the space
between pins to retain evidence of bent or missing pins. Visible texture
there can still affect scores. Small features outside the estimated outline
may be missed. A photo that fails registration receives no classification.

The memory bank and nearest-neighbor scoring use 800 of 1,024 patch centres
per image. The 0.001 coreset retained 578 vectors. The inverse projection
restores scores to source coordinates and zeroes the exterior before pixel
calibration and thresholding. The heatmap and overlay preserve the original
scene outside the footprint. Local exports include the footprint in `region.png`.

After the dependency setup below, run from the repository root with fresh
output directories. The original full-image model remains usable.

```powershell
$py = '.\.venv\Scripts\python.exe'
$dataArgs = @('--root','data/raw/VisA','--manifest','artifacts/m1/pcb1_manifest.json','--device','auto')
$run = "artifacts/pcb1-aligned/repeat-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -m inspectai_ml.model_cli fit @dataArgs --algorithm patchcore --weights artifacts/m2/dependencies/resnet18-f37072fd.pth --preprocessing pcb1-v1 --output "$run/model"
& $py -m inspectai_ml.model_cli evaluate @dataArgs --model "$run/model" --tracking-root "$run/mlflow" --output "$run/eval"
& $py scripts/check_pcb1_background.py @dataArgs --baseline artifacts/m2/patchcore-v1 --aligned "$run/model" --output "$run/background.json"
& $py -m inspectai_ml.model_cli predict --model "$run/model" --image data/raw/VisA/pcb1/Data/Images/Normal/0000.JPG --output "$run/example"
```

The recorded model is in `artifacts/pcb1-aligned/v1`. Set `ML_ARTIFACT_DIR`
to the chosen model directory in the root `.env` and restart the API.
For a reproduction run use the actual path printed by the fit command.
See [measured results](evaluation.md#aligned-patchcore-follow-up).

## Current status and acceptance

M2 completed on 2026-12-13. The feature-distance baseline and Anomalib PatchCore
were fitted on the RTX 3050 and produced scores and source-resolution maps,
masks and overlays on unseen pcb1 images. EfficientAD, comparative evaluation,
AUROC/AUPRO reporting and MLflow are scheduled for M3.

## Dependencies and explicit weight acquisition

The installed stack on Windows x64 uses Python 3.11.9:

- Anomalib 2.9.1, using its low-level `PatchcoreModel` implementation.
- PyTorch 2.10.0 and torchvision 0.25.0.
- timm 1.0.32 for the frozen ResNet-18 feature extractor.
- Existing NumPy/Pillow dataset preparation and Anomalib's remaining dependencies.

PyTorch 2.10.0+cu126 detected the RTX 3050 and executed CUDA matrix multiplication.
The card has 8 GiB VRAM and uses driver 617.14. The matching torchvision build is
0.25.0+cu126. Both wheel hashes matched the official PyTorch index.

The user approved downloading ResNet-18 IMAGENET1K_V1 weights. The downloaded
46,830,571-byte file is `artifacts/m2/dependencies/resnet18-f37072fd.pth`:

```text
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
```

The source is the official PyTorch model URL:
https://download.pytorch.org/models/resnet18-f37072fd.pth.
The public filename carries the hash prefix; the full locally measured hash is
pinned by this implementation. Fitting takes an explicit local weights path and
checks that hash. Model constructors use `pre_trained=False` before loading
these tensors, so neither fitting nor artifact inference silently downloads
weights from timm/Hugging Face.

With the verified wheels in `artifacts/m2/dependencies`, install the ML stack from
the repository root. For a fresh virtual environment, first follow the README
to install `requirements-dev.lock`.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -e '.[ml]' 'artifacts/m2/dependencies/torch-2.10.0+cu126-cp311-cp311-win_amd64.whl' 'artifacts/m2/dependencies/torchvision-0.25.0+cu126-cp311-cp311-win_amd64.whl'
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pip check
```

The PyTorch wheel is 2,589,850,483 bytes, SHA-256:

```text
4749cd32e32ed55179ff2ff0407e0ae5077fe4d332bfa49258f4578d09eccb40
```

The matching torchvision wheel is 8,528,452 bytes, SHA-256:

```text
3476ee36355960b9559beee84491b8bd3d062e63ef612dd84a54b3c127eaa5d8
```

The wheel hashes come from the official index. Compare them with
`Get-FileHash -Algorithm SHA256 -LiteralPath <wheel-path>` before installation.
`requirements-ml.lock` records the 56 additional installed package versions.
The two PyTorch builds are selected by the local wheel paths. FrEIA builds from
its Python source distribution, so this installation requires allowing that
distribution in pip.

A CPU wheel configuration can be selected instead, using the official index:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -e '.[ml]'
```

CPU execution was tested with the installed CUDA-enabled wheel. The separate
CPU-only wheel installation remains unverified.

## Data boundaries and preprocessing

Fitting reads the validated M1 manifest and reconstructs its official labels and
seeded split. Fingerprint, source revision, sample uniqueness, counts and derived
assignments must match the documented protocol. Current image bytes are checked
against the manifest before being consumed.

- Fit: all 723 training normals.
- Calibrate: all 181 validation normals.
- Test: the 200 official held-out images; never used in fitting or calibration.

Only selected training/calibration images are read during fitting; masks and test
image bytes are not read. No automatic Anomalib validation split or supervised
F1 threshold selection is used.

M2 uses M1's full-image RGB stretch resize, default 256 x 256, and adds ImageNet
channel normalization with mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`. The classifier's usual center crop is deliberately omitted
to retain the whole board. Training, calibration and inference share these exact
transforms. Square resizing and small-defect resolution remain limitations; no
resolution was selected using test performance.

## Models and configuration

Both methods use frozen ResNet-18 features from `layer2` and `layer3`. Loading
the local torchvision state into timm checks all expected feature tensors.
No backbone optimization or gradient training is performed.

`feature_distance` is a simple spatial feature-mean baseline: accumulate the mean
pooled multiscale feature vector at each grid location, then use L2 distance
from that prototype. The maximum grid distance is its image score. It is
sensitive to normal pose/alignment variation and is not a PaDiM implementation.

`patchcore` delegates feature pooling/embedding generation, k-center-greedy
coreset selection, nearest-neighbor distances, weighted image score and smoothed
anomaly maps to Anomalib. The initial coreset ratio is 0.001 and the score uses
nine support neighbors. The verified run retained 740 coreset vectors with 384
features each from the 740,352 training patches at 256 x 256.

The small ResNet-18 backbone and coreset are explicit resource choices for the
available workstation. They do not reproduce the default wide-ResNet benchmark
configuration or imply equivalent accuracy. Seed 42, stable image ordering,
frozen backbone state, deterministic PyTorch settings and package versions are
recorded for reproduction. Cross-hardware bitwise equivalence is not promised.

## Threshold calibration

For each model, image scores and the maximum source-resolution anomaly-map value
are collected from the 181 normal validation images. For target alpha 0.05,
choose order statistic `ceil((181 + 1) * (1 - 0.05)) = 173`. A score strictly
greater than the threshold is anomalous; ties remain normal.

- The image threshold calibrates image-level normal false alarms.
- The pixel threshold calibrates whether **any** pixel is flagged within a normal
  image, using each validation image's map maximum. It is not a per-pixel FPR.

The finite-sample false-alarm interpretation assumes exchangeable calibration
and future normal samples. Distribution shift, correlated boards or acquisition
changes can invalidate that assumption. This protocol does not estimate recall
on anomalies and does not optimize F1. No anomaly score is a probability.

## Fit and infer

From the repository root, use new output directories when reproducing the fit:

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli fit --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest.json --weights artifacts/m2/dependencies/resnet18-f37072fd.pth --algorithm feature_distance --device auto --output artifacts/m2/baseline-review
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli fit --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest.json --weights artifacts/m2/dependencies/resnet18-f37072fd.pth --algorithm patchcore --device auto --output artifacts/m2/patchcore-review
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli predict --model artifacts/m2/patchcore-review --image data/raw/VisA/pcb1/Data/Images/Anomaly/000.JPG --output artifacts/m2/predictions/patchcore-review-000 --device auto
```

Use `--device cpu` for an explicit CPU run; `--device cuda` fails when CUDA is
unavailable. Defaults: image size 256, batch size 8, four CPU threads, seed 42,
coreset ratio 0.001, nine neighbors, alpha 0.05. Choose a new version directory
for every fit and a new prediction directory for every inference export.

Fitting writes tensor-only `model.pt`, per-image `calibration.json`, and a final
`metadata.json` completion marker. Metadata records preprocessing, configuration,
training/validation identities, dataset fingerprint, weights/checkpoint hashes,
calibration evidence, hardware, versions, timing and CUDA allocation when used.
The model ID binds checkpoint, configuration, dataset and calibration. Partial
runs without completed metadata are not accepted by the inference loader.

Inference loads the frozen backbone and fitted state from the checkpoint using
`torch.load(..., weights_only=True)`. No training code or original pretrained
weight file is needed for inference. Each prediction exports:

- `prediction.json`: score, thresholds, classification, model identity, source
  checksum, source dimensions and measured end-to-end inference latency.
- `anomaly_map.npy`: float32 raw distances, with pickle disabled.
- `mask.png`: source-resolution binary threshold mask.
- `heatmap.png` and `overlay.png`: source-resolution visualizations on a fixed
  validation-derived display scale of zero through twice the pixel threshold.

Display intensity is not a probability. Image classification and pixel masks
use distinct calibrated thresholds and need not agree on whether any pixels
are flagged. Outputs make no defect-type, severity or root-cause claims.
Latency excludes loading a model and writing output files; formal benchmarking
and model comparisons remain in M3.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The full suite passed 120 tests with no skips. It includes actual Anomalib tensor
operations, the legacy torchvision checkpoint regression, checkpoint round trips,
artifact integrity, output geometry, calibration and dataset boundaries. Ruff
linting and formatting passed, and pip found no broken requirements.

Both CUDA fits used all 723 training normals and all 181 separate validation
normals. Recomputing the thresholds from the saved calibration scores reproduced
the artifact values. For each model, 8 of 181 validation image scores and 8 of
181 validation map maxima exceeded their respective thresholds.

| Model | ID | Image threshold | Pixel threshold | Fit / calibration | Peak CUDA allocation |
| --- | --- | ---: | ---: | --- | ---: |
| Feature distance | `415909ab70f89147` | 3.403499 | 3.381984 | 27.65 s / 6.35 s | 95.3 MiB |
| PatchCore | `442f0a8bf132a51a` | 1.994199 | 2.028486 | 25.48 s / 4.38 s | 3015.4 MiB |

These timings are from one run per model and include data loading. CUDA allocation
is PyTorch's peak allocated tensor memory during fit and calibration.

The smoke check used the first held-out image by path in each class, selected
before prediction. Both saved models returned the same classification on CPU
and CUDA. The table shows the CUDA outputs.

| Model | Held-out normal `0011.JPG` | Held-out anomaly `000.JPG` |
| --- | --- | --- |
| Feature distance | Normal, score 1.682521 | Anomalous, score 3.463577 |
| PatchCore | Normal, score 1.856888 | Anomalous, score 2.081220 |

The exported maps and masks are 1404 × 1070. Binary masks matched the saved
raw map thresholds exactly. CPU and CUDA produced slightly different scores
and mask pixel counts. The two examples verify inference and exports. Full-set
performance and localization metrics are deferred to M3.

The fitted artifacts are in `artifacts/m2/baseline-v1` and
`artifacts/m2/patchcore-v1`. See `artifacts/m2/m2_audit.json` for the smoke-check
records and `artifacts/m2/predictions/` for the output images.

References consulted: [Anomalib PatchCore](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html),
[PyTorch ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html),
[PyTorch installation](https://pytorch.org/get-started/locally/), and the pinned
Anomalib 2.9.1 wheel's actual implementation and metadata.
