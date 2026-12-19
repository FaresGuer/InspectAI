# M1: Amazon VisA pcb1 preparation

## Source, release and attribution

Use the original Amazon Science [VisA release](https://github.com/amazon-science/spot-diff),
`VisA_20220922.tar`. The official archive is 1,929,840,640 bytes, approximately
1.80 GiB. The default command extracts only pcb1. No model weights are required.
The [additional PCB views](boards.md) use the same archive, separate pinned
subsets of the official CSV, a separate extraction root and one manifest per
view. Keep the CSV files in LF format to preserve their checksums.

Dataset attribution: Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and
Onkar Dabeer, *SPot-the-Difference Self-Supervised Pre-training for Anomaly
Detection and Segmentation*, ECCV 2022. Dataset license:
[CC BY 4.0](https://github.com/amazon-science/spot-diff/blob/main/LICENSE-DATASET).
The upstream repository code has a separate Apache 2.0 license.

The bundled pcb1 subset of the official one-class CSV is pinned to upstream
commit `2a692ab575001cbde74d402d897a7286086c6199`. The original CSV URL and SHA-256,
derived pcb1 CSV SHA-256, archive URL/size/ETag and license provenance are in
`ml/src/inspectai_ml/resources/provenance.json`. The dataset license accompanies
the bundled metadata. The image archive itself is excluded from Git.

## Setup and manual import

Run from the repository root using Python 3.11:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

The dependency snapshot includes the `data`, `dev` and `notebooks` extras.
`data` requires NumPy and Pillow. Notebook execution additionally uses nbformat,
nbclient and ipykernel. PyTorch and Anomalib are deferred to M2; no GPU is needed.
To intentionally resolve new versions rather than reproduce the snapshot, use
`pip install -e '.[data,dev,notebooks]'`, run the checks, and regenerate the
snapshot as described in [development.md](development.md).

The manual workflow accepts the untouched archive in any local directory,
including Downloads. It is read in place without moving or modifying it:

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.cli extract --archive "$env:USERPROFILE\Downloads\VisA_20220922.tar" --root data/raw/VisA
```

Alternatively, point `prepare` directly at an existing original-layout dataset
root. No copying is required. The expected layout is:

```text
VisA/                          # --root points here
  pcb1/Data/Images/Normal/*.JPG
  pcb1/Data/Images/Anomaly/*.JPG
  pcb1/Data/Masks/Anomaly/*.png
```

The reorganized MVTec-style `train/good`, `test/bad` layout is not accepted;
the official CSV references the original release. Other categories need not be
present and are never loaded by the pcb1 tooling.

## Optional download and safe extraction

Large downloads require explicit user permission. The downloader makes no
network requests unless the opt-in flag is supplied:

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.cli download --archive data/downloads/VisA_20220922.tar --allow-download
.\.venv\Scripts\python.exe -m inspectai_ml.cli extract --archive data/downloads/VisA_20220922.tar --root data/raw/VisA
```

The official S3 archive supports ranges. Four bounded 4 MiB requests run at a
time, with retries for connection failures. Each response must match the pinned
release ETag and requested byte range. The client records a local SHA-256 and
source URL in a sidecar. The ETag is a multipart S3 identifier, **not** an
upstream SHA-256. No publisher SHA-256 was supplied by the consulted source, so
the local digest supports later reproducibility rather than proving authenticity.
TLS verification remains enabled.

Downloads use `.part` files; extraction uses a `.partial` directory. Existing
archives, partials, provenance files and destination directories are preserved
rather than overwritten. Failed or interrupted operations retain partial data
for inspection. Download resume is not implemented; choose a new destination
or explicitly manage the partial files before retrying. Because downloads write
ranges at offsets, a partial file's logical size is not its completion status.
Only a completed operation publishes the final archive filename.

Extraction writes only the 1,104 images and 100 anomaly masks referenced by the
pinned pcb1 CSV. It rejects traversal, escaping paths, links, duplicate members,
oversized members and missing expected files. It never calls `extractall`.
Other categories and unused annotation files remain in the archive. Budget space
for the archive, extracted pcb1 data and generated experiment artifacts.

## Validation and manifest generation

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.cli prepare --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest.json --seed 42 --validation-fraction 0.2
```

`--root` can instead point at a manually extracted original dataset. The CLI
always uses the bundled official CSV and validates every referenced file. A
manifest is written only after all checks pass and must live outside the raw
dataset root. Existing manifests are preserved; select another filename for a
new run. Paths in the manifest are relative to the supplied root, so moving the
dataset does not change sample identities. No source file is rewritten.

Checks include:

- File existence, actual PNG/JPEG contents and full image decode; images are
  limited to 25 million pixels and animated/multiframe inputs are rejected.
- Only normal images in official training; expected label directories and
  corresponding anomaly-mask names; no masks for normal records.
- Integer single-channel anomaly masks with the original image dimensions and
  at least one nonzero pixel. Raw labels are retained in source files.
- Duplicate paths, content appearing in both official train and test, and
  conflicting labels on identical decoded images.
- SHA-256 of source files, masks and decoded RGB pixels. Decoded hashes catch
  exact image copies with different PNG encodings as well as renamed files.

These checks detect exact content duplication, not perceptual near-duplicates
or shared physical boards. The official release does not provide board-group
identifiers for stronger group separation. Unreferenced extra files are ignored.
Without upstream per-image checksums, decoding and local hashes alone cannot
authenticate every image; obtain raw files from the official source.

The manifest contains pinned source provenance, preprocessing policy, validation
configuration, partition counts, source dimensions, content/file hashes and a
dataset fingerprint. Its fingerprint covers the ordered sample records and
assignments; preprocessing and validation configuration are recorded separately.
It contains no measured anomaly scores or model performance metrics.

## Holdout and validation protocol

The official pcb1 one-class CSV contains:

| Official assignment | Images |
| --- | ---: |
| Training, normal | 904 |
| Test, normal | 100 |
| Test, anomalous | 100 |

The 200 test images remain assigned to test. Validation is derived exclusively
from normal official training images. For seed 42 and fraction 0.2:

1. Group normal training images by decoded RGB content hash.
2. Rank distinct content groups by SHA-256 of `seed:content_hash`.
3. Assign the first `ceil(number_of_groups * fraction)` groups to validation,
   retaining at least one training group.
4. Keep remaining training groups for fitting. Preserve every test record.

Assignments are independent of CSV order and filesystem iteration. Identical
training content stays together. The fraction applies to distinct content groups;
with duplicates, the image fraction can differ. With 904 distinct training images,
the derived counts are 723 training and 181 validation. These counts were
confirmed in the actual-data audit on 2026-12-10.

Validation contains no known anomalies. Later milestones can calibrate a
predeclared false-positive target using these normal validation scores, but
cannot select a supervised F1-optimal threshold or estimate anomaly sensitivity
from this partition alone. Thresholds, model selection and preprocessing tuning
must never use test labels or test performance. No threshold is fitted in M1.

## Preprocessing contract

`inspectai_ml.preprocessing.preprocess` reads one image and optional raw mask:

- Explicit RGB conversion, preserving source raster orientation.
- Default target `(height, width) = (256, 256)`; configurable dimensions from
  1 to 4096. Resizing stretches to the target aspect ratio.
- Bilinear image resize, float32 division by 255, contiguous CHW RGB in [0, 1].
- Mask labels greater than zero become anomaly; nearest-neighbor resize gives a
  uint8 HW mask with values 0/1. Normal images receive zero masks.
- No crop, augmentation, EXIF rotation, fitted statistics or model-specific
  normalization. No source file writes.

Small defects may disappear during downsampling. Original masks remain the
reference for future source-resolution evaluation. M2 must document any
model-specific transforms and apply them consistently without test-set tuning.
Anomaly scores will not be treated as calibrated probabilities.

## Exploration notebook

Open `notebooks/01_visa_pcb1_exploration.ipynb` in VS Code with the project venv,
or execute it reproducibly from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/run_notebook.py --root data/raw/VisA --output artifacts/m1/pcb1_executed.ipynb
```

The runner creates a temporary kernel specification for its exact interpreter,
stops the kernel, and removes the temporary specification afterward. It does not
install a global Jupyter kernel or alter the source notebook. It refuses existing
output files and outputs inside the raw dataset root.

The notebook validates the dataset, summarizes dimensions and partitions,
displays normal images and annotated anomalies, inspects raw mask labels, and
checks preprocessing for all images. Overlays are clearly identified as ground
truth, not predictions. M1 test-image inspection is limited to data integrity
and documented descriptive exploration; test data remains unavailable for
training, threshold calibration or choosing model settings.

## Automated checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

Unit fixtures are tiny generated images labeled as synthetic test data. They
exercise corruption, path and archive attacks, byte-range download validation,
split leakage, repeated content, mask geometry, preprocessing, CLI failures and
the isolated notebook kernel. They are distinct from the real dataset audit and
do not demonstrate model performance. Actual milestone results and unresolved
limitations belong in [roadmap.md](roadmap.md).

## Actual pcb1 audit: 2026-12-10

M1 acceptance criteria are satisfied. The manually downloaded archive at
`data/downloads/VisA_20220922.tar` matched the pinned release size. Only pcb1 was
extracted into `data/raw/VisA`; the archive and interrupted download files were
preserved.

| Observation | Actual result |
| --- | --- |
| Archive bytes | 1,929,840,640 |
| Validated images / anomaly masks | 1,104 / 100 |
| Source image dimensions, width x height | 1404 x 1070 for every image |
| Unique decoded RGB images | 1,104 |
| Derived normal training / validation | 723 / 181 |
| Official test normal / anomalous | 100 / 100, unchanged |
| Exact decoded-content overlap across partitions | None |
| Raw mask label values observed | 0, 1, 2, 3, 4; all nonzero labels map to anomaly |
| Raw anomalous-image annotation coverage, min / median / max | 0.0766% / 0.1982% / 12.7259% |
| Preprocessing and notebook execution | Passed for all 1,104 images |
| Source image/mask hashes after preprocessing | All unchanged |
| Automated tests / lint / formatting / dependency check | 74 passed / passed / passed / passed |

Annotation coverage describes ground-truth mask area, not model performance.
Normal-image previews and three anomaly/mask/annotation-overlay previews were
visually inspected; the displayed masks and overlays align in those examples.
No exact defect type, severity or root cause is inferred from the annotations.

Locally measured archive SHA-256:

```text
2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362
```

Manifest sample/assignment fingerprint (seed 42, validation fraction 0.2):

```text
108e9850ba468e228dbd81cb35b268f948c7bd3d575e6882070e5eb9cec3baaf
```

The standalone manifest and the notebook's independent manifest construction
produced the same fingerprint. Generated local evidence is in `artifacts/m1/`:
`archive_audit.json`, `pcb1_manifest.json`, `pcb1_audit.json`,
`pcb1_executed.ipynb`, `pcb1_normal_preview.png` and
`pcb1_annotation_preview.png`. These outputs are excluded from Git; the source
notebook remains without stored outputs.

The direct notebook run emitted Windows event-loop and kernel TCP-transport
warnings but completed with no cell errors. The automated notebook-kernel smoke
test also passed. Windows/Python 3.11 is verified; other platforms remain
untested. No model was fitted, no thresholds were calibrated and no performance
metrics were produced. M2 remains a separate, explicitly requested milestone.

To reproduce validation and notebook execution using the extracted data while
preserving the existing audit outputs, choose fresh output filenames:

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.cli prepare --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest_review.json --seed 42 --validation-fraction 0.2
.\.venv\Scripts\python.exe scripts/run_notebook.py --root data/raw/VisA --output artifacts/m1/pcb1_executed_review.ipynb
```
