# M3 evaluation and experiment tracking

The [final evaluation report](evaluation_report.md) covers the deployed
four-view configuration, CPU replay, manual review and copilot.

The [Phase 3 screening experiment](screening.md) measures transfer to
entirely withheld PCB designs separately from supported-view results.

The [four-view follow-up](boards.md) reports the additional per-view tests
and the separate evaluation of automatic selection.

M3 fitted EfficientAD-S and evaluated it alongside the previously fitted
feature-distance and PatchCore models on all 200 official VisA pcb1 test
images. PatchCore is the deployment candidate under the documented ranking
rule. EfficientAD-S had the strongest localization metrics on this split.

## Data and scoring protocol

The evaluator checks the model's dataset fingerprint and saved training and
validation identities against the M1 manifest. It checks the SHA-256 of each
test image and each annotated anomaly mask. Raw scores and saved thresholds
determine predictions. The 100 normal and 100 anomalous test images contribute
to the metrics. EfficientAD fitting uses the 723 train normals for optimization,
teacher statistics and map scaling, then the 181 separate validation normals
for thresholds. Test scores never feed these steps.

Image AUROC uses the continuous image scores. Accuracy, precision, recall, F1
and false-positive rate use the saved strict-greater-than image threshold.
The reports include confusion counts and per-image predictions.

Pixel metrics use original 1404 by 1070 maps and masks. Pixel AUROC pools all
foreground and background pixels. AUPRO gives equal weight to each
8-connected ground-truth region, integrates per-region overlap through
background FPR 0.30, and divides the area by 0.30. To bound memory, both pixel
metrics accumulate 65,536 score bins using the monotonic mapping
`score / (score + saved_pixel_threshold)` with a positive minimum scale.
Scores within a bin tie. Pixel AUROC and AUPRO are therefore histogram
approximations, while image metrics use unbinned scores.

Benchmarking uses the first 45 validation paths in sorted order, with five
warm-up images followed by 40 timed single-image predictions. The timed path
includes image decoding, preprocessing, model inference, map resizing and
thresholding. It excludes model loading, export and metric computation.
Peak CUDA memory is PyTorch's allocated tensor peak after warm-up. Process
working set is sampled every 5 ms during inference and includes runtime memory.
The comparison runs each model in its own process on the same GPU. Single-run
latencies can vary with machine load.

## Measured results

The following results are from the RTX 3050 with CUDA 12.6 and PyTorch
2.10.0+cu126. Each run covered all 200 test images and 304 annotated defect regions.

| Model | Image AUROC | Accuracy | Precision | Recall | F1 | Pixel AUROC | AUPRO at 30% FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feature distance | 0.8391 | 68.5% | 77.6% | 52.0% | 0.6228 | 0.9494 | 0.6205 |
| PatchCore | 0.9056 | 82.5% | 93.3% | 70.0% | 0.8000 | 0.9862 | 0.7272 |
| EfficientAD-S | 0.9173 | 79.0% | 87.2% | 68.0% | 0.7640 | 0.9879 | 0.8900 |

| Model | TP / FP / TN / FN | p50 / p95 / p99 (ms) | Peak CUDA allocated (MiB) | Peak process RSS (MiB) |
| --- | --- | --- | ---: | ---: |
| Feature distance | 52 / 15 / 85 / 48 | 27.18 / 34.09 / 36.79 | 59.4 | 1283.5 |
| PatchCore | 70 / 5 / 95 / 30 | 27.38 / 33.60 / 36.87 | 91.0 | 1564.5 |
| EfficientAD-S | 68 / 10 / 90 / 32 | 36.81 / 38.17 / 39.78 | 100.8 | 1345.6 |

The candidate ranking uses highest image F1, highest AUPRO, lowest p95 latency
and lowest peak device memory, in that order. PatchCore (`442f0a8bf132a51a`)
ranks first, followed by EfficientAD-S and the baseline. The full ranking is in
`artifacts/m3/candidate.json`. The 5% validation calibration target produced
observed test false-positive rates of 5% for PatchCore, 10% for EfficientAD-S
and 15% for the baseline. PatchCore missed 30 of 100 annotated test anomalies.
An independent evaluation dataset is required for an unbiased estimate of the
selected candidate's performance.

## Camera variation follow-up

The `pcb1-v2` experiment used 723 original training normals and 723 simulated
camera views of those same boards. It retained 1,156 vectors. On the RTX 3050
fitting took 65.22 s and calibration took 4.53 s. Thresholds were 1.918170
for images and 1.934585 for source-space map maxima. Each threshold was
exceeded by 8 of 181 original validation normals in batched calibration.
Both models used the same alpha of 0.05. Their raw distances have different
scales.

On the original 200 official test images, v2 had 92.5% accuracy, 92.08%
precision, 93% recall, 0.9254 F1 and 0.9757 image AUROC. Source-resolution
pixel AUROC was 0.9938 and AUPRO at 30% FPR was 0.9079 over 304 regions.
Following the M3 benchmark protocol, p50/p95/p99 were 35.35/42.45/47.02 ms,
peak CUDA tensor allocation was 53.60 MiB and sampled peak process RSS was
1,732.89 MiB.

The [camera check](../scripts/check_pcb1_camera.py) applies each change to
the entire decoded RGB photo before board localization. It compares the
two frozen profiles using their own saved thresholds and records registration
failures separately. Each row uses the same 100 test normals and 100 test
anomalies. There were no registration failures.

| Condition | v1 false alarms | v2 false alarms | v1 anomalies detected | v2 anomalies detected |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 5 | 8 | 93 | 93 |
| 62% brightness | 100 | 7 | 100 | 92 |
| 516 × 393 area resize | 12 | 7 | 94 | 95 |
| Resize, gamma 1.15, RGB gains 0.78/0.71/0.67 | 100 | 6 | 100 | 95 |

At 62% brightness the earlier model labeled every test image anomalous.
The same change on 181 validation normals produced 181 flags for v1 and
eight for v2. In this single-image replay, unmodified validation counts were
nine for v1 and eight for v2. Batched calibration and single-image inference
can differ at the strict decision threshold. These simulated views share the
same source images and do not provide an independent field estimate.
The lighting correction improves tolerance to synthetic dimming but cannot
restore missing detail or establish whether an unfamiliar board is defective.

Model ID `c5e4bbfff4d81ce6`, MLflow run `02baf900de224289b938c79f0612087b`.
See `artifacts/pcb1-aligned/v2/`, `eval-v2/` and `camera-v2.json` under the
same parent for local evidence. Optional unlabeled photo predictions are
excluded from the counts. See [reproduction commands](models.md#lighting-normalized-pcb1-patchcore).

## Aligned PatchCore follow-up

On 2026-12-19 the `pcb1-v1` profile registered all 723 training normals, 181
calibration normals and 200 test photos. Fitting took 22.61 s on the RTX 3050
and calibration took 7.53 s. Normal-only calibration produced an image threshold
of 2.060539 and a source-map threshold of 2.078606. Each was exceeded on
8 of 181 calibration photos. The saved artifact is `6022691c0ff96e44`.
The same official test split as M3 was evaluated after freezing the profile.

| PatchCore input | TP / FP / TN / FN | Accuracy | Precision | Recall | F1 | Image AUROC | Pixel AUROC | AUPRO |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full image (M3) | 70 / 5 / 95 / 30 | 82.5% | 93.3% | 70% | 0.8000 | 0.9056 | 0.9862 | 0.7272 |
| Aligned pcb1 | 93 / 5 / 95 / 7 | 94.0% | 94.9% | 93% | 0.9394 | 0.9760 | 0.9937 | 0.9029 |

The aligned benchmark used the M3 warm-up and 40-image timing protocol.
p50/p95/p99 were 27.98/30.15/33.83 ms. Peak CUDA tensor allocation was
52.75 MiB and sampled process RSS was 1,744.86 MiB. Pixel metrics use the
entire source image including zero exterior scores. The original 304 ground
truth regions were retained. The comparison includes multiple changes to
preprocessing and scoring. It cannot isolate the effect of background masking.

### Background and pose checks

The [paired check](../scripts/check_pcb1_background.py) takes every fourth
sorted validation normal, starting with the first. It changes the area outside
a fixed envelope around the board and connector, independently of predicted
geometry. Each count below is the number of normal photos flagged out of 46.
Neither model rejected a photo in this check.

| Input | Full image | Aligned pcb1 |
| --- | ---: | ---: |
| Original | 2 | 0 |
| Near-white outer background | 46 | 0 |
| Checkerboard outer background | 46 | 0 |
| Rotation of 17 degrees with 0.83 scale | 46 | 2 |

The aligned score was identical to the original for all 92 background variants.
These are synthetic checks on calibration data. They leave a margin around the
board and the area between pins unchanged. They do not establish performance
under new lighting, glare, altered connector backgrounds or real camera changes.
An independent collection of matching pcb1 photos is still needed to assess those.

The local directory `artifacts/pcb1-aligned/` holds `v1/`, `eval-v1/metrics.json`,
`eval-v1/predictions.json`, `background.json` and the MLflow store
(`760d48bc8eaa4782ad47526f67765cb3`). See [reproduction commands](models.md#aligned-pcb1-patchcore).

## Reproduce the comparison

Use the validated M2 environment from [the model guide](models.md), then
install the local MLflow client and SQLite dependencies. The evaluation CLI
opens a local database directly. Outputs are saved under ignored
`artifacts/m3/` and every evaluation is linked to an MLflow run with its
configuration, dataset fingerprint, thresholds, checkpoint, calibration scores
and results.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-dev.lock -c requirements-ml.lock -c requirements-tracking.lock -e '.[tracking]'
$reviewRoot = "artifacts/m3/reproduction-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
$evalArgs = @('--root','data/raw/VisA','--manifest','artifacts/m1/pcb1_manifest.json','--tracking-root',"$reviewRoot/mlflow",'--device','cuda')
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli evaluate @evalArgs --model artifacts/m2/baseline-v1 --output "$reviewRoot/baseline-cuda"
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli evaluate @evalArgs --model artifacts/m2/patchcore-v1 --output "$reviewRoot/patchcore-cuda"
```

All three MLflow runs were verified as finished with the recorded image AUROC,
AUPRO, model identity and checkpoint artifacts. Each output directory contains
`metrics.json`, `predictions.json` and `mlflow_run_id.txt`.

| Model | Output under `artifacts/m3/` | MLflow run ID |
| --- | --- | --- |
| Feature distance | `baseline-v1-cuda/` | `149fe2bc377947179ffae58dd66083f6` |
| PatchCore | `patchcore-v1-cuda/` | `566737817c0644c290c90b197f39a415` |
| EfficientAD-S | `efficient-ad-v1-cuda/` | `4d9ffd8907b84d22bea64ee9fbd47b8a` |

## EfficientAD-S

Inputs are the [Anomalib teacher ZIP](https://github.com/open-edge-platform/anomalib/releases/download/efficientad_pretrained_weights/efficientad_pretrained_weights.zip)
and the [Imagenette 160 px archive](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz).
The trainer verifies the teacher archive against Anomalib's published SHA-256,
loads the small teacher with tensor-only deserialization, and records both
archive and teacher hashes. It reads the 9,469 Imagenette training JPEGs
directly from their archive for the auxiliary penalty loss.
The supplied Imagenette archive had SHA-256
`64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5`.

The scorer uses Anomalib's EfficientAD-S at 256 × 256, with ImageNet
normalization inside the network. Student and autoencoder training use Adam
with batch size 1, seed 42, a learning rate of 0.0001, a weight decay of
0.00001, and a ten-epoch workstation budget. The two branch ranges use the
90th and 99.5th percentiles estimated on every fourth source-grid row and
column of each training map at model resolution. The two branch maps are
scaled by those ranges before averaging. Keeping a zero origin adds a constant
relative to centered normalization and preserves the ranking and the
corresponding calibrated decisions. The resulting score is a scaled squared
feature discrepancy.

The real fit completed 7,230 optimizer steps in 714.7 seconds. Mean epoch loss
fell from 11.1266 to 2.1839. Calibration took another 6.1 seconds. Sorting the
181 saved validation scores reproduced the image threshold (0.403627) and
source-resolution pixel threshold (0.402851).

The saved EfficientAD checkpoint also ran on CPU for the first eight normal
and eight anomalous test paths in sorted order. CPU and CUDA returned the same
decisions for all 16. The largest absolute image score difference was about
0.00020. The full comparison and resource measurements use CUDA.

```powershell
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli fit --algorithm efficient_ad --root data/raw/VisA --manifest artifacts/m1/pcb1_manifest.json --weights artifacts/m3/dependencies/efficientad_pretrained_weights.zip --penalty-archive artifacts/m3/dependencies/imagenette2-160.tgz --device cuda --epochs 10 --output "$reviewRoot/efficient-ad"
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli evaluate @evalArgs --model "$reviewRoot/efficient-ad" --output "$reviewRoot/efficient-ad-cuda"
.\.venv\Scripts\python.exe -m inspectai_ml.model_cli compare --reports "$reviewRoot/baseline-cuda/metrics.json" "$reviewRoot/patchcore-cuda/metrics.json" "$reviewRoot/efficient-ad-cuda/metrics.json" --output "$reviewRoot/candidate.json"
```

References: [EfficientAD paper](https://arxiv.org/abs/2303.14535),
[Anomalib EfficientAD source](https://github.com/open-edge-platform/anomalib/tree/main/src/anomalib/models/image/efficient_ad),
[Imagenette](https://github.com/fastai/imagenette) and
[MLflow local tracking](https://www.mlflow.org/docs/latest/ml/tracking/tutorials/local-database/).
