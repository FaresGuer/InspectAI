# InspectAI evaluation report

**27 December 2026** · [Model card](model_card.md) · [Technical methods](evaluation.md)

The four-view system made **734 correct decisions in 802 VisA photos**.
The largest remaining risk was missed anomalies on unfamiliar layouts.
The web app therefore separates strict inspection from manual review.
These results describe image-level behavior under the tested conditions.

## 1. Supported views

The [routing run](boards.md) used the official VisA one-class test splits.
It matched every photo to its correct view. The confusion matrix includes
all images, with anomalies treated as positive.

| Actual label | Flagged | Classified normal | Total |
| --- | ---: | ---: | ---: |
| Anomaly | 360 | 40 | 400 |
| Normal | 28 | 374 | 402 |
| Total | 388 | 414 | 802 |

Pooling decisions gives 91.52% accuracy, 92.78% precision, 90.00% recall,
0.9137 F1 and 6.97% false-positive rate. These are pooled counts. The
models use different score scales, so AUROC is reported by view.

| View | TP / FP / TN / FN | Precision | Recall | F1 | Image AUROC | Pixel AUROC | AUPRO |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCB1 | 93 / 8 / 92 / 7 | 0.9208 | 0.93 | 0.9254 | 0.9757 | 0.9938 | 0.9079 |
| PCB2 | 85 / 5 / 95 / 15 | 0.9444 | 0.85 | 0.8947 | 0.9468 | 0.9838 | 0.9144 |
| PCB3 | 84 / 9 / 92 / 16 | 0.9032 | 0.84 | 0.8705 | 0.9567 | 0.9665 | 0.9157 |
| PCB4 | 98 / 6 / 95 / 2 | 0.9423 | 0.98 | 0.9608 | 0.9850 | 0.9752 | 0.8897 |

Pixel metrics use source-resolution masks and a 65,536-bin histogram.
AUPRO averages overlap across connected regions and integrates through
30% background false-positive rate. The pixel metrics are approximations.
High pixel AUROC can coexist with missed image-level anomalies.

**Selection and reuse.** In the original PCB1 comparison, full-image
PatchCore led on image F1 (0.8000), followed by EfficientAD-S (0.7640)
and the feature baseline (0.6228). EfficientAD-S led on image AUROC
(0.9173) and AUPRO (0.8900). Later PCB1 alignment reached 94.0% accuracy.
The configured lighting-normalized profile traded some original accuracy
(92.5%) for robustness to simulated lighting changes. These variants
reused the same test split. The results are descriptive and need independent
confirmation on new captures. [Camera and background checks](evaluation.md#camera-variation-follow-up)

## 2. Inference cost

The automatic four-view run on an NVIDIA RTX 3050 measured **45.09 ms
median and 61.09 ms p95** over 802 images. It includes decoding, matching
and prediction. It excludes model initialization, HTTP, saving images and
database work. The table measures each isolated model on the first 45
sorted validation images, with five warm-ups and 40 measured predictions.

The M8 Windows CPU replay matched all four CUDA routing and confusion
tables. Across the same 802 inputs, CPU latency including routing was
75.63 ms median and 90.30 ms p95. These aggregated counts do not prove
that every per-image score or pixel matched across devices.

| View | p50 / p95 / p99, ms | Peak CUDA allocated, MiB | Sampled peak process RSS, MiB |
| --- | --- | ---: | ---: |
| PCB1 | 35.35 / 42.45 / 47.02 | 53.6 | 1,732.9 |
| PCB2 | 34.73 / 37.94 / 40.74 | 52.8 | 1,850.2 |
| PCB3 | 30.47 / 33.46 / 34.58 | 52.9 | 1,848.7 |
| PCB4 | 33.60 / 40.51 / 41.18 | 53.0 | 1,851.8 |

The [CPU ONNX experiment](deployment.md#measured-windows-cpu-results-2026-12-27)
changed only the PCB1 feature extractor. Median latency fell from 87.35
to 63.49 ms on the same inputs. Decisions matched on all 200 test images,
but four binary pixels changed out of 300,456,000. The strict parity check
failed. Keep PyTorch for serving. This single run does not measure overall
service throughput.

## 3. Unfamiliar layouts and solder photographs

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Three VisA design exclusions | TP 148, FP 39, TN 363, FN 252 | 37% recall at the reference cutoff. Do not use it to clear boards. |
| Supplemental solder quality gate | 401/686 photos accepted, 285 rejected | The following results cover accepted images only. |
| Peak inside a labeled box | Ensemble 193/255, V4 189/255, V2 13/255 | One peak per scored positive photo. This does not measure the fraction of defects found. |
| Ensemble reference cutoff | 159/255 positives flagged, 0/146 negatives flagged | It missed 96 scored positives despite the strong peak result. |

The design-exclusion runs withheld the target layouts during fitting. They
are separate from both the calibrated models and the all-view reviewer
used for supplemental photos. The 10% V2 weight was selected on supplemental
validation. Test photos were reused across studies. [Protocol and caveats](screening.md)

## 4. Document evidence

The [GIGA manual study](rag.md#shortlist-and-verification-follow-up)
used eight answerable questions and four unsupported ones. The profile
was fixed using Pico development examples before the GIGA evaluation.

| CPU measure | Default dense retrieval and Qwen | Experimental shortlist, LoRA and verifier |
| --- | ---: | ---: |
| Designated page in top five | 3/8 | 8/8 |
| Expected answer and page citation | 2/8 | 5/8 |
| Unsupported questions correctly declined | 4/4 | 4/4 |
| Mean time per question | 3.45 s | 10.46 s |

The combined profile declined two supported questions and returned one
wrong citation. Finding the correct page did not guarantee correct sentence
selection. The sample is too small to establish a general abstention rate.
The live portfolio's synthetic connector example demonstrates the workflow.
It is excluded from the manual results.

## 5. Audit and reproduction

The final audit checked all four checkpoint digests, configuration IDs,
manifest fingerprints, fitting and validation membership, cross-partition
pixel hashes and all 802 test image digests. It recomputed image metrics
from saved predictions and reconciled decisions with `artifacts/boards/routing.json`.
Pixel metrics, CUDA timings, supplemental results and manual studies above
come from existing experiment outputs. The final audit did not refit models.

To repeat the CPU routing check from the repository root with the fitted
models and manifests in place, choose a new output file for each run.
The audit used `artifacts/m8/routing-cpu.json`.

```powershell
New-Item -ItemType Directory -Force artifacts/m8 | Out-Null
.\.venv\Scripts\python.exe scripts/check_board_routing.py --primary artifacts/pcb1-aligned/v2 --primary-manifest artifacts/m1/pcb1_manifest.json --primary-root data/raw/VisA --models artifacts/boards --root data/raw/VisA-extra --device cpu --output artifacts/m8/routing-repeat.json
```

- Recreate the manifests and training runs with [dataset preparation](dataset.md),
  [model fitting](models.md), [MLflow evaluation](evaluation.md) and
  [four-view routing](boards.md#reproduce-from-the-local-archive).
- Per-view `metrics.json` and `predictions.json` live under
  `artifacts/pcb1-aligned/eval-v2` and `artifacts/boards/eval-pcb{2,3,4}`.
  CPU parity data is in `artifacts/m7/pcb1-cpu/comparison.json`.
- [Reproduce the ensemble](screening.md#reproduce-the-ensemble) to obtain
  `artifacts/screening/ensemble-test.json` and `eval-ensemble/totals.json`.
- [Reproduce the manual evaluation](rag.md#shortlist-and-verification-follow-up)
  to obtain `metrics.json` under `artifacts/m4/evidence-gate/giga-baseline-v1`
  and `giga-verified-v1`. The [question set](../rag/evaluation/giga_manual.json)
  contains the publisher URL, edition digest and reference pages.
- [Portfolio verification](portfolio.md) covers local tests and the recording.
  Datasets, weights and generated results remain outside Git.
