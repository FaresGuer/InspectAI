# Model card · InspectAI visual inspection

**Reviewed 27 December 2026** · Local engineering prototype · PyTorch inference

## Intended use

An operator submits a JPEG or PNG showing one supported PCB, straight on,
with its complete outline and connectors visible. The system checks the
layout and compares the registered board to normal examples of the same
view. Use the image score, original and heatmap together to decide what to
examine. A normal result cannot certify a board. An anomalous result does
not identify a cause. The input contains no electrical or thermal measurements.

## Supported configuration

| View | Profile | Artifact ID | Image threshold | Pixel threshold |
| --- | --- | --- | ---: | ---: |
| Ultrasonic front | pcb1-v2 | `c5e4bbfff4d81ce6` | 1.918170 | 1.934585 |
| Ultrasonic back | pcb2-v1 | `f7bce1e58bade749` | 1.915613 | 1.962377 |
| Optical sensor | pcb3-v1 | `03b0125e1a03b9b1` | 2.023154 | 2.077359 |
| USB module | pcb4-v1 | `a954bfc1f72ca70d` | 2.018960 | 2.030412 |

The labels describe four specific VisA layouts. Check `GET /api/v1/models`
against these identities. Serving uses the full-precision thresholds in
each verified checkpoint's metadata. The table rounds them for display.
A different artifact can change both thresholds and performance.

1. The router uses geometric alignment for PCB1 and ORB feature matches
   against pinned training references for PCB2–4. Strict inspection
   requires exactly one match. Zero or multiple matches return HTTP 422.
2. Each model aligns to 256 × 256, normalizes lighting and restricts
   comparisons to board and connector regions. A frozen ImageNet ResNet-18
   produces layer2 and layer3 features. Anomalib PatchCore uses a 0.001
   coreset ratio and nine neighbors for image scoring.
3. An image is anomalous when its distance exceeds its own image threshold.
   The inverse transform restores the map to the original image dimensions.
   A separate pixel threshold creates a binary mask. Scores are distances,
   with no probability interpretation or cross-view ranking.
4. A successful strict inspection records its artifact identity, thresholds,
   evidence and latency. User uploads never update the model.

## Data and calibration

[Amazon VisA](dataset.md), release `VisA_20220922`, has separate official
training and test assignments. The four manifests contain **2,890 fit
normals, 724 validation normals and 802 test photos**. See the
[per-view counts and reference checks](boards.md). Validation uses seeded
content groups from normal training images, seed 42. Simulated views
augment fitting only. Exact pixel hashes are checked for partition overlap.
Similar photos may still exist. External user photos have no independent
labels and contribute to none of these metrics.

Each view has 181 original validation normals. At α = 0.05 the upper order
statistic is rank 173, computed separately on image scores and per-image
map maxima. The latter controls whether any pixel exceeds the threshold
under the calibration assumptions. A 5% target assumes future normal
images are exchangeable with calibration data. Observed test false alarms
were 28/402 (7.0%). No test labels set thresholds.

## Evidence and failure modes

Across 802 supported test images, the router matched 802 and PatchCore
classified 734 correctly. It missed 40 of 400 anomalies. Recall ranged
from 84% for the optical sensor to 98% for the USB module. Review the
[complete evaluation](evaluation_report.md) before interpreting these numbers.

- Revisions, glare, shadows, blur and different cameras can change scores.
  Normalization can reduce sensitivity to broad discoloration.
- A damaged or partly obscured board can fail registration. A similar
  unfamiliar product can also match the wrong reference. Retake a poor
  image and check the displayed view before acting.
- The heatmap may emphasize ordinary components and miss small defects.
  The prototype does not establish defect type, repair instructions,
  manufacturing yield or fitness for service.
- A change of camera, line or board revision calls for independent labeled
  checks and new normal calibration data. Keep a fresh test partition for
  any future release decision.

## Experimental review for other boards

The manual reviewer `bb3efc3f7043139c` combines V2 `1c508b270c9747df`
and tiled DINOv2 V4 `ae43574d0c5bea55`. It weights normalized responses
10% and 90% respectively. V4 uses a full frame and 20 overlapping crops.
The agreement overlay shows where both original masks exceed their own
cutoffs. It cannot establish correctness. No automated verdict, saved
inspection or report is issued. The design-held-out experiment missed
252/400 anomalies at the reference cutoff.

See [training sources, licensing and reproduction](screening.md). The
supplemental ParsaVictor dataset has separate research and redistribution
terms. This portfolio distributes no checkpoints or supplemental images.
VisA attribution and CC BY 4.0 details are in the [dataset guide](dataset.md).

## Deployment and maintenance

Use [the deployment guide](deployment.md) to mount the fitted artifacts
read-only. CPU is the verified container path. PyTorch remains active after
the [ONNX parity comparison](deployment.md#reproduce-the-onnx-experiment).
Recreate models through [the fitting guide](models.md) and [board
routing commands](boards.md#reproduce-from-the-local-archive). Re-evaluate
each changed model and its routing before replacing a mounted directory.
Keep the previous version and recorded IDs for rollback.
