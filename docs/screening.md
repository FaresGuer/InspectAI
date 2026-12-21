# Phase 3 · Visual review of unfamiliar PCB designs

**Experimental only.** Unmatched photos receive a combined V2 and V4
heatmap for manual review. The ensemble has no validated pass/fail rule
for unfamiliar designs. Keep using
[the calibrated PatchCore models](boards.md) for supported boards.

## Use the review

Open **New Inspection**, choose a JPEG or PNG and select **Run inspection**.
One unique layout match produces a saved PatchCore inspection. Otherwise
the same upload gets a temporary visual review. A poor photo of a supported
board can also take this path. Retake it straight on with all edges visible.
An unrelated object or the background can also produce a response.

Use **Agreement** to see the intersection of the original two masks in white.
**Compare model results** switches between the combined response and the
individual layers without a second upload. **Advanced options** also lets
you request a review directly, including for a supported board, or restrict
the workflow to supported boards only.

Compare the original with the adjustable overlay, heatmap and mask. Warmer
colors indicate a stronger model response. The strongest point can still be
below the reference threshold.
White mask pixels correspond to responses above the source pixel cutoff.
Binding the display scale to the source threshold avoids stretching weak
responses into apparent defects. Always review the entire photo. A clear
mask cannot establish that a board is healthy. The model cannot identify a
specific defect or check electrical function.

## V2 and V4 ensemble

The ensemble checks both artifact identities, profiles, source fingerprints,
validation lists, device and supplemental dataset. It requires V2 and the
unmasked tiled V4. The API requires all four source views. The benchmark
uses matched folds and verifies the training and validation splits of both
members. Neither model is retrained.

For each nonnegative response `x` with positive reference cutoff `t`,
compute `2x / (x + t)`. This places each member's reference at 1 and
bounds large responses. Combine the two normalized results using 10% V2
and 90% V4. Compute this separately for the image scores and corresponding
source pixels. The combined mask uses a strict cutoff of 1. These inherited
references provide an offline comparison only. No combined false-alarm
rate or probability calibration is implied. Agreement uses a logical AND
of both original masks before resizing. A single strong response can still
raise the weighted map above 1 outside that intersection.

### Selecting the blend

The quality gate accepted 398 of 687 solder validation photos, including
250 positives. The primary criterion was the strongest heatmap point
inside a labeled box. The 10% board weight was frozen before the combined
test run. The weights were chosen on solder photos, which limits transfer
to general board views. All comparisons reuse previously studied datasets.

| V2 / V4 weight | Validation hits / 250 | Above reference / 250 positives | False alarms / 148 |
| --- | ---: | ---: | ---: |
| 10% / 90% | 197 | 158 | 0 |
| 25% / 75% | 179 | 177 | 0 |
| 50% / 50% | 113 | 226 | 59 |

### Frozen solder comparison

Of 686 supplemental test photos, 401 passed the quality gate. Rejections
included four positives. Results below cover the same scored photos.
The all-view ensemble identity is `bb3efc3f7043139c`. Its hash includes both
member IDs, the normalization recipe, reference, weight and source views.

| Model | Peak inside a box / 255 | Image AUROC | Above reference / 255 positives | False alarms / 146 |
| --- | ---: | ---: | ---: | ---: |
| V2 | 13 | 0.4088 | 241 | 139 |
| Tiled V4 | 189 | 0.9625 | 146 | 0 |
| Ensemble | 193 | 0.9570 | 159 | 0 |

The ensemble localized four more positives than V4. Its image AUROC fell
slightly and 96 scored positives remained below or at the reference.
These are approximate localization counts, not segmentation accuracy.

### Frozen VisA comparison

Each matched pair of models excluded the evaluated board design from
training and threshold selection. These measurements run the reviewers
directly on all 802 photos, bypassing the supported-board router. They
describe the fusion method on held-out designs. They do not measure the
accuracy of the production routing workflow or of arbitrary phone uploads.

| Reviewer | False alarms / 402 | Missed anomalies / 400 | Offline accuracy |
| --- | ---: | ---: | ---: |
| V2 | 209 | 133 | 57.4% |
| Tiled V4 | 63 | 252 | 60.7% |
| Ensemble | 39 | 252 | 63.7% |

The blend reduced false alarms while missing 63% of anomalies at its
reference. The lower miss count from V2 is one reason to inspect individual
layers. The three local MLflow runs include both frozen checkpoints, their
metadata and the combined recipe under `artifacts/screening/eval-ensemble`.
The latency figures cover decoding and both forward passes on the RTX 3050,
excluding model loading, layout routing, previews and HTTP. Other local work
ran during parts of the benchmark.

| Held-out design | Image AUROC | Pixel AUROC | AUPRO@30% | FP | FN | CUDA p50 / p95 / p99 ms | Peak RSS / CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Ultrasonic | 0.6625 | 0.4772 | 0.4888 | 39 | 99 | 263.1 / 277.6 / 280.9 | 1347 / 336 |
| Optical | 0.6909 | 0.8726 | 0.8630 | 0 | 86 | 284.0 / 303.8 / 318.4 | 1461 / 337 |
| USB | 0.9241 | 0.9147 | 0.6962 | 0 | 67 | 281.2 / 317.2 / 323.0 | 1459 / 338 |

## Original synthetic detector (v1)

The original VisA one-class training data contains normal images only. To
learn local cues without a design template, the training code makes temporary
copies of normal crops and draws synthetic lines and irregular marks, or
replaces a region with shifted image content. The mask marks edited pixels
with a channel change above ten levels inside the shape. One in five crops
is left unedited in expectation. Rotations, flips and exposure changes precede
the edits. Original files and the separate validation set remain unchanged.

The small convolutional network combines fine detail at half resolution with
wider context at quarter resolution. It learns from 160 × 160 crops with a
positive loss weight of 10. Training uses seed 42, 128 selected normal
images per included view, 20 epochs, batch size 16, AdamW at 0.002 with
cosine decay, and no downloaded weights. Images retain their aspect ratio
with the long side resized to 640. Images under 128 pixels on the short
side, wider or taller than 4:1, or with very low contrast or sharpness are
rejected. The quality checks are heuristics.

Inference smooths the positive responses with a Gaussian kernel, averages
the strongest 0.02% for the image score, and restores the heatmap to source
dimensions. Image scores and map maxima have separate upper order statistic
thresholds from 181 untouched validation normals per **included** view
(alpha 0.05). Scores are uncalibrated on new designs. The false alarm target
requires a matching distribution, which these evaluations clearly violate.

## V1 transfer on 2026-12-21

Each fold excluded an entire board design from both fitting and threshold
selection. Both ultrasonic views were held out together. Evaluation verified
the exact source lists, manifest fingerprints, file checksums and pixel
duplicates across partitions and views. All 802 official test photos were
scored once by their respective held-out model. Test labels and masks were
used for measurement only. The thresholded image decisions below are offline
diagnostics. The API omits these decisions.

| Held-out design | Training views | Model ID | Detected | False alarms | Accuracy | Image AUROC | Precision | Recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultrasonic | PCB3, PCB4 | `f6e126e6a7303bf2` | 168/200 | 165/200 | 50.75% | 0.4530 | 0.5045 | 0.8400 | 0.6304 |
| Optical | PCB1, PCB2, PCB4 | `97242de1e43bf615` | 100/100 | 101/101 | 49.75% | 0.5937 | 0.4975 | 1.0000 | 0.6645 |
| USB | PCB1, PCB2, PCB3 | `c150bf00e2fe5f78` | 95/100 | 101/101 | 47.26% | 0.8468 | 0.4847 | 0.9500 | 0.6419 |

Across the three folds, 398/802 decisions were correct (49.6%), with 37
misses and 367 false alarms. On the optical design every image was flagged.
Even the USB fold, with reasonable image ranking, flagged every normal photo.
These results do not justify a universal threshold. The poor optical pixel
AUROC also shows that changing the threshold alone cannot fix localization.

| Held-out design | Pixel AUROC | AUPRO@30% | p50 / p95 / p99 ms | Peak RSS MiB | Peak CUDA MiB |
| --- | ---: | ---: | --- | ---: | ---: |
| Ultrasonic | 0.6406 | 0.3583 | 21.84 / 22.94 / 23.94 | 979.2 | 53.8 |
| Optical | 0.1718 | 0.0027 | 25.93 / 31.96 / 50.18 | 1081.0 | 67.6 |
| USB | 0.8645 | 0.5276 | 24.16 / 27.94 / 29.59 | 1080.0 | 67.6 |

The [M3 benchmark](evaluation.md) used an RTX 3050, five warmups and
40 timed source validation images per fold. Times include decoding and
scoring, excluding loading, HTTP and preview encoding. RSS samples cover
the entire evaluation process. CUDA figures measure allocated tensor memory.
The local MLflow run IDs are `c8819f2a19a0462f8957817bb68b1d5c`,
`49e426fd79214e60b0f52d23d94ce115` and `db7439c0cfbb46aba6099446dcc91f71`
in table order.

The original v1 app artifact, `ac580dd240d93f5f`, was trained on 512 normal
images from all four views and calibrated on 724 validation normals. Its
image and pixel reference cutoffs are 3.358805 and 3.665279. The table
measures the training method's transfer across the three VisA designs.
Evaluating this final artifact on a genuinely new design requires additional
independently labeled boards. User uploads never enter training.

## Additional training data and versions

The [ParsaVictor assembly and solder dataset](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection/tree/219ff5062b63bd7de745a1669a3d336243695440)
provides nine classes of YOLO boxes. Its [license](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection/blob/219ff5062b63bd7de745a1669a3d336243695440/LICENSE.md)
allows research, education and internal engineering. Contact the author for
commercial use or redistribution. Keep the archive and artifacts local.

Only the 3,836 training files contribute gradients, including 344 with empty
labels. These include augmented variants and tiles. Files are not independent
physical boards. The reader verifies the archive size and SHA-256 and checks
the publisher's group boundaries. It reads images and boxes in memory,
rejecting exact decoded matches between supplemental training data and VisA.
This check cannot rule out every possible near-duplicate or related design.
The 687 validation and 686 test files remain separate. The photo quality
checks can reject small, low-contrast or blurry inputs before scoring.

**V2** mixes equal numbers of synthetic VisA training crops and crops from
the assembly dataset. It uses group normalization, color and blur variation,
and averages responses across the original photo and its horizontal flip.
Box targets have one quarter of the weight of the synthetic masks because
they can include healthy pixels. Each fold uses 20 epochs and recalibrates
on the designated source validation normals. V1 remains loadable.

**V3** uses whole supplemental training frames resized to 320 × 320. A
frozen ImageNet ResNet-18 supplies layer 2 and 3 features. Only the dense
prediction head trains on a 40 × 40 grid using focal loss. A positive
cell intersects an annotated box of any class. The score averages the four
strongest smoothed cells. The same fitted weights are reused across folds
with thresholds calibrated separately on source VisA validation normals.
No VisA image contributes gradients to v3. During fitting, frozen features
use approximately 2.2 GiB of host memory in addition to library overhead.

The epoch comparison starts two fresh runs with seed 42 and identical
images and architecture. The cosine schedule spans the requested 10 or
20 epochs, so this compares two training budgets. The longer run does
not resume the shorter checkpoint. The selection criterion is the number
of positive validation photos whose maximum response lands in any annotated
box, with image AUROC as a tie-breaker. A hit measures approximate location.
It does not establish a correct segmentation, class or defect count.

## Results from the additional experiments

The original Visual Anomaly dataset (VisA) comparisons use the same 802
official test images and the same three design exclusions throughout.
V2 improved pixel ranking in every fold and reduced false alarms by 158,
at a cost of 96 more misses. It detected 267/400 anomalies. V3 detected only
44/400, so it is unsuitable as a general replacement. These are repeated
benchmarks that informed development. They are not independent confirmation
on new board families. Test data did not enter gradient updates, threshold
calibration or epoch selection.

| VisA measure | V1 | V2 | V3, 20 epochs |
| --- | ---: | ---: | ---: |
| Offline image accuracy | 49.6% | 57.4% | 52.1% |
| False alarms / 402 | 367 | 209 | 28 |
| Misses / 400 | 37 | 133 | 356 |
| Image sensitivity | 90.8% | 66.8% | 11.0% |

| Model and withheld design | Image AUROC | Pixel AUROC | AUPRO@30% | False alarms | Misses | CUDA p95 ms | Peak RSS / CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 ultrasonic | 0.5902 | 0.6622 | 0.1590 | 102 | 74 | 30.36 | 1094 / 89 |
| V2 optical | 0.5154 | 0.8422 | 0.7666 | 101 | 0 | 28.10 | 1110 / 108 |
| V2 USB | 0.8754 | 0.8995 | 0.6466 | 6 | 59 | 29.30 | 1111 / 108 |
| V3 ultrasonic | 0.4406 | 0.4404 | 0.1711 | 1 | 200 | 30.93 | 1147 / 26 |
| V3 optical | 0.4203 | 0.8937 | 0.6919 | 16 | 86 | 26.32 | 1249 / 27 |
| V3 USB | 0.6736 | 0.7659 | 0.5299 | 11 | 70 | 27.01 | 1250 / 27 |

Supplemental validation had 687 files. The shared input checks rejected 289.
The remaining 398 included 250 positives. With 10 epochs, v3 placed the
strongest point inside a box on 154/250 positives (61.6%) with an image
AUROC of 0.9375. With 20 epochs, this improved to 161/250 (64.4%) and
0.9537. The latter run was selected before testing v3. This is one
seed and a modest gain. It does not establish that more epochs always help.

On the separate supplemental test split all three models scored the same
401/686 files. Input checks rejected 285, including four positives. The
following numbers exclude rejections and cover 255 positives and 146 negatives.
V3 substantially improved localization on this set but missed more positive
images than either prior version at the frozen VisA thresholds. Tile and
source differences can confound the metrics. V1 and v2 results had already
been inspected when the v3 approach was developed.

| Supplemental test | Peak inside a box | Image AUROC | Detected / 255 | False alarms / 146 |
| --- | ---: | ---: | ---: | ---: |
| V1 | 31/255 | 0.8852 | 185 | 25 |
| V2 | 13/255 | 0.4088 | 241 | 139 |
| V3, 20 epochs | 174/255 | 0.9566 | 152 | 0 |

The configured board model is `1c508b270c9747df` (v2) and the previous solder
model was `ce24396514b697ca` (v3, 20 epochs). The comparison uses each
version's all-view artifact on the solder dataset. Detailed per-fold metrics,
model IDs, prediction rows and MLflow runs are under `artifacts/screening/`
in `eval-v2` and `eval-selected`. Original artifacts remain intact.

## V4 DINOv2 and multi-scale review

The [pinned DINOv2 Small checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
is loaded locally after SHA-256 verification. The converter combines the
query, key and value tensors for timm, drops the unused pretraining mask
token and resamples the positional embeddings once. The frozen backbone
uses 336 × 336 inputs, ImageNet normalization and a 24 × 24 grid of
384-dimensional patch tokens. The class token is discarded. The V3 dense
head architecture, focal loss, seed 42, batch size 24, 20 epochs and 3,836
training photos are reused. Feature caching takes about 1.6 GiB of host RAM.
Training took 107.3 seconds and shared calibration took 184.5 seconds on the
local RTX 3050 workstation.

Four configurations share the same weights. Each uses separate image
and pixel thresholds computed only from its fold's included validation
normals. No VisA images contribute gradients. The all-view artifacts use
724 validation normals. The tiled variants evaluate the full image plus
2 × 2 and 4 × 4 grids of overlapping crops from the original photo. Each
tile spans 1.2 times the nominal cell size. Smoothed tile responses are
blended with tapered edge weights, then the three scales are averaged on
a 96 × 96 grid. The mean of the four strongest cells is the image score.
The display map is restored to the original dimensions. The V3 comparison
also changes grid resolution and pooling geometry. The comparison within
V4 isolates the effects of tiling and masking.

The optional mask estimates background color from the photo border in
Lab space. It keeps the convex hull of one enclosed foreground region,
including a margin for connectors, and zeroes scores outside it. It falls
back to the full image on ambiguous contours, textured borders or cropped
objects. This heuristic does not recognize PCBs, rectify perspective or
prevent the background from influencing features inside the retained area.

### Solder results

All variants scored the same 398/687 validation and 401/686 test photos.
The shared quality gate excluded 285 test photos including four positives.
The first two numeric columns count scored positive photos whose strongest
response fell within an annotated box. The remaining columns use the test
split. Threshold detections use each model's frozen VisA reference cutoff.

| Model | Validation hits / 250 | Test hits / 255 | Image AUROC | Detected / 255 | False alarms / 146 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 ResNet-18 | 161 | 174 | 0.9566 | 152 | 0 |
| V4 frame | 164 | 168 | 0.9539 | 126 | 0 |
| V4 frame with masking | 164 | 168 | 0.9539 | 126 | 0 |
| V4 tiles | 197 | 189 | 0.9625 | 146 | 0 |
| V4 tiles with masking | 197 | 189 | 0.9625 | 146 | 0 |

The tiled variants tied for the best validation localization. The local
solder reviewer uses unmasked tiles (`ae43574d0c5bea55`) to avoid excluding
board details without measured benefit on solder validation. Test
localization rose from 68.2% to 74.1% against V3. The two models agreed
on 141 hits, V4 alone localized 48 photos and V3 alone localized 33.
The reference cutoff missed 109 positives compared with V3's 103.
On 65 of those 109, V4 still placed its peak in an annotated box. Check
the heatmap even when the reference mask is empty. These repeated
benchmarks use one seed and related images from the same dataset. They
cannot establish reliability on arbitrary uploads.

### VisA transfer and mask coverage

The same fold definitions and benchmarking harness as V1–V3 were used.
All 16 artifacts (three folds and one all-view model per configuration)
reproduced both reference cutoffs from their saved validation scores.
The mask zeroed part of the response on 236 of 802 photos. On the optical
design it also suppressed 25,131 of 759,972 annotated defect pixels (3.3%).
Masking left the counts of misses and false alarms unchanged for both
recipes. It improved image ranking for tiled USB photos and increased
pixel AUROC slightly in all three tiled folds.
Keep the original photo available for manual review.

Across the three held-out designs, V4 frame detected 136 of 400 anomalies
and flagged 52 of 402 normals (60.6% accuracy). V4 tiles detected 148 and
flagged 63 (60.7%). V2 detected 267 but flagged 209. The higher accuracy
of V4 on this split comes with a large loss of sensitivity. V2 remains
the general board reviewer. None of these experiments supports an automatic
pass/fail decision for new boards.

| Configuration and held-out design | Image AUROC | Pixel AUROC | AUPRO@30% | FP | FN | CUDA p50 / p95 / p99 ms | Peak RSS / CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Frame, ultrasonic | 0.7154 | 0.6464 | 0.5647 | 51 | 102 | 36.6 / 55.6 / 63.8 | 1203 / 127 |
| Frame, optical | 0.7088 | 0.8708 | 0.8093 | 0 | 94 | 37.3 / 45.1 / 46.7 | 1334 / 127 |
| Frame, USB | 0.9195 | 0.9306 | 0.7308 | 1 | 68 | 34.3 / 37.8 / 39.8 | 1332 / 127 |
| Masked frame, ultrasonic | 0.7154 | 0.6469 | 0.5649 | 51 | 102 | 44.6 / 49.6 / 50.0 | 1208 / 127 |
| Masked frame, optical | 0.7088 | 0.8653 | 0.8107 | 0 | 94 | 45.5 / 48.1 / 49.9 | 1347 / 127 |
| Masked frame, USB | 0.9195 | 0.9344 | 0.7388 | 1 | 68 | 44.2 / 46.3 / 48.0 | 1344 / 127 |
| Tiles, ultrasonic | 0.6257 | 0.4682 | 0.4766 | 62 | 94 | 250.7 / 265.7 / 278.5 | 1183 / 336 |
| Tiles, optical | 0.6900 | 0.8597 | 0.8552 | 0 | 92 | 243.2 / 258.6 / 268.4 | 1289 / 337 |
| Tiles, USB | 0.8759 | 0.8964 | 0.6526 | 1 | 66 | 232.9 / 243.6 / 255.6 | 1287 / 337 |
| Masked tiles, ultrasonic | 0.6257 | 0.4704 | 0.4767 | 62 | 94 | 252.9 / 273.4 / 281.0 | 1197 / 336 |
| Masked tiles, optical | 0.6900 | 0.8632 | 0.8565 | 0 | 92 | 258.6 / 274.8 / 285.4 | 1306 / 337 |
| Masked tiles, USB | 0.8903 | 0.9064 | 0.6753 | 1 | 66 | 244.9 / 265.0 / 269.9 | 1298 / 337 |

Timing uses five warmups and forty source validation photos per fold,
excluding API transport, model loading and preview encoding. Other local
workloads ran during parts of the experiment. Treat latency as indicative.
See `artifacts/screening/eval-v4/<variant>/<fold>/metrics.json` for full
results and the adjacent `mlflow_run_id.txt` for each tracked run.

## Reproduce

Use the [four prepared manifests and dataset roots](boards.md), project ML
and tracking dependencies, and fresh model and output paths. From the
repository root in PowerShell run the following commands.

```powershell
$py = '.\.venv\Scripts\python.exe'
$dataArgs = @('--primary-root','data/raw/VisA','--primary-manifest','artifacts/m1/pcb1_manifest.json','--root','data/raw/VisA-extra','--manifests','artifacts/boards','--models','artifacts/screening/v1','--device','auto')
& $py -m inspectai_ml.screening_experiment fit @dataArgs
& $py -m inspectai_ml.screening_experiment evaluate @dataArgs --output artifacts/screening/eval-v1
```

The reported runs used `--device cuda`. CPU is supported. Fit creates three
folds and an `all` artifact with tensor weights, source lists, calibration
scores, thresholds and a versioned identity. Evaluation writes per-image
results, metrics, local MLflow runs and pooled counts. To repeat evaluation
alone, reuse the frozen artifacts and choose another output path.

For the additional experiments, place the verified
[images_and_labels.zip](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection/resolve/219ff5062b63bd7de745a1669a3d336243695440/images_and_labels.zip)
under the filename below. Reuse the existing [M2 weights](models.md).
Run these commands after the baseline in a new workspace, using fresh
output names for repeats. Evaluation requires frozen artifacts.

```powershell
$zip = 'data/downloads/solder-219ff5062b63bd7de745a1669a3d336243695440.zip'
$weights = 'artifacts/m2/dependencies/resnet18-f37072fd.pth'
$roots = @('--primary-root','data/raw/VisA','--primary-manifest','artifacts/m1/pcb1_manifest.json','--root','data/raw/VisA-extra','--manifests','artifacts/boards','--device','auto')
$run = 'artifacts/screening'
& $py -m inspectai_ml.screening_experiment fit @roots --models "$run/v2" --solder $zip
& $py -m inspectai_ml.screening_experiment evaluate @roots --models "$run/v2" --output "$run/eval-v2"
& $py -m inspectai_ml.screening_experiment fit @roots --models "$run/v3" --solder $zip --frame-weights $weights --frame-epochs 10
& $py -m inspectai_ml.screening_experiment fit @roots --models "$run/v3-20" --solder $zip --frame-weights $weights --frame-epochs 20
& $py scripts/check_solder_transfer.py --archive $zip --models "$run/v1/all" "$run/v2/all" "$run/v3/all" "$run/v3-20/all" --split val --output "$run/solder-validation.json"
# Reproduce the recorded selection of the 20-epoch model.
& $py -m inspectai_ml.screening_experiment evaluate @roots --models "$run/v3-20" --output "$run/eval-selected"
& $py scripts/check_solder_transfer.py --archive $zip --models "$run/v1/all" "$run/v2/all" "$run/v3-20/all" --split test --output "$run/solder-selected.json"
```

### Reproduce V4

Use the same `$py`, `$run`, `$zip` and `$roots` as above. With permission,
save the [official weights](https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors)
as `artifacts/screening/dependencies/dinov2-small.safetensors`. The SHA-256
is `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
No code path fetches weights. The ML lock already includes timm and
safetensors. Set the cuBLAS workspace before starting Python for deterministic
CUDA matrix operations. Use fresh output paths for repeats.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $py -m inspectai_ml.screening_experiment fit @roots --models "$run/v4" --solder $zip --dino-weights "$run/dependencies/dinov2-small.safetensors" --frame-epochs 20
$variants = @('frame','frame-masked','tiles','tiles-masked')
$models = @("$run/v3-20/all") + @($variants | ForEach-Object { "$run/v4/$_/all" })
foreach ($split in @('val','test')) {
    & $py scripts/check_solder_transfer.py --archive $zip --models @models --split $split --output "$run/solder-v4-$split.json"
}
foreach ($variant in $variants) {
    & $py -m inspectai_ml.screening_experiment evaluate @roots --models "$run/v4/$variant" --output "$run/eval-v4/$variant"
}
```

Set `ML_SCREENING_DIR=./artifacts/screening/v2/all` and
`ML_SOLDER_DIR=./artifacts/screening/v4/tiles/all` in `.env`. Restart the API
after changing them. Omitting the settings retains the v1 board and V3
solder defaults. Select `v4/tiles-masked/all` under the same directory to
experiment with background suppression. Never use a held-out fold for serving.
For a CPU check independent of PostgreSQL, run the following commands.

```powershell
$env:INSPECTAI_TEST_SCREENING = '1'
$env:INSPECTAI_TEST_V4 = '1'
& $py -m pytest -q ml/tests/test_screening.py ml/tests/test_screening_tiles.py backend/tests/test_m5.py::test_screening_without_database
```

### Reproduce the ensemble

Use the V2 and tiled V4 directories above, including their held-out folds.
The first command compares candidate weights on validation only. The
remaining evaluations use the fixed 10% board weight. Choose fresh output
names on subsequent runs. No ensemble checkpoint or additional weights
are required.

```powershell
& $py scripts/check_solder_transfer.py --archive $zip --models "$run/v2/all" "$run/v4/tiles/all" --ensemble --device cuda --split val --output "$run/ensemble-val.json"
& $py scripts/check_solder_transfer.py --archive $zip --models "$run/v2/all" "$run/v4/tiles/all" --ensemble --device cuda --split test --output "$run/ensemble-test.json"
& $py -m inspectai_ml.screening_experiment evaluate @roots --models "$run/v2" --ensemble-solder "$run/v4/tiles" --output "$run/eval-ensemble"
$env:INSPECTAI_TEST_ENSEMBLE='1'
& $py -m pytest -q ml/tests/test_screening_ensemble.py backend/tests/test_m5.py::test_real_auto_ensemble_without_database
```

Set `ML_BOARD_MODELS_DIR=./artifacts/boards` and use the aligned primary
PatchCore model as described in [board routing](boards.md). Configure
the V2 and V4 directories above and restart the API. See the
[browser verification](frontend.md#verify) for live model ID checks.
