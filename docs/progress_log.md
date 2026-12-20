# Progress log

Running record of what was done, decisions, and the reasons for them. Newest entries at the bottom.
Measured numbers name the script and the file that produced them.

## 2026-12-20: Planning

- The Review 1 deck (19 slides) was read with `python-pptx` and treated as the specification. The
  architecture is on slide 11, the workflow on slide 12, requirements on slide 13, modules and the
  UI wireframe on slide 14, and the planned experiments on slide 15.
- **Develop natively on Windows, not in WSL2.** WSL2 cannot start on the development laptop
  ("Virtual Machine Platform" is not enabled), and its virtual disk would sit on C:, which has
  about 9 GB free. CUDA PyTorch works natively with the installed driver. This also means the
  Windows release can be tested on real Windows here. Docker Desktop needs the same
  virtualization feature, so the Docker setup will be verified in GitHub Actions instead.
- **Everything heavy lives on E:.** That covers the repo, the data, the uv cache, uv-managed
  Pythons, and model-weight caches (`.cache/` in the repo).
- **Downloads approved:** the PyTorch CUDA build (about 2 GB) and FETAL_PLANES_DB (2.09 GB).
  FETAL_PLANES_DB is Zenodo record 3904280, DOI 10.5281/zenodo.3904280, licence CC BY 4.0.
- **FETAL_PLANES_DB is used only for the plane-check model, not as a source of "normal" images**
  for the 16-class model. Mixing sources would let the model learn the hospital or machine
  instead of the anatomy. Deck slides 2, 4, 11 and 12 must be updated (see `docs/deck_updates.md`
  when written).
- **Milestones M5 and M6 swapped.** ONNX export comes before the one-time test evaluation, so test
  results are measured on the exact ONNX pipeline that ships.
- **Figures that show dataset scans are kept out of git** (`reports/figures/scans/`), because of
  the "no dataset images in the repo" rule. Charts without scans are committed.

## 2026-12-20: M0 Environment

- Installed uv 0.14.0 with the official installer (`%USERPROFILE%\.local\bin`). uv's cache is set
  to `E:\preethi\.cache\uv` in the user-level uv config. uv-managed Pythons go to
  `E:\preethi\.cache\uv-python`, set with the user environment variable `UV_PYTHON_INSTALL_DIR`,
  because uv has no config-file key for it.
- Python 3.12.16 (uv-managed), pinned in `.python-version`.
- `pyproject.toml` has four dependency groups:
  - `runtime`: the minimal set for Preethi's laptop.
  - `train`: includes runtime, plus PyTorch, timm, albumentations, mlflow, grad-cam and others.
  - `data`: roboflow, resolved separately because it pins many packages.
  - `dev`: pytest, ruff, pre-commit and others.

  The lock covers Windows (PyTorch CUDA 13.0 build) and Linux (CPU build, for CI and Docker).
  `grad-cam`'s `opencv-python` dependency is dropped, so that training and runtime share one
  `opencv-python-headless` build and preprocessing is identical in both.
- `albumentations` stays at 2.0.8, the last MIT-licensed release of that package. Later development
  moved to a differently licensed fork.

### GPU check

Produced by `scripts/check_gpu.py`, written to `reports/env_gpu_check.json` and
`reports/env_gpu_check_channels_last.json`.

- PyTorch 2.14.1+cu130 (CUDA runtime 13.0, cuDNN 9.24) sees the **NVIDIA GeForce RTX 4050 Laptop
  GPU**: 6.0 GB, compute capability 8.9, driver 610.91. timm 1.0.32.
- Training steps used fp16 autocast + GradScaler, batch 32 at 224×224, random data, no pretrained
  weights. **The laptop was on battery (about 55 %)**, so the speeds are lower than they will be
  on AC power. Memory use does not depend on power.

  | Model | Params (M) | Peak GPU memory reserved (GB) | Training images/s, NCHW | Training images/s, channels_last |
  |---|---|---|---|---|
  | ResNet-50 | 23.5 | 2.04 | 198 | 43 |
  | EfficientNet-B0 | 4.0 | 1.57 | 306 | 66 |
  | ConvNeXt-Tiny | 27.8 | 2.46 | 173 | 178 |
  | MobileNetV3-Large | 4.2 | 0.95 | 441 | 127 |

- **Decision: train in the default (NCHW) memory format, not channels_last.** In channels_last,
  cuDNN 9.24's BatchNorm kernels took about 87 % of GPU time on this card, measured with
  `torch.profiler` in a throwaway probe. That makes the BatchNorm models (ResNet, EfficientNet,
  MobileNet) 3–5× slower; ConvNeXt has no BatchNorm and is unaffected.
- Batch 32 uses at most 2.5 GB of the 6 GB, so there is headroom. If a model ever runs out of
  memory, lower the batch size.

### Library compatibility (one-off checks, not metrics)

- OpenCV 5.1 (inpaint, colormap, resize, connected components), albumentations 2.0.8 with the
  planned augmentations, grad-cam 1.5.7, imagehash, pydicom 3.0 and ReportLab 5.1 all work on
  Windows with numpy 2.5.
- ONNX export with torch's dynamo exporter works. onnxruntime 1.32 matched PyTorch to 4e-8 on a
  ResNet-18. onnxruntime also lists an "AzureExecutionProvider", so the runtime will always pass
  `providers=["CPUExecutionProvider"]` explicitly to keep inference local.
- **MLflow 3.18 refuses the plain `./mlruns` file store**: it is in maintenance mode and raises an
  error unless overridden. **Decision:** use a local SQLite tracking store (`mlflow.db`) with
  artifacts in `mlruns/`. Both are local and git-ignored. A check run confirmed params,
  per-epoch metric history and artifacts work. View runs with
  `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

### Tooling

- Ruff (lint and format) and pytest are configured in `pyproject.toml`. pre-commit runs local hooks
  that use the project's own tools through `uv run`, so the ruff version matches CI. The hooks
  are: ruff check and format, a large-file check, private-key detection, YAML/TOML checks, and a
  hook that blocks data images, `.env`, model weights, `mlruns/`, `models/` and `dist/`.
- Smoke tests: the package imports, and importing it does not pull in PyTorch.

## 2026-12-20: M1 Data

### Roboflow dataset
- Downloaded with `scripts/download_data.py` (the `roboflow` package, key from `.env`; the key is
  never printed). The project has **only version 1** (2023-10-20), so there is no un-augmented
  version to prefer. It is a **classification** project (one folder per class, single label), not
  object detection, so no box-to-label rules were needed. 1,768 files, all 640×640, stretched to
  a square by Roboflow.
- **Finding: most files are the uploader's augmented copies.** File names give the source image
  (`..._aug_N...`). The 1,768 files come from 212 sources, which are 207 distinct pictures. Seen
  on contact sheets, the copies are rotated with a grey fill, flipped (also upside down), zoomed
  and re-contrasted, and the copies without an `_aug_` suffix are edited too.
- **Finding: the export's own train/valid/test split leaks.** 94 % of valid and 97 % of test files
  are copies of a picture that is also in train. Any result on that split would be inflated.
  **Decision:** make our own split.
- **Finding: the normal class is FETAL_PLANES_DB.** All 102 normal sources are FETAL_PLANES_DB
  brain images from 31 patients (709–740), all from the paper's training split. The anomaly images
  come from one other, unnamed source. This is exactly the source mixing the brief wanted to avoid,
  and it cannot be undone with this dataset. The normals are also full screen captures (logo,
  settings text, grey-scale bar), unlike the anomaly images. M2 crops to the scan sector; the
  model's heatmaps are checked against this in M3 and M6.
- **Finding: images are stretched.** The normals' FETAL_PLANES_DB originals are 1.45–1.63:1, so
  heads are squeezed sideways in the training images. Real uploads are not. To handle in M2
  (options: aspect-ratio jitter in augmentation, or stretching uploads the same way).

### De-duplication and cases
- **Decision: three levels.** Files → sources (by name), sources → pictures (identical MD5, or pHash
  plain/mirrored within 6 bits), pictures → cases (same FETAL_PLANES_DB patient; or same class and
  same number in `Copy-of-<class>-<number><letter>`). Cases are what the split keeps together.
- **Why group anomaly images by number:** on contact sheets, same-class images that share the
  number (for example `encephalocele-20a/20b/20c`, `m-magna-29b/29c/29n`) look like frames of one
  case. The number may be a gestational week; grouping on it can only make the split stricter.
- **pHash threshold 6** was set by viewing pairs: every pair at 0–6 bits was the same picture,
  and at 8 bits the first different pictures appear.
- pHash only finds copies made with the same edit, so `scripts/find_near_duplicates.py` also ranked
  every cross-case pair by DINO ViT-S/16 embedding similarity (flip-averaged). The top 48 pairs
  were checked by eye at full size: no further duplicates. The top 3 were the ones pHash had found.
- **Two pictures carry two labels**: colpocephaly-36c = moderate ventriculomegaly-36b, and
  cerebellar hypoplasia_20c = moderate ventriculomegaly_20c (pixel-identical). **Decision: both
  are left out** (70 files), since a single-label model cannot learn both labels. Their cases
  are merged, so related images stay in one split.

### Split
- `scripts/build_splits.py` writes `data/splits/{roboflow_files,train,val,test}.csv` and
  `reports/data_summary.json`. Whole cases go to one split, 70/15/15 by pictures, seed 42, rare
  classes placed first. Rules: 1 case → train only; 2 cases → train + test; 3+ → all splits.
- **Result:** train 141 pictures (48 cases), val 33 (14), test 31 (15). **15 of 16 classes have
  fewer than 30 pictures after de-duplication.** Holoprosencephaly, hydranencephaly, intracranial
  tumour, mega cisterna magna and vein of Galen have **one case each**, so they cannot be both
  trained on and tested. Seven classes have no validation pictures and five have no test
  pictures. This is the stop rule's situation; the class decision is asked for at the end of M1.
  These splits are provisional until then.

### FETAL_PLANES_DB (plane check)
- Downloaded with `scripts/download_fetal_planes.py`: 2,088,522,169 bytes, MD5 matches the Zenodo
  record. 12,400 images, 1,792 patients.
- `scripts/build_plane_check_split.py`:
  - label 1 = trans-thalamic, trans-cerebellum or trans-ventricular; label 0 = abdomen, femur,
    thorax, cervix or "Other";
  - left out: 136 brain images in a non-standard plane, and all 347 images of the 31 patients
    whose brain images are the Roboflow normal class, so the plane check never sees them;
  - test = the paper's test patients; the paper's training patients are split 85/15 by patient
    into train and val.
- Result: train 732 patients (1,217 brain-plane / 4,544 other), val 130 (227 / 724), test 895
  (1,406 / 3,799).

### Docs and tests
- `docs/dataset_card.md` is generated by `scripts/make_dataset_card.py`. It also writes the checks
  behind the card (`reports/dataset_checks.json`) and a sample grid (git-ignored).
- Display names for misspelled folders are in `configs/data.yaml`. Hydranencephaly (`hydracenphaly`),
  mega cisterna magna (`m-magna`) and porencephaly (`polencephaly`) are assumed readings, to confirm.
- Tests: `tests/test_data.py` covers name parsing, case keys, union-find, pHash pairs, conflicts and
  the split rules on synthetic inputs. `tests/test_splits.py` checks the committed CSVs: no picture
  or case in two splits, conflicts left out, labels match the config, and no plane-check patient
  overlaps the Roboflow normals.

## 2026-12-20: M1 decision, M2 started

- **Class decision (user): option A, keep all 16 classes.** The five single-case classes
  (holoprosencephaly, hydranencephaly, intracranial tumour, mega cisterna magna, vein of Galen)
  stay in the model and the app; the results will mark them "not measurable: one case in the
  dataset". The M1 splits are therefore final as committed.
- **Correction to the M1 notes:** the Roboflow normals are the full FETAL_PLANES_DB frames squeezed
  to 640×640 (not cropped), but the uploader erased the machine logo and the settings text panel.
  The grey-scale bar and depth ticks remain. The dataset card is updated.
- **M2 in progress: scan-area mask** (scratch probes on every picture, not committed):
  - "dark or flat pixels touching the border are background" cut dark fluid out of the scan (an
    arachnoid cyst lost its cyst; a dark tumour image kept 1 %): rejected;
  - the convex hull of the largest textured region fixed that, but missed parts of dark images;
  - the convex hull of all textured regions above 0.5 % of the frame covers every picture checked,
    but takes in FETAL_PLANES_DB text panels. The next version leaves thin bright strokes (text,
    ticks) out of the mask computation only, never out of the image; it has run but is not
    reviewed yet.
  - **Decision:** no brightness-based inpainting inside the scan. In this data the "small bright
    marks" are tissue echoes, not overlays, and removing them would damage anatomy unevenly by
    class. Only coloured marks will be inpainted.

## 2026-12-20: M2 preprocessing (done)

The user asked me to finish the whole project without stopping at each milestone, so from here
on milestones are logged but not paused at.

**Algorithm** (`src/fetalscan/preprocess.py`, used by training through the cache and by the app):
1. Decode by file content (not name): JPEG, PNG (and BMP/TIFF/WebP via Pillow, EXIF rotation
   applied) or DICOM (first frame of multi-frame files; MONOCHROME1 inverted; VOI LUT/window when
   present, else min-max for >8-bit; RGB converted). Unsupported compression, empty, unreadable or
   tiny (<32 px) inputs raise `UnsupportedImageError` with a plain message. Strongly coloured pixels
   (max-min channel > 40) are noted as possible coloured calipers.
2. Grey, longer side scaled to 640 px (working size).
3. Scan area = convex hull of the "thick textured regions": 5x5 local std >= 1.5, computed on a
   copy where very dark frames are brightened (99th percentile to 160, gain <= 8) and thin bright
   strokes are removed; closing 5 px; opening 21 px (zero border); regions >= 0.5 % of the frame.
   Outside the area is set to black (margins, grey rotation fill, text panels, grey-scale bars,
   depth ticks). Inside it, thin bright strokes on a flat background (screen text) are set to black.
4. Coloured marks inside the area are inpainted (OpenCV TELEA).
5. Crop to the area's bounding box, pad to square with black, resize to 224 (INTER_AREA).
   `to_model_input` replicates to 3 channels and applies ImageNet normalisation.

**What was tried and rejected** (scratch probes on every picture, viewed as contact sheets):
- "dark or flat pixels touching the border are background": cut dark fluid out of the scan;
- hull of the largest textured region: missed parts of dark images;
- hull of all large textured regions: took in FETAL_PLANES_DB text panels and grey-scale bars;
- the 21 px opening with OpenCV's default border kept grey-scale bars touching the image edge
  (fixed with a zero border);
- heavily darkened augmented copies (two encephalocele files kept 2 % of the frame): fixed by
  brightening dark frames when finding the area (the image itself is not brightened);
- a first text rule ("thin bright strokes away from thick regions") blanked thin echoes inside
  205 of 282 normal files. Replaced by "on a flat background": now 0 Roboflow files are touched,
  and 107 of a sample of 200 FETAL_PLANES_DB validation screenshots have small text removed.

**Measured** (`scripts/preprocess_dataset.py` -> `reports/preprocess_summary.json`): median share
of the frame inside the scan area 0.55-0.88 by class; crop aspect about 1.0 (expected: Roboflow
squeezed every image to 640x640); 0 files with coloured marks; 0 Roboflow files with text strokes
blanked. Before/after sheets for every class and every FETAL_PLANES_DB plane:
`scripts/preprocess_grid.py` -> `reports/figures/scans/preprocess_grid_*.png` (not committed).

**Text and calipers.** The training images have no text or calipers inside the scan (M1), so
inpainting has nothing to act on in training. White calipers inside the anatomy of a real upload
are *not* removed: in this data the small bright marks inside the scan are tissue echoes, and a
brightness rule would damage them unevenly by class. Grad-CAM checks (M3 quick check and M6
energy check) look for heatmaps outside the scan area or on the crop border instead.

**Cache.** `data/processed/roboflow.npy` (1,698 files, 33 s) and `plane_check.npy` (11,917
files, about 110 s) with 8 processes; a fingerprint of preprocess.py is stored and checked on load.

**Tests.** 13 synthetic tests: fan with text, bar and ticks; grey fill; coloured caliper;
aspect/padding; file vs bytes parity; JPEG/PNG/DICOM (MONOCHROME1, multi-frame, RGB, 16-bit
with a VOI window); errors; no torch import at runtime.

## 2026-12-20: M3 training set-up

- Models: baseline CNN (from scratch, about 1.7 M parameters), ResNet-50, EfficientNet-B0,
  DenseNet-121, MobileNetV3-Large and ConvNeXt-Tiny (timm ImageNet weights). All end in feature
  map -> GAP -> dropout 0.3 -> linear, so the CAM is exact (ConvNeXt's LayerNorm is applied at
  every position before pooling; MobileNetV3's extra 1280-unit head layer is dropped).
- Each training picture is equally likely to be drawn (file weight 1/copies); class weights are
  1/sqrt(pictures in class), normalised. Full inverse-frequency weights would give the
  single-picture classes 71x the weight of normal; the square root is a compromise (not tuned).
- AdamW, warmup + cosine, head-only for the first 2 epochs, AMP fp16, batch 32, up to 40 epochs
  (80 for the baseline), early stop after 12 (20) epochs without a better validation macro-F1.
- Validation metrics are picture-weighted (each file 1/copies); macro-F1 is over the 10 classes
  that have validation pictures.
- Augmentation: horizontal flip, rotation +-15 deg, scale 0.87-1.13 independently in x and y
  (aspect jitter), shift +-6 %, brightness/contrast +-0.2, multiplicative noise 0.85-1.15.
- Sweep: 6 architectures x seeds 0, 1, 2 (`scripts/sweep.py`). First started at 05:08 as a
  detached process; it was killed when the previous Claude Code session ended (at 07:44 only an
  unfinished `baseline_cnn_s0.pt` existed, no run had finished and the GPU was idle). The sweep
  was made resumable (a run counts as done only when its summary JSON exists) and restarted at
  07:44:56 as a tracked background job; it re-trained every run from scratch. Warm epochs take
  2-4 s; the first epoch about 80 s (Windows worker start-up). Peak GPU memory 1.4 GB for
  EfficientNet-B0; the whole sweep stayed under 2.7 GB of the 6 GB.

## 2026-12-20: Plane check (M4, part)

- MobileNetV3-Large, brain plane (trans-thalamic, trans-ventricular, trans-cerebellar) vs every
  other FETAL_PLANES_DB view, with the Roboflow training pictures as extra brain examples;
  split by patient (`scripts/build_plane_check_split.py`), trained by `scripts/train_plane_check.py`
  (7 epochs, 4.3 min, restarted at 07:45 with the sweep for the same reason).
- Acceptance threshold set on validation as the highest threshold that still accepts at least
  99 % of brain planes in both validation sources (FETAL_PLANES_DB patients and Roboflow
  pictures), so wrong views are rejected as often as possible without turning away real brain
  scans: 0.969 (`reports/plane_check_val.json`). Test numbers come from
  `scripts/evaluate.py`.
- A simple colour test also rejects ordinary colour photos before the model runs.

## 2026-12-20: Backend, interface, tests and package (M7-M9, built while training ran)

- Backend (FastAPI, ONNX Runtime, no PyTorch): health, predict (20 MB limit, file type read
  from the bytes, 413/415/422/503 errors), PDF report (ReportLab), clinician decision, history,
  model information, demo samples. SQLite audit log keeps the SHA-256 and the result, never the
  image; uploads are kept in memory for the report only (`FSC_STORE_UPLOADS=true` to keep them).
  Binds to 127.0.0.1; `/docs` off unless `FSC_ENABLE_DOCS=true` (its assets come from a CDN).
- Heatmap: exact CAM from the ONNX feature map and head weights, scaled exactly as
  pytorch-grad-cam does (ReLU, min-max, resize, min-max; a test compares the two to 1e-3). For
  display only, the map is smoothed (Gaussian, sigma = size/64), faded at the scan edge and given
  a soft opacity ramp, so it no longer shows hard 7 x 7 blocks. The "energy inside the scan"
  check uses the unsmoothed map.
- Interface (React 19, Vite, TypeScript; Instrument Sans bundled locally, no CDN): Analyse
  (upload or sample, ultrasound-monitor viewer with Scan / Heatmap / Compare and an opacity
  slider, result with confidence ring, top three, referral banner, PDF and the clinician's
  assessment), History (audit log), Model performance (every number read from reports/*.json,
  each block naming its script), About. Checked by screenshot at 1366 x 657 (a maximised
  window on 1366 x 768), 1024 and 390 px wide; no console errors. The Chrome extension was not
  connected, so screenshots came from headless Chrome (puppeteer-core) on the same machine.
- Tests: 84 pass (referral rule, metrics, CAM vs pytorch-grad-cam, ONNX export parity, pipeline
  and API with tiny hand-built ONNX models, PDF text, audit log, runtime imports without
  PyTorch).
- Windows package (`scripts/make_release.py`): start.bat installs Python 3.12.16 and the hashed
  runtime requirements into the app folder with a bundled uv.exe (nothing system-wide, no admin
  rights), waits for /api/health and opens the browser; stop.bat; benchmark.bat. Tested with
  development models from fresh folders with spaces in the path and PATH cut to the Windows
  folders: first start 24 s on this connection (downloads about 100 MB), later starts about
  7 s, a moved folder repairs itself, and the offline zip starts with the internet blocked.
  Found and fixed: the launcher's local health check went through HTTP_PROXY, so start.bat would
  have timed out on a network with a proxy.
- CI (GitHub Actions) and Docker were written but cannot run on this laptop (no WSL2 or Docker
  engine); they will run on GitHub after the first push.

## 2026-12-20: M3 results and M4 selection, calibration and threshold

- Sweep finished at 08:46 (18 runs, none failed). Validation macro-F1, mean +- SD over 3 seeds
  (`reports/val_comparison.json`, `scripts/compare_runs.py`): every model is low and the top four
  are within noise of each other; table and chart in results.md section 2.
- Latency of each classifier alone through ONNX Runtime, 4 threads: all far under the 2 s limit
  (`reports/latency_candidates.json`, `scripts/benchmark_latency.py`).
- Selection by the rule fixed before training (`scripts/select_model.py`): ConvNeXt-Tiny had the
  highest mean, DenseNet-121, EfficientNet-B0 and MobileNetV3-Large were within one SD of it, so
  the fastest of those was taken: **MobileNetV3-Large, seed 2**. The deck names ResNet-50 and
  EfficientNet-B0, so `docs/deck_updates.md` lists the slide changes. ResNet-50 had the lowest
  validation macro-F1 of the six.
- ONNX export: largest logit difference to PyTorch 2.5e-6 (classifier) and 9.2e-7 (plane check).
- Temperature scaling on validation (`scripts/calibrate.py`): T = 1.75; ECE and NLL fell a little
  (`reports/calibration.json`). With 33 validation pictures the reliability bins are sparse.
- Referral threshold (`scripts/choose_threshold.py`): the plan's rule (smallest t that refers at
  least 97 % of abnormal validation pictures) returned **t = 0**, because the model called no
  abnormal validation picture normal. That would switch the confidence clause off completely, and
  18 abnormal validation pictures cannot resolve a 97 % target (one miss is 94 %). Decision, made
  after seeing this validation result and **before any test data was used**: a floor of 0.5. Below
  0.5 the calibrated probability of some anomaly (1 - P(normal)) exceeds P(normal) even when
  normal is the single most likely of the 16 classes, so a screening tool should refer. The floor
  is a decision boundary, not a fitted value, and it can only add referrals. On validation it
  keeps every abnormal picture referred and refers about 10 % of normal pictures instead of about
  1 % (`reports/referral_threshold.json`). Released threshold: 0.5.
- evaluate.py got `--rehearse`: the identical code on the validation split, output to
  .cache/rehearsal/ only. The rehearsal ran end to end and found three label bugs in the figures
  (tiny shares printed as 0 %, empty rows not greyed in the new counts matrix, percentages cut
  off in the heatmap grid); fixed before the test run. It also showed that most heatmaps sit on
  brain anatomy but some sit on the sector edge or the near field under the probe.
- Spec items added: a counts confusion matrix next to the normalised one; start.bat installs uv
  with its official installer (same version, into tools\, PATH untouched) if the bundled
  tools\uv.exe is missing in the normal package.

## 2026-12-20: M5 test evaluation (once), docs and interface on the real model

- `scripts/evaluate.py` ran once, 08:54:36-08:55:57, at commit fb04ac0 with a clean working tree
  (checked with `git status` just before). `reports/test_run.json` says `git_dirty: True` only
  because the marker is written at the end of the run, when the run's own new output files
  (test_metrics.json, figures) are still untracked. The test split has not been used again.
- Results are in results.md sections 4-7. In short: 16-class accuracy is modest with a wide
  interval; the referral rule referred every abnormal test picture; several classes have one or
  two test pictures and five have none. The normal-vs-abnormal figures are probably flattered,
  because every normal picture comes from FETAL_PLANES_DB and every anomaly from another source
  (dataset card, item 2); this caveat is now next to those numbers in results.md, the model card,
  the deck notes and the Model performance page.
- On test, EfficientNet-B0 (one of the comparison models) scored higher than the chosen
  MobileNetV3-Large; its scores are inside the chosen model's confidence intervals. The model was
  not changed: choosing on test results would be tuning on the test set. Stated in results.md
  section 5 and on the Model performance page.
- Grad-CAM test grid reviewed by eye: fewer than half of the heatmaps sit on brain structures
  inside the skull; the rest sit on the skull edge, the near field or below the head, also for
  correct suggestions (results.md section 7).
- The 0.5 referral floor mattered on test: some copies of abnormal pictures had "normal" as the
  top class (0.6 % of the abnormal picture weight; top-class sensitivity 99.4 %), and all of them
  had P(normal) below 0.5, so the rule with the floor referred every abnormal picture (100 %).
- Interface checked on the real model at 1366 x 657 in Chrome and Edge (headless, same machine):
  every page, the referred, not-referred and rejected states, no console errors. Fixed: chart
  text scaling in the reliability diagrams, overlapping labels in the referral chart, two-decimal
  labels and a squashed axis in the selection chart, fractional counts shown as "16.0", and the
  chosen model's row missing from the test comparison table.

## 2026-12-20: M9 release with the real model

- `scripts/make_release.py` rebuilt both zips with the released models. New
  `scripts/test_release.py` extracts a zip into a new folder whose path has spaces, runs
  start.bat with PATH cut down to the Windows system folders (offline: internet blocked by a
  proxy setting that points at a closed port), checks /api/health, analyses a sample, downloads
  its PDF, runs stop.bat, a second start and benchmark.bat, and writes
  `reports/release_test_*.json`. `scripts/update_readme_release.py` copies the numbers into the
  README, so none are typed by hand.
- Problems found and fixed on the way:
  - The test script hung at first: it read start.bat's output through a pipe, and the server
    that start.bat leaves running inherits that pipe, so it never closed. Output now goes to a
    log file. The package itself was fine (the server answered on its port).
  - The first size count said 1,011 MB after set-up. uv hard-links the packages from its cache
    into .venv, so a plain sum counted them twice; files are now counted once.
  - make_release.py printed MB as Windows shows them (1,048,576 bytes) and the test used
    decimal MB. Both now use the Windows convention, which is what File Explorer will show.
  - start.bat and README_RUN.txt promised "about 100 MB" of downloads. uv's setup log lists
    108 MB (Python 3.12 archive and the larger packages; small ones are not listed), so both now
    say about 110 MB.
- The uv fallback was tested: with tools\uv.exe deleted, start.bat installed uv with its official
  installer (pinned to the version the package was built with) and the app started.
- DLL check of the installed package (import tables read with pefile): ONNX Runtime needs
  msvcp140.dll and msvcp140_1.dll from the Microsoft Visual C++ Redistributable, which the
  package does not bundle (Python brings vcruntime140*.dll; numpy carries its own renamed copy).
  This laptop has the redistributable installed system-wide, which is why every test passed. On
  a computer without it the server would fail on start and start.bat would only say, after two
  minutes, that it did not start. Decision: do not copy Microsoft's DLLs into the package (their
  redistribution terms come with a Visual Studio licence); instead start.bat now runs
  `serve --check-runtime` first, which names the missing redistributable and gives Microsoft's
  download link (aka.ms/vc14/vc_redist.x64.exe, checked to resolve to download.visualstudio
  .microsoft.com). Tested with a simulated "DLL load failed" error (tests/test_runtime_check.py);
  it could not be tested for real here without uninstalling the redistributable.
- Not tested here: a real low-spec laptop, Windows SmartScreen on a downloaded zip (a zip made
  locally carries no download mark), and a computer without the Visual C++ Redistributable.
  These are on the checklist for Preethi's laptop.

## 2026-12-20: v0.2 enhancements: plane type, step-by-step view, patient details

Asked to "enhance and advance the project". Limits kept: the 16-class model and its test result
are not changed (its test set was used once; testing a new model on it would break the rule),
and preprocess.py is not edited (its hash is the cache fingerprint stored with the models).

- New model, plane type: names the standard axial plane of an accepted scan (trans-thalamic,
  trans-ventricular or trans-cerebellar). Each anomaly is judged on particular planes, so this
  tells the clinician what the suggestion was based on. Data: FETAL_PLANES_DB's own plane labels
  ("Other" brain images left out), the plane check's patient-level split and preprocessing cache:
  train 694 / 226 / 297 images (414 patients), validation 120 / 50 / 57 (80 patients).
  Rule fixed in the script before training (scripts/train_plane_type.py): MobileNetV3-Large,
  three seeds, best validation macro-F1 per seed and then the best seed, temperature fitted on
  validation, class-balanced draws.
- Validation (reports/plane_type_val.json): seed 0 chosen; accuracy 85.9 %, macro-F1 0.849;
  recall 93 % / 74 % / 81 %; most errors are trans-ventricular or trans-cerebellar images named
  trans-thalamic. Temperature 2.21 lowered the calibration error from 0.111 to 0.063.
- Exported to ONNX (scripts/export_plane_type.py, max logit difference 6e-6). A rehearsal of
  scripts/evaluate_plane_type.py on validation reproduced the validation numbers through ONNX.
  The test patients (FETAL_PLANES_DB's official test split) are evaluated once, next.
- App: the plane type is optional (the app works without the model file), shown with the plane
  check, written to the audit log (new columns added to older logs on start-up) and the PDF.
  Each analysis also returns pictures of the preprocessing steps, drawn from masks the pipeline
  already computes. The PDF has a patient section; details typed in the app are printed on that
  copy only and never stored (sent by POST, not in the address).
- Plane-type test, run once (11:07:35-11:07:46, reports/plane_type_test.json): 1,406 images from
  536 patients; accuracy 83.4 % (95 % CI 81.3-85.2 %, resampling patients), macro-F1 0.820;
  recall trans-thalamic 88 %, trans-ventricular 71 %, trans-cerebellar 83 %; calibration error
  0.027. As on validation, the main error is trans-ventricular images named trans-thalamic (28 %).
  The marker's `git_dirty: True` again only reflects the run's own new output files; the tree was
  clean at commit 7a1b0a7 when it started.
- On the Roboflow test pictures (no plane labels) it names 87 % trans-thalamic, 13 %
  trans-cerebellar and almost never trans-ventricular, although ventriculomegaly is usually
  measured on the trans-ventricular plane. That cannot be checked without labels; it may be a
  shift between the two image sources. The interface says the plane type was tested on
  FETAL_PLANES_DB images only.
- Correction: an earlier draft of the entry above gave 895 test patients; the report says 536
  (reports/plane_type_test.json). Calibration note: the training script's validation error
  (0.111 before, 0.063 after the temperature) was computed on mixed-precision GPU outputs; the
  exported full-precision ONNX model gives 0.073 after the temperature on the same validation
  images (scripts/evaluate_plane_type.py --rehearse). Accuracy and macro-F1 are identical in both.
- Interface (version 0.2.0), all on the Analyse page unless noted:
  - Steps view in the scan viewer: replays the processing on the uploaded image (upload in
    greyscale; scan area outlined, crop box and removed text or calipers marked; cleaned and
    cropped; the 224 x 224 network input; heatmap), with a caption per step built from numbers
    the pipeline measured on that image. Works for rejected images too, to show why.
  - Plane type next to the plane check and in the result, with the model's test accuracy quoted
    from reports/plane_type_test.json; History, the audit log and the PDF record it.
  - All 16 scores on request, and a close-call note when the top two are within 10 points.
  - For demo samples, the dataset's own label beside the result (match or differs), so wrong
    answers are visible rather than hidden.
  - Optional patient details (reference, gestational age, scan date, sonographer) printed on the
    PDF; sent in the request body, never in the address, never stored (tested).
  - Dark "reading-room" theme with its own palette (charts follow it through CSS variables),
    remembered in the browser.
  - Model page: a plane-type section; the 16-class confusion matrix now numbers its columns so
    it fits its card at 1366 px (before, the last columns were behind a horizontal scroll).
- Tests: 96 pass (9 new: plane type optional and calibrated, not run on rejected images, step
  pictures and their numbers, API fields, report details printed but not stored, older audit
  logs migrated). The PDF test caught the "Plane type (model)" label wrapping in its 24 mm
  column; the label is now "Plane type" with "(54%, model)" in the value.
- The release builder ships plane_type.onnx/.json and the two plane-type reports when present.
- Bug found on review before the release tests: the patient-details form kept what was typed
  when the next scan was analysed, so one patient's details could reach the next report. Fixed by
  giving the form a fresh state per analysis. The first version of that fix reused the
  assessment form's React key, which made the report block render twice after the next
  re-render; the screenshot run caught it in Chrome and Edge, and the forms now have distinct
  keys. A browser check confirms the form is empty after a new analysis.
- Release 0.2.0, built from 02896c4 and tested three ways by scripts/test_release.py
  (reports/release_test_*.json, README table): zips 46.9 / 153.9 MB (the plane-type model adds
  about 10.5 MB); first start 21.4 s online, 18.7 s offline with the internet blocked, 24.7 s with
  the uv installer fallback; later starts 7.4-7.9 s; benchmark.bat median 0.18-0.19 s per scan,
  now including the plane-type model. These runs had no other server running; the 0.1.0 runs
  (0.22 s) had the demo server running.
- Demo copy (E:\preethi\FetalScanCheck) refreshed to 0.2.0 from the offline zip and started with
  start.bat; its 0.1.0 audit log gained the plane-type columns and History is still empty.
  Screenshots for slide 14: reports/figures/scans/ui/v0.2/ (not committed: they show scans).
- Left for the user to delete: ".cache/release test" (release-test folders, including a partial
  one, "online run 114013", from a run stopped to fix the patient-details bug).

## 2026-12-20 (afternoon): version 0.2.1 for Preethi's laptop

- Her laptop, from a photo of its Settings > System > About screen: HP Pavilion 14, 12th Gen
  Intel Core i5-1235U, 16 GB RAM, 64-bit Windows 11, Edge and Chrome installed. That runs the
  existing Windows x64 package as it is; the 16-class model, the plane models and every test result
  stay unchanged. Not known yet: its display resolution and scale (the checklist now asks), and its
  speed (benchmark.bat on that laptop; nothing is claimed until it has run).
- Decisions by the user: the layout must fit all three likely screen settings; the guide watches
  on the laptop screen, not a projector; the app keeps opening in a normal browser tab; add a
  desktop icon, a source-code copy and a demo script.
- Layout problem found by measuring the Analyse page in Edge at the page sizes a maximised tab
  leaves (1920 x 1080 at 150 % -> about 1280 x 591; 1366 x 768 at 100 % -> 1366 x 639;
  1920 x 1080 at 125 % -> 1536 x 735): at 1280 x 591 the referral box started below the bottom
  edge and the report button further down; at 1366 x 639 the referral box was cut in half.
  Fix: the result column now goes suggestion, referral advice, scores, plane, report, assessment;
  the dataset label became a small chip under the suggestion; "Show all 16" moved into the
  "Top three" row and swaps the list; the heatmap slider moved into the scan panel's header so the
  view buttons no longer wrap at 1280 px; and pages up to 780 px high get tighter spacing and a
  scan sized to the window. Measured again: everything through the report button shows at all
  three sizes, there is no horizontal scrolling, and 1920 x 951 is unchanged. These checks used a
  headless-browser script during development, not a repository script.
- Desktop icon: packaging/windows/make_desktop_icon.bat creates "FetalScan Check.lnk" on the
  desktop (PowerShell and the Windows shell; no execution-policy change), with
  packaging/windows/fetalscan.ico drawn from the app logo by scripts/make_icon.py.
  scripts/test_release.py now runs it with the shortcut sent to a test folder and reads the
  shortcut back.
- Source copy: scripts/make_release.py also writes dist/FetalScanCheck_source.zip with
  `git archive HEAD` plus ABOUT_THIS_COPY.txt: the committed code, docs, results and charts,
  without data, dataset images or model weights.
- Demo script: scripts/make_demo_script.py writes docs/demo_script.md and docs/demo_script.pdf
  (shipped as DEMO_SCRIPT.pdf): ten click-and-say steps on page 1 and short answers on page 2.
  Every number is read from reports/*.json; the PDF is byte-for-byte reproducible.
- docs/laptop_checklist.md rewritten for her laptop. It recommends the offline zip, because
  college networks often block the downloads the normal zip makes on its first start.
- Release 0.2.1 built from ba6d2f1 and tested three ways by scripts/test_release.py, now also
  running make_desktop_icon.bat into a test folder: the shortcut points at start.bat, starts in
  the app folder and uses fetalscan.ico, in all three runs. Zips 46.9 / 153.9 MB, source zip
  1.2 MB. The timings (first start 21-34 s, later starts about 9 s, 0.25-0.26 s per scan) are
  slower than 0.2.0's because this laptop was on battery power: the release tests now record
  mains or battery, and the README table says which. The analysis code is the same as 0.2.0.

## 2026-12-20 (afternoon): GitHub

- With the user's yes, created the private repository sumzbiz/fetal-abnormality-detection and
  pushed main. The login needed the extra `workflow` permission (granted by the user) because the
  repository contains .github/workflows/ci.yml. The first CI run on GitHub passed.
- Published release v0.2.1 (tag on ba6d2f1, the commit the zips were built from) with
  FetalScanCheck.zip, FetalScanCheck_offline.zip and the three ONNX models with their JSON files,
  checked to be byte-identical to the models inside the zips. The source zip was not uploaded:
  GitHub offers the same source archive for every tag.
- With the user's yes, deleted the leftover test installs in .cache/release test (8.1 GB freed).
