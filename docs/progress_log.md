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
