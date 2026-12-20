"""The app must run with the runtime dependencies only: no PyTorch or training libraries."""

import subprocess
import sys

TRAINING_ONLY = ["torch", "timm", "albumentations", "sklearn", "pandas", "matplotlib", "scipy"]
TRAINING_ONLY += ["mlflow", "yaml", "pytorch_grad_cam", "onnx"]


def test_backend_imports_no_training_libraries():
    code = (
        "import sys; import app.backend.main, fetalscan.inference, fetalscan.cam, "
        "fetalscan.referral, app.backend.report_pdf; "
        f"print([m for m in {TRAINING_ONLY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd="."
    ).stdout.strip()
    assert out == "[]", f"runtime imports pulled in: {out}"
