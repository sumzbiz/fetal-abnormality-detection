"""Basic package checks."""

import subprocess
import sys


def test_package_imports() -> None:
    import fetalscan

    assert fetalscan.__version__


def test_package_import_does_not_pull_in_torch() -> None:
    # The runtime on Preethi's laptop has no PyTorch, so importing the package must not need it.
    code = "import sys, fetalscan; assert 'torch' not in sys.modules, 'torch was imported'"
    subprocess.run([sys.executable, "-c", code], check=True)
