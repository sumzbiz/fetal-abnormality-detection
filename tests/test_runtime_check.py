"""The start-up check that explains a missing Microsoft Visual C++ runtime."""

import builtins

from app.backend import serve


def test_check_runtime_passes_when_packages_load():
    assert serve.check_runtime() == 0


def test_check_runtime_explains_a_missing_vc_runtime(monkeypatch, capsys):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError(
                "DLL load failed while importing onnxruntime_pybind11_state: "
                "The specified module could not be found."
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(serve.sys, "platform", "win32")
    assert serve.check_runtime() == 3
    out = capsys.readouterr().out
    assert "Visual C++ Redistributable" in out
    assert serve.VC_REDIST_URL in out


def test_check_runtime_reports_other_import_errors(monkeypatch, capsys):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("No module named 'cv2'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert serve.check_runtime() == 3
    assert "could not be loaded" in capsys.readouterr().out
