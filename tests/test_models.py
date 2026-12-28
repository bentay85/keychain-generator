"""The helper processes that run the AI models."""

import hashlib
import subprocess
import sys

import numpy as np
import pytest


def _fake_sessions(monkeypatch, loaded):
    from types import SimpleNamespace

    from backend import modelhelper

    class Session:
        def __init__(self, provider):
            self.provider = provider
            loaded.append(provider)

        def get_providers(self):
            return [self.provider]

        def get_inputs(self):
            return [SimpleNamespace(name="picture")]

        def run(self, _outputs, inputs):
            if self.provider != "CPUExecutionProvider" and "broken" in loaded:
                raise RuntimeError("The GPU will not respond")
            pixels = inputs["picture"]
            assert pixels.shape == (1, 3, 1024, 1024) and pixels.dtype == np.float32
            return [np.where(pixels[:, :1] > 0, 20, -20).astype(np.float32)]

    monkeypatch.setattr(modelhelper, "_model_files", lambda name: [name])
    monkeypatch.setattr(modelhelper, "_session", lambda path, providers: Session(providers[0]))
    monkeypatch.delenv("KEYCHAIN_GENERATOR_CPU", raising=False)
    return modelhelper.Remover()


def _half_white():
    image = np.full((20, 30, 4), 255, np.uint8)
    image[:, :15, :3] = 0
    return image


def test_gpu_failure_falls_back_to_the_cpu(monkeypatch):
    loaded = ["broken"]
    got = _fake_sessions(monkeypatch, loaded).remove("m", _half_white())
    assert got.shape == (20, 30) and (got[:, :13] < 3).all() and (got[:, 17:] > 252).all()
    assert loaded == ["broken", "DmlExecutionProvider", "CPUExecutionProvider"]


def test_a_model_loaded_ahead_is_used_once(monkeypatch, tmp_path):
    from backend.constants import BIREFNET_FP16 as name

    loaded = []
    remover = _fake_sessions(monkeypatch, loaded)
    from backend import modelhelper

    monkeypatch.setattr(modelhelper, "MODEL_DIR", tmp_path)
    monkeypatch.setitem(modelhelper.FILES, name, [(f"{name}.onnx", "", 0, "")])
    remover.warm()
    assert not loaded  # never downloads by itself
    (tmp_path / name).mkdir()
    (tmp_path / name / f"{name}.onnx").touch()
    remover.warm()
    assert len(loaded) == 1
    image = _half_white()
    remover.remove(name, image)
    assert len(loaded) == 1 and remover._ahead is None
    remover.remove(name, image)
    assert len(loaded) == 2


def test_helper_reports_errors_and_survives_a_crash():
    from backend import models

    helper = models.Helper("select")
    try:
        nothing = np.zeros((1, 1, 1, 2), np.float32)
        assert helper.call("answers", 5, nothing, nothing, nothing) is None
        with pytest.raises(models.ModelError, match="no_such_thing"):
            helper.call("no_such_thing")
        helper._process.kill()
        helper._process.wait()
        assert helper.call("answers", 5, nothing, nothing, nothing) is None
    finally:
        helper.stop()
    with pytest.raises(models.ModelError):
        helper.call("answers", 5, nothing, nothing, nothing)
    broken = models.Helper("no such role")
    with pytest.raises(models.ModelError, match="stopped unexpectedly"):
        broken.call("answers")


def test_missing_model_files_are_downloaded_and_checked(monkeypatch, tmp_path):
    from backend import modelhelper
    from backend.constants import DEFAULT_MODEL, MODELS

    names = [model for _, model in MODELS]
    assert DEFAULT_MODEL in names and set(names) <= modelhelper.FILES.keys()

    source = tmp_path / "source.bin"
    source.write_bytes(b"a model")
    good = hashlib.sha256(b"a model").hexdigest()
    monkeypatch.setattr(modelhelper, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setitem(modelhelper.FILES, "m", [("m.onnx", source.as_uri(), 7, "0" * 64)])
    with pytest.raises(OSError, match="damaged"):
        modelhelper._model_files("m")
    assert not list((tmp_path / "models" / "m").iterdir())
    monkeypatch.setitem(modelhelper.FILES, "m", [("m.onnx", source.as_uri(), 7, good)])
    [path] = modelhelper._model_files("m")
    assert path.read_bytes() == b"a model" and modelhelper._is_here("m")
    source.unlink()
    assert modelhelper._model_files("m") == [path]  # not downloaded again


def test_heavy_packages_stay_out():
    code = (
        "import sys, backend.server, backend.modelhelper, backend.imaging, backend.export_build;"
        "assert not {'rembg', 'cv2', 'numba', 'llvmlite', 'PySide6'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
