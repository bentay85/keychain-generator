"""The helper processes that run the AI models."""

import hashlib
import subprocess
import sys

import numpy as np
import pytest

from backend import modelhelper
from backend.constants import BIREFNET_FP16

from conftest import DISC, MODEL_HOME, SAMPLE, overlap


@pytest.fixture
def loaded(monkeypatch):
    """Where the real BiRefNet was loaded, in this process."""
    real, seen = modelhelper._session, []

    def session(path, providers):
        seen.append(providers[0])
        return real(path, providers)

    monkeypatch.setattr(modelhelper, "MODEL_DIR", MODEL_HOME / "models")
    monkeypatch.setattr(modelhelper, "_session", session)
    return seen


def test_gpu_failure_falls_back_to_the_cpu(monkeypatch, loaded):
    real = modelhelper.Remover._mask

    def mask(session, picture):
        if len(loaded) == 1:  # a failure of the graphics card can only be made up
            raise RuntimeError("The GPU will not respond")
        return real(session, picture)

    monkeypatch.delenv("KEYCHAIN_GENERATOR_CPU", raising=False)
    monkeypatch.setattr(modelhelper.Remover, "_mask", staticmethod(mask))
    got = modelhelper.Remover().remove(BIREFNET_FP16, SAMPLE)
    assert overlap(got > 127, DISC) > 0.95
    assert loaded == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_a_model_loaded_ahead_is_used_once(monkeypatch, tmp_path, loaded):
    remover = modelhelper.Remover()
    with monkeypatch.context() as empty:
        empty.setattr(modelhelper, "MODEL_DIR", tmp_path)
        remover.warm()
    assert not loaded  # never downloads by itself
    modelhelper._model_files(BIREFNET_FP16)
    remover.warm()
    assert len(loaded) == 1
    remover.remove(BIREFNET_FP16, SAMPLE)
    assert len(loaded) == 1 and remover._ahead is None
    remover.remove(BIREFNET_FP16, SAMPLE)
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
