"""The process that runs an AI model: python -m backend.modelhelper remove|select

Started by models.py. Loading a model blocks a whole Python process for
seconds, so it must not happen in the one with the window. The model is
loaded ahead, used once and loaded again: a fresh one holds about 0.1 GB of
graphics memory, a used one up to 5 GB.

It reads pickled requests (name, arguments) from stdin and answers
(ok, result, log text) on stdout. It ends when stdin closes, so it never
outlives the app.
"""

from __future__ import annotations

import gc
import hashlib
import os
import pickle
import sys
import time
import traceback
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import BIREFNET_FILES, BIREFNET_FP16, SELECT_FILES, SELECT_MODEL
from .paths import MODEL_DIR

FILES = {BIREFNET_FP16: BIREFNET_FILES, SELECT_MODEL: SELECT_FILES}
CPU = ["CPUExecutionProvider"]


def _is_here(model: str) -> bool:
    return all(
        path.is_file() and path.stat().st_size == size
        for path, (_, _, size, _) in zip(_paths(model), FILES[model])
    )


def _paths(model: str) -> list[Path]:
    return [MODEL_DIR / model / name for name, *_ in FILES[model]]


def _model_files(model: str) -> list[Path]:
    """The files of a model; missing ones are downloaded and checked."""
    paths = _paths(model)
    for path, (_, url, size, sha256) in zip(paths, FILES[model]):
        if not path.is_file() or path.stat().st_size != size:
            _download(url, path, sha256)
    return paths


def _download(url: str, path: Path, sha256: str) -> None:
    print("models: downloading", path.name, file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    found = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as target:
            while block := source.read(1 << 20):
                found.update(block)
                target.write(block)
        if found.hexdigest() != sha256:
            raise OSError(f"{path.name}: the download is damaged, please try again")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _session(path: Path, providers: list[str]):
    import onnxruntime

    return onnxruntime.InferenceSession(str(path), _options(), providers=providers)


def _providers() -> list[str]:
    """DirectML runs on any DirectX-12 GPU (NVIDIA / AMD / Intel); without
    one, onnxruntime uses the CPU by itself."""
    return CPU if os.environ.get("KEYCHAIN_GENERATOR_CPU") else ["DmlExecutionProvider", *CPU]


def _options():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    # Same masks, far less memory: with graph fusion BiRefNet needs several
    # times as much RAM and graphics memory, and is slower. The arena
    # only helps repeated runs, and costs 5 GB on the CPU.
    options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    options.enable_cpu_mem_arena = False
    return options


class Remover:
    """Background removal with BiRefNet."""

    SIZE = (1024, 1024)  # what the model was trained on
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self):
        self._ahead: tuple | None = None  # (model name, session)

    def warm(self) -> None:
        if _is_here(BIREFNET_FP16):
            self._ahead = (BIREFNET_FP16, self._load(BIREFNET_FP16, _providers()))

    @staticmethod
    def _load(name: str, providers: list[str]):
        return _session(_model_files(name)[0], providers)

    @classmethod
    def _mask(cls, session, picture: Image.Image) -> Image.Image:
        """Run the model: a grey mask of the picture's size, 255 = keep."""
        small = np.array(picture.convert("RGB").resize(cls.SIZE, Image.Resampling.LANCZOS))
        pixels = (small / max(small.max(), 1e-6) - cls.MEAN) / cls.STD
        pixels = pixels.transpose(2, 0, 1)[None].astype(np.float32)
        found = session.run(None, {session.get_inputs()[0].name: pixels})[0][0, 0]
        found = 1 / (1 + np.exp(-found))
        low, high = found.min(), found.max()
        found = (found - low) / max(high - low, 1e-6)
        mask = Image.fromarray((found * 255).astype(np.uint8))
        return mask.resize(picture.size, Image.Resampling.LANCZOS)

    def remove(self, name: str, image: np.ndarray) -> np.ndarray:
        from .imaging import array_to_pil, mask_to_array

        picture = array_to_pil(image)
        ahead, self._ahead = self._ahead, None
        session = ahead[1] if ahead is not None and ahead[0] == name else None
        del ahead
        mask = None
        try:
            if session is None:
                session = self._load(name, _providers())
            print("models: remove on", session.get_providers()[0], file=sys.stderr)
            mask = self._mask(session, picture)
        except Exception:
            if _providers() == CPU:
                raise
            # e.g. the graphics card ran out of memory or was reset
            traceback.print_exc()
        del session
        gc.collect()  # frees the graphics memory
        if mask is None:
            mask = self._mask(self._load(name, CPU), picture)
        return mask_to_array(mask)


class Selector:
    """SAM 2.1: reads a picture once, then answers clicks and boxes."""

    def __init__(self):
        self._encoder = self._decoder = None
        self._pictures: dict[int, dict] = {}  # the last ones read

    def warm(self) -> None:
        if _is_here(SELECT_MODEL):
            self._load(_providers())

    def _load(self, providers: list[str]) -> None:
        encoder, _, decoder, _ = _model_files(SELECT_MODEL)
        if self._encoder is None:
            self._encoder = _session(encoder, providers)
        if self._decoder is None:
            self._decoder = _session(decoder, providers)

    def _run(self, work: Callable):
        """Do the work on the graphics card, or on the CPU if that fails."""
        try:
            self._load(_providers())
            return work()
        except Exception:
            if _providers() == CPU:
                raise
            traceback.print_exc()
        self._encoder = self._decoder = None
        gc.collect()
        os.environ["KEYCHAIN_GENERATOR_CPU"] = "1"
        self._load(CPU)
        return work()

    def read(self, token: int, pixels: np.ndarray) -> None:
        """Read a picture (a float32 array, 1 x 3 x 1024 x 1024)."""
        found = self._run(lambda: self._encoder.run(None, {"pixel_values": pixels}))
        self._encoder = None  # used: it holds almost 1 GB of graphics memory
        gc.collect()
        while len(self._pictures) > 1:
            del self._pictures[min(self._pictures)]
        self._pictures[token] = {f"image_embeddings.{i}": e for i, e in enumerate(found)}

    def answers(self, token: int, points, labels, boxes) -> tuple[np.ndarray, np.ndarray] | None:
        """Scores and masks, or None if the picture has to be read again."""
        picture = self._pictures.get(token)
        if picture is None:
            return None
        prompt = {"input_points": points, "input_labels": labels, "input_boxes": boxes}
        scores, masks, _ = self._run(lambda: self._decoder.run(None, {**prompt, **picture}))
        return scores[0, 0].astype(np.float32), masks[0, 0].astype(np.float32)


def main(role: str) -> None:
    # stdout carries the answers: whatever libraries print goes to stderr
    requests = os.fdopen(os.dup(0), "rb")
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = sys.stderr
    served = {"remove": Remover, "select": Selector}[role]()
    while True:
        try:
            if role == "remove" or served._encoder is None:
                served.warm()
        except Exception:
            traceback.print_exc()  # the request tries again and reports it
        try:
            name, args = pickle.load(requests)
        except EOFError:
            return
        t0 = time.perf_counter()
        try:
            reply = (True, getattr(served, name)(*args))
        except Exception:
            reply = (False, traceback.format_exc())
        pickle.dump((*reply, time.perf_counter() - t0), replies, protocol=5)
        replies.flush()
        del args, reply


if __name__ == "__main__":
    main(sys.argv[1])
