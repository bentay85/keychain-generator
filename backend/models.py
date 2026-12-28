"""The app's side of the AI models, which run in processes of their own
(modelhelper.py), so that loading and running them never freezes the window.

warm() starts them early, so a model is loaded before it is needed.
"""

from __future__ import annotations

import atexit
import logging
import os
import pickle
import subprocess
import sys
import threading

logger = logging.getLogger("keychain_generator.models")


class ModelError(RuntimeError):
    """The model failed; the text is the end of what went wrong."""


class Helper:
    """One helper process, started when it is first needed."""

    def __init__(self, role: str):
        self._role = role
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()  # one request at a time
        self._start_lock = threading.Lock()
        self._cpu = False
        self._stopped = False

    def start(self) -> subprocess.Popen:
        with self._start_lock:
            if self._stopped:
                raise ModelError("the app is closing")
            process = self._process
            if process is None or process.poll() is not None:
                env = dict(os.environ)
                if self._cpu:
                    env["KEYCHAIN_GENERATOR_CPU"] = "1"
                process = self._process = subprocess.Popen(
                    [sys.executable, "-s", *(["-P"] if sys.flags.safe_path else []),
                     "-m", f"{__package__}.modelhelper", self._role],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self._errors(),
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                logger.info("models: %s helper started, pid %d", self._role, process.pid)
            return process

    @staticmethod
    def _errors():
        """Where the helper's messages go: the app's own error output."""
        try:
            sys.stderr.fileno()
            return sys.stderr
        except (AttributeError, OSError, ValueError):
            return subprocess.DEVNULL

    def call(self, name: str, *args):
        """Run a method of the helper and wait for its result. If the process
        dies (a graphics driver can take it down), try once more on the CPU."""
        with self._lock:
            for last in (False, True):
                process = self.start()
                try:
                    pickle.dump((name, args), process.stdin, protocol=5)
                    process.stdin.flush()
                    ok, result, seconds = pickle.load(process.stdout)
                    break
                except (OSError, EOFError, ValueError, pickle.UnpicklingError) as exc:
                    process.kill()
                    process.wait()
                    if self._stopped or last:
                        raise ModelError("the AI model stopped unexpectedly") from exc
                    logger.warning("models: %s helper died, using the CPU", self._role)
                    self._cpu = True
        if not ok:
            raise ModelError(result)
        logger.debug("models: %s took %.2fs", name, seconds)
        return result

    def stop(self) -> None:
        with self._start_lock:
            self._stopped = True
            if self._process is not None and self._process.poll() is None:
                self._process.kill()


REMOVER = Helper("remove")
SELECTOR = Helper("select")


def warm() -> None:
    """Load both models in the background. Returns at once."""
    for helper in (SELECTOR, REMOVER):
        try:
            helper.start()
        except (OSError, ModelError):
            logger.warning("models: could not start ahead", exc_info=True)


def stop() -> None:
    """End the helpers, also in the middle of a run."""
    for helper in (SELECTOR, REMOVER):
        helper.stop()


atexit.register(stop)
