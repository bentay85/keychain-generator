"""Entry point for `python -m backend`, used by the setup exe
(see frontend/)."""

import os
import sys


def _ensure_streams() -> None:
    """Give a windowed run (pythonw, no console) real output streams.

    sys.stdout and sys.stderr are None there, which crashes libraries that
    print. The setup exe names a file in KEYCHAIN_GENERATOR_OUTPUT so it can
    show start-up errors.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    path = os.environ.get("KEYCHAIN_GENERATOR_OUTPUT") or os.devnull
    try:
        stream = open(path, "w", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


if __name__ == "__main__":
    _ensure_streams()
    # imported after the streams exist, so an import error is recorded too
    from backend.server import main

    main()
