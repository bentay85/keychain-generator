"""The real setup page, outside the screen (SetupDrive.cs).

It downloads from a server in this file: uv is a stand-in (FakeUv.cs) that
"installs" the Python and the packages of this checkout, and the models are a
few made-up bytes. The app that it then starts is the real one.
"""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.constants import BIREFNET_FP16, SELECT_MODEL

from conftest import ROOT

FOLDERS = {"app", "logs", "models", "python", "template", "uv", "venv"}  # cache is gone when done


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Web:
    """Serves files. ``stall``: sends half of this one, once, then nothing.
    ``damage``: sends this one with a wrong byte, once."""

    def __init__(self):
        self.files, self.asked, self.stall, self.damage = {}, [], None, None
        web = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = web.files[self.path]
                start = self.headers.get("Range")
                web.asked.append((self.path, start))
                at = int(start.removeprefix("bytes=").rstrip("-")) if start else 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - at))
                if start:
                    self.send_header("Content-Range", f"bytes {at}-{len(data) - 1}/{len(data)}")
                self.end_headers()
                if web.stall == self.path:
                    web.stall = None
                    self.wfile.write(data[: len(data) // 2])
                    try:
                        self.connection.recv(1)  # until the setup hangs up
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                if web.damage == self.path:
                    web.damage = None
                    data = data[:-1] + bytes([data[-1] ^ 1])
                self.wfile.write(data[at:])

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """The setup exe with its real contents, but with links to a Web."""
    folder = tmp_path_factory.mktemp("setup")
    spec = importlib.util.spec_from_file_location("build", ROOT / "frontend/build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    build.WORK = folder / "work"

    uv = folder / "uv.exe"
    subprocess.run(
        [str(build.FRAMEWORK / "csc.exe"), "/nologo", f"/out:{uv}", str(ROOT / "tests/FakeUv.cs")], check=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.write(uv, "uv.exe")
        for name in ("python.exe", "pythonw.exe"):
            z.write(Path(sys.prefix) / "Scripts" / name, f"seed-python/{name}")
        z.write(Path(sys.prefix) / "pyvenv.cfg", "seed-python/pyvenv.cfg")
        # the libraries of this checkout, but not its backend
        z.writestr("seed-packages/sitecustomize.py",
                   f"import sys; sys.path.append({str(Path(sys.prefix) / 'Lib/site-packages')!r})")

    web = Web()
    web.files["/uv.zip"] = buffer.getvalue()
    app_zip = build.payload()
    text, _ = build.manifest("1.2.3", app_zip)
    rows = [line.split("\t") for line in text.splitlines()]
    for row in rows:
        if row[0] == "uv":
            data = web.files["/uv.zip"]
            row[2:5] = web.url + "/uv.zip", str(len(data)), _sha(data)
        elif row[0] == "file":
            path = f"/{row[1]}/{row[2]}"
            data = web.files[path] = (path.encode() * 20000)[:300_000]
            row[3:6] = web.url + path, str(len(data)), _sha(data)
    exe = folder / "KeychainGenerator.exe"
    build.compile_exe("1.2.3", app_zip, "\n".join(map("\t".join, rows)) + "\n", exe, (
        "/main:KeychainGenerator.SetupDrive", str(ROOT / "tests/SetupDrive.cs"),
    ))

    def run(home, *steps):
        # none of these may be used: everything belongs in the home folder
        outside = folder / "outside"
        outside.mkdir(exist_ok=True)
        redirect = dict.fromkeys(("TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "UV_CACHE_DIR", "PYTHONPATH"), str(outside))
        script, results = folder / "script.json", folder / "results.json"
        script.write_text(json.dumps(steps), encoding="utf-8")
        results.unlink(missing_ok=True)
        web.asked.clear()
        subprocess.run([str(exe), str(home), str(script), str(results)],
                       env={**os.environ, **redirect}, timeout=120, check=False)
        found = json.loads(results.read_text(encoding="utf-8"))
        assert found["error"] is None, found["error"]
        assert not list(outside.iterdir())
        return {r["name"]: r for r in found["results"]}

    yield SimpleNamespace(run=run, web=web, rows=rows, exe=exe)
    web.server.shutdown()


@pytest.fixture(scope="module")
def installed(setup, tmp_path_factory):
    """A first start in an empty folder, with the Magic Wand's model left out."""
    home = tmp_path_factory.mktemp("home")
    seen = setup.run(
        home, ["dump", "empty"], ["tick", SELECT_MODEL, False], ["download"], ["loaded"],
        ["dump", "ready"], ["start"], ["dump", "started"],
    )
    return SimpleNamespace(home=home, seen=seen, asked=list(setup.web.asked))


def test_the_setup_installs_everything_and_starts_the_app(setup, installed):
    empty, ready, started = (installed.seen[name] for name in ("empty", "ready", "started"))
    assert not empty["start"] and not empty["loaded"]
    assert {i["status"] for i in empty["items"].values()} == {"Not downloaded"}
    for name, item in empty["items"].items():
        links = [row[4] for row in setup.rows if row[:2] == ["license", name]]
        assert links and item["licences"] == links
    state = {name: item["status"] for name, item in ready["items"].items()}
    assert state.pop(SELECT_MODEL) == "Skipped" and set(state.values()) == {"Ready"}
    assert not [path for path, _ in installed.asked if SELECT_MODEL in path]
    assert ready["start"] and ready["loaded"] and ready["app"] is None  # loaded behind the page
    assert "Snapmaker U1" in started["app"]


def test_everything_stays_in_the_folder(installed):
    home = installed.home
    assert {p.name for p in home.iterdir()} == FOLDERS
    calls = (home / "uv/calls.txt").read_text(encoding="utf-8").splitlines()
    assert [c.split()[1] for c in calls if c.startswith("> ")] == ["python", "sync"]
    settings = [c.partition("=")[::2] for c in calls if not c.startswith("> ")]
    paths = {name: value for name, value in settings if ":\\" in value}
    assert {"TEMP", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_PROJECT_ENVIRONMENT"} <= paths.keys()
    assert all(Path(value).is_relative_to(home) for value in paths.values()), paths


def test_a_moved_folder_works_and_its_templates_are_left_alone(setup, installed, tmp_path):
    first = tmp_path / "first"
    shutil.copytree(installed.home, first)
    template = first / "template/Snapmaker U1.3mf"
    changed = template.read_bytes() + b"changed by the user"
    template.write_bytes(changed)
    home = tmp_path / "moved"
    first.rename(home)
    template = home / "template/Snapmaker U1.3mf"
    engine = home / "app/backend/engine.py"
    engine.write_text("old", encoding="utf-8")
    (home / "app/version.txt").write_text("0" * 64, encoding="utf-8")  # an older version
    seen = setup.run(home, ["loaded"], ["dump", "moved"])["moved"]
    assert seen["start"] and not setup.web.asked  # nothing to download again
    assert engine.read_bytes() == (ROOT / "backend/engine.py").read_bytes()  # updated
    assert template.read_bytes() == changed

    template.rename(home / "template/mine.3mf")
    setup.run(home)
    assert [p.name for p in (home / "template").iterdir()] == ["mine.3mf"]
    assert (home / "template/mine.3mf").read_bytes() == changed
    (home / "template/mine.3mf").unlink()
    setup.run(home)
    assert template.read_bytes() == (ROOT / "template/Snapmaker U1.3mf").read_bytes()


def test_downloads_are_resumed_and_checked(setup, installed, tmp_path):
    home = tmp_path / "home"
    shutil.copytree(installed.home, home)
    shutil.rmtree(home / "models")
    web = setup.web
    cut, damaged = (
        next(f"/{row[1]}/{row[2]}" for row in setup.rows if row[:2] == ["file", model])
        for model in (BIREFNET_FP16, SELECT_MODEL)
    )
    web.stall, web.damage = cut, damaged
    part = home / f"models{cut}.part"
    seen = setup.run(home, ["cancel", str(part)], ["dump", "cancelled"], ["download"], ["dump", "damaged"])
    assert "carry on where it stopped" in seen["cancelled"]["status"]
    assert seen["cancelled"]["items"][BIREFNET_FP16]["status"] == "Not downloaded"
    first, second = [start for path, start in web.asked if path == cut]
    assert first is None and 0 < int(second.removeprefix("bytes=").rstrip("-")) <= 150_000
    assert (home / f"models{cut}").read_bytes() == web.files[cut] and not part.exists()

    assert "damaged" in seen["damaged"]["status"]
    assert seen["damaged"]["items"][BIREFNET_FP16]["status"] == "Ready"
    assert seen["damaged"]["items"][SELECT_MODEL]["status"] == "Failed"
    assert not (home / f"models{damaged}").exists() and not (home / f"models{damaged}.part").exists()
    seen = setup.run(home, ["download"], ["dump", "again"])["again"]
    assert seen["items"][SELECT_MODEL]["status"] == "Ready"
    assert (home / f"models{damaged}").read_bytes() == web.files[damaged]


def test_a_failed_start_is_kept_in_the_log(setup, installed, tmp_path):
    home = tmp_path / "home"
    shutil.copytree(installed.home, home)
    server = home / "app/backend/server.py"
    server.write_text('raise RuntimeError("made up")\n', encoding="utf-8")
    log = home / "logs/last-run.log"
    log.write_text("the run before", encoding="utf-8")
    seen = setup.run(home, ["start"], ["dump", "failed"])["failed"]
    assert seen["app"] is None and "RuntimeError: made up" in seen["status"] and str(log) in seen["status"]
    text = log.read_text(encoding="utf-8")
    assert "Traceback" in text and "server.py" in text and "the run before" not in text
