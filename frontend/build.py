"""Build bin/KeychainGenerator.exe, the single-file setup exe for Windows.

    uv run python frontend/build.py                # build
    uv run python frontend/build.py --run          # build, then open the app
                                                   # with this source and Python
    uv run python frontend/build.py --check-links  # check the licence links

The exe is a small WPF program: the setup page and the app's window (the .cs
and .xaml files here). It carries this
app's own source, pyproject.toml, uv.lock and the default template, and
downloads uv, Python, the locked packages and the AI models. It is compiled
with the C# compiler that is part of Windows, so nothing extra is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from packaging.markers import Marker
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from backend.constants import (
    BIREFNET_FILES,
    BIREFNET_FP16,
    SELECT_FILES,
    SELECT_MODEL,
)
from backend.theme import APP_ID, tokens

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "frontend"
WORK = ROOT / "temp" / "exe-build"
ICON = HERE / "icon.ico"
EXE = ROOT / "bin" / "KeychainGenerator.exe"
FRAMEWORK = (
    Path(os.environ.get("WINDIR", r"C:\Windows"))
    / "Microsoft.NET" / "Framework64" / "v4.0.30319"
)

PYTHON_VERSION = "3.12.14"
PYTHON_SIZE = 22_000_000  # download, approximate (uv checks the file itself)

UV_VERSION = "0.12.5"
UV_URL = (
    "https://github.com/astral-sh/uv/releases/download/"
    f"{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
)
UV_SIZE = 20329591
UV_SHA256 = "4c4d49d8738847d9b71ba319e49a5688c93eac0fe6204b1df24e98528dddf39a"

# name, title, files (name, url, size, sha256), description
MODELS = [
    (BIREFNET_FP16, "BiRefNet General Lite", BIREFNET_FILES,
     "Background removal for cartoons and photos. The app's default method."),
    (SELECT_MODEL, "SAM 2.1 Small", SELECT_FILES,
     "Magic Wand: finds the parts of a picture."),
]


def runtime_packages() -> list[dict]:
    """Locked packages that `uv sync --no-dev` installs on Windows."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in lock["package"]}
    seen: set[tuple[str, tuple[str, ...]]] = set()
    todo: list[tuple[str, tuple[str, ...]]] = [("keychain-generator", ())]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        name, extras = key
        package = by_name[name]
        deps = list(package.get("dependencies", []))
        for extra in extras:
            deps += package.get("optional-dependencies", {}).get(extra, [])
        for dep in deps:
            if "marker" in dep and not Marker(dep["marker"]).evaluate({"extra": ""}):
                continue
            todo.append((dep["name"], tuple(dep.get("extra", []))))
    names = sorted({name for name, _ in seen} - {"keychain-generator"})
    return [by_name[name] for name in names]


def wheel_size(package: dict) -> int:
    """Download size of the wheel that this Python would install."""
    rank = {tag: i for i, tag in enumerate(sys_tags())}
    best = None
    for wheel in package.get("wheels", []):
        filename = wheel["url"].rsplit("/", 1)[-1]
        ranks = [rank[t] for t in parse_wheel_filename(filename)[3] if t in rank]
        if ranks and (best is None or min(ranks) < best[0]):
            best = (min(ranks), wheel.get("size", 0))
    if best is None:
        sys.exit(f"{package['name']}: no Windows wheel in uv.lock")
    return best[1]


def installed_size(package: dict) -> int:
    """Unpacked size, from this environment (drives the progress bar)."""
    dist = importlib.metadata.distribution(package["name"])
    if dist.version != package["version"]:
        sys.exit(f"{package['name']}: environment is out of date, run 'uv sync'")
    paths = (Path(f.locate()) for f in dist.files or [] if f.suffix != ".pyc")
    return sum(p.stat().st_size for p in paths if p.is_file())


def payload() -> bytes:
    """Zip of the app itself. Fixed timestamps keep the build repeatable."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "backend", "template"],
        cwd=ROOT, capture_output=True, check=True,
    ).stdout.decode("utf-8")
    names = [n for n in listed.split("\0") if n and (ROOT / n).is_file()]
    names += ["pyproject.toml", "uv.lock", "README.md", "LICENSE"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(names):
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / name).read_bytes())
    return buffer.getvalue()


def manifest(version: str, app_zip: bytes) -> tuple[str, list[str]]:
    """Tab-separated rows the setup page reads, and every licence link."""
    licenses = tomllib.loads((HERE / "licenses.toml").read_text(encoding="utf-8"))
    packages = runtime_packages()
    names = {p["name"] for p in packages}
    if missing := names - licenses["packages"].keys():
        sys.exit(f"licenses.toml: add {', '.join(sorted(missing))}")
    if unused := licenses["packages"].keys() - names:
        sys.exit(f"licenses.toml: remove {', '.join(sorted(unused))}")

    rows: list[tuple] = []
    links: list[str] = []

    def add_licenses(item: str, label: str, ver: str, entries: list) -> None:
        for text, link in entries:
            link = link.replace("{v}", ver)
            links.append(link)
            rows.append(("license", item, label, text, link))

    lock_hash = hashlib.sha256(
        (ROOT / "uv.lock").read_bytes().replace(b"\r\n", b"\n")
        + PYTHON_VERSION.encode()
    ).hexdigest()
    rows.append(("app", version, hashlib.sha256(app_zip).hexdigest()))
    rows.append(("uv", UV_VERSION, UV_URL, UV_SIZE, UV_SHA256))
    add_licenses("uv", f"uv {UV_VERSION}", UV_VERSION, licenses["components"]["uv"])
    rows.append(("python", PYTHON_VERSION, PYTHON_SIZE))
    add_licenses("python", f"Python {PYTHON_VERSION}", PYTHON_VERSION,
                 licenses["components"]["python"])
    rows.append((
        "packages", len(packages), sum(map(wheel_size, packages)),
        sum(map(installed_size, packages)), lock_hash,
    ))
    for p in packages:
        add_licenses("packages", f"{p['name']} {p['version']}", p["version"],
                     licenses["packages"][p["name"]])
    for name, title, files, about in MODELS:
        rows.append(("model", name, title, about))
        rows += [("file", name, *file) for file in files]
        add_licenses(name, title, "", licenses["models"][name])
    text = "\n".join("\t".join(map(str, row)) for row in rows) + "\n"
    return text, links


def check_links(links: list[str]) -> None:
    def status(link: str) -> tuple[str, str]:
        request = urllib.request.Request(link, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return link, str(response.status)
        except urllib.error.HTTPError as error:
            return link, str(error.code)
        except OSError as error:
            return link, str(error)

    unique = sorted(set(links))
    with ThreadPoolExecutor(6) as pool:
        bad = [r for r in pool.map(status, unique) if r[1] != "200"]
    for link, result in bad:
        print(f"{result}  {link}")
    print(f"{len(unique) - len(bad)} of {len(unique)} licence links work")
    if bad:
        sys.exit(1)


def compile_exe(
    version: str, app_zip: bytes, rows: str, out: Path = EXE, extra: tuple[str, ...] = ()
) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "app.zip").write_bytes(app_zip)
    (WORK / "manifest.tsv").write_text(rows, encoding="utf-8", newline="\n")
    styles = (HERE / "Style.xaml").read_text(encoding="utf-8")
    for file in ("Setup.xaml", "App.xaml"):
        page = (HERE / file).read_text(encoding="utf-8")
        head, _, body = page.partition("-->")  # the comment names {{styles}} too
        page = head + "-->" + body.replace("{{styles}}", styles)
        for name, value in tokens().items():
            page = page.replace("{{" + name + "}}", value)
        (WORK / file).write_text(page, encoding="utf-8")
    (WORK / "app_id.txt").write_text(APP_ID, encoding="utf-8")
    numeric = ".".join((re.findall(r"\d+", version) + ["0"] * 4)[:4])
    (WORK / "Version.cs").write_text(
        "using System.Reflection;\n"
        f'[assembly: AssemblyVersion("{numeric}")]\n'
        f'[assembly: AssemblyFileVersion("{numeric}")]\n'
        f'[assembly: AssemblyInformationalVersion("{version}")]\n',
        encoding="utf-8",
    )
    references = [
        "System.dll", "System.Core.dll", "System.Xml.dll", "System.Xaml.dll",
        "System.Web.Extensions.dll", "System.IO.Compression.dll", "System.IO.Compression.FileSystem.dll",
        r"WPF\WindowsBase.dll", r"WPF\PresentationCore.dll",
        r"WPF\PresentationFramework.dll",
    ]
    subprocess.run(
        [
            str(FRAMEWORK / "csc.exe"), "/nologo", "/noconfig", "/target:winexe",
            "/platform:x64", "/optimize+", "/warnaserror+", "/codepage:65001",
            f"/out:{out}",
            f"/win32icon:{ICON}",
            f"/win32manifest:{HERE / 'app.manifest'}",
            *(f"/reference:{FRAMEWORK / name}" for name in references),
            f"/resource:{WORK / 'app.zip'},app.zip",
            f"/resource:{WORK / 'manifest.tsv'},manifest.tsv",
            f"/resource:{WORK / 'Setup.xaml'},Setup.xaml",
            f"/resource:{WORK / 'App.xaml'},App.xaml",
            f"/resource:{WORK / 'app_id.txt'},app_id.txt",
            f"/resource:{ICON},icon.ico",
            *extra, *map(str, sorted(HERE.glob("*.cs"))), str(WORK / "Version.cs"),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the setup exe.")
    parser.add_argument("--check-links", action="store_true",
                        help="check that every licence link opens, then stop")
    parser.add_argument("--run", action="store_true",
                        help="open the app from this source, without the setup page")
    args = parser.parse_args()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    app_zip = payload()
    rows, links = manifest(version, app_zip)
    if args.check_links:
        check_links(links)
        return
    compile_exe(version, app_zip, rows)
    print(f"built {EXE} ({EXE.stat().st_size / 1e6:.2f} MB)")
    if args.run:
        python = Path(sys.executable).with_name("pythonw.exe")
        subprocess.run([str(EXE), "--source", str(python), str(ROOT)], check=True)


if __name__ == "__main__":
    main()
