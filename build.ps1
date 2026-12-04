# Build the Keychain Generator .exe with Nuitka (standalone folder build).
#
#   .\build.ps1            # -> bin\KeychainGenerator\KeychainGenerator.exe
#
# Needs: uv on PATH, MSVC Build Tools 2022 (C++ workload).
# The whole bin\KeychainGenerator folder is the app: copy/zip the folder,
# not just the .exe. ref\ (template projects) is bundled into it; logs\
# (with --log) and saved 3MF files go next to the .exe.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run python -m nuitka `
    --mode=standalone `
    --enable-plugin=pyside6 `
    --windows-console-mode=attach `
    --include-data-dir=ref=ref `
    --nofollow-import-to=*.tests `
    --nofollow-import-to=*.testing `
    --noinclude-pytest-mode=nofollow `
    --noinclude-unittest-mode=nofollow `
    --noinclude-setuptools-mode=nofollow `
    --noinclude-IPython-mode=nofollow `
    --noinclude-dask-mode=nofollow `
    --msvc=latest `
    --output-dir=bin `
    --output-folder-name=KeychainGenerator `
    --output-filename=KeychainGenerator.exe `
    --report=bin\nuitka-report.xml `
    src\keychain_generator
exit $LASTEXITCODE
