@echo off
rem Lab 06: one command does everything. Run from Git CMD:
rem   scripts\lab06.bat
setlocal
cd /d "%~dp0.."
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "PYTHONUTF8=1"
rem findex is imported straight from src\, so a half-installed .venv
rem (Windows/antivirus locking files) cannot break the later steps
set "PYTHONPATH=%CD%\src"
title findex lab 06

echo.
echo ================================================================
echo  Lab 06 runs by itself. It takes about 5-10 minutes.
echo  Do not close this window. If Windows asks whether Python may
echo  use the network, either answer works (it only uses 127.0.0.1).
echo ================================================================
echo.

echo [1/7] Installing dependencies (uv sync) ...
rem first the libraries only (httpx is new), without touching findex itself
uv sync --no-install-project
if errorlevel 1 goto fail
uv sync
if not errorlevel 1 goto synced
echo uv sync failed, trying again in 10 seconds ...
timeout /t 10 /nobreak >nul
uv sync
if not errorlevel 1 goto synced
rem a locked findex-*.dist-info folder is harmless: findex comes from src\
uv run --no-sync python -c "import httpx, pytest, typer, rich, findex.crawler"
if errorlevel 1 goto fail
echo WARNING: uv sync could not finish, but every package works. Continuing.
:synced

echo.
echo [2/7] Checking the corpus ...
if not exist "data\20news" (
    uv run --no-sync python scripts\download_corpus.py
    if errorlevel 1 goto fail
)

echo.
echo [3/7] Formatting and lint (ruff) ...
uv run --no-sync ruff format .
if errorlevel 1 goto fail
uv run --no-sync ruff check --fix .
if errorlevel 1 goto fail

echo.
echo [4/7] Tests (pytest) ...
uv run --no-sync pytest -q
if errorlevel 1 goto fail

echo.
echo [5/7] Local mirror site, experiments, crawl benchmark ...
uv run --no-sync python scripts\bench_lab06.py run --corpus data\20news --runs 3
if errorlevel 1 goto fail

echo.
echo [6/7] Writing the Lab 06 section of README.md ...
uv run --no-sync python scripts\add_lab06_readme.py
if errorlevel 1 goto fail

echo.
echo [7/7] Commit, push and tag lab-06 ...
git add -A src tests scripts docs
if errorlevel 1 goto fail
git add README.md pyproject.toml
if errorlevel 1 goto fail
if exist uv.lock git add uv.lock
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "Lab 06: asyncio crawler (findex crawl), benchmark on a local mirror"
    if errorlevel 1 goto fail
)
git push
if errorlevel 1 goto fail
git tag -f lab-06
git push -f origin lab-06
if errorlevel 1 goto fail

echo.
echo ================================================================
echo  DONE. Lab 06 is on GitHub with the tag lab-06.
echo  Submit https://github.com/8635416studw/findex in Classroom.
echo ================================================================
exit /b 0

:fail
echo.
echo ================================================================
echo  STOPPED: the step above failed. Take a photo of this window.
echo ================================================================
exit /b 1
