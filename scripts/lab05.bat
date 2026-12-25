@echo off
rem Lab 05: one command does everything. Run from Git CMD:
rem   scripts\lab05.bat
setlocal
cd /d "%~dp0.."
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "PYTHONUTF8=1"
rem findex is imported straight from src\, so a half-installed .venv
rem (Windows/antivirus locking files) cannot break the later steps
set "PYTHONPATH=%CD%\src"
title findex lab 05

echo.
echo ================================================================
echo  Lab 05 runs by itself. It takes about 20-40 minutes.
echo  Do not close this window. Best: do not use the laptop meanwhile.
echo  If it stops or hangs: run the same command again.
echo  Finished measurements are kept and are not repeated.
echo ================================================================
echo.

echo [1/8] Installing dependencies (uv sync) ...
rem leftovers of the old 0.4.0 install make uv reinstall findex every time
if exist ".venv\Lib\site-packages\findex-0.4.0.dist-info" rmdir /s /q ".venv\Lib\site-packages\findex-0.4.0.dist-info"
uv sync
if not errorlevel 1 goto synced
echo uv sync failed, trying again in 10 seconds ...
timeout /t 10 /nobreak >nul
uv sync
if not errorlevel 1 goto synced
rem a locked findex-*.dist-info folder is harmless: findex comes from src\
uv run --no-sync python -c "import pytest, typer, rich, hypothesis, findex.parallel"
if errorlevel 1 goto fail
echo WARNING: uv sync could not finish, but every package works. Continuing.
:synced

echo.
echo [2/8] Checking the corpus ...
if not exist "data\20news" (
    uv run --no-sync python scripts\download_corpus.py
    if errorlevel 1 goto fail
)

echo.
echo [3/8] Formatting and lint (ruff) ...
uv run --no-sync ruff format .
if errorlevel 1 goto fail
uv run --no-sync ruff check --fix .
if errorlevel 1 goto fail

echo.
echo [4/8] Tests (pytest) ...
uv run --no-sync pytest -q
if errorlevel 1 goto fail

echo.
echo [5/8] Experiments and benchmark - the long part ...
uv run --no-sync python scripts\bench_lab05.py run --corpus data\20news --runs 3
if errorlevel 1 goto fail

echo.
echo [6/8] Speedup plot (matplotlib) ...
uv run --no-project --python 3.13 --with matplotlib python scripts\plot_lab05.py
if errorlevel 1 echo WARNING: the plot failed, the README will be written without it.

echo.
echo [7/8] Writing the Lab 05 section of README.md ...
uv run --no-sync python scripts\add_lab05_readme.py
if errorlevel 1 goto fail

echo.
echo [8/8] Commit, push and tag lab-05 ...
git add -A src tests scripts docs
if errorlevel 1 goto fail
git add README.md pyproject.toml
if errorlevel 1 goto fail
if exist uv.lock git add uv.lock
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "Lab 05: parallel indexing (threads, processes, 3.13t), benchmark, GIL notes"
    if errorlevel 1 goto fail
)
git push
if errorlevel 1 goto fail
git tag -f lab-05
git push -f origin lab-05
if errorlevel 1 goto fail

echo.
echo ================================================================
echo  DONE. Lab 05 is on GitHub with the tag lab-05.
echo  Submit https://github.com/8635416studw/findex in Classroom.
echo ================================================================
exit /b 0

:fail
echo.
echo ================================================================
echo  STOPPED: the step above failed. Take a photo of this window.
echo ================================================================
exit /b 1
