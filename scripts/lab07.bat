@echo off
rem Lab 07: one command does everything. Run it from the project folder:
rem   scripts\lab07.bat
rem If Render gave the service another address than the expected one:
rem   scripts\lab07.bat https://the-address.onrender.com
rem Only write the README again from the saved measurements:
rem   scripts\lab07.bat readme
rem It can be run again at any time: finished parts are kept.
setlocal
cd /d "%~dp0.."
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "PYTHONUTF8=1"
rem findex is imported straight from src\ and is not installed, and the
rem libraries get a new folder of their own: so there is no old
rem findex-*.dist-info to delete, which the antivirus blocked in lab 06
set "PYTHONPATH=%CD%\src"
set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\findex-venv-lab07"
rem the same Python as in CI and in the Docker image
set "UV_PYTHON=3.13"
set "NOTE="
title findex lab 07
if /i "%~1"=="readme" goto readme

echo.
echo ================================================================
echo  Lab 07 runs by itself. Close other programs if you can: it
echo  measures speed. Do not close this window.
echo  Steps 1-6: about 5-10 minutes. In step 7 it opens Render in the
echo  browser and tells you what to press. Then it finishes by itself.
echo ================================================================
echo.

echo [1/8] Installing libraries (uv sync) ...
uv sync --no-install-project
if not errorlevel 1 goto synced
echo that did not work, trying again in 10 seconds ...
timeout /t 10 /nobreak >nul
uv sync --no-install-project
if not errorlevel 1 goto synced
uv run --no-sync python -c "import httpx, httpx2, pytest, hypothesis, typer, rich, findex.web"
if errorlevel 1 goto fail
echo WARNING: uv sync could not finish, but every package works. Continuing.
:synced

echo.
echo [2/8] Corpus and index ...
if exist "data\20news" goto corpus
uv run --no-sync python scripts\download_corpus.py
if errorlevel 1 goto fail
:corpus
if not exist "data\lab07" mkdir "data\lab07"
if exist "data\lab07\index.bin" goto indexed
uv run --no-sync python -m findex index data\20news --out data\lab07\new.bin --positions
if errorlevel 1 goto fail
move /y "data\lab07\new.bin" "data\lab07\index.bin" >nul
if errorlevel 1 goto fail
:indexed

echo.
echo [3/8] Formatting and lint (ruff) ...
uv run --no-sync ruff format .
if errorlevel 1 goto fail
uv run --no-sync ruff check --fix .
if errorlevel 1 set "NOTE=ruff (step 3) has remarks. Take a photo of them."

echo.
echo [4/8] Tests (pytest) ...
uv run --no-sync pytest -q
if not errorlevel 1 goto tested
echo once more, only the tests that failed ...
uv run --no-sync pytest -q --lf
if errorlevel 1 goto fail
:tested

echo.
echo [5/8] Experiments and load tests on this laptop ...
if exist "docs\lab07\results.json" goto measured
uv run --no-sync python scripts\experiments_lab07.py --out docs\lab07\experiments.json
if errorlevel 1 goto fail
uv run --no-sync python scripts\bench_lab07.py local --index data\lab07\index.bin
if errorlevel 1 goto fail
:measured

echo.
echo [6/8] README, commit and push (Render builds from GitHub) ...
uv run --no-sync python scripts\add_lab07_readme.py
if errorlevel 1 goto fail
call :commit "Lab 07: web search with FastAPI, Docker image, load tests"
if errorlevel 1 goto fail
git push
if errorlevel 1 goto fail

echo.
echo [7/8] The public address (Render) ...
uv run --no-sync python scripts\deploy_lab07.py %1
if errorlevel 1 goto fail
set "ADDRESS="
set /p ADDRESS=<"data\lab07\url.txt"

echo.
echo [8/8] Load test of the public service, README, tag lab-07 ...
uv run --no-sync python scripts\bench_lab07.py deployed --url "%ADDRESS%"
if errorlevel 1 goto fail
uv run --no-sync python scripts\add_lab07_readme.py
if errorlevel 1 goto fail
rem [skip render]: only the README changed, no need to build the image again
call :commit "Lab 07: public address and its load test [skip render]"
if errorlevel 1 goto fail

:publish
git push
if errorlevel 1 goto fail
git tag -f lab-07
git push -f origin lab-07
if errorlevel 1 goto fail

echo.
echo ================================================================
echo  DONE. Lab 07 is on GitHub with the tag lab-07.
echo  Live:   %ADDRESS%
echo  Submit https://github.com/8635416studw/findex in Classroom.
if defined NOTE echo  NOTE: %NOTE%
echo ================================================================
start "" "%ADDRESS%"
exit /b 0

:readme
echo.
echo Writing the Lab 07 section of README.md again ...
uv run --no-sync python scripts\add_lab07_readme.py
if errorlevel 1 goto fail
uv run --no-sync ruff format scripts
if errorlevel 1 goto fail
call :commit "Lab 07: explain the deployed row by its CPU share [skip render]"
if errorlevel 1 goto fail
set "ADDRESS="
if exist "data\lab07\url.txt" set /p ADDRESS=<"data\lab07\url.txt"
goto publish

:commit
git add -A src tests scripts docs .github
if errorlevel 1 exit /b 1
git add README.md pyproject.toml uv.lock Dockerfile .dockerignore render.yaml
if errorlevel 1 exit /b 1
git add .env.example .gitignore
if errorlevel 1 exit /b 1
git diff --cached --quiet
if not errorlevel 1 exit /b 0
git commit -m %1
exit /b

:fail
echo.
echo ================================================================
echo  STOPPED: the step above failed. Take a photo of this window.
echo ================================================================
exit /b 1
