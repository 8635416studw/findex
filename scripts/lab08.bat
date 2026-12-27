@echo off
rem Lab 08: one command does everything. Run it from the project folder:
rem   scripts\lab08.bat
rem Put the link to the demo video at the top of the README:
rem   scripts\lab08.bat video "https://youtu.be/..."
rem Only write README and lab report again from the saved measurements:
rem   scripts\lab08.bat readme
rem It can be run again at any time: finished parts are kept.
setlocal
cd /d "%~dp0.."
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "PYTHONUTF8=1"
rem findex is imported straight from src\ and is not installed; the libraries get
rem a new folder of their own, so nothing old has to be deleted (see lab 07)
set "PYTHONPATH=%CD%\src"
set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\findex-venv-lab08"
rem the same Python as in CI and in the Docker image
set "UV_PYTHON=3.13"
set "WORK=data\lab08"
set "OLD=data\lab08\before"
set "NOTE="
rem below, "%errorlevel%"=="0" and not `if errorlevel 1`: a program that crashes on
rem Windows returns a negative number, which `if errorlevel 1` takes for success
title findex lab 08
if /i "%~1"=="readme" goto readme
if /i "%~1"=="video" goto video

echo.
echo ================================================================
echo  Lab 08 runs by itself for about 40 minutes and asks nothing.
echo  Plug the laptop in, close other programs if you can (it
echo  measures speed), and do not close this window.
echo ================================================================
echo.

echo [1/10] Installing libraries (uv sync) ...
uv sync --no-install-project
if "%errorlevel%"=="0" goto synced
echo that did not work, trying again in 10 seconds ...
timeout /t 10 /nobreak >nul
uv sync --no-install-project
if "%errorlevel%"=="0" goto synced
uv run --no-sync python -c "import httpx, httpx2, hypothesis, numpy, pytest, pytest_benchmark, rich, typer, uvicorn"
if not "%errorlevel%"=="0" goto fail
echo WARNING: uv sync could not finish, but every package works. Continuing.
:synced
uv run --no-sync python -c "import onnxruntime"
if not "%errorlevel%"=="0" goto redist

echo.
echo [2/10] Corpus, embedding model (23 MB), index ...
if not exist "%WORK%" mkdir "%WORK%"
if exist "data\20news" goto corpus
uv run --no-sync python scripts\download_corpus.py
if not "%errorlevel%"=="0" goto fail
:corpus
uv run --no-sync python -c "from findex.semantic.model import Embedder, download; Embedder(download()).embed_text('ready')"
if not "%errorlevel%"=="0" goto fail
if exist "%WORK%\index.bin" goto indexed
uv run --no-sync python -m findex index data\20news --out "%WORK%\new.bin" --positions
if not "%errorlevel%"=="0" goto fail
move /y "%WORK%\new.bin" "%WORK%\index.bin" >nul
if not "%errorlevel%"=="0" goto fail
:indexed

echo.
echo [3/10] Profiles of the lab 07 code, saved before the new code ...
if exist "%OLD%\src\findex\rank.py" goto unpacked
git rev-parse -q --verify lab-07 >nul 2>nul
if not "%errorlevel%"=="0" git fetch origin tag lab-07
git worktree prune
git worktree add --force --detach "%OLD%" lab-07
if not "%errorlevel%"=="0" goto fail
:unpacked
if exist "docs\lab08\before.json" goto profiled
uv run --no-sync python scripts\profile_lab08.py before --src "%OLD%\src" --index "%WORK%\index.bin"
if not "%errorlevel%"=="0" goto fail
:profiled
git ls-files --error-unmatch docs/lab08/before.json >nul 2>nul
if "%errorlevel%"=="0" goto written
git add docs/lab08/hypotheses.md docs/lab08/before.json
if not "%errorlevel%"=="0" goto fail
git add scripts/profile_lab08.py scripts/searches_lab08.py
if not "%errorlevel%"=="0" goto fail
rem no pictures if py-spy did not work here: that is no reason to stop
git add docs/lab08/before-*.svg 2>nul
git commit -q -m "Lab 08: profiles and hypotheses, before any change [skip render]"
if not "%errorlevel%"=="0" goto fail
:written

echo.
echo [4/10] The tables of lab 02 that were still missing in the report ...
uv run --no-sync python scripts\bench_lab08.py lab02 --before "%OLD%"
if not "%errorlevel%"=="0" set "NOTE=the lab 02 tables (step 4) did not work. Take a photo."

echo.
echo [5/10] Lint, types, tests ...
uv run --no-sync ruff format .
if not "%errorlevel%"=="0" goto fail
uv run --no-sync ruff check --fix .
if not "%errorlevel%"=="0" set "NOTE=ruff (step 5) has remarks. Take a photo of them."
uv run --no-sync pyright
if not "%errorlevel%"=="0" set "NOTE=pyright (step 5) has remarks. Take a photo of them."
uv run --no-sync pytest -q
if "%errorlevel%"=="0" goto tested
echo once more, only the tests that failed ...
uv run --no-sync pytest -q --lf
if not "%errorlevel%"=="0" goto fail
:tested

echo.
echo [6/10] Profiles of the new code, experiments, old against new ...
if exist "docs\lab08\after.json" goto compared
uv run --no-sync python scripts\profile_lab08.py after --src src --index "%WORK%\index.bin"
if not "%errorlevel%"=="0" goto fail
:compared
if exist "docs\lab08\experiments.json" goto tried
uv run --no-sync python scripts\experiments_lab08.py
if not "%errorlevel%"=="0" goto fail
:tried
uv run --no-sync python scripts\bench_lab08.py speed --before "%OLD%"
if not "%errorlevel%"=="0" goto fail

echo.
echo [7/10] Vectors for 43,000 passages (5-15 minutes, once) ...
uv run --no-sync python scripts\bench_lab08.py embed
if not "%errorlevel%"=="0" goto fail
uv run --no-sync python scripts\bench_lab08.py modes
if not "%errorlevel%"=="0" goto fail
uv run --no-sync python scripts\bench_lab08.py load --before "%OLD%"
if not "%errorlevel%"=="0" goto fail

echo.
echo [8/10] README, commit and push (Render builds from GitHub) ...
uv run --no-sync python scripts\add_lab08_readme.py
if not "%errorlevel%"=="0" goto fail
call :commit "Lab 08: BM25 in NumPy, search by meaning, hybrid search, v1.0.0"
if not "%errorlevel%"=="0" goto fail
git push
if not "%errorlevel%"=="0" goto fail

echo.
echo [9/10] The public service gets version 1.0.0, then a load test ...
uv run --no-sync python scripts\deploy_lab08.py
if not "%errorlevel%"=="0" goto fail
set "ADDRESS=https://findex-8635416studw.onrender.com"
if exist "data\lab07\url.txt" set /p ADDRESS=<"data\lab07\url.txt"
uv run --no-sync python scripts\bench_lab08.py deployed --url "%ADDRESS%"
if not "%errorlevel%"=="0" goto fail
uv run --no-sync python scripts\add_lab08_readme.py
if not "%errorlevel%"=="0" goto fail
rem [skip render]: only the texts changed, no need to build the image again
call :commit "Lab 08: load test of the public service [skip render]"
if not "%errorlevel%"=="0" goto fail

:publish
echo.
echo [10/10] Push, tags lab-08 and v1.0.0 ...
git push
if not "%errorlevel%"=="0" goto fail
git tag -f lab-08
git tag -f v1.0.0
git push -f origin refs/tags/lab-08 refs/tags/v1.0.0
if not "%errorlevel%"=="0" goto fail

echo.
echo ================================================================
echo  DONE. Lab 08 is on GitHub with the tags lab-08 and v1.0.0.
if defined ADDRESS echo  Live: %ADDRESS%
echo  Submit https://github.com/8635416studw/findex in Classroom.
if /i not "%~1"=="video" echo  Still yours: the 2-3 minute video, then
if /i not "%~1"=="video" echo    scripts\lab08.bat video "LINK"
if defined NOTE echo  NOTE: %NOTE%
echo ================================================================
if defined ADDRESS start "" "%ADDRESS%"
exit /b 0

:readme
uv run --no-sync python scripts\add_lab08_readme.py
if not "%errorlevel%"=="0" goto fail
call :commit "Lab 08: README and lab report [skip render]"
if not "%errorlevel%"=="0" goto fail
goto publish

:video
if "%~2"=="" echo Write the link after the word video.
if "%~2"=="" goto fail
uv run --no-sync python scripts\add_lab08_readme.py --video "%~2"
if not "%errorlevel%"=="0" goto fail
call :commit "Lab 08: link to the demo video [skip render]"
if not "%errorlevel%"=="0" goto fail
goto publish

:commit
git add -A src tests scripts docs vectors .github
if not "%errorlevel%"=="0" exit /b 1
git add README.md pyproject.toml uv.lock qrels.json Dockerfile .dockerignore
if not "%errorlevel%"=="0" exit /b 1
git add render.yaml .env.example .gitignore
if not "%errorlevel%"=="0" exit /b 1
git diff --cached --quiet
if "%errorlevel%"=="0" exit /b 0
git commit -q -m %1
exit /b

:redist
echo.
echo ================================================================
echo  ONNX Runtime does not start. It needs a small package from
echo  Microsoft (Visual C++ Redistributable). Install it from
echo    https://aka.ms/vs/17/release/vc_redist.x64.exe
echo  and then run the same command again.
echo ================================================================
exit /b 1

:fail
echo.
echo ================================================================
echo  STOPPED: the step above failed. Take a photo of this window.
echo  The same command goes on from here.
echo ================================================================
exit /b 1
