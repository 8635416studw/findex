# syntax=docker/dockerfile:1
#
#   docker build -t findex .
#   docker run -e INDEX_PATH=/app/index.bin -p 8000:8000 findex

# ---------------- stage 1: build ----------------
# uv, its downloads and the build tools stay in this stage.
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# The steps go from what never changes to what changes often: Docker repeats
# only the steps after the first change.

# 1. the corpus
COPY scripts/download_corpus.py scripts/
RUN python scripts/download_corpus.py

# 2. the libraries, exactly as written in uv.lock
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# 3. the index, baked into the image (two workers: build machines are small)
COPY src src
ARG INDEX_LIMIT=0
RUN PYTHONPATH=src .venv/bin/python -m findex index data/20news \
    --out index.bin --positions --workers 2 --limit ${INDEX_LIMIT}

# 4. the vectors. Making them takes minutes on a laptop, so they come from the
#    repository; the model is downloaded because it has to read the questions
COPY vectors vectors
RUN PYTHONPATH=src .venv/bin/python -m findex embed index.bin \
    --unpack vectors/20news.npz

# 5. findex itself, as a normal installed package
COPY README.md ./
RUN uv sync --frozen --no-editable

# ---------------- stage 2: run ----------------
FROM python:3.13-slim
RUN useradd --create-home --uid 10001 findex
WORKDIR /app
COPY --from=build /app/data data
COPY --from=build /app/index.* ./
COPY --from=build /app/.venv .venv
# OPENBLAS_NUM_THREADS: NumPy would start a thread for every CPU of the host, but
# the container gets a small part of one
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    INDEX_PATH=/app/index.bin \
    MODEL_ROOT=/app/data/models \
    CORPUS_NAME="Usenet posts from 1993"
USER findex
EXPOSE 8000
# the port comes from $PORT (8000 if it is not set), like all other settings
CMD ["findex", "serve", "--host", "0.0.0.0"]
