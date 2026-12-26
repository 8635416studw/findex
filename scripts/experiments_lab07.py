"""Lab 07: the "prove it to yourself" experiments, answers saved as JSON.

    uv run python scripts/experiments_lab07.py --out docs/lab07/experiments.json

1. a one-route app: what does ?k=abc answer, and who wrote /docs?
2. what does Pydantic do with "12", "0.9" and "twelve"?
3. time.sleep(2) in an `async def` route and in a `def` route, two clients
4. INDEX_PATH names a file that does not exist: when is that noticed?
(5., oha with 1 and 4 workers, is the load test in bench_lab07.py.)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any

import httpx
import uvicorn
from bench_lab07 import env, free_port
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent.parent


def one_route() -> dict[str, Any]:
    app = FastAPI()

    @app.get("/search")
    def search(k: Annotated[int, Query(ge=1, le=100)] = 10) -> dict[str, int]:
        return {"k": k}

    client = TestClient(app)
    refused = client.get("/search?k=abc")
    docs = client.get("/docs")
    return {
        "status": refused.status_code,
        "detail": refused.json()["detail"][0],
        "docs_status": docs.status_code,
        "docs_is_swagger": "Swagger UI" in docs.text,
    }


def coercion() -> dict[str, Any]:
    class SearchResult(BaseModel):
        doc_id: int
        score: float

    data: dict[str, Any] = {"doc_id": "12", "score": "0.9"}
    result = SearchResult(**data)
    try:
        SearchResult(**{**data, "doc_id": "twelve"})
        error = "accepted"
    except ValidationError as exc:
        error = exc.errors()[0]["type"]
    return {
        "doc_id": repr(result.doc_id),
        "doc_id_type": type(result.doc_id).__name__,
        "score": repr(result.score),
        "score_type": type(result.score).__name__,
        "twelve": error,
    }


def sleeping_routes(seconds: float = 2.0) -> dict[str, float]:
    """Two clients at once; the clock runs until both have their answer."""
    app = FastAPI()

    @app.get("/async")
    async def blocks_the_loop() -> dict[str, bool]:
        time.sleep(seconds)
        return {"ok": True}

    @app.get("/def")
    def runs_in_the_pool() -> dict[str, bool]:
        time.sleep(seconds)
        return {"ok": True}

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    result: dict[str, float] = {"seconds": seconds}
    for name in ("async", "def"):
        url = f"http://127.0.0.1:{port}/{name}"
        clients = [
            threading.Thread(target=httpx.get, args=(url,), kwargs={"timeout": 30})
            for _ in range(2)
        ]
        started = time.perf_counter()
        for client in clients:
            client.start()
        for client in clients:
            client.join()
        result[name] = time.perf_counter() - started
    server.should_exit = True
    thread.join(timeout=10)
    return result


def missing_index() -> dict[str, Any]:
    """Start the service twice with a wrong INDEX_PATH: our command, and uvicorn."""
    out: dict[str, Any] = {}
    port = str(free_port())
    commands = {
        "findex serve": [sys.executable, "-m", "findex", "serve", "--port", port],
        "uvicorn": [sys.executable, "-m", "uvicorn", "findex.web:app", "--port", port],
    }
    for name, command in commands.items():
        started = time.perf_counter()
        done = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, **env(Path("no/such.bin"))},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        lines = [ln.strip() for ln in (done.stdout + done.stderr).splitlines()]
        words = ("no such file", "not found", "startup failed")
        said = [ln for ln in lines if any(w in ln.lower() for w in words)]
        out[name] = {
            "exit_code": done.returncode,
            "seconds": time.perf_counter() - started,
            "said": said[-2:],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 07 experiments")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results: dict[str, Any] = {}
    for name, experiment in (
        ("one_route", one_route),
        ("coercion", coercion),
        ("sleep", sleeping_routes),
        ("missing_index", missing_index),
    ):
        print(f"experiment: {name} ...", flush=True)
        results[name] = experiment()
        print(f"  {json.dumps(results[name], ensure_ascii=False)[:300]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
