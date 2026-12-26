"""Lab 07, M2: the other version of /search, only for the benchmark.

    uv run python scripts/async_variant.py --port 8001      (needs INDEX_PATH)

The same app and the same code inside the route, but declared `async def`, so
FastAPI runs it on the event loop instead of in the thread pool. While one
search computes, the loop can do nothing else: this is the lab 06 mistake
(blocking code in a coroutine) in a web framework. The project keeps `def`.
"""

import argparse

import uvicorn
from fastapi import APIRouter

from findex.web import api, create_app
from findex.web.deps import IndexDep
from findex.web.logs import log_config
from findex.web.models import SearchResponse

router = APIRouter()


@router.get("/search")
async def search(
    q: api.QueryParam,
    index: IndexDep,
    k: api.KParam = 10,
    scorer: api.ScorerParam = "bm25",
    page: api.PageParam = 1,
) -> SearchResponse:
    return api.search(q, index, k, scorer, page)  # blocks the event loop


app = create_app(router)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="/search as `async def`")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    uvicorn.run(app, port=args.port, log_config=log_config("INFO"), access_log=False)
