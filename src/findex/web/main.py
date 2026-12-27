"""The application object: routes, start-up, and what happens on errors."""

import logging
import mimetypes
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import APIRouter, FastAPI, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Scope

from findex.semantic.modes import load_semantic
from findex.semantic.vectors import has_vectors
from findex.store import load
from findex.web import api, pages
from findex.web.middleware import RequestLogMiddleware
from findex.web.settings import get_settings

log = logging.getLogger("findex.web")

# on Windows the registry may say something else about these two, and browsers
# ignore a stylesheet that arrives as text/plain
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")

API_PATHS = ("/search", "/docs", "/stats", "/health", "/openapi.json")

DESCRIPTION = """\
Full-text search over a corpus, built step by step in a Python course: my own
inverted index, BM25 and TF-IDF ranking, a small query language with AND, OR,
NOT, "exact phrases" and parentheses, and search by meaning with embeddings.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the index once, before the first request; free it after the last.

    A missing or broken index raises here, so the server refuses to start
    instead of failing on the first visitor's search.
    """
    settings = get_settings()
    anyio.to_thread.current_default_thread_limiter().total_tokens = settings.threads
    started = time.perf_counter()
    # mmap: the numbers stay in the file, and all worker processes share them
    index = load(settings.index_path, mmap=True)
    app.state.index = index
    app.state.semantic = None
    if has_vectors(settings.index_path):
        app.state.semantic = load_semantic(
            index, settings.index_path, settings.model_root
        )
    log.info(
        "index loaded",
        extra={
            "fields": {
                "path": str(settings.index_path),
                "documents": index.num_docs,
                "terms": len(index),
                "semantic": app.state.semantic is not None,
                "seconds": round(time.perf_counter() - started, 2),
            }
        },
    )
    try:
        yield
    finally:
        app.state.index = app.state.semantic = None
        index.close()
        log.info("index closed")


def is_api(path: str) -> bool:
    return path.startswith(API_PATHS)


def crash_response(scope: Scope, request_id: str) -> Response:
    """The answer to an unexpected exception: an id to quote, no traceback."""
    if is_api(scope["path"]):
        return JSONResponse(
            {"detail": "Internal Server Error", "request_id": request_id}, 500
        )
    message = "Something broke on the server. The search was not finished."
    return pages.error_page(Request(scope), 500, message, request_id)


def create_app(*first: APIRouter) -> FastAPI:
    """Build the app. Routers in `first` win over the standard routes; the
    benchmark uses that to try another version of /search."""
    app = FastAPI(
        title="findex",
        version=pages.app_version(),
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.add_middleware(RequestLogMiddleware, crash_response=crash_response)
    app.mount("/static", StaticFiles(directory=pages.STATIC_DIR), name="static")
    for router in (*first, api.router, pages.router):
        app.include_router(router)

    # the API always answers errors as JSON with a `detail` field; a person
    # who opened a page in the browser gets a page

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        if is_api(request.url.path):
            return await http_exception_handler(request, exc)
        message = (
            "There is nothing at this address."
            if exc.status_code == 404
            else f"The server answered: {exc.detail}."
        )
        return pages.error_page(request, exc.status_code, message)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> Response:
        if is_api(request.url.path):
            return await request_validation_exception_handler(request, exc)
        return pages.error_page(
            request, 422, "This address contains a value the page cannot use."
        )

    return app


app = create_app()
