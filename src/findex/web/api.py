"""The JSON API. FastAPI reads the signatures: types and limits below are the
validation, the 422 answers and the interactive page at /docs, all at once.
"""

import time
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query

from findex.rank import ScorerName
from findex.semantic.modes import Mode
from findex.snippets import join_parts
from findex.web import service
from findex.web.deps import IndexDep, SemanticDep, SettingsDep
from findex.web.models import (
    DocumentResponse,
    ErrorResponse,
    HealthResponse,
    SearchResponse,
    SearchResult,
    StatsResponse,
)

MAX_QUERY = 200
MAX_PAGE = 1000
NO_VECTORS = "this server has no vectors, only mode=keyword works"
STARTED = time.monotonic()

QueryParam = Annotated[
    str,
    Query(
        min_length=1,
        max_length=MAX_QUERY,
        description='Words mean AND. Also: OR, NOT, "exact phrase", ( ).',
        examples=["space shuttle"],
    ),
]
KParam = Annotated[int, Query(ge=1, le=100, description="Results per page.")]
PageParam = Annotated[int, Query(ge=1, le=MAX_PAGE, description="Page, from 1.")]
ScorerParam = Annotated[ScorerName, Query(description="Ranking formula.")]
ModeParam = Annotated[
    Mode, Query(description="By words, by meaning, or both rankings fused.")
]

router = APIRouter(
    tags=["search"],
    responses={503: {"model": ErrorResponse, "description": "Index not loaded."}},
)


@router.get("/search", summary="Ranked search", response_model_exclude_none=True)
def search(
    q: QueryParam,
    index: IndexDep,
    semantic: SemanticDep,
    k: KParam = 10,
    scorer: ScorerParam = "bm25",
    page: PageParam = 1,
    mode: ModeParam = "keyword",
) -> SearchResponse:
    """One page of ranked results with snippets.

    A plain `def` on purpose: scoring and snippets are CPU work, so FastAPI runs
    this in its thread pool and the event loop stays free for other requests.
    The measurements behind this choice are in docs/lab-reports.md (lab 07).
    """
    if mode != "keyword" and semantic is None:
        raise HTTPException(status_code=503, detail=NO_VECTORS)
    try:
        found = service.run_search(index, q, scorer, k, page, mode, semantic)
    except service.BadQuery as exc:
        raise HTTPException(status_code=422, detail=f"bad query: {exc}") from exc
    return SearchResponse(
        query=found.query,
        total=found.total,
        took_ms=round(found.took_ms, 2),
        page=found.page,
        pages=found.pages,
        k=found.k,
        mode=found.mode,
        scorer=found.scorer,
        results=[
            SearchResult(
                doc_id=hit.doc_id,
                title=hit.title,
                score=round(hit.score, 4),
                snippet=join_parts(hit.snippet),
                keyword_rank=hit.keyword_rank if mode == "hybrid" else None,
                semantic_rank=hit.semantic_rank if mode == "hybrid" else None,
            )
            for hit in found.hits
        ],
    )


@router.get(
    "/docs/{doc_id}",
    summary="One document",
    responses={404: {"model": ErrorResponse, "description": "Unknown document."}},
)
def document(
    doc_id: Annotated[int, Path(ge=0, description="doc_id from a search result.")],
    index: IndexDep,
) -> DocumentResponse:
    """The full text of one document."""
    doc = service.get_document(index, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"no document with id {doc_id}")
    return DocumentResponse(
        doc_id=doc.doc_id,
        title=doc.title,
        source=doc.source,
        tokens=doc.tokens,
        text=doc.text,
    )


@router.get("/stats", summary="Index statistics")
def stats(
    index: IndexDep, semantic: SemanticDep, settings: SettingsDep
) -> StatsResponse:
    """Size of the index and how long this process has been running."""
    try:
        size = settings.index_path.stat().st_size
    except OSError:  # deleted after loading: the copy in memory still works
        size = None
    return StatsResponse(
        documents=index.num_docs,
        vocabulary=len(index),
        postings=index.n_postings(),
        tokens=sum(index.doc_lengths.values()),
        average_document_length=round(index.avg_doc_length, 1),
        positions=index.has_positions,
        chunks=len(semantic.vectors) if semantic is not None else 0,
        index_size_bytes=size,
        uptime_s=round(time.monotonic() - STARTED, 1),
    )


@router.get("/health", summary="Is the service ready?")
async def health(index: IndexDep) -> HealthResponse:
    """200 if this process can answer searches, 503 if it has no index.

    The hosting platform calls this: it sends visitors only to a process that
    answers 200. `async def`, because it does no work that could block.
    """
    return HealthResponse()
