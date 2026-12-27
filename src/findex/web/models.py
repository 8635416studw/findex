"""Pydantic models: the shape of everything that crosses the HTTP border.

Inside, the program keeps the dataclasses of labs 02 and 03. Those are built by
our own code, so checking them again would only cost time. Data from outside is
checked once, at the edge, and these models also become the OpenAPI schema.
"""

from typing import Literal

from pydantic import BaseModel, Field

from findex.rank import ScorerName
from findex.semantic.modes import Mode


class SearchResult(BaseModel):
    doc_id: int
    title: str
    score: float = Field(
        description="BM25 or TF-IDF (keyword), cosine similarity (semantic), or the "
        "sum of 1 / (60 + rank) over both rankings (hybrid)."
    )
    snippet: str = Field(description="Best passage, matches between **double stars**.")
    keyword_rank: int | None = Field(
        default=None, description="Hybrid only: place in the keyword ranking."
    )
    semantic_rank: int | None = Field(
        default=None, description="Hybrid only: place in the semantic ranking."
    )


class SearchResponse(BaseModel):
    query: str
    total: int = Field(
        description="How many documents are ranked, on all pages: every match in "
        "keyword mode, the closest 100 in semantic mode, both lists in hybrid mode."
    )
    took_ms: float
    page: int
    pages: int = Field(description="Number of pages at this k (0 = no match).")
    k: int = Field(description="Results per page.")
    mode: Mode
    scorer: ScorerName
    results: list[SearchResult]


class DocumentResponse(BaseModel):
    doc_id: int
    title: str
    source: str = Field(description="File the document was indexed from.")
    tokens: int
    text: str


class StatsResponse(BaseModel):
    documents: int
    vocabulary: int = Field(description="Number of distinct terms.")
    postings: int
    tokens: int
    average_document_length: float
    positions: bool = Field(description='True if "exact phrase" queries work.')
    chunks: int = Field(description="Passages with a vector (0 = keyword only).")
    index_size_bytes: int | None = Field(description="Size of the index file.")
    uptime_s: float


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    detail: str
