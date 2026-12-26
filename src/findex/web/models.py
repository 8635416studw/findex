"""Pydantic models: the shape of everything that crosses the HTTP border.

Inside, the program keeps the dataclasses of labs 02 and 03. Those are built by
our own code, so checking them again would only cost time. Data from outside is
checked once, at the edge, and these models also become the OpenAPI schema.
"""

from typing import Literal

from pydantic import BaseModel, Field

from findex.rank import ScorerName


class SearchResult(BaseModel):
    doc_id: int
    title: str
    score: float
    snippet: str = Field(description="Best passage, matches between **double stars**.")


class SearchResponse(BaseModel):
    query: str
    total: int = Field(description="How many documents match, on all pages.")
    took_ms: float
    page: int
    pages: int = Field(description="Number of pages at this k (0 = no match).")
    k: int = Field(description="Results per page.")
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
    index_size_bytes: int | None = Field(description="Size of the index file.")
    uptime_s: float


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    detail: str
