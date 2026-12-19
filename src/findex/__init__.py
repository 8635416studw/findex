"""findex — a small search engine built step by step during the course."""

from findex.corpus import Document, iter_documents
from findex.tokenize import tokenize

__all__ = ["Document", "iter_documents", "tokenize"]
