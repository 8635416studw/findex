"""The HTML pages: the same service functions, rendered with Jinja2.

The address of a results page holds everything about it (query, mode, formula,
page number), so a link to it shows the same page to somebody else.

Jinja2 escapes every value by default, so a post that contains <script> is
shown as text. Matches arrive as (piece, is_match) pairs and the template puts
<mark> around them: no HTML is ever glued together from strings.
"""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from findex.posts import body_start, split_post
from findex.rank import ScorerName
from findex.semantic.modes import Mode
from findex.web import service
from findex.web.api import MAX_PAGE, MAX_QUERY
from findex.web.deps import IndexDep, SemanticDep, SettingsDep

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
PER_PAGE = 10
WINDOW = 2  # page links on each side of the current page

# each example teaches one piece of the query language, the last one the modes
EXAMPLES: tuple[tuple[str, str, Mode], ...] = (
    ("space shuttle", "both words, anywhere in the text", "keyword"),
    ('"stanley cup"', "the exact phrase", "keyword"),
    ("nasa OR esa", "either word", "keyword"),
    ("encryption NOT clipper", "the first word without the second", "keyword"),
    (
        "robbers took my two-wheeler",
        "by meaning: finds stolen motorcycles, in other words",
        "semantic",
    ),
)


@lru_cache
def app_version() -> str:
    try:
        return version("findex")
    except PackageNotFoundError:  # run from the source folder, not installed
        return "dev"


def page_numbers(page: int, pages: int) -> list[int | None]:
    """Pages to link: 1 … 4 5 [6] 7 8 … 42. None stands for a gap."""
    near = range(max(1, page - WINDOW), min(pages, page + WINDOW) + 1)
    out: list[int | None] = []
    for number in sorted({1, pages, *near}):
        previous = out[-1] if out else None
        if previous is not None and number > previous + 1:
            out.append(None)
        out.append(number)
    return out


def search_url(q: str, scorer: str, page: int = 1, mode: str = "keyword") -> str:
    """Address of a results page, without the values that are defaults anyway."""
    params: dict[str, str | int] = {"q": q}
    if mode != "keyword":
        params["mode"] = mode
    if scorer != "bm25":
        params["scorer"] = scorer
    if page > 1:
        params["page"] = page
    return "/?" + urlencode(params)


def api_url(q: str, scorer: str, page: int = 1, mode: str = "keyword") -> str:
    return "/search?" + urlencode(
        {"q": q, "k": PER_PAGE, "mode": mode, "scorer": scorer, "page": page}
    )


def doc_url(
    doc_id: int,
    q: str = "",
    mode: str = "keyword",
    passage: tuple[int, int] | None = None,
) -> str:
    """Address of a document, with the query it was found by."""
    params = {"q": q} if q else {}
    if mode != "keyword":
        params["mode"] = mode
    if passage is not None:
        params["passage"] = f"{passage[0]}-{passage[1]}"
    address = f"/doc/{doc_id}" + ("?" + urlencode(params) if params else "")
    return address + ("#passage" if passage is not None else "")


def page_tools(request: Request) -> dict[str, Any]:
    """Helpers that every template can call."""
    return {
        "version": app_version(),
        # without vectors there is nothing to choose, so no toggle
        "semantic": getattr(request.app.state, "semantic", None) is not None,
        "search_url": search_url,
        "api_url": api_url,
        "doc_url": doc_url,
        "page_numbers": page_numbers,
    }


templates = Jinja2Templates(
    directory=HERE / "templates", context_processors=[page_tools]
)

router = APIRouter(include_in_schema=False)


def render(
    request: Request, name: str, status_code: int = 200, **context: Any
) -> HTMLResponse:
    context = {"q": "", "scorer": "bm25", "mode": "keyword", **context}
    return templates.TemplateResponse(request, name, context, status_code=status_code)


@router.get("/")
def home(
    request: Request,
    index: IndexDep,
    semantic: SemanticDep,
    settings: SettingsDep,
    q: Annotated[str, Query(max_length=MAX_QUERY)] = "",
    scorer: ScorerName = "bm25",
    page: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 1,
    mode: Mode = "keyword",
) -> HTMLResponse:
    """The start page, or results when the form was sent (/?q=...)."""
    q = q.strip()
    if not q:
        return render(
            request,
            "home.html",
            documents=index.num_docs,
            corpus_name=settings.corpus_name,
            examples=[e for e in EXAMPLES if e[2] == "keyword" or semantic],
        )
    if mode != "keyword" and semantic is None:
        return error_page(request, 503, "This server can only search by words.")
    try:
        found = service.run_search(index, q, scorer, PER_PAGE, page, mode, semantic)
    except service.BadQuery as exc:
        name, status, extra = "bad_query.html", 422, {"reason": str(exc)}
    else:
        name, status, extra = "results.html", 200, {"found": found}
    return render(request, name, status, q=q, scorer=scorer, mode=mode, **extra)


@router.get("/doc/{doc_id}")
def document_page(
    request: Request,
    doc_id: int,
    index: IndexDep,
    q: Annotated[str, Query(max_length=MAX_QUERY)] = "",
    mode: Mode = "keyword",
    passage: Annotated[str, Query(pattern=r"^\d{1,9}-\d{1,9}$")] = "",
) -> HTMLResponse:
    """One document. The words of the query it was found with stay marked, and
    the passage whose meaning was closest has a bar in the margin."""
    doc = service.get_document(index, doc_id)
    if doc is None:
        return error_page(request, 404, f"There is no document number {doc_id}.")
    try:
        terms = service.query_terms(q) if q.strip() and mode != "semantic" else []
    except service.BadQuery:  # an address edited by hand: show it unmarked
        terms = []
    headers, body = split_post(doc.text)
    begin = body_start(doc.text)
    start, _, end = passage.partition("-")
    near = (int(start) - begin, int(end) - begin) if passage else (0, 0)
    lines = service.body_lines(body, terms, near)
    return render(
        request,
        "document.html",
        q=q,
        mode=mode,
        doc=doc,
        headers=headers,
        lines=lines,
        first_near=next((i for i, line in enumerate(lines) if line.near), None),
    )


def error_page(
    request: Request, status_code: int, message: str, request_id: str = ""
) -> HTMLResponse:
    return render(
        request, "error.html", status_code, message=message, request_id=request_id
    )
