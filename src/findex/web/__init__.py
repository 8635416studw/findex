"""Lab 07: the search engine on the web (FastAPI).

    findex serve                 # the usual way in
    uvicorn findex.web:app       # the same app, started by hand

Layers, from the outside in:

    middleware.py  request id, one log line per request, a clean 500
    api.py         JSON routes: /search, /docs/{id}, /stats, /health
    pages.py       HTML routes: /, /doc/{id} (Jinja2)
    models.py      Pydantic models: only what crosses the HTTP border
    service.py     plain functions and dataclasses, no web framework inside
"""

from findex.web.main import app, create_app

__all__ = ["app", "create_app"]
