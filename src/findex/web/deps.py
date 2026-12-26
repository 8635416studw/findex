"""What routes ask for with Depends(): the index and the settings.

A route only names what it needs. Who provides it is decided here, and a test
can swap the provider without touching the route:

    app.dependency_overrides[get_index] = lambda: tiny_index
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Request

from findex.index import Index
from findex.web.settings import Settings, get_settings


async def get_index(request: Request) -> Index:
    """The index the lifespan loaded, or 503 while there is none.

    `async def` because it only reads an attribute: a plain `def` would make
    FastAPI visit the thread pool for nothing.
    """
    index: Index | None = getattr(request.app.state, "index", None)
    if index is None:
        raise HTTPException(status_code=503, detail="the index is not loaded")
    return index


IndexDep = Annotated[Index, Depends(get_index)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
