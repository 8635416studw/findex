"""Request ids, one log line per request, and a clean answer to a crash.

A plain ASGI middleware: an ASGI app is an async callable (scope, receive,
send), so wrapping one means passing it a `send` that looks at every message.
"""

import logging
import re
import time
import uuid
from collections.abc import Callable

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from findex.web.logs import request_id_var

log = logging.getLogger("findex.web")

HEADER = "X-Request-ID"
# an id sent by a proxy is reused, but only if it is safe to write into a log
_SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RequestLogMiddleware:
    def __init__(
        self, app: ASGIApp, crash_response: Callable[[Scope, str], Response]
    ) -> None:
        self.app = app
        self.crash_response = crash_response

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # lifespan messages pass through untouched
            await self.app(scope, receive, send)
            return

        sent_id = Headers(scope=scope).get(HEADER, "")
        request_id = sent_id if _SAFE_ID.fullmatch(sent_id) else uuid.uuid4().hex[:16]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status: int | None = None

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            # the traceback goes to the log, next to the request id; the
            # client gets the id only and can quote it in a bug report
            log.exception("unhandled error in %s %s", scope["method"], scope["path"])
            if status is None:  # nothing was sent yet
                response = self.crash_response(scope, request_id)
                await response(scope, receive, send_with_id)
        finally:
            ms = (time.perf_counter() - started) * 1000
            log.info(
                "%s %s",
                scope["method"],
                scope["path"],
                extra={"fields": {"status": status, "ms": round(ms, 1)}},
            )
            request_id_var.reset(token)
