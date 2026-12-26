"""Lab 06, M2: one spelling per page (URL canonicalization).

Different strings can name the same page:

    HTTP://Example.ORG:80/docs/?b=2&a=1#intro
    http://example.org/docs?a=1&b=2

canonicalize() turns both into the second form, so the `seen` set can tell
they are one page:

* scheme and host in lower case, the default port (:80, :443) dropped,
  user:password@ dropped;
* the #fragment dropped (it only scrolls inside the same page);
* "." and ".." path segments resolved, an empty path becomes "/";
* a trailing slash removed (except for the root "/");
* query parameters sorted by name.

Only http and https URLs are kept (mailto:, javascript:, ftp: -> None).
"""

from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

DEFAULT_PORTS = {"http": 80, "https": 443}


def _remove_dot_segments(path: str) -> str:
    out: list[str] = []
    for segment in path.split("/"):
        if segment == "..":
            if len(out) > 1:
                out.pop()
        elif segment != ".":
            out.append(segment)
    result = "/".join(out)
    if path.endswith(("/.", "/..")):
        result += "/"
    return result if result.startswith("/") else "/" + result


def canonicalize(url: str, base: str | None = None) -> str | None:
    """The canonical form of `url` (resolved against `base`), or None."""
    try:
        joined = urljoin(base, url.strip()) if base else url.strip()
        parts = urlsplit(joined)
        port = parts.port
    except ValueError:  # e.g. "http://[broken" or a port that is not a number
        return None
    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        return None
    host = (parts.hostname or "").lower()
    if not host:
        return None
    if ":" in host:  # an IPv6 address needs its brackets back
        host = f"[{host}]"
    netloc = host if port in (None, DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    path = _remove_dot_segments(parts.path or "/")
    if len(path) > 1:
        path = path.rstrip("/") or "/"
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, netloc, path, query, ""))


def without_fragment(url: str, base: str | None = None) -> str:
    """`url` resolved against `base`, minus the #fragment, otherwise untouched.

    Used to follow a redirect to exactly the address the server named (a
    server that redirects /docs to /docs/ must get /docs/, not /docs again).
    """
    joined = urljoin(base, url.strip()) if base else url.strip()
    return urlunsplit(urlsplit(joined)._replace(fragment=""))


def host_key(url: str) -> str:
    """host[:port]: politeness limits and robots.txt are per host."""
    return urlsplit(url).netloc.lower()


def domain_allowed(url: str, allowed: frozenset[str]) -> bool:
    """example.org allows example.org and any subdomain (docs.example.org)."""
    host = (urlsplit(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in allowed)
