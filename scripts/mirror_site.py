"""Lab 06: a local website built from the 20 Newsgroups corpus, to crawl.

    uv run python scripts/mirror_site.py --corpus data/20news

Why a local site: crawling it needs nobody's permission (it is my own
server on my own machine), it never puts load on a real site, and every run
crawls exactly the same pages, so benchmark runs can be compared.

* It listens on 127.0.0.1 only, on --hosts ports at once. Each port is a
  separate "host" for the crawler (politeness limits and robots.txt are per
  host:port), and the pages link across them.
* Every answer waits a random --latency (default 50-150 ms) before it is
  sent, like a server on the other side of the internet. On localhost a
  request would otherwise take a fraction of a millisecond and there would
  be nothing to wait for, which is the whole point of asyncio.
* /robots.txt disallows /private/ (a test that the crawler obeys it).
* /faults/ links to pages that misbehave on purpose: a 429 with Retry-After,
  a 503 that works on the second try, a page that never answers in time, a
  redirect loop and a 404.
* /__stats returns request counters as JSON (not linked from any page).

It prints one line "READY {...ports...}" when it is listening.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

PER_PAGE = 25
ROBOTS = "User-agent: *\nDisallow: /private/\n"


class Site:
    def __init__(self, corpus: Path, ports: list[int], latency: tuple[float, float]):
        root = corpus
        self.paths = sorted(p for p in root.rglob("*.txt") if p.is_file())
        if not self.paths:
            sys.exit(f"no .txt files under {corpus}")
        self.ports = ports
        self.latency = latency
        self.groups: dict[str, list[int]] = {}
        for i, path in enumerate(self.paths):
            self.groups.setdefault(path.parent.name, []).append(i)
        self.group_names = sorted(self.groups)
        self.lock = threading.Lock()
        self.counters: dict[str, int] = {}
        self.fault_hits: dict[str, int] = {}

    # ---------------- addresses ----------------

    def base(self, key: str) -> str:
        port = self.ports[zlib.crc32(key.encode()) % len(self.ports)]
        return f"http://127.0.0.1:{port}"

    def doc_url(self, i: int) -> str:
        return f"{self.base(f'doc{i}')}/d/{i}.html"

    def group_url(self, group: str, page: int = 1) -> str:
        url = f"{self.base(group)}/g/{group}/"
        return url if page == 1 else f"{url}?page={page}&sort=date"

    # ---------------- pages ----------------

    def count(self, name: str) -> None:
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + 1

    def hit(self, name: str) -> int:
        with self.lock:
            self.fault_hits[name] = self.fault_hits.get(name, 0) + 1
            return self.fault_hits[name]

    @staticmethod
    def page(title: str, body: str) -> str:
        return (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title></head><body>{body}</body></html>"
        )

    def home(self) -> str:
        items = "".join(
            f'<li><a href="{self.group_url(g)}">{g}</a> '
            f'(<a href="{self.group_url(g)}#top">top</a>)</li>'
            for g in self.group_names
        )
        return self.page(
            "findex mirror: 20 Newsgroups",
            f"<h1>20 Newsgroups mirror</h1><p>{len(self.paths):,} posts in "
            f"{len(self.group_names)} groups.</p><ul>{items}</ul>",
        )

    def group(self, group: str, page: int) -> str | None:
        ids = self.groups.get(group)
        if ids is None:
            return None
        pages = (len(ids) + PER_PAGE - 1) // PER_PAGE
        if not 1 <= page <= pages:
            return None
        chunk = ids[(page - 1) * PER_PAGE : page * PER_PAGE]
        items = "".join(
            f'<li><a href="{self.doc_url(i)}">{html.escape(self.subject(i))}</a></li>'
            for i in chunk
        )
        nav = ""
        if page < pages:
            nxt = self.group_url(group, page + 1)
            # the same next page spelled twice: canonicalization must merge them
            other = nxt.replace(
                f"page={page + 1}&sort=date", f"sort=date&page={page + 1}"
            )
            nav = f'<p><a href="{nxt}">next</a> <a href="{other}">next page</a></p>'
        home = f"{self.base('home')}/"
        return self.page(
            f"{group}, page {page}",
            f'<h1>{group}</h1><p><a href="{home}">home</a></p><ul>{items}</ul>{nav}',
        )

    def subject(self, i: int) -> str:
        try:
            with self.paths[i].open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("subject:"):
                        return line[8:].strip() or f"post {i}"
                    if not line.strip():
                        break
        except OSError:
            pass
        return f"post {i}"

    def doc(self, i: int) -> str | None:
        if not 0 <= i < len(self.paths):
            return None
        path = self.paths[i]
        text = path.read_text(encoding="utf-8", errors="replace")
        group = path.parent.name
        ids = self.groups[group]
        pos = ids.index(i)
        links = [
            ("group", self.group_url(group, pos // PER_PAGE + 1)),
            ("previous", self.doc_url(ids[pos - 1])),
            ("next", self.doc_url(ids[(pos + 1) % len(ids)])),
            ("see also", self.doc_url((i * 7 + 3) % len(self.paths))),
            ("see also", self.doc_url((i * 13 + 5) % len(self.paths))),
        ]
        nav = " | ".join(f'<a href="{u}">{name}</a>' for name, u in links)
        return self.page(
            self.subject(i),
            f"<h1>{html.escape(self.subject(i))}</h1><p>{nav}</p>"
            f"<pre>{html.escape(text)}</pre>",
        )

    def faults_hub(self) -> str:
        # no link back home: a crawl that starts here visits only these pages
        # and then ends by itself, after every fault has played out
        names = ["busy", "flaky", "slow", "loop-a", "gone"]
        items = "".join(f'<li><a href="/faults/{n}">{n}</a></li>' for n in names)
        return self.page(
            "faults",
            f"<h1>Pages that misbehave</h1><ul>{items}"
            '<li><a href="/private/secret">private</a></li></ul>',
        )


def make_handler(site: Site) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: connections are reused
        server_version = "findex-mirror/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            pass  # quiet

        def send(
            self,
            status: int,
            body: str = "",
            headers: dict[str, str] | None = None,
            ctype: str = "text/html; charset=utf-8",
        ) -> None:
            data = body.encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the client gave up (timeout): nothing to do

        def do_GET(self) -> None:  # noqa: N802 (the name http.server expects)
            parts = urlsplit(self.path)
            path = parts.path
            if path == "/__stats":
                with site.lock:
                    body = json.dumps(
                        {"counters": site.counters, "faults": site.fault_hits}
                    )
                self.send(200, body, ctype="application/json")
                return
            time.sleep(random.uniform(*site.latency))  # the "network"
            site.count("requests")
            if path == "/robots.txt":
                site.count("robots")
                self.send(200, ROBOTS, ctype="text/plain")
            elif path == "/":
                self.send(200, site.home())
            elif path.startswith("/g/"):
                group = path[3:].strip("/")
                page = int((parse_qs(parts.query).get("page") or ["1"])[0] or 1)
                body = site.group(group, page)
                if body:
                    self.send(200, body)
                else:
                    self.send(404, "no such page")
            elif path.startswith("/d/") and path.endswith(".html"):
                site.count("docs")
                number = path[3:-5]
                body = site.doc(int(number)) if number.isdigit() else None
                if body:
                    self.send(200, body)
                else:
                    self.send(404, "no such post")
            elif path.startswith("/private/"):
                site.count("private")  # robots.txt says no: must stay 0
                self.send(200, site.page("private", "<p>you should not be here</p>"))
            elif path.rstrip("/") == "/faults":
                self.send(200, site.faults_hub())
            elif path == "/faults/busy":
                if site.hit("busy") <= 2:
                    self.send(429, "slow down", {"Retry-After": "1"})
                else:
                    self.send(200, site.page("busy", "<p>finally served</p>"))
            elif path == "/faults/flaky":
                if site.hit("flaky") == 1:
                    self.send(503, "try again")
                else:
                    self.send(200, site.page("flaky", "<p>second try worked</p>"))
            elif path == "/faults/slow":
                site.hit("slow")
                time.sleep(60)  # longer than any client timeout
                self.send(200, site.page("slow", "<p>too late</p>"))
            elif path == "/faults/loop-a":
                site.hit("loop-a")
                self.send(302, "", {"Location": "/faults/loop-b"})
            elif path == "/faults/loop-b":
                site.hit("loop-b")
                self.send(302, "", {"Location": "/faults/loop-a"})
            else:
                self.send(404, "not found")

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256  # many connections at once must not be refused

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # a client that disconnects mid-answer is normal here


def main() -> None:
    parser = argparse.ArgumentParser(description="Local 20 Newsgroups website")
    parser.add_argument("--corpus", type=Path, default=Path("data/20news"))
    parser.add_argument("--hosts", type=int, default=4, help="how many ports")
    parser.add_argument("--latency", type=float, nargs=2, default=(0.05, 0.15))
    args = parser.parse_args()

    servers = [
        Server(("127.0.0.1", 0), BaseHTTPRequestHandler) for _ in range(args.hosts)
    ]
    ports = [s.server_address[1] for s in servers]
    site = Site(args.corpus, ports, (args.latency[0], args.latency[1]))
    for server in servers:
        server.RequestHandlerClass = make_handler(site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    info = {
        "ports": ports,
        "home": f"http://127.0.0.1:{ports[0]}/",
        "docs": len(site.paths),
    }
    print("READY " + json.dumps(info), flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
