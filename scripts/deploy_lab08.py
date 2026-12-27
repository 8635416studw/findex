"""Lab 08: wait until the public service runs the new version.

    uv run python scripts/deploy_lab08.py

After every push Render builds a new image. The old version keeps answering until
the new one is ready, so /health says nothing: this script asks for the version
number, and then for one search by meaning. Prints the address, or what to do.
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
LAB7 = ROOT / "docs" / "lab07" / "deployed.json"
URL_FILE = ROOT / "data" / "lab07" / "url.txt"
WAIT_MINUTES = 45


def address() -> str:
    if URL_FILE.is_file():
        return URL_FILE.read_text(encoding="utf-8").strip().rstrip("/")
    return json.loads(LAB7.read_text(encoding="utf-8"))["url"]


def running_version(client: httpx.Client, url: str) -> str:
    """'0.7.0', or in words why there is no answer."""
    try:
        response = client.get(f"{url}/openapi.json")
        if response.status_code != 200:
            return f"no answer yet (HTTP {response.status_code})"
        return str(response.json()["info"]["version"])
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return f"no answer yet ({type(exc).__name__})"


def searches_by_meaning(client: httpx.Client, url: str) -> bool:
    try:
        query = "/search?q=robbers+took+my+two-wheeler&mode=semantic"
        response = client.get(url + query)
        return response.status_code == 200 and bool(response.json()["results"])
    except (httpx.HTTPError, ValueError, KeyError):
        return False


def main() -> int:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wanted = pyproject["project"]["version"]
    url = address()
    print(f"waiting until {url} runs version {wanted}", flush=True)
    print("(Render downloads, builds and starts it: usually 5-15 minutes)", flush=True)
    started = time.monotonic()
    said = ""
    with httpx.Client(timeout=90, follow_redirects=True) as client:
        while (minutes := (time.monotonic() - started) / 60) < WAIT_MINUTES:
            version = running_version(client, url)
            if version == wanted and searches_by_meaning(client, url):
                print(f"it runs version {version}, search by meaning works", flush=True)
                return 0
            if version == wanted:
                version += ", but search by meaning does not work yet"
            line = f"  {minutes:2.0f} min: {version}"
            if line != said:
                print(line, flush=True)
                said = line
            time.sleep(10)
    print(
        f"\nAfter {WAIT_MINUTES} minutes {url} still does not run version {wanted}.\n"
        "Open https://dashboard.render.com, click findex, then Events, and take a\n"
        "photo of that page. Then start the same command again: it goes on here."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
