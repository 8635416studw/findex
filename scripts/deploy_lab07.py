"""Lab 07: open Render in the browser and wait until the service answers.

    uv run python scripts/deploy_lab07.py [address]

Render builds the image from the GitHub repository with the settings in
render.yaml. Signing in and pressing the button is up to a person; this script
only watches the public address and saves it to data/lab07/url.txt when
/health says that the index is loaded.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
URL_FILE = ROOT / "data" / "lab07" / "url.txt"
REPO = "https://github.com/8635416studw/findex"
DEPLOY = f"https://render.com/deploy?repo={REPO}"
EXPECTED = "https://findex-8635416studw.onrender.com"  # name: in render.yaml
WAIT_MINUTES = 60
LINE = "=" * 64


def clean(address: str) -> str | None:
    """'findex-ab12.onrender.com/ ' -> 'https://findex-ab12.onrender.com'."""
    address = address.strip().strip("\"'").rstrip("/")
    if "." not in address and "localhost" not in address:
        return None
    if not address.startswith(("http://", "https://")):
        address = "https://" + address
    scheme, _, rest = address.partition("://")
    return f"{scheme}://{rest.split('/')[0]}"


def answers(address: str) -> bool:
    """True if a findex with a loaded index answers there."""
    try:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            if client.get(f"{address}/health").status_code != 200:
                return False
            return "vocabulary" in client.get(f"{address}/stats").json()
    except (httpx.HTTPError, ValueError):
        return False


def listen(typed: queue.Queue[str]) -> None:
    """Collect lines typed into this window without stopping the waiting."""
    try:
        for line in sys.stdin:
            typed.put(line)
    except (OSError, ValueError):
        pass  # no keyboard attached


def finish(address: str) -> None:
    URL_FILE.parent.mkdir(parents=True, exist_ok=True)
    URL_FILE.write_text(address + "\n", encoding="utf-8")
    print(f"\nThe service answers: {address}", flush=True)


def main() -> int:
    address = None
    if len(sys.argv) > 1 and sys.argv[1]:
        address = clean(sys.argv[1])
        if address is None:
            print(f"this is not an address: {sys.argv[1]}")
            return 1
    elif URL_FILE.exists():
        address = clean(URL_FILE.read_text(encoding="utf-8"))
    address = address or EXPECTED

    print(f"looking for the service at {address} ...", flush=True)
    if answers(address):
        finish(address)
        return 0

    print(
        f"""
{LINE}
 YOUR TURN: put the service on Render (free, no payment card).
 A browser page is opening. If it does not open, go to:
   {DEPLOY}

 1. Sign in with GitHub.
 2. Blueprint name: type findex
 3. Press the button "Deploy Blueprint" (or "Apply").
 4. Come back to this window and wait. When the site is ready,
    the lab finishes by itself. Building takes 5-15 minutes.

 Only if Render shows ANOTHER address than
   {address}
 copy it from there, paste it here and press Enter.
{LINE}
""",
        flush=True,
    )
    webbrowser.open(DEPLOY)

    typed: queue.Queue[str] = queue.Queue()
    threading.Thread(target=listen, args=(typed,), daemon=True).start()
    started = time.monotonic()
    said = -1
    while (minutes := int((time.monotonic() - started) / 60)) < WAIT_MINUTES:
        while not typed.empty():
            other = clean(typed.get())
            if other is not None:
                address = other
                print(f"\nnow waiting for {address}", flush=True)
        if minutes != said:
            print(f"waiting for {address} ... {minutes} min", flush=True)
            said = minutes
        if answers(address):
            finish(address)
            return 0
        time.sleep(5)
    print(f"\nNothing answered at {address} in {WAIT_MINUTES} minutes.")
    print("Take a photo of the Render page, then run the same command again.")
    return 1


if __name__ == "__main__":
    code = main()
    # the thread may still be waiting for a line from the keyboard; a normal
    # exit would wait for it too
    sys.stdout.flush()
    os._exit(code)
