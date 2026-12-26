"""Download the 20 Newsgroups corpus (~18,800 posts, ~35 MB of text) into data/.

Run from the project root:
    uv run python scripts/download_corpus.py

Each post is saved as data/20news/<split>/<group>/<id>.txt.
The archive is read as a stream; nothing is extracted to a temp folder.
Some posts are not valid UTF-8: they are kept as-is on purpose, so that
iter_documents() can show that it logs and skips bad files.

Since lab 07 this also runs while the Docker image is built, so it needs only
the standard library and has a second address in case the first one is down
(the copy that scikit-learn uses; the same archive).
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

URLS = (
    "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz",
    "https://ndownloader.figshare.com/files/5975967",
)
OUT = Path("data/20news")
EXPECTED = 18_846  # posts in the archive


def download(url: str) -> int:
    """Save every post of the archive at `url`; returns how many there were."""
    count = 0
    request = urllib.request.Request(url, headers={"User-Agent": "findex/0.7"})
    with (
        urllib.request.urlopen(request, timeout=60) as resp,
        tarfile.open(fileobj=resp, mode="r|gz") as tar,
    ):
        for member in tar:  # streaming mode: one member at a time
            if not member.isfile():
                continue
            # e.g. 20news-bydate-train/sci.space/60804
            parts = Path(member.name).parts
            if len(parts) != 3:
                continue
            split, group, name = parts
            target = OUT / split.removeprefix("20news-bydate-") / group / f"{name}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            data = tar.extractfile(member)
            if data is not None:
                target.write_bytes(data.read())
                count += 1
    return count


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for url in URLS:
        print(f"downloading {url} ...", flush=True)
        try:
            count = download(url)
        except (OSError, tarfile.TarError) as exc:  # URLError is an OSError
            print(f"  failed: {exc}", flush=True)
            continue
        if count == EXPECTED:
            print(f"saved {count:,} documents to {OUT}/")
            return
        print(f"  incomplete: {count:,} of {EXPECTED:,} posts", flush=True)
    sys.exit("the corpus could not be downloaded")


if __name__ == "__main__":
    main()
