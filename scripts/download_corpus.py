"""Download the 20 Newsgroups corpus (~18,800 posts, ~35 MB of text) into data/.

Run from the project root:
    uv run python scripts/download_corpus.py

Each post is saved as data/20news/<split>/<group>/<id>.txt.
The archive is read as a stream; nothing is extracted to a temp folder.
Some posts are not valid UTF-8: they are kept as-is on purpose, so that
iter_documents() can show that it logs and skips bad files.
"""

import tarfile
import urllib.request
from pathlib import Path

URL = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
OUT = Path("data/20news")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} ...")
    count = 0
    with (
        urllib.request.urlopen(URL) as resp,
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
    print(f"saved {count:,} documents to {OUT}/")


if __name__ == "__main__":
    main()
