# findex

A small search engine built step by step in the Python course.
Author: Maksym Svystun.

## Setup

```bash
uv sync                                    # creates .venv, installs pytest + ruff
uv run python scripts/download_corpus.py   # downloads the corpus into data/
uv run pytest                              # tests
uv run ruff check .                        # lint
```

## Corpus

**20 Newsgroups** (by-date version): about 18,800 Usenet posts from 20 topic
groups (space, cars, religion, computers, …), about 35 MB of plain text.

* Source: http://qwone.com/~jason/20Newsgroups/ (`20news-bydate.tar.gz`)
* How to get it: `uv run python scripts/download_corpus.py`
* It is saved to `data/20news/`, and `data/` is in `.gitignore`, so the corpus
  is never committed.
* Some posts are not valid UTF-8 (old Latin-1 text). `iter_documents` logs them
  as warnings and skips them instead of crashing.

---

## Lab 01: Streams, Not Lists

### What I built

| File | What it does |
|---|---|
| `src/findex/corpus.py` | `iter_documents(root)` is a generator that opens one file at a time and yields a `Document(doc_id, path, text)`. It supports a folder of `.txt` files (`rglob`) and `.jsonl` files. Bad encodings are logged and skipped. |
| `src/findex/tokenize.py` | `tokenize(text)` is a generator: NFC, then `casefold()`, then `re.finditer`. |
| `src/findex/stats.py` | Counts documents, tokens, vocabulary and the top 50 terms in a single pass. It prints the time and peak memory, supports `--limit N` through `itertools.islice`, and has an `--eager` version for comparison. |
| `tests/` | Tests for the tokenizer (Cyrillic, combining accents, apostrophes, hyphens, digits, empty string) and for the corpus reader. |

Run:

```bash
uv run python -m findex.stats data/
uv run python -m findex.stats data/ --limit 2000
uv run python -m findex.stats data/ --limit 2000 --eager
```

### Tokenizer policy

1. **Normalization:** `unicodedata.normalize("NFC", …)` first, so that `e` plus a
   combining accent and the single character `é` become the same string. Then
   `casefold()` instead of `lower()`, so that `Straße` becomes `strasse`.
2. **Word:** a run of letters (any script) or digits. The underscore is not part
   of a word.
3. **Apostrophes:** kept when they are inside a word (`п'ять`, `don't`). The
   variants `’` and `ʼ` are turned into `'`, so all spellings give the same
   token. Apostrophes at the edge of a word are dropped.
4. **Hyphens:** kept when they are inside a word (`будь-який`, `well-known`).
   A hyphen on its own or at the edge is dropped.
5. **Digits:** kept as tokens (`2024`, `covid19`). `3.14` becomes `3` and `14`.
6. **Combining marks** that NFC cannot merge (like a stress mark on Cyrillic `о́`)
   stay inside the word.

### Measurements: eager vs lazy

The same slice of the corpus (first 2,000 documents of 20 Newsgroups) was run
with both versions on my laptop (Windows 11, Python via uv):

```
uv run python -m findex.stats data/ --limit 2000
uv run python -m findex.stats data/ --limit 2000 --eager
```

| Version | Documents | Tokens | Vocabulary | Peak memory | Elapsed |
|---|---:|---:|---:|---:|---:|
| lazy  | 2,000 | 740,173 | 63,138 | **5.1 MiB**  | 7.36 s |
| eager | 2,000 | 740,173 | 63,138 | **41.4 MiB** | 6.65 s |

Both versions give exactly the same counts, but the eager one needs about
**8 times more memory**. The eager one is a little faster here, because
building a list in one go has less per-item overhead than pulling items
through several generators. The price is memory that grows with the corpus.

Note: `tracemalloc` makes Python slower while it watches every allocation, so
the times above are slower than without it. The comparison between the two rows
is still fair, because both are measured the same way.

### Where did the memory go?

The **eager** version keeps everything at once. First `list(docs)` holds the text
of every document in memory. Then the token list holds a separate Python string
object for every single token, millions of them, and each one costs about 50+
bytes plus 8 bytes for its slot in the list. Only after that does `Counter`
start counting. So its peak memory grows with the size of the corpus.

The **lazy** version pulls one document, splits it into tokens one by one,
adds each token to the `Counter`, and then throws the document away before
reading the next one. At any moment memory holds one document, one token, and
the `Counter`. The `Counter` is why the lazy version is not zero: it grows
with the vocabulary (the number of different words), not with the total number
of words. That is why its peak memory stays almost flat however many documents
we read.

### Notes on the data

* Some posts are not valid UTF-8; they are logged as `WARNING: skip …` and
  skipped, and the run does not crash.
* The most frequent "word" is `ax` (62,100 times in 2,000 documents). It does
  not come from normal text: some posts contain encoded binary attachments,
  and the tokenizer splits them into many short repeated pieces like `ax`.
  Real data is messy, and this will matter later for search quality.

### What I learned

A generator does not do any work until someone asks it for the next item, so
a chain of generators processes the corpus one document and one token at a
time. Memory then depends on the size of the result (the Counter), not on the
size of the input. Calling `list()` anywhere in the chain breaks this and
loads everything at once.
