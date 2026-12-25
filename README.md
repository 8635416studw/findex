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

---

## Lab 02: The Inverted Index

### What I built

| File | What it does |
|---|---|
| `src/findex/index.py` | `build_index()` builds `postings: dict[str, list[Posting]]` (sorted by `doc_id`), `doc_lengths: dict[int, int]` and `doc_meta: dict[int, DocMeta]` in **one streaming pass** over the lab 01 pipeline. Each document's `Counter` is flushed into a `defaultdict(list)` and thrown away. `--positions` also stores token positions. |
| `src/findex/search.py` | Boolean queries: `a b` = AND, `OR`, `NOT`, evaluated left to right. Two-pointer merges for AND / OR / AND NOT, and the same operations with sets (`--engine set`). |
| `src/findex/store.py` | `save(index, path)` / `load(path)` in two formats: **pickle** and our own **binary** format (JSON header + one contiguous `array('I')`). |
| `src/findex/bench.py` | Runs every measurement below and writes the tables into this README. |
| `tests/` | Tests for hashing/frozen/slots, sorted postings, all representations agree, merge == set on random lists, query semantics, save/load round trips. |

`Posting(doc_id, tf, positions=())` and `DocMeta(path, title)` are
`@dataclass(frozen=True, slots=True)`: frozen makes them hashable (they can go
into a `set` or be dict keys), slots removes the per-instance `__dict__`.
Documents are numbered 0, 1, 2 … in the order they are streamed, so appending
keeps every postings list sorted by `doc_id` with no sorting step.

### How to run

```bash
uv run python -m findex.index data/ --out index.bin          # build + save (binary)
uv run python -m findex.index data/ --out index.pkl          # build + save (pickle)
uv run python -m findex.search index.bin "space shuttle"     # AND
uv run python -m findex.search index.bin "nasa OR esa"       # OR
uv run python -m findex.search index.bin "space NOT shuttle" --engine set
uv run python -m findex.bench data/ --write-readme           # all tables below
```

Both CLIs print elapsed time and peak memory (`tracemalloc`). The format is
chosen by the file extension (`.pkl` = pickle, anything else = binary), and
`load()` detects it from the first bytes of the file.

### Why pickle is dangerous

`pickle.load` does not just read data: a pickle file can tell Python to call
any function with any arguments while it is being loaded (through
`__reduce__`), for example `os.system("...")`. So loading a `.pkl` file
someone sent you can run their code on your machine. **Only load pickle files
you created yourself.** The binary format cannot do this: loading it only reads
JSON and raw numbers.

### Measurements

<!-- BENCH:START -->
Corpus: 18,773 documents. Python 3.15.3 on Windows AMD64.

#### Memory study (M4)

Postings in the index: **3,012,368**. File size and load time are for pickle (the binary format stores the same numbers for every row, so it would hide the difference).

| Representation | Peak build memory | Peak memory per posting | Index file size (pickle) | Load time | Build time |
|---|---:|---:|---:|---:|---:|
| `list[PlainPosting]`, plain `@dataclass` | 342.9 MiB | 119 B | 67.5 MiB | 5.28 s | 92.0 s |
| `list[Posting]`, `slots=True` | 227.9 MiB | 79 B | 50.2 MiB | 12.60 s | 83.0 s |
| `array('I')` pairs (doc_ids, tfs), no objects | 97.3 MiB | 34 B | 32.9 MiB | 0.80 s | 67.0 s |
| `list[Posting]`, `slots=True` **+ positions** | 441.5 MiB | 154 B | 66.7 MiB | 14.54 s | 106.6 s |

#### Save / load (M3)

Same index (`slots` representation) saved in both formats:

| Format | File size | Save time | Load time |
|---|---:|---:|---:|
| pickle | 50.2 MiB | 20.26 s | 14.94 s |
| binary | 29.3 MiB | 1.57 s | 0.61 s |

#### Search: merge vs set (M2)

Most common terms: `from` (df 18,773), `subject` (df 18,773). Rarest: `aaaa` (df 1), `aaaaaaaaaaaa` (df 1). Index loaded from the binary file; both engines return identical results (checked).

| Query | Matches | merge | set | Faster |
|---|---:|---:|---:|---|
| `from subject` | 18,773 | 5,468.6 µs | 3,154.8 µs | set |
| `from OR subject` | 18,773 | 4,874.1 µs | 3,474.7 µs | set |
| `from NOT subject` | 0 | 5,999.6 µs | 2,333.0 µs | set |
| `aaaa aaaaaaaaaaaa` | 0 | 10.4 µs | 11.1 µs | merge |
| `aaaa OR aaaaaaaaaaaa` | 2 | 10.7 µs | 11.0 µs | merge |
| `from aaaa` | 1 | 9.6 µs | 986.7 µs | merge |
<!-- BENCH:END -->

### Where the bytes go

* **Plain `@dataclass`.** Every posting is a full Python object: a header
  (reference count + type pointer, plus extra bytes for the garbage
  collector), and room for a per-instance attribute dictionary, because
  without `__slots__` you are allowed to add new attributes to any object at
  any time. On top of that, the postings list stores an 8-byte pointer to
  each object.
* **`slots=True`.** The attribute dictionary disappears: the object holds just
  three fixed 8-byte slots (`doc_id`, `tf`, `positions`) after the header.
  Same object count, but each object is smaller, which is the gap between the
  first two rows. What we lose: no new attributes and no `__dict__`.
* **`array('I')` pairs.** No objects at all: each posting is two raw 4-byte
  unsigned integers inside two arrays, about 8 bytes instead of an object plus
  a pointer. What is left in the "per posting" column is the shared cost:
  the term strings and the dictionary that maps them, document metadata, the
  arrays' spare capacity, and the per-document `Counter` alive during the
  build.
* **Positions.** Every posting gets its own tuple of positions: a tuple
  header plus 8 bytes per occurrence, so the index grows roughly with the
  total number of tokens, not with the number of postings.
* **Pickle load of `slots=True` is slow.** A frozen slotted dataclass is
  restored through `__setstate__`, which sets each field with
  `object.__setattr__` in Python code, once per posting. A plain object just
  gets its `__dict__` filled in C, and the arrays are restored as one block of
  bytes, which is why that row loads fastest.

### Merge vs set

The merge walks both sorted lists once: O(n + m) steps, no extra memory, and
the output is already sorted. But each step is a Python bytecode loop. Set
operations do the same O(n + m) work inside C (hash every element, then look
them up), so on two long lists the set engine wins despite building two sets
on every query. When one list is much shorter than the other (a rare term AND
a common term), `intersect` switches to binary search (`bisect`) through the
long list: O(small · log big), so it no longer pays for the common term at
all. That is where merge clearly beats set, because the set engine still has
to hash the whole common list.

### What I learned

A dict is a hash table: lookups are fast because the hash tells Python where
to look, which is why keys must be immutable and must keep the
"equal objects have equal hashes" contract. Memory is dominated by the number
of Python objects, not by the numbers inside them: the same postings take
several times less space as raw integers in an `array` than as dataclass
objects.
