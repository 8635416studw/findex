# findex

[![CI](https://github.com/8635416studw/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/8635416studw/findex/actions/workflows/ci.yml)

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
Run `uv run python -m findex.bench data/ --write-readme` to fill this block.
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

---

## Lab 03: Ranking and the Object Model

### What I built

| File | What it does |
|---|---|
| `src/findex/index.py` | `Index` is now a real object: a read-only `collections.abc.Mapping` from term to `list[Posting]`. `len(index)` (number of terms), `"nasa" in index`, `index["nasa"]`, `for term in index`, `repr`, `==` (returns `NotImplemented` for other types), `bool` (has documents), `index("query")` (ranked search). `num_docs`, `avg_doc_length` (`functools.cached_property`), `doc_length(doc_id)`, `df(term)`. `open_index(path)` is a `@contextmanager` that always closes the index, also when the `with` block raises. |
| `src/findex/rank.py` | `Scorer` protocol (`score(term, posting, index) -> float`), `TfIdf` and `BM25(k1=1.5, b=0.75)` as frozen dataclasses that can also be called like functions. `search(index, query, scorer=BM25(), k=10)` accumulates `scores[doc_id] += weight` and takes the top k with `heapq.nlargest`. Results are `SearchResult(doc_id, score, title)`, a dataclass with `order=True`. |
| `src/findex/query.py` | Recursive-descent parser: implicit AND, `AND`, `OR`, `NOT`, parentheses, `"quoted phrases"`. It produces a tree of `Term` / `Phrase` / `And` / `Or` / `Not` nodes, which overload `&`, `\|`, `~` and have `evaluate(index)`. Phrases use token positions (`--positions`). |
| `src/findex/timing.py` | `@timed` (with `functools.wraps`) logs the elapsed milliseconds. It is used on `build_index`, `load` and `search`, and also accepts arguments: `@timed(level=logging.DEBUG)`. |
| `src/findex/snippets.py` | A window of ±80 characters around the place where the most different query terms appear together, with matched terms in `**bold**`. |
| `src/findex/evaluation.py`, `qrels.json` | 10 labelled queries and precision@5 for TF-IDF vs BM25. |
| `src/findex/report.py` | Measures everything below on my corpus and writes it into this README. |

The binary index format (lab 02) now also stores positions (version 2;
version 1 files still load). `query → matching doc_ids` is cached with
`functools.lru_cache(maxsize=256)`. Each `Index` wraps its own method in its
own cache, because decorating the method directly would put the unhashable
`self` into every cache key and keep old indexes alive.

### Formulas

* TF-IDF: `(1 + log tf) · log(N / df)`
* BM25: `idf · tf · (k1 + 1) / (tf + k1 · (1 − b + b · dl / avgdl))`, with
  `idf = log(1 + (N − df + 0.5) / (df + 0.5))`, so the idf is never negative.

### How to run

```bash
uv run python -m findex.index data/ --out index.bin --positions
uv run python -m findex.search index.bin '"space shuttle" (nasa OR launch) NOT russian'
uv run python -m findex.search index.bin "clipper chip" --scorer tfidf
uv run python -m findex.search index.bin "space shuttle" --repeat 2     # cache hit in the log
uv run python -m findex.evaluation index.bin                            # P@5 table
uv run python -m findex.report index.bin --data data/ --write-readme    # the block below
```

### Relevance labels

A result counts as relevant if it was posted to the newsgroup that matches the
query topic (for example `sci.space` for `"space shuttle" launch`). The
authors of the posts chose these groups themselves, so every document already
carries a human-made topic label. To judge the top-5 documents one by one
instead, run `uv run python -m findex.evaluation index.bin --label`: it saves
the chosen documents into `qrels.json`, and the table then uses those labels.

### Results

<!-- LAB3:START -->
#### Ranking sanity checks (M2)

Corpus: N = 18,773 documents, average length 307 tokens. Common word `article` (df 8,360), rare word `leniency` (df 5).

**1. A rare term outranks a common one.** One occurrence (tf = 1) of each word in the same typical document (doc 290, 307 tokens):

| Term | df | TF-IDF | BM25 |
|---|---:|---:|---:|
| `article` | 8,360 | 0.809 | 0.809 |
| `leniency` | 5 | 8.231 | 8.141 |

Query `article OR leniency` with BM25: the top 3 results all contain the rare word (3/3), although the common word matches 8,360 documents.

**2. Under BM25 the 20th repetition adds almost nothing.** Score of `article` in doc 290 if it appeared tf times:

| tf | TF-IDF | BM25 | BM25 gain from the previous row |
|---:|---:|---:|---:|
| 1 | 0.809 | 0.809 | +0.809 |
| 2 | 1.370 | 1.156 | +0.347 |
| 3 | 1.698 | 1.349 | +0.193 |
| 5 | 2.111 | 1.556 | +0.207 |
| 10 | 2.672 | 1.759 | +0.203 |
| 19 | 3.191 | 1.875 | +0.116 |
| 20 | 3.232 | 1.881 | +0.007 |

The 20th occurrence adds 0.0069, which is 0.8% of what the first one added (k1 = 1.5: the score can never exceed idf x (k1 + 1)).

**3. A short document with one match outranks a long one with one match.** Both contain `article` exactly once:

| Document | Length (tokens) | TF-IDF | BM25 |
|---|---:|---:|---:|
| [17863] Re: Zionism is Racism | 27 | 0.809 | 1.372 |
| [1352] Re: More Cool BMP files?? | 15,622 | 0.809 | 0.035 |

TF-IDF gives both the same score (it ignores length); BM25 ranks the short one higher because of the length normalisation (b = 0.75).

#### precision@5: TF-IDF vs BM25 (M4)

| Query | Relevant = | P@5 TF-IDF | P@5 BM25 |
|---|---|---:|---:|
| `"space shuttle" launch` | group `sci.space` | 1.0 | 1.0 |
| `clipper chip encryption` | group `sci.crypt` | 1.0 | 1.0 |
| `(hockey OR nhl) playoffs goalie` | group `rec.sport.hockey` | 1.0 | 1.0 |
| `pitcher (batting OR hitting) season` | group `rec.sport.baseball` | 1.0 | 1.0 |
| `motorcycle helmet (riding OR ride)` | group `rec.motorcycles` | 1.0 | 1.0 |
| `car engine oil NOT motorcycle` | group `rec.autos` | 1.0 | 1.0 |
| `jpeg image format` | group `comp.graphics` | 1.0 | 1.0 |
| `"for sale" shipping` | group `misc.forsale` | 1.0 | 1.0 |
| `doctor treatment patients` | group `sci.med` | 1.0 | 0.8 |
| `mac monitor apple` | group `comp.sys.mac.hardware` | 1.0 | 1.0 |
| **mean** | | **1.00** | **0.98** |

#### @timed and lru_cache in the log (M4)

Build of 200 documents, `open_index`, then the same query twice (second time: cache hit), then with the other scorer (same boolean part, so also a cache hit):

```text
[findex.timed] build_index took 416.7 ms
[findex.timed] load took 1019.2 ms
[findex.index] opened index.bin: Index(num_docs=18773, num_terms=191654, representation='array', positions=True)
[findex.cache] cache miss for 'space shuttle' (128 docs)
[findex.timed] search took 4.9 ms
[findex.cache] cache hit for 'space shuttle' (128 docs)
[findex.timed] search took 3.2 ms
[findex.cache] cache hit for 'space shuttle' (128 docs)
[findex.timed] search took 2.3 ms
[findex.index] closed index.bin
```

#### Ranked search with a phrase and parentheses

`"space shuttle" (nasa OR launch) NOT russian` parses to:

```text
And(left=And(left=Phrase(terms=('space', 'shuttle')), right=Or(left=Term(term='nasa'), right=Term(term='launch'))), right=Not(child=Term(term='russian')))
```

1. **30.58** [16950] Re: Single Launch Space Station  
   From: kjenks@gothamcity.jsc.**nasa**.gov Subject: Re: Single **Launch** **Space** Station Organization: **NASA**/JSC/GM2, **Space** **Shuttle** Program Office X-Newsreader:...
2. **26.87** [8620] Weekly reminder for Frequently Asked Questions list  
   ...posted approximately monthly. It also covers many questions that come up on sci.**space**.**shuttle** (for **shuttle** **launch** dates, see below). The FAQ is posted with...
3. **26.46** [8139] Space FAQ 09/15 - Mission Schedules  
   ...Questions Archive-name: **space**/schedule Last-modified: $Date: 93/04/01 14:39:23 $ **SPACE** **SHUTTLE** ANSWERS, **LAUNCH** SCHEDULES, TV COVERAGE **SHUTTLE** LAUNCHINGS AND...
4. **23.88** [8135] Space FAQ 01/15 - Introduction  
   ...Camp / **Space** Commerce Corporation / Spacehab / SPOT Image Other commercial **space** businesses 9 **Space** **shuttle** answers, **launch** schedules, TV coverage...
5. **23.67** [8136] Space FAQ 02/15 - Network Resources  
   ...for further details. Elements is a moderated list for fast distribution of **Space** **Shuttle** Keplerian Elements before and during **Shuttle** flights. **NASA** two...
<!-- LAB3:END -->

### Why BM25 behaves like this

* **Rare beats common**, because the idf is large when few documents contain
  the term. A word that is in half of the corpus says little about any
  single document.
* **Saturation:** in BM25 the factor `tf · (k1 + 1) / (tf + k1 · …)` can never
  go above `k1 + 1`. Once a word has appeared a few times, extra repetitions
  barely change the score, so a spam document cannot win by repeating a word.
  TF-IDF with `1 + log tf` keeps growing, only more slowly.
* **Length normalisation:** `dl / avgdl` inflates the denominator for long
  documents. One match in a 40-token post means more than one match in a
  4,000-token post. With `b = 0` BM25 ignores length completely, and with
  `b = 1` it normalises fully.
* **`heapq.nlargest(k, …)`** keeps a heap of only k items: O(n log k) instead
  of O(n log n) for `sorted(...)[:k]`, and much less memory.

---

## Lab 04: Types, Tests, Packaging and the CLI

### Install

From the release wheel (no clone needed):

```bash
uv tool install https://github.com/8635416studw/findex/releases/download/v0.4.0/findex-0.4.0-py3-none-any.whl
findex --help
```

From a clone of this repository:

```bash
uv tool install .      # puts the `findex` command on the PATH
uv build               # makes dist/findex-0.4.0-py3-none-any.whl
```

### The `findex` command

```bash
findex index data/ --out index.bin --positions       # rich progress bar
findex search index.bin '"space shuttle" (nasa OR launch)' --k 5
findex search index.bin "clipper chip" --scorer tfidf
findex search index.bin "nasa" --json > hits.jsonl   # JSON lines, pipe-friendly
findex stats index.bin --top 20                      # the lab 01 numbers
findex -v search index.bin "nasa"                    # INFO logs: timings, cache
findex -vv search index.bin "nasa"                   # DEBUG logs
```

* Results go to **stdout**. Logs, the progress bar and errors go to
  **stderr**, so `--json` output can be piped into another program untouched.
* Expected errors (a missing index file, a broken query, a file that is not
  an index) print one red line and exit with code 1, with no traceback.
* Logging is configured once, in the root command of `cli.py` (`-v` = INFO,
  `-vv` = DEBUG). The other modules only call `logging.getLogger(__name__)`.
* `[project.scripts] findex = "findex.cli:app"` in `pyproject.toml` creates the
  `findex` command when the package is installed.

### Typing

* `[tool.pyright] typeCheckingMode = "strict"` covers all of `src/findex`,
  with **0 errors**.
* `Scorer` is a `typing.Protocol`. `TfIdf` and `BM25` do not inherit from it:
  pyright checks that their `score` methods have the right signature.
* The pipeline is typed with `Iterator` / `Iterable`. Fixed sets of strings
  are `Literal` types: `Engine = Literal["merge", "set"]`,
  `ScorerName = Literal["bm25", "tfidf"]`, `Representation`, `Format`.
* `@timed` uses PEP 695 generics with a `ParamSpec`
  (`def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]`), so a decorated
  function keeps its exact signature for the type checker.
* Every `# type: ignore` has a comment explaining why it is there.

### Tests

`uv run pytest` runs more than 140 tests. They cover:

* the tokenizer, parametrized, including Cyrillic, Greek, ligatures,
  combining accents and CJK;
* an index built on a small fixture corpus (`tests/conftest.py`,
  session-scoped);
* the merge algorithms, the query parser (whole trees compared, not strings),
  both scorers with the three sanity checks from lab 03, save/load in both
  formats, and the CLI through `typer.testing.CliRunner`.

There are five **Hypothesis** properties:

* `load(save(index)) == index`;
* postings are always sorted and unique;
* the merges agree with Python set operations;
* the skewed (bisect) intersection agrees with sets;
* tokens never contain spaces or start or end with `'` or `-`.

The one test that takes several seconds is marked `@pytest.mark.slow`; skip
it with `uv run pytest -m "not slow"`.

### Coverage

<!-- COVERAGE:START -->
**Total coverage: 63%** (statements and branches, `uv run pytest --cov=findex`).

| Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| `__init__.py` | 3 | 0 | 100% |
| `__main__.py` | 2 | 2 | 0% |
| `bench.py` | 142 | 142 | 0% |
| `cli.py` | 153 | 8 | 93% |
| `corpus.py` | 68 | 14 | 79% |
| `evaluation.py` | 79 | 79 | 0% |
| `index.py` | 252 | 46 | 81% |
| `query.py` | 160 | 7 | 94% |
| `rank.py` | 65 | 3 | 94% |
| `report.py` | 118 | 118 | 0% |
| `search.py` | 165 | 52 | 69% |
| `snippets.py` | 56 | 3 | 92% |
| `stats.py` | 69 | 69 | 0% |
| `store.py` | 89 | 6 | 90% |
| `timing.py` | 20 | 0 | 100% |
| `tokenize.py` | 15 | 0 | 100% |
<!-- COVERAGE:END -->

**What is not covered, on purpose:**

* `bench.py`, `report.py` and most of `evaluation.py`: the measurement scripts
  from labs 02 and 03. They need the full 20 Newsgroups corpus, run for
  minutes, and their output is the README tables themselves, so I run them by
  hand.
* The `main()` functions of `index.py`, `search.py` and `stats.py`: the old
  `python -m findex.…` entry points from labs 01 to 03. The same features are
  now tested through the `findex` CLI.
* `evaluation.label()`, which asks for keyboard input.
* `__main__.py`, which is just `python -m findex` → `cli.app()`.

### CI

`.github/workflows/ci.yml` runs on every push and pull request: `uv sync`,
`ruff check`, `ruff format --check`, `pyright` (strict) and `pytest` with
coverage. The badge at the top of this README shows the result.
