# The eight lab reports

[findex](../README.md) was built in a Python course, one lab at a time. These are
the reports in the order they were written: what was built, how it was measured,
the experiments, and the answers to the questions of each lab. Numbers and file
names are those of their time; a later lab may have replaced the code. The README
has the short version and the most important tables.

[Lab 01](#lab-01-streams-not-lists): streams ·
[Lab 02](#lab-02-the-inverted-index): the index ·
[Lab 03](#lab-03-ranking-and-the-object-model): ranking ·
[Lab 04](#lab-04-types-tests-packaging-and-the-cli): types, tests, CLI ·
[Lab 05](#lab-05-concurrency-and-the-gil): the GIL ·
[Lab 06](#lab-06-async-crawler-asyncio): crawler ·
[Lab 07](#lab-07-search-on-the-web-fastapi): web ·
[Lab 08](#lab-08-fast-then-smart): speed and meaning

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
| `src/findex/bench.py` | Runs every measurement below and writes the tables into this file. |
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
Measured during lab 08, with the code of the tag lab-07.
Corpus: 18,773 documents. Python 3.13.18 on Windows AMD64.

#### Memory study (M4)

Postings in the index: **3,012,368**. File size and load time are for pickle (the binary format stores the same numbers for every row, so it would hide the difference).

| Representation | Peak build memory | Peak memory per posting | Index file size (pickle) | Load time | Build time |
|---|---:|---:|---:|---:|---:|
| `list[PlainPosting]`, plain `@dataclass` | 343.9 MiB | 120 B | 67.5 MiB | 3.15 s | 64.1 s |
| `list[Posting]`, `slots=True` | 228.0 MiB | 79 B | 50.2 MiB | 8.38 s | 64.9 s |
| `array('I')` pairs (doc_ids, tfs), no objects | 96.9 MiB | 34 B | 32.9 MiB | 0.48 s | 50.6 s |
| `list[Posting]`, `slots=True` **+ positions** | 452.4 MiB | 157 B | 66.7 MiB | 9.84 s | 74.2 s |

#### Save / load (M3)

Same index (`slots` representation) saved in both formats:

| Format | File size | Save time | Load time |
|---|---:|---:|---:|
| pickle | 50.2 MiB | 12.59 s | 8.43 s |
| binary | 29.8 MiB | 1.00 s | 0.40 s |

#### Search: merge vs set (M2)

Most common terms: `from` (df 18,773), `subject` (df 18,773). Rarest: `aaaa` (df 1), `aaaaaaaaaaaa` (df 1). Index loaded from the binary file; both engines return identical results (checked).

| Query | Matches | merge | set | Faster |
|---|---:|---:|---:|---|
| `from subject` | 18,773 | 3,405.2 µs | 1,538.2 µs | set |
| `from OR subject` | 18,773 | 3,399.0 µs | 1,712.9 µs | set |
| `from NOT subject` | 0 | 4,091.6 µs | 1,244.9 µs | set |
| `aaaa aaaaaaaaaaaa` | 0 | 5.4 µs | 5.7 µs | merge |
| `aaaa OR aaaaaaaaaaaa` | 2 | 5.8 µs | 5.8 µs | set |
| `from aaaa` | 1 | 5.7 µs | 501.7 µs | merge |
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
| `src/findex/report.py` | Measures everything below on my corpus and writes it into this file. |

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
  minutes, and their output is the tables in this file, so I run them by
  hand.
* The `main()` functions of `index.py`, `search.py` and `stats.py`: the old
  `python -m findex.…` entry points from labs 01 to 03. The same features are
  now tested through the `findex` CLI.
* `evaluation.label()`, which asks for keyboard input.
* `__main__.py`, which is just `python -m findex` → `cli.app()`.

### CI

`.github/workflows/ci.yml` runs on every push and pull request: `uv sync`,
`ruff check`, `ruff format --check`, `pyright` (strict) and `pytest` with
coverage. The badge at the top of the README shows the result.

<!-- LAB5:START -->
## Lab 05: Concurrency and the GIL

### What I built

- `build_index` is split into **`build_partial(doc_paths)`** (map) and **`merge(partials)`** (reduce), in `src/findex/parallel.py`. Workers get file *paths*, not documents, and send back compact `array('I')` postings. Each chunk gets its doc_id range up front; files skipped for bad UTF-8 leave holes that `merge` closes.
- **`findex index --workers N --executor {serial,threads,processes}`**: the same `build_partial` + `merge` under a plain loop, a `ThreadPoolExecutor` or a `ProcessPoolExecutor` (start method `spawn`, launch code behind `if __name__ == "__main__":`).
- A failing worker fails the whole build with `IndexBuildError`; its original traceback is printed (it travels back from the worker process), chunks not started yet are cancelled, nothing hangs.
- Tests (`tests/test_parallel.py`): serial, threads and processes write **byte-identical** index files, identical to the lab 04 `build_index`, also with a badly encoded file and a `.jsonl` file in the corpus; worker crashes; progress; the CLI.
- `--executor processes` is the default: it won on this machine (2.7x with 12 workers).

```sh
uv run findex index data/20news --out index.bin                  # processes, one per CPU
uv run findex index data/20news --out index.bin --executor threads -w 4
uv run python scripts/bench_lab05.py run --corpus data/20news --runs 3
uv run --no-project --python 3.13 --with matplotlib python scripts/plot_lab05.py
uv run python scripts/add_lab05_readme.py   # writes this section
```

### Machine and method

- CPU: **AMD Ryzen 5 5600H with Radeon Graphics**, 12 logical CPUs, 6 physical cores; Windows-11-10.0.26300-SP0
- Python: 3.15.3 (GIL) and free-threaded 3.13.18t (no GIL)
- Corpus: 20 Newsgroups, 18,846 files, 18,773 documents indexed (positions off).
- Every cell was measured **3 times**, each run in a fresh process (so peak RSS is per run); the table shows the **median** wall time and its min-max spread. One warm-up build first fills the OS file cache.
- Wall = clock time of `build_parallel` (map + merge). CPU = CPU time of the parent (all its threads) plus the CPU of every worker process (start-up and imports included). Peak RSS = the parent process. Merge = the serial merge alone. Speedup = serial wall / wall, on the same interpreter.
- Workers: 1, 2, 4, 8 and `os.cpu_count()`. Threads/processes split the files into 2 chunks per worker.

### Results

| Python | Executor | Workers | Wall (s, median) | Wall min-max | CPU (s) | Peak RSS (MiB) | Merge (s) | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3.15.3 (GIL) | serial | 1 | 14.58 | 14.03-14.71 | 14.34 | 222 | 0.52 | 1.00x |
| 3.15.3 (GIL) | threads | 1 | 14.71 | 14.65-14.91 | 14.53 | 239 | 0.72 | 0.99x |
| 3.15.3 (GIL) | threads | 2 | 14.38 | 14.32-14.66 | 16.31 | 254 | 1.00 | 1.01x |
| 3.15.3 (GIL) | threads | 4 | 14.37 | 14.34-14.46 | 18.30 | 273 | 1.18 | 1.01x |
| 3.15.3 (GIL) | threads | 8 | 14.82 | 14.80-14.87 | 19.30 | 299 | 1.42 | 0.98x |
| 3.15.3 (GIL) | threads | 12 | 15.10 | 15.02-15.11 | 19.83 | 315 | 1.38 | 0.97x |
| 3.15.3 (GIL) | processes | 1 | 16.45 | 16.45-16.55 | 16.05 | 247 | 1.04 | 0.89x |
| 3.15.3 (GIL) | processes | 2 | 10.49 | 10.40-10.55 | 18.81 | 260 | 1.37 | 1.39x |
| 3.15.3 (GIL) | processes | 4 | 7.18 | 7.14-7.39 | 21.47 | 277 | 1.50 | 2.03x |
| 3.15.3 (GIL) | processes | 8 | 5.54 | 5.54-5.57 | 25.97 | 303 | 1.72 | 2.63x |
| 3.15.3 (GIL) | processes | 12 | 5.47 | 5.18-5.52 | 30.97 | 320 | 1.70 | 2.67x |
| 3.13.18t (no GIL) | serial | 1 | 19.60 | 19.55-20.19 | 19.28 | 223 | 0.54 | 1.00x |
| 3.13.18t (no GIL) | threads | 1 | 19.91 | 19.90-20.09 | 19.62 | 240 | 0.83 | 0.98x |
| 3.13.18t (no GIL) | threads | 2 | 12.45 | 12.41-12.71 | 23.16 | 257 | 0.99 | 1.57x |
| 3.13.18t (no GIL) | threads | 4 | 8.39 | 8.37-8.39 | 26.42 | 282 | 1.20 | 2.34x |
| 3.13.18t (no GIL) | threads | 8 | 6.05 | 5.97-6.12 | 29.70 | 309 | 1.47 | 3.24x |
| 3.13.18t (no GIL) | threads | 12 | 17.90 | 6.02-18.53 | 85.12 | 333 | 1.53 | 1.10x |

All 17 configurations produced the same index file (sha256 `981736619f6d6566...`).

![Speedup vs workers](lab05/speedup.png)

I/O counter-benchmark: reading all 18,846 files as bytes (no parsing) with a thread pool.

| Threads | Wall (s, median) | Speedup |
|---:|---:|---:|
| 1 | 3.64 | 1.00x |
| 2 | 2.28 | 1.60x |
| 4 | 1.68 | 2.17x |
| 8 | 1.40 | 2.59x |
| 12 | 1.38 | 2.65x |

### Prove-it experiments

CPU-bound `crunch()` (pure Python loop), seconds:

| | GIL build | 3.13t (no GIL) |
|---|---:|---:|
| 1 call | 0.57 | 0.63 |
| 2 calls, one after the other | 1.14 | 1.28 |
| 2 calls in 2 threads | 1.11 | 0.84 |
| 2 calls in 2 processes (incl. start-up) | 0.98 | 1.34 |

Lost updates: 4 threads x 250,000 increments = 1,000,000 expected (switch interval lowered to 1 microsecond):

| Shared update | lost, GIL build | lost, 3.13t (no GIL) |
|---|---:|---:|
| `int += 1` | 0 | 742,381 |
| `int += 1 with Lock` | 0 | 0 |
| `read, call, write` | 540,286 | 732,214 |
| `read, call, write with Lock` | 0 | 0 |
| `Counter[w] += 1` | 0 | 706,833 |
| `Counter[w] += 1 with Lock` | 0 | 0 |

Switch interval (2 threads running `crunch`, GIL build; default `sys.getswitchinterval()` = 0.005): 0.1 s -> 1.12 s, 0.005 s -> 1.11 s, 0.0001 s -> 1.34 s, 1e-06 s -> 1.36 s.

A lambda sent to a `ProcessPoolExecutor`: `PicklingError: Can't pickle local object <function lambda_to_process.<locals>.<lambda> at 0x000001DACBC61640>`.

Bytecode of `counter += 1` (`dis`, GIL build):

```
249           RESUME                   0

251           LOAD_GLOBAL              0 (counter)
              LOAD_SMALL_INT           1
              BINARY_OP               13 (+=)
              STORE_GLOBAL             0 (counter)
              LOAD_COMMON_CONSTANT     7 (None)
              RETURN_VALUE
```

### Why: the GIL, processes, pickling and Amdahl

**What the GIL is.** CPython frees an object as soon as its reference count drops to zero, and those counts are changed all the time by every line of Python. The Global Interpreter Lock makes that safe: only the thread holding it runs Python bytecode; the others wait and the lock is handed over every switch interval (5 ms) or when a thread blocks on I/O. The GIL protects the interpreter's own data (reference counts, dicts, lists), **not my invariants**: `counter += 1` is four bytecodes (load, add, store, see `dis` above), and a switch between the load and the store loses an update.

**Why threads did not speed up indexing at all.** Indexing is CPU-bound: reading a file takes microseconds, tokenizing and counting take almost all the time, and all of that is Python bytecode. With the GIL only one thread runs it at a time, so 12 threads did the same work one after another: the best threaded run reached **1.01x** (4 threads), and 12 threads were slower than serial (15.10 s vs 14.58 s) because of GIL hand-overs and a merge with more chunks. CPU time stays close to wall time (19.83 s vs 15.10 s): never more than one core busy.

**Why processes sped it up, and what that cost.** Each worker process has its own interpreter and its own GIL, so tokenizing really runs on several cores: **2.67x with 12 workers** (5.47 s instead of 14.58 s). The bill: CPU time went from 14.34 s to 30.97 s (+16.62 s), spent on starting 12 interpreters with `spawn` and importing findex in each, pickling every partial index back to the parent, and the bigger merge. Peak RSS of the parent rose from 222 MiB to 320 MiB because it holds all the partials and the merged index at the same time.

**Pickling.** Everything crossing to a process is pickled. That is why the worker function is a module-level `def` (a lambda fails, see above: pickle stores functions by their importable name), why workers get paths (a few bytes each) instead of document texts (the whole corpus), and why they return `array('I')` postings (4 bytes per number) instead of objects.

**Amdahl's law.** speedup(N) = 1 / ((1 - p) + p / N), where p is the part that runs in parallel. The merge always runs in one thread: 0.52 s = 4% of the serial build. With 12 workers it took 1.70 s (31% of that run), because more chunks mean more lists to join. Counting that merge as the serial part (12% of the serial time), the speedup can never pass **8.6x**, however many cores. Process start-up is another serial piece, which is why the curve bends away from the ideal line.

**What changed on 3.13t.** `sys._is_gil_enabled()` returned **False** in every free-threaded run. One thread is 34% slower than on the normal build (19.60 s vs 14.58 s: 3.13t turns off the specializing interpreter and uses biased, partly atomic reference counting). Threads scaled: **3.24x with 8 threads**. CPU time now grows past wall time (29.70 s CPU in 6.05 s), so several cores really run Python at once, in one process, without pickling and without copies of the data.

**Races.** Without the GIL the plain `counter += 1` lost 742,381 updates (normal build: 0) and `Counter[word] += 1` lost 706,833. A `threading.Lock` around the update fixed every case (0 lost) at the price of speed. The normal build hides most of these races only because it rarely switches in the middle of `+=`; the read-call-write version (a function call between reading and writing) lost 540,286 updates even with the GIL. The index build itself has **no shared mutable state**: every worker fills its own `PartialIndex`, only the main thread merges, so nothing needed a lock and all executors give the same bytes.

**I/O vs CPU.** Reading files is different: while a thread waits for the disk or the OS it releases the GIL, so other threads run. Reading every file got **2.6x** faster with 12 threads, the same machine where threads did nothing for tokenizing. Threads for waiting, processes (or 3.13t) for computing.

### Reflection

1. *What does the GIL lock?* The right to run bytecode in one interpreter. It exists so reference counting and built-in objects stay consistent without a lock on every object. It does not make multi-step updates of my data atomic.
2. *Why were 12 threads no faster than serial?* CPU-bound pure Python: they took turns on one GIL.
3. *8 s wall but 45 s CPU in a process run?* Several cores busy at once, plus start-up of every interpreter, imports, pickling and unpickling (here: 30.97 s CPU in 5.47 s wall).
4. *Why module-level functions?* Pickle sends a function as its module + name and the worker imports it; a lambda or nested function has no importable name.
5. *fork vs spawn?* fork copies the parent process (fast, but copies locks and threads in whatever state they are); spawn starts a fresh interpreter that imports the main module again, so without the `__main__` guard each worker would start workers itself.
6. *Amdahl with a 15% merge?* max speedup = 1 / 0.15 = 6.7x. Mine: 12% -> 8.6x.
7. *Why can 3.13t expose hidden bugs?* Threads really run at the same time, so a read-modify-write that the GIL rarely interrupted now interleaves all the time.
8. *Where does `counter += 1` lose an update?* Between `LOAD_GLOBAL counter` and `STORE_GLOBAL counter`: another thread stores its value in between and this store overwrites it.
9. *Threads / processes / neither?* Threads: many file reads or downloads (I/O). Processes: tokenizing and indexing (CPU). Neither: thousands of network requests, which asyncio handles in one thread (lab 06).

<!-- LAB5:END -->

<!-- LAB6:START -->
## Lab 06: Async Crawler (asyncio)

### What I built

- `src/findex/crawler/fetch.py`: `fetch(client, url, timeout=10.0)` under `asyncio.timeout`; records status, bytes, elapsed time and attempts. 429, 5xx, timeouts and broken connections are retried, at most 3 attempts, waiting `min(cap, base * 2**attempt) + jitter`; a `Retry-After` header (seconds or HTTP date) replaces that wait; other 4xx are never retried.
- `crawler/robots.py`: `RobotsCache` downloads `robots.txt` once per host (workers arriving at the same time share one download) and answers `allowed(url)`; a missing robots.txt allows everything, an unreachable one disallows the host (RFC 9309).
- `crawler/crawl.py`: `crawl(seeds, max_pages, concurrency, per_host, allowed_domains)` is an **async generator**. Frontier = `asyncio.Queue`; `concurrency` workers in one `TaskGroup`; a per-host semaphore + minimum delay between requests to the same host, then a global semaphore; URL canonicalization (`crawler/urls.py`) and a `seen` set (no URL fetched twice); links and text via `html.parser` (`crawler/html.py`); redirects followed by the worker (loops detected); at `max_pages` the workers are cancelled and the client is closed.
- User-Agent: `findex-crawler/0.6 (student search-engine project; +https://github.com/8635416studw/findex)`.
- **`findex crawl <seed> [--max-pages 500] [--concurrency 10] [--per-host 2] [--delay 0.25] [--out data/crawl.jsonl] [--log crawl.log] [--debug]`**: writes one JSON line per page as it arrives (`id`, `url`, `title`, `text`, `fetched_at`; nothing is kept in memory), a `rich` live table (pages, pages/s, requests in flight, errors, queue depth, retries) and `crawl.log` with every URL's status. `iter_documents` (lab 01) reads the JSONL; `findex index data/crawl.jsonl` indexes it after the crawl, outside the event loop; search snippets read the text back from the JSONL line.
- Tests use `httpx.MockTransport` only (no network): retries and their exact waits, `Retry-After`, timeouts, robots.txt, canonicalization, the HTML parser, and a fake site that checks concurrency limits, per-host delay, no duplicate fetches, `max_pages`, redirect loops, a clean early exit, and `findex crawl` -> `findex index` -> `findex search`.

```sh
uv run python scripts/mirror_site.py --corpus data/20news   # prints the address
uv run findex crawl http://127.0.0.1:PORT/ --max-pages 300 -c 20 --per-host 5 --delay 0.05
uv run findex index data/crawl.jsonl --out crawl.bin
uv run findex search crawl.bin "space shuttle"
uv run python scripts/bench_lab06.py run --corpus data/20news
```

### What I crawl, and why that is allowed

A **local mirror**: `scripts/mirror_site.py` serves the 20 Newsgroups posts from my own corpus folder as a small website (18,846 post pages, group pages with paging, links between posts) on `127.0.0.1` only, on 4 ports at once, so the crawler sees 4 hosts. It is my own server on my own machine: no one else's site gets any load and no permission is needed; it also makes every benchmark run crawl the same pages. Its `robots.txt`:

```
User-agent: *
Disallow: /private/
```

The crawler obeyed it: the mirror counted **0** requests to `/private/`. Localhost answers in microseconds, so the mirror waits a random 50-150 ms before each answer, like a server across the internet: that waiting is what asyncio overlaps. Politeness settings for my own server: at most 5 requests at once per host and 50 ms between request starts to one host (for a real site I would use `--per-host 2 --delay 0.25` or slower, and follow its Crawl-delay).

### Benchmark

Machine: AMD Ryzen 5 5600H with Radeon Graphics, 12 logical CPUs, 6 physical cores; Windows-11-10.0.26300-SP0; Python 3.15.3. Same seed (the mirror's home page) and `--max-pages 300` in every run; each row is the median of 3 runs, each run in a fresh process (peak RSS is per run). One warm-up crawl first.

| Concurrency | Per-host limit | Pages | Wall (s) | Wall min-max | Pages/s | Errors | Retries | Peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 300 | 35.28 | 34.91-35.35 | 8.5 | 0 | 0 | 51 |
| 5 | 5 | 300 | 7.91 | 7.88-8.30 | 37.9 | 0 | 0 | 51 |
| 20 | 5 | 300 | 4.51 | 4.51-4.52 | 66.5 | 0 | 0 | 52 |
| 20 | 1 | 300 | 9.40 | 9.28-9.43 | 31.9 | 0 | 0 | 51 |

Same 300 URLs fetched with 20 at a time, no politeness limits:

| Approach | Wall (s) | Threads | Peak RSS (MiB) |
|---|---:|---:|---:|
| 20 asyncio tasks, one thread | 3.09 | 1 | 54 |
| 20 threads (ThreadPoolExecutor) | 1.87 | 21 | 51 |

Debug run (`asyncio.run(..., debug=True)`, concurrency 20): **1** "slow callback" warnings, i.e. no coroutine held the event loop for more than 0.1 s. (Experiment 5 below shows what such a warning looks like.)

### Why

**Why 20 requests in one thread beat the lab 05 approach for this work.** A crawler spends almost all its time waiting: at concurrency 1, 300 pages took 35.3 s, about 118 ms per page, nearly all of it the server's answer time. `await` on a socket hands control back to the event loop, which starts other requests and resumes each coroutine when the OS reports its socket readable. So 20 waits overlap: **7.8x faster** at concurrency 20 (4.51 s), with 52 MiB and one thread. In lab 05 the work was CPU-bound tokenizing: there is nothing to wait for, threads only took turns on the GIL, and only extra processes helped. Here 20 threads would also overlap the waiting (the table above: 1.87 s vs 3.09 s), but they need 21 OS threads, each with its own stack, while asyncio needs one, and a coroutine costs a few KB, so the same design scales to thousands of connections. Processes would add start-up and pickling for no gain: the CPU is idle anyway.

**What the per-host limit costs, and why it stays.** With concurrency 20 but only 1 request at a time per host, the crawl took 9.40 s instead of 4.51 s (2.1x slower): 4 hosts x 1 = at most 4 requests in flight, so 16 workers mostly wait. Going from 5 to 20 workers gained only 1.8x (7.91 s -> 4.51 s) because the 50 ms minimum gap caps each host at 20 requests/s. That ceiling is the point: a global limit only protects ME (sockets, memory); the per-host limit and delay protect each SERVER, which would otherwise get all 20 requests at once from one client. Without it a crawler is a small denial-of-service attack, gets 429s and bans, and breaks the trust that `robots.txt` is based on.

**Where the loop would block if indexing ran inline.** The event loop runs one callback at a time and only switches at an `await`. Indexing the 300 crawled pages took 0.39 s of pure CPU with no `await` inside: run in a worker, it would freeze the loop for that long; no socket would be read, every in-flight request would sit unanswered (and could hit its timeout), the per-host timers would fire late and the live display would stop. And it grows with the corpus (the full corpus took seconds in lab 05). So the crawler only writes JSONL; `findex index` runs after `asyncio.run` has returned. If CPU work had to happen during the crawl, it would go to `loop.run_in_executor` with a `ProcessPoolExecutor` (or `asyncio.to_thread` on 3.13t), which the crawler already does for HTML pages over 512 KB.

Search in the crawled index, `space shuttle`: sci.space, page 1 (14.22); QuickTime performance (was Re: Rumours about 3DO ???) (7.65).

### Handled failures (from crawl.log)

A crawl that starts at the mirror's `/faults/` page, where every link misbehaves on purpose (`--timeout 2`). Full log: [docs/lab06/failure-demo.log](lab06/failure-demo.log).

```
2026-12-26 18:23:36,117 RETRY status 429, attempt 1/3, waiting 1.00 s (Retry-After) http://127.0.0.1:64550/faults/busy
2026-12-26 18:23:36,148 RETRY status 503, attempt 1/3, waiting 0.90 s (backoff) http://127.0.0.1:64550/faults/flaky
2026-12-26 18:23:37,178 SKIP disallowed by robots.txt http://127.0.0.1:64550/private/secret
2026-12-26 18:23:37,222 RETRY status 429, attempt 2/3, waiting 1.00 s (Retry-After) http://127.0.0.1:64550/faults/busy
2026-12-26 18:23:38,480 STATUS 302 bytes=0 ms=99 attempts=1 http://127.0.0.1:64550/faults/loop-a
2026-12-26 18:23:38,480 REDIRECT 302 http://127.0.0.1:64550/faults/loop-a -> http://127.0.0.1:64550/faults/loop-b
2026-12-26 18:23:38,624 STATUS 404 bytes=9 ms=144 attempts=1 http://127.0.0.1:64550/faults/gone
2026-12-26 18:23:38,737 STATUS 302 bytes=0 ms=113 attempts=1 http://127.0.0.1:64550/faults/loop-b
2026-12-26 18:23:38,737 SKIP redirect loop: http://127.0.0.1:64550/faults/loop-b -> http://127.0.0.1:64550/faults/loop-a (already seen)
2026-12-26 18:23:39,193 RETRY timeout, attempt 1/3, waiting 0.75 s (backoff) http://127.0.0.1:64550/faults/slow
2026-12-26 18:23:41,963 RETRY timeout, attempt 2/3, waiting 1.35 s (backoff) http://127.0.0.1:64550/faults/slow
2026-12-26 18:23:45,339 ERROR timeout bytes=0 ms=8160 attempts=3 http://127.0.0.1:64550/faults/slow
```

- **429 Too Many Requests**: the server sent `Retry-After: 1`, so the crawler waited exactly 1 s instead of its own backoff, twice, and the third attempt got the page.
- **503**: retried after an exponential backoff with jitter; the second attempt worked.
- **Timeout**: the page never answers; each attempt is cut by `asyncio.timeout` after 2 s, retried with growing waits, and after 3 attempts recorded as an error. The other workers kept going the whole time.
- **Redirect loop**: loop-a -> loop-b -> loop-a. loop-b redirects to a URL already in `seen`, so the worker stops instead of bouncing forever.
- **404** is final (not retried) and **/private/** was never requested (robots.txt).
- The demo crawl finished by itself in 9.9 s: 2 errors, 5 retries, 1 URL blocked by robots.txt.

### Prove-it experiments

1. `answer()` without `await` returns a `coroutine` object and runs nothing; dropping it gives `RuntimeWarning: coroutine 'answer' was never awaited`; `asyncio.run(answer())` returns 42. Same as lab 01: calling a generator function returns a `generator` and runs nothing until someone asks for the next value.
2. Three `asyncio.sleep(1)`: one after another 3.03 s, in a TaskGroup 1.01 s (they wait together), in a TaskGroup with `time.sleep(1)` 3.00 s: `time.sleep` never gives control back, so the tasks run one after another.
3. One task raises after 0.1 s, the other would sleep 10 s: the block ended after 0.11 s; the TaskGroup cancelled the sleeper and raised `ExceptionGroup` with ValueError: broken page, caught with `except* ValueError`.
4. 30 requests one after another: a new `AsyncClient` per request 4.75 s, one shared client 3.59 s (it reuses the open connection; on localhost a new connection is cheap, over the internet with TLS it costs a round trip or three).
5. Debug mode with `time.sleep(0.5)` in a coroutine: `Executing <Task finished name='sleepy' coro=<debug_mode.<locals>.sleepy() done, defined at C:\Users\Admin\Downloads\findex (1)\findex\scripts\experiments_lab06....`

### Reflection

1. *The event loop:* a loop over ready callbacks plus a selector (epoll / IOCP). `await reader.read()` registers the socket and suspends the coroutine; the loop runs others; when the OS says the socket is readable, the loop schedules the coroutine to continue right after its `await`.
2. *Cooperative vs preemptive:* cooperative switches only at `await`, so code between two awaits is never interrupted (few locks needed), but one blocking call freezes everything. Preemptive threads survive a blocking call, but can be interrupted anywhere (races, locks). asyncio needs a lock again when a check and its update are separated by an `await`.
3. *`time.sleep(1)` in one worker:* the other 19 stop for 1 s, because the loop never gets control back. Use `await asyncio.sleep(1)`, which suspends only this coroutine and lets the loop run the rest.
4. *`async def` vs generators:* both are functions that can pause; a coroutine is a generator-like object paused at `await` (built on the same machinery as `yield`). Calling `fetch(url)` only creates that object; nothing runs until it is awaited or wrapped in a task.
5. *TaskGroup vs gather:* if one task fails, a TaskGroup cancels its siblings, waits for them and raises an `ExceptionGroup` with every failure; `gather` returns the first error and leaves the others running. An `ExceptionGroup` holds several exceptions at once; `except*` handles them by type.
6. *Concurrency 20 in one thread fast, lab 05 threads not:* the crawler waits on the network and the GIL is not needed while waiting; the indexer computed in Python bytecode all the time and the GIL let one thread do that at a time.
7. *`CancelledError` is a `BaseException`* so `except Exception` does not swallow it: cancelling must reach the task. A worker that caught it would ignore the stop at `max_pages`, and the TaskGroup would wait for it forever. My workers catch `Exception` for one broken page and let cancellation through.
8. *Per-host vs global semaphore:* global caps my own resources (sockets, memory); per-host caps the load on each server. Both: many hosts in parallel, none flooded. `Retry-After` replaces my guessed backoff with the server's own number.
9. *CPU work during the crawl:* in a `ProcessPoolExecutor` via `loop.run_in_executor` (or threads on a free-threaded build), never inline in a coroutine.

<!-- LAB6:END -->

<!-- LAB7:START -->
## Lab 07: Search on the Web (FastAPI)

### What I built

| File | What it does |
|---|---|
| `src/findex/web/main.py` | The app. `lifespan` loads the index **once** from `Settings.index_path` and closes it at the end; a missing index stops the start, not the first search. |
| `web/api.py` | `GET /search`, `/docs/{doc_id}`, `/stats`, `/health`. Types and limits in the signatures are the validation, the 422 answers and the page at `/docs`. |
| `web/models.py` | Pydantic models, only at the HTTP border. Inside, the dataclasses of labs 02 and 03 are unchanged. |
| `web/deps.py`, `web/settings.py` | `get_index` and `get_settings` for `Depends`; `Settings` reads `INDEX_PATH`, `PORT`, `LOG_LEVEL`, `CORPUS_NAME`, `THREADS` from the environment or `.env` (`.env.example`). |
| `web/middleware.py`, `web/logs.py` | A request id for every request (also in the `X-Request-ID` header), one JSON log line per request on stdout, and for an unexpected exception the traceback in the log and a clean 500 with the id outside. |
| `web/service.py` | Search, paging and text preparation without any web framework; the JSON and the HTML routes share it. |
| `web/pages.py`, `templates/`, `static/` | The Jinja2 pages: `/` (search box, highlighted snippets, scores, page links) and `/doc/{doc_id}`. No JavaScript. |
| `findex serve [--port 8000] [--workers 1]` | Starts uvicorn, so the CLI stays the way in. |
| `Dockerfile`, `render.yaml` | Two-stage image from `uv.lock`, not root; the deployment settings. |
| `tests/test_web_*.py` | `TestClient` with `dependency_overrides` and a tiny index in memory: success, paging, 422, 404, 503, a crash, start-up, HTML escaping. No index file is read. |

```sh
uv run findex index data/20news --out index.bin --positions
cp .env.example .env                 # INDEX_PATH and the rest
uv run findex serve --port 8000      # http://127.0.0.1:8000

curl "http://127.0.0.1:8000/search?q=space+shuttle&k=3&page=2"
curl "http://127.0.0.1:8000/search?q=nasa&k=abc"     # 422 and the reason
curl http://127.0.0.1:8000/docs/42                   # one document
```

### `def` or `async def` for `/search`? Measured

20 searches sent at the same moment to one worker, and `/health` asked again and again while they ran (median of 7 rounds):

| `/search` written as | All 20 answered after (ms) | Median search (ms) | `/health` meanwhile, typical (ms) | slowest (ms) | answers |
|---|---:|---:|---:|---:|---:|
| `async def` | 481 | 305 | 77 | 191 | 6 |
| `def`, FastAPI's default pool of 40 threads | 498 | 432 | 53 | 80 | 9 |
| `def`, a pool of 2 threads (this project) | 531 | 468 | 11 | 83 | 29 |

One search costs about 15 ms of pure Python (BM25, then snippets) and has nothing to `await`.

- **`async def`** runs that work on the event loop itself. The searches run one after another and nothing else happens: `/health` waited up to 191 ms, 40% of the whole burst. This is the lab 06 mistake, blocking code inside a coroutine.
- **`def`** makes FastAPI run it in a thread pool, so the loop is free to answer. But threads do not make Python compute faster, they take turns on the GIL (lab 05). With the default pool all the searches and the event loop compete for it at once: a typical `/health` answer took 53 ms, the slowest 80 ms, and the burst took 4% more than with `async def`.
- **`def` with 2 threads** keeps the loop free and leaves it only two rivals. Two searches run, the others wait in the queue without touching the GIL. A typical `/health` answer took 11 ms, 4.8x sooner than with 40 threads; the slowest took 83 ms, 2.3x sooner than with `async def`. The price: the whole burst took 531 ms against 481 ms.

**Decision: plain `def`, pool of 2** (`THREADS`). The reason is not speed but that the server keeps answering: Render gives `/health` five seconds, and on its small free CPU a queue of searches in `async def` would use them up. The `async def` version exists only for this table, in `scripts/async_variant.py`.

### Load test

Local rows: `oha -z 15s -c 50 --disable-keepalive` (oha 1.17.0) after a 3 s warm-up. Deployed: 30 s with 20 clients. Query `space shuttle`, 18,773 documents. Machine: AMD Ryzen 5 5600H with Radeon Graphics, 12 logical CPUs, 6 physical cores; Windows-11-10.0.26300-SP0; Python 3.13.18.

`--disable-keepalive` opens a new connection for every request, as new visitors do. With permanent connections the worker that wakes up first can accept nearly all 50 of them while the others stay idle, and the row with several workers becomes a lottery.

| Target | Route | Concurrency | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| local, 1 worker, `async def` | `/search` | 50 | 53.6 | 940 | 1,014 | 1,558 |
| local, 1 worker, `def` | `/search` | 50 | 56.6 | 893 | 1,193 | 1,305 |
| local, 4 workers, `def` | `/search` | 50 | 219.3 | 207 | 487 | 607 |
| deployed, 1 worker, `def` | `/search` | 20 | 13.3 | 1,502 | 2,014 | 2,116 |

Every answer was a 200.

**What explains each row** (labs 05 and 06):

- **One worker, either way: the GIL.** One process computes one search at a time, about 15 ms each, so about 66 per second is the ceiling for both rows (54 and 57). The 50 clients stand in a queue, and p50 is the length of that queue: 50 / 54 per second = 932 ms.
- **`def` against `async def`: the thread pool.** It moves the work off the event loop but cannot add computing power: 6% more than `async def` in requests per second. What it changed is in the table above this one: the loop still answers. In lab 06 waiting overlapped because waiting needs no GIL; here nobody waits, everybody computes.
- **4 workers: several processes.** 4 processes have 4 GILs, and each has its own index: 3.9x the requests per second, and p99 went from 1,305 to 607 ms. The price is memory: 4 copies of the index.
- **Deployed: a tenth of a CPU.** When the service is idle, one search takes 8 ms there (15 ms here), so the processor is not slow. But the free plan gives only 0.1 of it, about 100 ms of computing per second: 100 / 8 = about 13 searches per second, close to the measured 13.3. 20 clients queue for 20 / 13.3 = 1.5 s. A round trip to `/health`, which computes nothing, takes 420 ms from my laptop, so about 28% of p50 is the way there and back and the rest is waiting for the CPU. More workers would not help here: they would share the same tenth.

### Docker and deployment

```sh
docker build -t findex .
docker run -e INDEX_PATH=/app/index.bin -p 8000:8000 findex
```

- **Stage 1** has uv: it downloads the corpus, installs the exact versions from `uv.lock` and builds the index. **Stage 2** is a clean `python:3.13-slim` that receives only the finished environment, the index and the texts, and runs as the user `findex`, not root.
- The layers go from what never changes (corpus) to what changes often (code), so a small edit does not download 20 Newsgroups again.
- CI builds this image on every push, starts it with `docker run -e INDEX_PATH=...`, and checks `/health`, a search, and that the process is not root.
- **Render** runs it at <https://findex-8635416studw.onrender.com>. `render.yaml` holds the settings: free plan, `healthCheckPath: /health`, configuration only in environment variables (Render adds `PORT`), and `autoDeployTrigger: commit`, which deploys every push to `main`. The JSON log lines are visible in its dashboard.
- A free service sleeps after 15 minutes without visitors; the next visitor waits about a minute.

### Prove-it experiments

1. `?k=abc` on a one-route app: 422, `Input should be a valid integer, unable to parse string as an integer`, location `query.k`. I wrote no check: it comes from `k: int`. FastAPI also wrote the `/docs` page, from the same signature.
2. `SearchResult(doc_id="12", score="0.9")` holds `12` (int) and `0.9` (float): Pydantic converts. `doc_id="twelve"` is a `ValidationError` (`int_parsing`).
3. `time.sleep(2)` with two clients at once: 4.6 s in total when the route is `async def` (the second client waits for the blocked loop), 2.0 s when it is `def` (two threads sleep at the same time; sleeping needs no GIL).
4. `INDEX_PATH` names a file that does not exist: `findex serve` stops after 2.7 s with exit code 1 and one line (`index file not found`). Started as `uvicorn findex.web:app`, the lifespan raises `FileNotFoundError` and uvicorn exits with code 3. Both before the first request.
5. Load on `/search`: p50 893 ms and p99 1,305 ms with 1 worker, 207 and 607 ms with 4.

### Reflection

1. *A request, there and back:* `curl` opens a TCP connection and sends text. **Uvicorn** owns the socket and the event loop, parses the HTTP and calls the app as **ASGI** says: `await app(scope, receive, send)`. **Starlette** passes it through the middleware and finds the route. **FastAPI** solves the dependencies and reads the parameters, **Pydantic** checks and converts them, and my `def` runs in a thread. On the way back Pydantic turns the returned model into JSON, Starlette makes the response, Uvicorn writes it to the socket.
2. *WSGI and ASGI:* WSGI is one synchronous call per request, so a waiting request holds a whole thread or process. ASGI is an async callable that exchanges messages, so one event loop can hold thousands of open connections while they wait. It helps with waiting, not with computing.
3. *`Query(10, ge=1, le=100)` and 422:* at import time FastAPI reads the signature, as `inspect` and `typing.get_type_hints` let anyone do (lab 04), and builds a Pydantic validator from the type and the limits. The text from the address goes through it before my function is called; if it fails, the errors become the 422 body.
4. *Pydantic or dataclass:* Pydantic for data I did not make: parameters, environment, answers that promise a schema. Dataclasses for postings, hits and query trees that my own code builds. Checking hundreds of thousands of `Posting` objects again would cost time and find nothing.
5. *`Depends`:* the route names what it needs, FastAPI calls that function first and passes the result. In tests `app.dependency_overrides[get_index] = lambda: small_index` replaces it; the route does not change and no file is read.
6. *30 ms of CPU work:* `def`. As `async def`, 50 requests would hold the loop for 50 x 30 ms = 1.5 s, and not even `/health` would be answered. In my measurement 20 searches blocked it for 191 ms. `def` does not make them faster, it keeps the server alive meanwhile.
7. *Config from the environment:* the same image must run in dev and in prod, so nothing inside it may differ; each place gives it its own `INDEX_PATH`, `PORT` and `LOG_LEVEL`. A `config.py` would mean another build per place, and sooner or later a secret in git.
8. *p99 with 1 and with 4 workers:* 1,305 ms and 607 ms. With one process every request waits for all those before it, because only one thread holds the GIL. More processes compute at the same time, so the queue is shorter for everyone, most of all for the unlucky ones at its end.
9. *What `/health` must check:* that this process can do its job, here that the index is in memory, and nothing slow. A route that always says 200 only proves that the port is open. Render asks every few seconds and waits up to five; a 503 counts as unhealthy, so a new version that cannot load its index never gets visitors (the old one keeps running), and a running instance that keeps failing is restarted.

<!-- LAB7:END -->

<!-- LAB8:START -->
## Lab 08: Fast, Then Smart

### What I built

| File | What it does |
|---|---|
| `block.py`, `store.py` | All postings in one `int32` array, in memory or mapped from the file. The file format is still that of lab 2. |
| `rank.py` | BM25 and TF-IDF for a whole word at once, `np.argpartition` for the best ten. The loop of lab 3 stays as `search_loop`, the reference for the tests. |
| `query.py` | AND, OR, NOT and phrases on arrays of true and false. |
| `tokenize.py`, `snippets.py` | The matching loop runs in C (`findall`); snippets look for the words of the query instead of splitting the whole post. |
| `semantic/wordpiece.py`, `chunks.py` | Text to pieces, posts to passages. |
| `semantic/model.py`, `build.py` | Download the model and check it, one vector per passage, on several threads, and go on after an interruption. |
| `semantic/vectors.py`, `modes.py` | `E @ q`, the best passage per post, saving and packing the matrix; the three modes and their fusion. |
| `cli.py` | `findex embed`, `findex search --mode semantic` or `hybrid`. |
| `web/` | `?mode=` in the API; “By words / By meaning / Both” on the page; in a post the closest passage is marked at the margin. |
| `qrels.json`, `evaluation.py` | Five more queries, precision@5 for the three modes. |
| `tests/`, `ci.yml` | The same ranking as lab 3, the model against known vectors, the modes with a tiny fake model, benchmarks. |

Measured on: AMD Ryzen 5 5600H with Radeon Graphics, 6 cores, 12 logical CPUs; Windows-11-10.0.26300-SP0; Python 3.13.18. How to repeat it: `scripts/profile_lab08.py`, `scripts/bench_lab08.py`, `scripts/experiments_lab08.py`.

### M1: profile first

The profiled program is lab 07 (tag `lab-07`) with all 18,773 documents. Three runs, because each of them hides what the others show: one `findex search` as typed in a terminal, 125 searches in one process as in the web service, and `findex index` in one process. Share of the run that was spent in the function itself, without the functions that it calls. A dash means that it is not among the first twelve of that profiler.

| Run | Function | cProfile | py-spy | Scalene: Python + native |
|---|---|---:|---:|---:|
| `findex search` (1.7 s) | `_load_binary` (`store.py`) | 31% | 40% | – |
|  | `FileLoader.get_data` (importing modules) | – | 7% | – |
|  | `JSONDecoder.raw_decode` (`decoder.py`) | – | 6% | – |
| 125 searches, index loaded once (6.7 s) | `Index.__getitem__` (`index.py`) | – | 27% | – |
|  | `Posting.__init__` | – | 17% | – |
|  | `search` (`rank.py`) | 11% | 16% | – |
| `findex index`, one process (26.2 s) | `tokenize` (`tokenize.py`) | 19% | 36% | 0% + 2% |
|  | `count_tokens` (`index.py`) | 16% | 17% | – |
|  | `build_partial` (`parallel.py`) | – | 12% | 0% + 1% |

Scalene did not get through every run on this machine.

![Flame graph of 125 searches with the code of lab 07](lab08/before-searches.svg)

The wider a bar, the more time went into that function and everything under it. All pictures: before ([search](lab08/before-search.svg), [searches](lab08/before-searches.svg), [index](lab08/before-index.svg)) and after ([search](lab08/after-search.svg), [searches](lab08/after-searches.svg), [index](lab08/after-index.svg)). Downloaded and opened in a browser they can be clicked and searched.

Then I wrote down what I expected, [before changing anything](lab08/hypotheses.md), and changed one thing after the other:

1. **Loading the index.** One search spent 40% of its time in `_load_binary`, cutting the file into 574,962 small arrays, and then used three words. *Hypothesis:* keep one block, cut on demand, at least 3x faster. *Outcome:* 524 ms became 190 ms (2.8x), and 170 ms (3.1x) when the block stays on the disk with `np.memmap`. The hypothesis was right. What is left is the header: JSON with 191,654 words and 18,773 titles.
2. **Scoring.** In the run with many searches 16% of the time went into the loop over postings: an object, a call of `score`, a call of `idf` and what they call, for every document of every word. *Hypothesis:* as array expressions tens of times faster for a common word, nothing gained for a rare one. *Outcome:* 48x for `the`, 0.36x for `leniency`. The hypothesis was right; the table is in M2.
3. **Tokenizing.** `count_tokens` with everything it calls is 53% of the build in one process. *Hypothesis:* text is no work for NumPy, but fewer steps per word could make the build 1.5x faster. *Outcome:* 26.2 s became 15.4 s (1.7x); with a process per CPU, the way `findex index` normally runs, 10.4 s became 9.9 s (1.1x). The hypothesis was right: `findall` does the matching loop in C, and with positions the count of a word is just the length of its list.

After the changes the same runs spend their time elsewhere:

| Run | Function | cProfile | py-spy | Scalene: Python + native |
|---|---|---:|---:|---:|
| `findex search` (1.1 s) | `_path_stat` (importing modules) | – | 15% | – |
|  | `FileLoader.get_data` (importing modules) | – | 15% | – |
|  | `_load_binary` (`store.py`) | 12% | 13% | – |
| 125 searches, index loaded once (0.7 s) | `JSONDecoder.raw_decode` (`decoder.py`) | – | 15% | – |
|  | `_load_binary` (`store.py`) | 15% | 12% | – |
|  | `FileLoader.get_data` (importing modules) | – | 11% | – |
| `findex index`, one process (15.4 s) | `token_list` (`tokenize.py`) | – | 21% | – |
|  | `build_partial` (`parallel.py`) | 2% | 18% | 0% + 1% |
|  | `Path.open` (`pathlib`) | – | 17% | – |

### M2: the scorer in NumPy

All postings are one `int32` array. The three parts of a word (which posts, how often, where) are views into it: a start and a length, nothing is copied. `doc_len` is an `int32` array too, and BM25 for a whole word is one expression:

```python
norm = 1 - b + b * doc_len[ids] / avg_doc_length
scores[ids] += idf * tfs * (k1 + 1) / (tfs + k1 * norm)
```

AND, OR and NOT became `&`, `|` and `~` on arrays of true and false with one place per document. Median of 5 rounds of 25 searches (slowest and fastest round), old and new code taking turns:

| Query | Posts found | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |
|---|---:|---:|---:|---:|
| common term: `the` | 17,516 | 40.6 (40.2-45.6) | 0.85 (0.80-0.87) | **48x** |
| half of the posts: `article` | 8,360 | 17.2 (17.1-18.6) | 0.31 | **56x** |
| rare term: `leniency` | 5 | 0.035 (0.033-0.068) | 0.097 (0.097-0.100) | **0.36x** |
| 3 terms, all of them: `space shuttle launch` | 50 | 1.56 (1.55-1.64) | 0.24 (0.24-0.25) | **6.4x** |
| 3 common terms, any: `the OR of OR and` | 18,443 | 115 (113-136) | 2.09 (1.94-2.17) | **55x** |

**Why the common word gained so much.** `the` is in 17,516 posts. The loop of lab 3 made about ten calls for each of them, 2,319 ns per post. NumPy makes a dozen calls for the whole list; the loop over the posts runs inside them, in compiled code, over numbers that lie side by side in memory: 49 ns per post.

**Why the rare word gained nothing.** `leniency` is in 5 posts. The dozen calls cost the same as before, but there is no long list to share the price: NumPy needs 0.097 ms where 5 turns of a loop needed 0.035 ms. The old code is faster here, by 0.063 ms that nobody will notice.

**The query with three words** finds only 50 posts, but both versions have to walk through the whole list of each word, so there is enough work for NumPy: 6.4x.

**The ranking is identical**: same posts, same order, same scores to the last bit. The search of lab 3 is still in the code as `search_loop`, and `tests/test_numpy_rank.py` compares the two on random collections and random queries. The hard part was not the formula but the ties. Lab 3 kept equal scores in the order in which its dict had been filled; `np.argpartition` promises no order at all, and when the tenth place is shared it picks somebody. So `top_k` takes everybody on the last place, and `best_first` sorts them by the old rule, now written down.

**Loading** the index file:

| Loader | Time (ms) |
|---|---:|
| lab 2: three small arrays per word | 524 (519-545) |
| one block in memory | 190 (188-205) |
| one block mapped with `np.memmap` | 170 (169-180) |

With `np.memmap` the operating system reads the pages of the file that a query touches, and only then. Four server processes also share those pages instead of holding four copies. The numbers have to start at a multiple of their size for that, which the file of lab 2 did not care about, so new files have a few spaces after the header. Old files still open.

### M3: search by meaning, and both together

- **Model.** `all-MiniLM-L6-v2`, as the lab suggests, but not through `sentence-transformers`: that needs PyTorch, a few hundred megabytes on its own, and the free server has 512 MB for everything. ONNX Runtime runs the authors' own 8-bit file of the same network (23 MB). What sentence-transformers does around the network is in this repository: the WordPiece tokenizer and the average over all pieces. `tests/test_model.py` compares the result with known vectors.
- **Passages.** 18,773 posts became 43,137 passages of at most 256 pieces, the most this model reads. Neighbours overlap by 32 pieces, so a short sentence on the border is whole in one, and each starts with the title of its post. Pictures that people sent as text (uuencode) are left out.
- **Vectors.** It took 10 minutes on this laptop. Passages per second by number of threads: 19 with 1, 35 with 2, 58 with 4, 74 with 6 and 76 with 12. In lab 5 threads gained nothing for the index; here 12 of them are 4.0x faster than one, because ONNX Runtime lets the GIL go while it computes. The matrix has 43,137 x 384 numbers, 66 MB. For the server a copy with 8 bits per number is in git (14 MB): making the vectors there would take hours.
- **Search.** The question becomes a vector (2.19 ms), `E @ q` compares it with every passage (2.66 ms), and a post is as good as its best passage. `NOT` works in every mode: those posts are taken out first.
- **Both.** Reciprocal Rank Fusion: a post gets 1 / (60 + its place) from each list, and the sum decides. First in one list and missing in the other is 1/61 = 0.016; tenth in both is 2/70 = 0.029 and wins. Agreement counts more than one good place.

One search takes 0.37 ms by words, 5.98 ms by meaning and 6.92 ms with both (median over the 15 queries below).

### Does it find better? 15 queries

Every query was asked in all three ways. The number is precision@5: which part of the first five posts comes from the right newsgroup. 1.0 means all five, 0.0 none.

| Query | Right = posted in | By words | By meaning | Both |
|---|---|---:|---:|---:|
| `"space shuttle" launch` | `sci.space` | 1.0 | 1.0 | 1.0 |
| `clipper chip encryption` | `sci.crypt` | 1.0 | 1.0 | 1.0 |
| `(hockey OR nhl) playoffs goalie` | `rec.sport.hockey` | 1.0 | 1.0 | 1.0 |
| `pitcher (batting OR hitting) season` | `rec.sport.baseball` | 1.0 | 1.0 | 1.0 |
| `motorcycle helmet (riding OR ride)` | `rec.motorcycles` | 1.0 | 1.0 | 1.0 |
| `car engine oil NOT motorcycle` | `rec.autos` | 1.0 | 0.8 | 1.0 |
| `jpeg image format` | `comp.graphics` | 1.0 | 1.0 | 1.0 |
| `"for sale" shipping` | `misc.forsale` | 1.0 | 0.8 | 1.0 |
| `doctor treatment patients` | `sci.med` | 0.8 | 1.0 | 1.0 |
| `mac monitor apple` | `comp.sys.mac.hardware` | 1.0 | 0.8 | 1.0 |
| **10 queries of lab 3, average** | | **0.98** | **0.94** | **1.00** |
| `robbers took my two-wheeler` | `rec.motorcycles` | 0.0 | 1.0 | 1.0 |
| `lift-off was postponed` | `sci.space` | 0.0 | 0.6 | 0.6 |
| `goalkeeper with fast reflexes` | `rec.sport.hockey` | 0.0 | 0.8 | 0.8 |
| `pills for sneezing every spring` | `sci.med` | 0.0 | 1.0 | 1.0 |
| `automobile will not start on a freezing morning` | `rec.autos` | 0.0 | 0.2 | 0.2 |
| **5 in other words, average** | | **0.00** | **0.72** | **0.72** |
| **all 15, average** | | **0.65** | **0.87** | **0.91** |

**By words** the first ten queries are easy (0.98): I wrote them with words from the posts. In the last five I said the same kind of thing in other words, and then not one post contains them all: 0.00.

**By meaning** those five get 0.72, although no post has all of their words. The price is precision where the exact word matters: “car engine oil NOT motorcycle”, “"for sale" shipping” and “mac monitor apple” get worse. `NOT motorcycle` removes the word, but not posts about oil in a motorcycle that never say it. It is better at “doctor treatment patients”.

**It also fails**, at “automobile will not start on a freezing morning”. The first five answers come from `rec.motorcycles`, `comp.sys.ibm.pc.hardware`, `sci.electronics` and `rec.autos`. A post about a motorcycle that does not start is not bad advice, it only counts as wrong here. A computer that freezes really is wrong: this small model hardly sees a difference between the two kinds of freezing.

**Both together** is the best of the three (0.91 against 0.65 and 0.87): where the words match, a post that is in both lists goes to the top; where they do not, the list by words is empty and the other one decides alone. That is also its limit: it cannot be right when both are wrong.

15 queries with five results each are few, and I wrote them myself. One wrong post moves the average of all by 0.013, so small differences mean nothing. Zero against more than half does.

### A bug that only Windows shows

Computing the vectors takes minutes, so `findex embed` writes every finished one to a file and goes on from there after an interruption. In the first version that file was mapped into memory. On Linux all tests passed. On my laptop one failed, the one that interrupts the work and starts it again: `PermissionError: [WinError 32]`, the file is used by another process.

The other process was the program itself. After an error Python keeps the calls that led to it, with all their variables, for the error message. One of these variables was the map of the file, so the file was still open, and Windows does not delete an open file. Linux does, and says nothing. Now it is an ordinary file in a `with` block, which closes it whatever happens. What I take from it: cleaning up belongs where it also runs when something goes wrong.

### The load test of lab 7 again

`/search?q=space+shuttle`, 50 clients on the laptop and 20 on the public address, a new connection for every request on the laptop, old and new code minutes apart:

| Server | Code | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|
| laptop, 1 process | lab 7 | 117 | 426 | 443 | 670 |
| laptop, 1 process | lab 8 | 203 | 244 | 263 | 307 |
| laptop, 4 processes | lab 7 | 399 | 106 | 303 | 377 |
| laptop, 4 processes | lab 8 | 626 | 109 | 184 | 238 |
| the public one, 0.1 CPU | lab 7 | 13 | 1,502 | 2,014 | 2,116 |
| the public one, 0.1 CPU | lab 8 | 31 | 672 | 795 | 900 |

All 17,007 answers of these runs were 200.

One answer, snippets included, went from 7.45 to 4.23 ms (1.8x), the server from 117 to 203 answers per second (1.7x). That is far from the speedups in M2: the search is now a small part of the work. Out of the 4.92 ms that one answer keeps the process busy, the search takes 0.28 ms, reading ten posts from the disk 2.11 ms and finding the snippets in them 0.49 ms. The rest is the way there and back: accepting the connection, reading HTTP, checking and writing JSON, the log line. It is Amdahl's law from lab 5 again: a faster search would change nothing here any more.

On the public server one search takes 1.99 ms by words, 9.18 ms by meaning and 9.82 ms with both, when nobody else is asking.

### Benchmarks in CI

`tests/test_bench.py` measures three searches, `build_index` and `load` with `pytest-benchmark`. A time from GitHub's machine says nothing next to one from my laptop, and two of GitHub's machines can differ by a third. So the job `bench` measures twice on the same machine: the previous commit, then this one. If anything takes more than 1.5 times longer, the commit fails.

### Prove-it experiments

1. `findex search` under cProfile, most of its own time first: `_load_binary` (`store.py`) 31%, `builtins.exec` (C) 7%, `raw_decode` (`decoder.py`) 6%. I had guessed the scorer. It is loading.
2. The widest bars of my own code in the flame graph of `findex index`: `build_partial` 86%, `count_tokens` 53%, `tokenize` 36%, `_read_txt` 18% (each with everything it calls).
3. The sum of a million squares: 82.4 ms in Python, 4.20 ms in NumPy, 20x. Of a hundred squares: 4.9 and 2.3 µs, 2.1x: the price of creating arrays and starting compiled loops is the same as for a million, but now only a hundred numbers share it.
4. `a[:, None] * b[None, :]` with shapes (5, 1) and (1, 3) has the shape (5, 3): every number of `a` meets every number of `b`.
5. Three sentences: the cat and the feline 0.56, the cat and the stock market 0.11, the feline and the stock market 0.08. The first two have only “the” and “on” in common.

### Reflection

1. *cProfile, py-spy, Scalene:* cProfile is told about every call and every return. The counts are exact, but the bookkeeping makes small functions look slower than they are. py-spy is another process: 200 times a second it reads from the memory of the program which functions are running. The program is not changed and hardly notices, so this is the one for production. Scalene samples from inside. A timer signal is handled only between two Python instructions, so if it comes late, the time went into native code: that is how it can split Python from C.
2. *`a + b`:* for two floats CPython reads the instruction, checks the types of both, adds, makes a new float object for the result and keeps the reference counts right. In a loop that is 80 ns per addition here. `A + B` checks the types once and runs one compiled loop over raw numbers, several per instruction: 1.8 ns. The addition itself was never the expensive part.
3. *Broadcasting `(N, 1)` with `(1, M)`:* the result is `(N, M)`. A side of length 1 is stretched without a copy: NumPy just does not move forward along it. But the result is real memory, N x M x 8 bytes. Two arrays with a million numbers each would need 8 TB.
4. *`argpartition`, not `argsort`:* sorting puts all n scores in order, O(n log n), and I look at ten. `argpartition` only brings the ten largest to the end, O(n), and those ten are sorted afterwards. For a million scores: 37.4 ms and 3.6 ms.
5. *48x for the common word, 0.36x for the rare one:* every search pays a fixed price for starting the NumPy functions and a tiny one per post. With 17,516 posts the fixed price disappears, with 5 it is all there is.
6. *An embedding* is a list of numbers, here 384, that a trained network gives to a text so that similar meanings point in similar directions. The cosine compares directions and ignores how long the vectors are. It is `a · b / (|a| |b|)`; when every vector has been scaled to length 1, only `a · b` is left. The cat and the feline: 0.56, the cat and the stock market: 0.11.
7. *Why passages:* the model reads 256 pieces and forgets the rest, and one vector for a long post would be an average of all its topics, close to none of them. With the best passage as its score, a post is found when one paragraph answers the question, however long the others are.
8. *RRF* adds 1 / (60 + place) over the lists. BM25 has no upper limit and a cosine stays between -1 and 1: added as they are, BM25 would always decide. Scaling them to each other needs a rule that fits every query, and places need no rule. The 60 makes the first places nearly equal, so being in both lists beats being first in one.
9. *The 15 queries:* by words, 5 found nothing right, all of them written in other words than the posts; by meaning, “car engine oil NOT motorcycle”, “"for sale" shipping” and “mac monitor apple” lost points. Both together kept the good half of each: 0.91 on average. The two kinds of search make different mistakes, and that is why adding them helps.
10. *50 million passages:* memory breaks first. The matrix would have 77 GB, and `E @ q` reads all of it for every question: 2.66 ms now, about 3 s then. Making the vectors at 76 per second would take 8 days. I would take an approximate index (HNSW, for example in FAISS), which looks at a few thousand vectors instead of all, keep 8 bits per number, compute the vectors on a graphics card, and split the word index over several machines.

<!-- LAB8:END -->
