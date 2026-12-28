# findex

A search engine written from scratch in Python. It searches 18,773 Usenet posts
from 1993 by their words, by their meaning, or by both at once.

<!-- LIVE:START -->
**Try it: <https://findex-8635416studw.onrender.com>** (a free server: it sleeps when nobody visits it, and then the first page takes about a minute)
<!-- LIVE:END -->

<!-- VIDEO:START -->
<!-- VIDEO:END -->

![The question "robbers took my two-wheeler" finds nothing by words. By meaning it finds posts about stolen motorcycles, and in the opened post the matching passage is marked.](docs/demo.gif)

<!-- HEADLINE:START -->
| 18,773 posts | 56 times faster | 184 ms |
|---|---|---|
| in 43,137 passages, every one of them compared with the question when you search by meaning | than my first version: `article` took 17.2 ms, now 0.31 ms, with exactly the same ranking | is what 95% of the answers stay under (p95) while 50 people search at once, on a laptop with 4 processes |
<!-- HEADLINE:END -->

[![CI](https://github.com/8635416studw/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/8635416studw/findex/actions/workflows/ci.yml)

Made by Maksym Svystun in the eight labs of a Python course. What was built in
which lab, and how it went: [docs/lab-reports.md](docs/lab-reports.md).

## What you can type

| Type | and get |
|---|---|
| `space shuttle` | posts with both words, the best first |
| `"stanley cup"` | the exact phrase |
| `nasa OR esa` | either word |
| `encryption NOT clipper` | the first word without the second |
| `(hockey OR nhl) playoffs` | parentheses work as in arithmetic |
| `robbers took my two-wheeler`, *By meaning* | posts about stolen motorcycles, which say it in other words |
| the same, *Both* | the two rankings together |

The same search is a command (`findex search`) and a JSON API (`/search?q=…&mode=hybrid`,
described at `/docs`).

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/) and about 1 GB of disk space.

```bash
git clone https://github.com/8635416studw/findex
cd findex
uv sync                                                          # Python 3.13 and the libraries
uv run python scripts/download_corpus.py                         # the posts, 35 MB of text
uv run findex index data/20news --out index.bin --positions      # seconds
uv run findex search index.bin "space shuttle launch"

uv run findex embed index.bin --unpack vectors/20news.npz        # by meaning: vectors, model (23 MB)
uv run findex search index.bin "robbers took my two-wheeler" --mode semantic
uv run findex serve --index index.bin                            # http://127.0.0.1:8000
```

`findex embed index.bin` without `--unpack` computes the vectors itself, for any
corpus: a folder of `.txt` files, or a website collected with `findex crawl`.
With Docker: `docker build -t findex . && docker run -p 8000:8000 findex`.

The corpus is **20 Newsgroups** (by-date version,
[source](http://qwone.com/~jason/20Newsgroups/)): posts from 20 groups about space,
cars, religion, computers and other things. It is downloaded, not committed.

## How it works

```mermaid
flowchart TB
    subgraph build ["Once: build the index"]
        direction LR
        website(["A website"]) --> crawler["Crawler<br/><i>lab 6</i>"]
        crawler --> reader["Corpus reader<br/><i>lab 1</i>"]
        posts(["Usenet posts"]) --> reader
        reader --> tokenizer["Tokenizer<br/><i>lab 1</i>"]
        tokenizer --> builder["Index builder<br/><i>lab 2, parallel in lab 5</i>"]
        reader --> embedder["Passages and vectors<br/><i>lab 8</i>"]
    end
    builder --> index[("index.bin")]
    embedder --> vectors[("vectors.npy")]
    subgraph search ["Every search"]
        direction LR
        page(["Web page<br/><i>lab 7</i>"]) --> api["API<br/><i>lab 7</i>"]
        cli(["Command line<br/><i>lab 4</i>"]) --> parser
        api --> parser["Query language<br/><i>lab 3</i>"]
        parser --> scorer["BM25, TF-IDF<br/><i>lab 3, NumPy in lab 8</i>"]
        parser --> nearest["Closest vectors<br/><i>lab 8</i>"]
        scorer --> fusion["Rank fusion<br/><i>lab 8</i>"]
        nearest --> fusion
    end
    index --> scorer
    vectors --> nearest
```

* **The index** knows for every word which posts contain it, how often and where:
  three million entries in one block of 32-bit numbers. The file is mapped into
  memory, so only the parts that a search touches are read.
* **By words.** `AND`, `OR`, `NOT` and phrases pick the posts, BM25 puts them in
  order: a rare word counts more than a common one, the tenth repetition adds
  little, and a long post needs more matches than a short one.
* **By meaning.** Every post is cut into passages, and a small neural network turns
  each passage into 384 numbers. Texts with a similar meaning get similar numbers.
  The question goes through the same network, and one matrix product compares it
  with every passage.
* **Both.** Each ranking gives a post 1 / (60 + its place), and the sum decides
  (Reciprocal Rank Fusion). A post that is good in both lists wins.

Written here: the tokenizers, the index and its file format, the query parser, the
ranking, the parallel build, the crawler, the vector search, the fusion and the web
pages. Not written here: NumPy, the network (all-MiniLM-L6-v2) and ONNX Runtime that
runs it, FastAPI, Typer and httpx.

## How fast it is

<!-- SPEED:START -->
Lab 3 scored one post after another in a Python loop. Lab 8 does the same arithmetic on whole arrays in NumPy. Both give the same posts in the same order with the same scores; a test checks it.

| Query | Posts found | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |
|---|---:|---:|---:|---:|
| common term: `the` | 17,516 | 40.6 | 0.85 | **48x** |
| half of the posts: `article` | 8,360 | 17.2 | 0.31 | **56x** |
| rare term: `leniency` | 5 | 0.035 | 0.097 | **0.36x** |
| 3 terms, all of them: `space shuttle launch` | 50 | 1.56 | 0.24 | **6.4x** |
| 3 common terms, any: `the OR of OR and` | 18,443 | 115 | 2.09 | **55x** |

**Why the common word gained so much.** `the` is in 17,516 posts. The loop of lab 3 made about ten calls for each of them, 2,319 ns per post. NumPy makes a dozen calls for the whole list; the loop over the posts runs inside them, in compiled code, over numbers that lie side by side in memory: 49 ns per post.

**Why the rare word gained nothing.** `leniency` is in 5 posts. The dozen calls cost the same as before, but there is no long list to share the price: NumPy needs 0.097 ms where 5 turns of a loop needed 0.035 ms. The old code is faster here, by 0.063 ms that nobody will notice.
<!-- SPEED:END -->

## How well it finds

<!-- QUALITY:START -->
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
<!-- QUALITY:END -->

## All measurements, lab by lab

<!-- MEASURED:START -->
Everything was measured on one laptop (AMD Ryzen 5 5600H with Radeon Graphics, 6 cores, Windows 11, Python 3.13 unless a table says otherwise) with the scripts in `scripts/`. The two tables above belong to lab 8; how each number came about is in [docs/lab-reports.md](docs/lab-reports.md).

**Lab 1, streams.** Reading the corpus one post at a time needs 5.1 MiB of memory, loading it first 41.4 MiB, for the same counts.

<details><summary>the table</summary>

The first 2,000 posts, read in two ways:

| Version | Documents | Tokens | Vocabulary | Peak memory | Elapsed |
|---|---:|---:|---:|---:|---:|
| lazy  | 2,000 | 740,173 | 63,138 | **5.1 MiB**  | 7.36 s |
| eager | 2,000 | 740,173 | 63,138 | **41.4 MiB** | 6.65 s |

</details>

**Lab 2, the index.** Numbers cost less than objects: an entry takes 120 B as a plain Python object and 34 B in arrays. My own file format loads in 0.40 s, pickle in 8.43 s.

<details><summary>3 tables</summary>

Memory for the same index in four forms:

| Representation | Peak build memory | Peak memory per posting | Index file size (pickle) | Load time | Build time |
|---|---:|---:|---:|---:|---:|
| `list[PlainPosting]`, plain `@dataclass` | 343.9 MiB | 120 B | 67.5 MiB | 3.15 s | 64.1 s |
| `list[Posting]`, `slots=True` | 228.0 MiB | 79 B | 50.2 MiB | 8.38 s | 64.9 s |
| `array('I')` pairs (doc_ids, tfs), no objects | 96.9 MiB | 34 B | 32.9 MiB | 0.48 s | 50.6 s |
| `list[Posting]`, `slots=True` **+ positions** | 452.4 MiB | 157 B | 66.7 MiB | 9.84 s | 74.2 s |

The same index in two file formats:

| Format | File size | Save time | Load time |
|---|---:|---:|---:|
| pickle | 50.2 MiB | 12.59 s | 8.43 s |
| binary | 29.8 MiB | 1.00 s | 0.40 s |

AND, OR, NOT: merging sorted lists or Python sets:

| Query | Matches | merge | set | Faster |
|---|---:|---:|---:|---|
| `from subject` | 18,773 | 3,405.2 µs | 1,538.2 µs | set |
| `from OR subject` | 18,773 | 3,399.0 µs | 1,712.9 µs | set |
| `from NOT subject` | 0 | 4,091.6 µs | 1,244.9 µs | set |
| `aaaa aaaaaaaaaaaa` | 0 | 5.4 µs | 5.7 µs | merge |
| `aaaa OR aaaaaaaaaaaa` | 2 | 5.8 µs | 5.8 µs | set |
| `from aaaa` | 1 | 5.7 µs | 501.7 µs | merge |

</details>

**Lab 3, ranking.** BM25 and TF-IDF both put the right newsgroup on top: precision@5 is 0.98 and 1.00. They differ in long posts and repeated words.

<details><summary>4 tables</summary>

A rare word counts more than a common one:

| Term | df | TF-IDF | BM25 |
|---|---:|---:|---:|
| `article` | 8,360 | 0.809 | 0.809 |
| `leniency` | 5 | 8.231 | 8.141 |

Repeating a word helps less and less:

| tf | TF-IDF | BM25 | BM25 gain from the previous row |
|---:|---:|---:|---:|
| 1 | 0.809 | 0.809 | +0.809 |
| 2 | 1.370 | 1.156 | +0.347 |
| 3 | 1.698 | 1.349 | +0.193 |
| 5 | 2.111 | 1.556 | +0.207 |
| 10 | 2.672 | 1.759 | +0.203 |
| 19 | 3.191 | 1.875 | +0.116 |
| 20 | 3.232 | 1.881 | +0.007 |

One mention in a short and in a very long post:

| Document | Length (tokens) | TF-IDF | BM25 |
|---|---:|---:|---:|
| [17863] Re: Zionism is Racism | 27 | 0.809 | 1.372 |
| [1352] Re: More Cool BMP files?? | 15,622 | 0.809 | 0.035 |

How many of the first five results are right:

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

</details>

**Lab 4, tests and types.** pyright finds no errors in strict mode. The tests run most of the code; the old measuring scripts are the part they leave out.

<details><summary>the table</summary>

Test coverage at the end of lab 4:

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

</details>

**Lab 5, many cores.** Building the index with 12 threads is 0.97x as fast as with one, because of the GIL; with 12 processes it is 2.67x. In the Python without a GIL 8 threads give 3.24x.

<details><summary>4 tables</summary>

Building the index:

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

Only reading the files, with threads:

| Threads | Wall (s, median) | Speedup |
|---:|---:|---:|
| 1 | 3.64 | 1.00x |
| 2 | 2.28 | 1.60x |
| 4 | 1.68 | 2.17x |
| 8 | 1.40 | 2.59x |
| 12 | 1.38 | 2.65x |

Counting to a large number twice, in seconds:

| | GIL build | 3.13t (no GIL) |
|---|---:|---:|
| 1 call | 0.57 | 0.63 |
| 2 calls, one after the other | 1.14 | 1.28 |
| 2 calls in 2 threads | 1.11 | 0.84 |
| 2 calls in 2 processes (incl. start-up) | 0.98 | 1.34 |

Updates lost when threads share a variable:

| Shared update | lost, GIL build | lost, 3.13t (no GIL) |
|---|---:|---:|
| `int += 1` | 0 | 742,381 |
| `int += 1 with Lock` | 0 | 0 |
| `read, call, write` | 540,286 | 732,214 |
| `read, call, write with Lock` | 0 | 0 |
| `Counter[w] += 1` | 0 | 706,833 |
| `Counter[w] += 1 with Lock` | 0 | 0 |

</details>

**Lab 6, the crawler.** One thread fetches 300 pages in 35.28 s one after another and in 4.51 s with asyncio and 20 requests on the way.

<details><summary>2 tables</summary>

Crawling 300 pages of a local copy:

| Concurrency | Per-host limit | Pages | Wall (s) | Wall min-max | Pages/s | Errors | Retries | Peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 300 | 35.28 | 34.91-35.35 | 8.5 | 0 | 0 | 51 |
| 5 | 5 | 300 | 7.91 | 7.88-8.30 | 37.9 | 0 | 0 | 51 |
| 20 | 5 | 300 | 4.51 | 4.51-4.52 | 66.5 | 0 | 0 | 52 |
| 20 | 1 | 300 | 9.40 | 9.28-9.43 | 31.9 | 0 | 0 | 51 |

The same downloads with tasks and with threads:

| Approach | Wall (s) | Threads | Peak RSS (MiB) |
|---|---:|---:|---:|
| 20 asyncio tasks, one thread | 3.09 | 1 | 54 |
| 20 threads (ThreadPoolExecutor) | 1.87 | 21 | 51 |

</details>

**Lab 7, the web service.** One process answered 57 searches per second, four answered 219.

<details><summary>2 tables</summary>

20 searches at the same moment:

| `/search` written as | All 20 answered after (ms) | Median search (ms) | `/health` meanwhile, typical (ms) | slowest (ms) | answers |
|---|---:|---:|---:|---:|---:|
| `async def` | 481 | 305 | 77 | 191 | 6 |
| `def`, FastAPI's default pool of 40 threads | 498 | 432 | 53 | 80 | 9 |
| `def`, a pool of 2 threads (this project) | 531 | 468 | 11 | 83 | 29 |

Load test:

| Target | Route | Concurrency | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| local, 1 worker, `async def` | `/search` | 50 | 53.6 | 940 | 1,014 | 1,558 |
| local, 1 worker, `def` | `/search` | 50 | 56.6 | 893 | 1,193 | 1,305 |
| local, 4 workers, `def` | `/search` | 50 | 219.3 | 207 | 487 | 607 |
| deployed, 1 worker, `def` | `/search` | 20 | 13.3 | 1,502 | 2,014 | 2,116 |

</details>

**Lab 8, the web service again.** With the faster search one process answers 203 searches per second instead of 117. The rest of the time goes into HTTP, the files of the posts and the snippets.

<details><summary>3 tables</summary>

The same load test with the code of lab 7 and of lab 8:

| Server | Code | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|
| laptop, 1 process | lab 7 | 117 | 426 | 443 | 670 |
| laptop, 1 process | lab 8 | 203 | 244 | 263 | 307 |
| laptop, 4 processes | lab 7 | 399 | 106 | 303 | 377 |
| laptop, 4 processes | lab 8 | 626 | 109 | 184 | 238 |
| the public one, 0.1 CPU | lab 7 | 13 | 1,502 | 2,014 | 2,116 |
| the public one, 0.1 CPU | lab 8 | 31 | 672 | 795 | 900 |

Opening the index:

| Loader | Time (ms) |
|---|---:|
| lab 2: three small arrays per word | 524 (519-545) |
| one block in memory | 190 (188-205) |
| one block mapped from the file | 170 (169-180) |

Computing the vectors, passages per second:

| Threads | Passages per second |
|---:|---:|
| 1 | 19 |
| 2 | 35 |
| 4 | 58 |
| 6 | 74 |
| 12 | 76 |

</details>

<!-- MEASURED:END -->

## What it does not do

* **Only English by meaning.** The network was trained on English text. Search by
  words works in any alphabet.
* **By words it is literal.** `thief` does not find `thieves`, `car` does not find
  `cars`, and a typing mistake finds nothing.
* **By meaning it always finds something**, for nonsense too, and the similarity is a
  weak hint: `asdf qwerty zxcv` gets 0.41, the stolen motorcycle 0.49.
* **Words with two senses confuse it.** A computer can also freeze and not start.
* **The quality numbers are small and coarse.** 15 queries, all written by me, and a
  post counts as right if it comes from the right newsgroup, not because a person
  has read it.
* **New posts need a new index.** Nothing can be added to an existing one.
* **73 of the 18,846 posts are missing**: they are not valid UTF-8.
* **The public server has a tenth of a processor** and sleeps after 15 quiet minutes.

## What I would do next

1. Fold word endings (`thief`, `thieves`) and suggest corrections.
2. Add new posts without building everything again: a small second index that is
   merged into the big one at night.
3. A multilingual network, so that a question in Ukrainian finds an English post.
4. For millions of passages, an approximate index (HNSW) instead of comparing the
   question with every one of them.
5. A language model on top that answers questions and quotes the posts it used.

## For developers

```bash
uv run pytest                                          # tests
uv run ruff check . && uv run pyright                  # lint, strict types
uv run pytest tests/test_bench.py --benchmark-enable   # benchmarks
```

GitHub runs all of this for every commit, compares the benchmarks with the commit
before, and builds and starts the Docker image. The code is in `src/findex/`, the
scripts that measured the numbers on this page are in `scripts/`, and
[docs/lab-reports.md](docs/lab-reports.md) explains every part in the order in which
it was built.
