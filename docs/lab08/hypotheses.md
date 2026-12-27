# Lab 08: hypotheses, written before changing any code

Profiled: the lab 07 code (tag `lab-07`), 20 Newsgroups, 18,773 documents.
The raw profiles are in this folder (`before-*.svg`, `before.json`).

Three things were profiled, because each of them hides another part:

* `findex index` with the serial executor (with worker processes a profiler
  would only see the parent waiting);
* `findex search`, one 3-term query, exactly as typed in a terminal;
* 125 searches in one process with the index already loaded, as in the web
  service. In a single `findex search` the scorer is about 1% of the time, so
  that profile cannot show it.

## Hotspot 1: `store._load_binary` (in `findex search`)

**What the profile says.** Most of the command is spent loading the index, not
searching it. The time is in one loop that cuts the big block of numbers into
small arrays: 191,654 terms x 3 slices = 574,962 `array` objects. The query then
uses 3 terms.

**Hypothesis.** The loop makes objects that nobody reads. If the numbers stay in
one block and a term only remembers where its part starts (offset, count), a
slice is made when a query asks for it: 3 instead of 574,962. With `np.memmap`
the block does not even have to be read from the disk first. Loading should then
cost only the JSON header: at least 3x faster.

## Hotspot 2: `Index.__getitem__`, `BM25.score`, `BM25.idf` (in the searches)

**What the profile says.** For every document of every term the code builds a
`Posting` object, calls `score`, which calls `idf`, which calls `df`, `num_docs`
and `math.log`. The idf is the same number for the whole term, yet it is
computed again for each document. About ten calls per posting.

**Hypothesis.** This is a loop over numbers with the same formula every time:
the textbook case for NumPy. The whole postings list in one array expression has
the same number of Python calls for 5 documents and for 17,516. So common terms
should become tens of times faster, and a term with 5 documents should gain
nothing or even lose: the calls into NumPy cost more than 5 turns of the loop.

## Hotspot 3: `tokenize` and `count_tokens` (in `findex index`)

**What the profile says.** More than half of the build. Per token there is a
generator step, a match object, `group()`, `translate()` and two dictionary
updates, one of them through `Counter.__missing__`, which is a Python function.
The corpus has 5.8 million tokens.

**Hypothesis.** NumPy cannot help here: this is text, not numbers. But three of
the steps are not needed per token. The apostrophes can be replaced once per
document; `findall` runs the whole matching loop in C; and with positions the
count of a term is just the length of its list of positions, so the `Counter`
can go. I expect the build to be about 1.5x faster, not 10x, because the loop
that stores positions stays in Python.
