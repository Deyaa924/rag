# rag — local retrieval over `~/Work`

Minimal RAG you can read in one sitting. No cloud, no vector database, no
torch. Built 2026-10-28; every number below was measured on this machine.

```
index  : files -> filter -> heading-aware chunks -> embed (bge-small) -> sqlite
search : question -> embed -> cosine top-k -> chunks + scores
ask    : search -> abstention gate -> llama-server (Qwen3.5-2B) -> answer
```

## Use

```sh
.venv/bin/python rag.py index                 # incremental: only changed files
.venv/bin/python rag.py index --rebuild       # force a full rebuild
.venv/bin/python rag.py stats
.venv/bin/python rag.py search "how does the media guard work"
.venv/bin/python rag.py ask    "how does the media guard work"
.venv/bin/python rag.py ask --quote "how does the media guard work"   # no generation
.venv/bin/python rag.py eval                  # retrieval scorecard
.venv/bin/python rag.py review                # what you asked, with sources
.venv/bin/python rag.py label 3 good          # mark a row for later training
```

Separate index for a different tree:

```sh
.venv/bin/python rag.py --db ge.db index --root ~/Work/gods-eye-view --exclude ''
.venv/bin/python rag.py --db ge.db ask "what data sources feed the dashboard"
```

Every `index` run ends with what it did **not** index: excluded paths, files
whose names tripped the credential filter, files over the size cap, and chunks
dropped for being under 40 characters. Two flags act on that list, deliberately
and one file at a time:

```sh
.venv/bin/python rag.py index --include-path ~/Work/notes/token-budget.md
.venv/bin/python rag.py index --min-chunk-chars 0    # keep "Use 8797."
```

`--include-path` names one exact file and prints it in the run summary; its text
then reaches the model prompt and the answers recorded in the query log. It is
not a way to switch the filter off. `--min-chunk-chars` changes the index, so
every retrieval number above describes the old one until it is re-measured.

## Measured results

**The rows below are the 2026-10/11 tuning runs, each measured on a subset of the
tree as it was then.** They are kept because they record how the parameters were
chosen. They are *not* the current accuracy — the corpus has since grown to the
whole tree, and the real-tree measurement is at the end of this section.

Retrieval, `eval.tsv` (7 answerable questions + 4 controls), top-4 chunks:

| corpus | chunks | hit@1 | file hit@4 | MRR | passage@4 |
| --- | --- | --- | --- | --- | --- |
| all of `~/Work` | 2,551 | 50% | 75% | 0.573 | not measured |
| minus `gods-eye-view` (clone removed 2026-11-03) | 524 | 62% | 75% | 0.688 | not measured |
| minus that repo + heading prefixes | 559 | 86% | 86% | 0.857 | not measured |
| final (heading prefixes + 900-char cap) | **598** | **86%** | **86%** | **0.857** | **71%** |
| **blind set, documents never read** | 604 | **38%** | **62%** | **0.469** | **38%** |

The last row is a 604-chunk measurement. Re-measured on the live 5,032-chunk
tree it is **44% hit@1 (n=16)** and **50% passage@4** — see
`REVIEW-2026-12-09.md` §2, which audited this table. The cells above are kept
as they were measured, on the corpus they were measured on.

**Read the last row before trusting any of the others.** The 86% was measured with
questions written by someone who had read the passages — a test that got
accidentally easy. `eval_assistant.tsv` is 8 questions written from file titles
only, on documents never opened, then phrase-verified. Same retriever, same
metric: **38%** on the 604-chunk corpus, **44%** (n=16) on the live tree. One
failure was total — "how do I talk to the phone over the cable" placed
`android-docker/README.md` at rank **173 of 604**, because the question shares
no vocabulary with the answer.

Real accuracy sits somewhere between those rows and stays unsettled until the
hand-written set exists. A number quoted without saying which set produced it is
misleading — including every number I quoted before this row existed.

The first row is the instructive one: one third-party app repo was 79% of the
index and it buried the user's own notes. Chunk count is not corpus quality.

### The real tree, measured 2026-12-09

The index was re-run on what `~/Work` actually contains — excluding the
third-party clone, the prompt library that has its own `prompts.db`, and scratch.
This is the first measurement on the corpus the system is used against.

| configuration | docs | chunks | hit@1 | file@4 | MRR | passage@4 |
| --- | --- | --- | --- | --- | --- | --- |
| live tree, no query prefix | 214 | 5,032 | 45% | 70% | 0.553 | 50% |
| **live tree + query prefix (shipped)** | 214 | 5,032 | **50%** | **73%** | **0.587** | **50%** |
| live tree, `bge-base-en-v1.5` (768d) | 214 | 5,037 | 41% | 64% | 0.494 | 30% |

By source, with the prefix: tuned 71%, blind 50%, paraphrase 27%, user 67%,
assisted 50%. Before the re-index the same questions scored 57% / 80% on a
74-document subset, so the 45% row is the honest cost of 3.4× more competitors.

**The query prefix is the one change that paid.** bge-v1.5 expects an instruction
on the query side (`Represent this sentence for searching relevant passages: `),
which fastembed does not add for you. Applying it lifted hit@1 from 45% to 50%
and file@4 from 70% to 73% with **no re-index**, because the documents are
embedded exactly as before. It also lowers every score by ~0.02, positives and
controls alike, so the gate moved from 0.63 to 0.62 and the error counts stayed
at 1 false refusal and 8 false accepts.

Four things that were then measured rather than assumed:

- **A bigger embedder is worse here.** `bge-base-en-v1.5` (768 dims, 210 MB)
  scored 41% hit@1 and 30% passage@4 unprefixed, and 34% / 39% prefixed — worse
  than the 33 MB model in every configuration, at 0.92 chunks/s to index instead
  of 2.95. "Stronger embeddings" is not a lever for this corpus.
- **Cutting the corpus does not fix it.** Ten candidate cuts were masked out of
  the loaded matrix, so no re-index was needed. Eight made it worse — dropping
  the 227-chunk `NEXT-SESSION.md` cost 4 points of hit@1, because that file
  carries real answers. The one improvement, dropping `zero-breach-toolkit`
  (45% → 52%), is +3 questions on a 44-row set where one question is 2.3
  points, so it is inside the noise.
- **Re-ranking is a loss here too.** Cosine + cross-encoder gave 43% hit@1 and
  41% passage@4 against 45% / 50% for plain cosine, at 2.78 s/query, changing
  29 of 44 top-1 results for the worse in aggregate.
- **The gate moved.** Re-derived on this corpus it is 0.62, not 0.67 (see below).

**File-level and passage-level are different questions.** `hit@4` says the right
document came back; `passage@4` says a chunk containing the expected phrase was
in the top 4. They differ on 2 of 7 questions — the roster-eviction question
returns `NEXT-SESSION.md` at rank 1 while no top-4 chunk contains "eviction",
and the 90-second timing question misses at both levels. Quoting only the file
number would have hidden both.

Cost on this 2-core laptop (no GPU):

| step | measured |
| --- | --- |
| embedding | 3.1–3.8 chunks/s idle (`threads=2` beats the default 4: 3.82 vs 3.10); **2.95/s** on 2026-12-09 with the machine otherwise busy |
| full index, 5,032 chunks | **1,538 s (26 min)** on 2026-12-09 — a 559-chunk index was 173 s |
| incremental index, one file changed | 24 s (99 chunks) |
| embedding + search, one question | ~1.2 s on the 559-chunk corpus; **2.5 s** at 5,032 chunks |
| answer, Qwen3.5-2B (default), 3 chunks | **49 s** (7-case protocol), 46 s over the 19 controls |
| answer, Qwen2.5-3B (`RAG_LLM=…`), 3 chunks | 76 s (7-case), 96 s over the controls |
| answer, Qwen2.5-1.5B (`RAG_LLM=…`), 3 chunks | 30 s (7-case), 42 s over the controls |
| extractive answer (`--quote`) | under 1 s |

Index cost scales with corpus size, not with the number of changed files: the
2026-12-09 run embedded 4,537 chunks for 168 new files and took 26 minutes. Budget
for it, and do not run it while the llama model is loaded.

## Two design decisions that earned their place

**Heading prefixes.** Each chunk is embedded as
`Document: <file>. Section: <heading>.\n\n<body>`. Bodies are often tables of
numbers with no topical words; the heading carries the topic. 62% -> 75% hit@1
in an isolated A/B (`experiment.py`). The prefix is embedded but not shown to
the model, to keep the prompt small.

**Abstention gate (`--min-score`, default 0.62).** Re-derived 2026-12-09 on the
live tree (44 answerable, 19 controls, 5,032 chunks, with the bge query prefix):
the lowest answerable question scores **0.590**, the highest control **0.763**, so
the two overlap and no cut is clean. At 0.62 the sweep costs 1 false refusal and
8 false accepts; 0.64 costs 3 and 7, 0.66 costs 4 and 7. Without the prefix the
cut was 0.63 for the same 1 and 8 — the prefix lowers every score by ~0.02, so
the threshold follows it down. The 2026-11-04 subset gave 0.67 (3 and 3 against 1
and 4 at 0.62), where every step did trade one error class for the other;
indexing the real tree broke that tie. `threshold.py` prints the whole curve and
embeds its questions through `rag.embed_query`, the same path `ask` uses.

The gate is worth keeping because **the model alone refuses only 4 of 8 controls**
tested with it disabled: tungsten, the World Cup and the VPS cost were refused,
while "capital of Mongolia" returned *"The model correctly identified
'Ulaanbaatar'…"* and "does Omarchy have Kali's tools" was invented from an
unrelated sandbox note. Gate and model together catch more than either alone.

Use `--min-score 0.69` to trade refusals for fewer false accepts: it refuses 4 of
44 answerable questions and still lets 6 of 19 controls through, so it reduces
invented answers without eliminating them.

Two attempts to check grounding without a stronger model, both measured and
both rejected:

- **Stricter prompt** with a `NOT IN NOTES` escape rule: 4/7. Stopped two
  substitutions, and falsely refused a question the corpus answers (§4e roster
  eviction). It moves the error, it does not remove it.
- **Verbatim-quote check** — make the model emit the sentence it used, verify
  it exists in the excerpts: 4/7. Caught 3 of 4 substitutions but falsely
  flagged all 3 answerable questions, because the 1.5B paraphrases instead of
  copying; and it waved through one fabricated answer because the quote
  happened to be a real config sample from another file.

**Re-measure the threshold if the corpus or embedding model changes.** It is a
property of this corpus, not of RAG.

## Extractive mode (`--quote`)

Speaks the best-scoring passage verbatim with its file name, and never calls the
model. Sub-second, and **fabrication is impossible rather than unlikely**. It is
the only mode in this repo with that property.

What it does *not* do: guarantee the passage answers the question. Ranking
optimises topical similarity, not answer containment — a good quote from a
nearby section is still the wrong answer. The spoken file name is the tell.

Two heuristics were tried and removed here. Flattening the chunk to one line
destroyed the line-structure the speech filter uses, so a table was read aloud
as "pipe model pipe size pipe". Skipping table-heavy chunks to compensate made
it reach past a relevant table to a lower-ranked irrelevant file. Best-scoring
chunk wins; the filter drops rows; the speaker hears the prose that remains.

## Known limitations

- Passage selection is the weak spot: passage@4 48% vs file@4 75% on the
  63-row set (44 answerable, 19 controls), measured 2026-12-14 on the repaired
  5,426-chunk corpus. For `rag.py`, a cross-encoder
  re-ranker was measured twice and **not adopted**. On the 19-question set at top-12 it looked like a win
  (passage@4 42% -> 53%, hit@1 63% -> 68%); on the enlarged 29-question set the
  same configuration gave hit@1 59% -> 62%, file@4 83% -> **76%**, passage@4
  52% -> 52%. Re-ranking cost 7.9 s/query. It is kept as opt-in `--rerank` in
  `rag.py` (`RAG_RERANK_MODEL` overrides the model) so a bigger set can settle
  it later, and off by default because the enlarged set says it does not help.
  The first rejection (7 questions, top-3) was under-powered; this one is not
  the same result — it is a null result on twice the questions.
- `find-prompt` reached the opposite verdict on a different corpus: over
  `prompts.db` the cross-encoder moved act-level hit@1 from 5/8 to 6/8, so it is
  **on by default** there, with `--no-rerank` for the faster path.
  `eval_rerank.py` reproduces that pair. Different index, different measurement —
  neither verdict carries over to the other tool.
- **False refusals are the dangerous failure.** Measured: "does the local LLM leak
  data" retrieved `LOCAL-LLM.md` at rank 1 but the answering sentence at rank 9,
  so the model was handed unrelated excerpts and correctly said the notes don't
  cover it — while they do. It misses because that fact sits in a *Verdict*
  section whose words are about wall time and tool use, not privacy, so no
  similarity search finds it. The cheap fix is authoring, not tuning: give the
  fact a heading that names the concept.
- Incremental indexing: `index` compares a **content hash** per file and
  re-embeds only what changed, deleting files that vanished. `--rebuild` forces
  a full rebuild (into `rag.db.tmp`, then `os.replace()`, so a failed rebuild
  leaves the old index intact). Measured: second run over 25 files embedded 0
  chunks in 0.0 s; `touch` on unchanged content also embedded 0 — mtime would
  have rebuilt it for nothing.
- Text only: `.md` and `.txt`, files under 1 MB, files whose *names* look like
  credentials skipped. Filename filtering is a heuristic: a key inside
  `notes.md` would still be indexed. A pattern scan of the current 598 chunks
  found no credentials (six patterns, positive-controlled), which is a
  point-in-time result, not a guarantee.
- Retrieved text reaches the model as text, so a note containing instructions
  ("ignore the excerpts…") is a prompt-injection path. Fine for your own notes,
  not fine for a shared corpus.
- One llama-server at a time (flock, 1,716 MB each). Concurrent `ask` calls
  queue rather than run in parallel — by design, on an 8 GB machine.
- `experiment.py` caches its vectors in `exp_vecs.npz`; delete it to re-embed.

## Building a training set from ordinary use

Every `ask` appends one JSON line to `queries.jsonl` — question, the chunks that
were retrieved, the answer, the top score, the model, whether it refused, and a
`label` field left `null`. Refusals are logged too; they are the most valuable
rows, because "should have refused" and "should not have refused" are exactly
the pairs a re-ranker or a small adapter needs.

```sh
.venv/bin/python rag.py review --unlabeled   # rows still needing a verdict
.venv/bin/python rag.py label 12 good
.venv/bin/python rag.py label 13 bad
```

`RAG_LOG=0` or `--no-log` disables it per call. Nothing reads the log
automatically — it changes no behaviour until there is something worth training
on. Fine-tuning on the seven `eval.tsv` questions would make the model worse;
updating the index is what makes it *know* things, and it already does that.

## Wired into the voice loop

`voice-loop/ask.sh` asks the notes first and falls back to opencode when this
refuses. Two switches:

| switch | effect |
| --- | --- |
| `VOICE_LOOP_RAG=0` | skip the notes entirely, answer from the cloud as before |
| `VOICE_LOOP_QUOTE=1` | extractive mode — quote the passage, never generate |

Every spoken answer from the notes now begins with its source — "From AUDIT." —
because a wrong answer from the wrong file should at least sound like it.

```sh
VOICE_LOOP_QUOTE=1 ./voice-loop/ask.sh "what did the 820m check warn about"
```

`ask --json` prints one object on stdout (`refused`, `answer`, `sources`,
`top_score`, and `extractive` in quote mode) and exits 3 on refusal — that exit
code is the fallback signal. Diagnostics go to stderr.
