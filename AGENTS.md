# rag — characteristics

Project instructions. Loaded when working in this directory. Global rules live
in `~/.config/opencode/AGENTS.md`, workspace rules in `~/Work/AGENTS.md`; this
file is what rag *is*.

## What it is

Local retrieval-augmented answers over `~/Work`, small enough to read in one
sitting. No cloud, no vector database, no torch: fastembed's `bge-small-en-v1.5`
(33 MB ONNX) on CPU, vectors as raw float32 blobs in sqlite, answers from
`llama-server`. The README carries the pipeline diagram and the measured scores;
this file carries the traps.

## Where it runs

The command line, from this directory, inside `.venv`. There is no service.

- Corpus root: `/home/de/Work` (hard-coded `ROOT`; `--root` and `--db` override)
- Index: `rag.db` (regenerable — delete and re-run `index --rebuild`)
- Query log: `queries.jsonl` (**not** regenerable — it is the training set). It
  follows `--db`: a non-default database logs to `<stem>.queries.jsonl` beside
  itself, so two corpora cannot share one training set. `--log` overrides it
- Model default: `Qwen3.5-2B-Q4_K_M.gguf`, overridable with `RAG_LLM`
- Env is **not** read from a `.env`: export the variables, or use `--` flags

## Surface

```sh
.venv/bin/python rag.py index [--rebuild]      # incremental unless --rebuild
.venv/bin/python rag.py index --include-path F # index one file the name filter skips
.venv/bin/python rag.py index --min-chunk-chars 0   # keep chunks under 40 chars
.venv/bin/python rag.py stats
.venv/bin/python rag.py search "question"      # chunks + scores, no model
.venv/bin/python rag.py ask "question"         # gate -> llama-server -> answer
.venv/bin/python rag.py ask --json "question"   # one JSON object; exit 3 on refusal
.venv/bin/python rag.py ask --quote "question"  # extractive, never generates
.venv/bin/python rag.py eval [--file ...]      # retrieval scorecard
.venv/bin/python rag.py review | label N good|bad
```

`ask` exits **3** when the gate refuses. That exit code is the contract the voice
loop uses to fall back to OpenCode — do not turn it into exit 1.

## Invariants — do not regress these

1. **The abstention gate is a measured number, not a taste.** Default
   `--min-score 0.62`; the comment in `rag.py` records the measurement that
   produced it: re-derived 2026-12-14 on the repaired tree (44 answerable, 19
   controls, 5,426 chunks, bge query prefix), the lowest answerable question
   scores 0.590 and the highest control 0.763, so no cut is clean: 0.62 costs
   2 false refusals and 9 false accepts, 0.64/0.65 cost 3 and 7, 0.66 costs 4
   and 7. The 0.64/0.65 point is a trade — one more refusal for two fewer
   accepts — not the strict win that justifies churning the default, and the
   sweep is fitted and scored on the same 63 rows, so one-question deltas are
   noise. Re-measure whenever the corpus, the eval set, the model or the
   prefix changes — `threshold.py` must be run against the same query path
   `ask` uses, which is why both call `rag.embed_query`.
2. **No model reliably obeys "answer only from the excerpts" — measure refusal
   behaviour on the controls, not on the prompt.** Measured 2026-12-09 over all
   19 eval controls, counting only the 8 that clear the gate: Qwen3.5-2B refused
   **5**, Qwen2.5-3B refused 3, Qwen2.5-1.5B refused 1. The 2B is the default for
   that reason, and it is also the fastest of the two honest ones (46 s against
   96 s). Two of `model_ab.py`'s original four controls had to be replaced that
   day because the corpus had grown to answer them: a control is only a control
   while the fact is genuinely absent.
3. **Chunks are packed from whole paragraphs, never mid-sentence.** A split
   sentence is the most common cause of "RAG ignored my file".
4. **Negative rows are controls.** In `eval_all.tsv`, 19 of 63 rows answer `-` and
   must score below the gate. A negative above the gate is a false accept, not a
   rounding error.
5. **`queries.jsonl` is append-only and valuable; `rag.db` is disposable.** Every
   `ask` logs one line, refusals included — those are the most useful rows.
6. **One `llama-server` at a time** (flock, ~1.7 GB). Concurrent `ask` calls queue
   by design on an 8 GB machine; the queue is not a bug to remove.
7. **The index says what it did not index.** Every `index` run ends with the
   paths it skipped and the reason (`excluded path`, `name-hint: token`, over
   size, unreadable) plus the chunks it dropped under `MIN_CHUNK_CHARS`. A file
   missing from the index is indistinguishable from a note that says nothing,
   so the omission has to be visible. `--include-path` names one exact path to
   override the credential filter; it is logged in the run summary because that
   text reaches prompts and the query log.
8. **`eval_all.tsv` is the canonical evaluation set** — 63 questions, 44 positive
   and 19 negative, columns *question · expected file · phrase · source*. The
   `source` column matters: `tuned` was written with the passages already read
   (optimistic), `blind` from titles only (realistic). Never quote a blended score
   as if the sets were equally hard.
8. **A database is tied to one corpus root, stamped in its `meta` table.**
   `incremental_update` removes whatever the walk does not see, so a run with a
   narrower `--root` would delete the rest of the index — which is how the
   2026-12-13 run lost every real document. A root change now refuses; use
   `--rebuild` to replace the corpus or `--db` for a second one. Legitimate
   deletion under the *same* root is unaffected.

## Verify before saying it works

```sh
.venv/bin/python rag.py stats
.venv/bin/python rag.py eval --file eval_all.tsv
.venv/bin/python rag.py ask "how does the media guard work"; echo "exit=$?"   # expect 0
.venv/bin/python rag.py ask "what is the capital of Mongolia"; echo "exit=$?"  # expect 3
```

The second `ask` is the control: a question outside the corpus must be **refused
with exit 3**, and `eval` prints a `controls (must score low …)` block whose
values must sit below the gate. A suite that only shows the happy path proves
nothing here.

## Known residuals

- `passage@4` is not measured on every corpus; the README marks those cells
  "not measured" rather than guessing.
- Gate scores are corpus-specific and were derived on `~/Work`; a different
  `--root` inherits a threshold that was never measured for it.
- No `.env` loading — a stale exported `RAG_LLM`/`RAG_CTX` in a shell silently
  changes behaviour.
- `experiment.py` caches vectors in `exp_vecs.npz`; a stale cache re-embeds
  nothing and quietly compares old vectors.

## Secrets & dangerous operations

- None of its own. It indexes whatever is under the root, including repositories
  containing `.env` files; `SKIP_NAME_HINTS` excludes `.env`, `id_rsa`,
  `secret`/`credential`/`password`/`token`-shaped names — keep that filter when
  changing the walker, or the index starts carrying tokens into prompts. The
  filter is substring-based and deliberately over-broad: `token-budget.md` is a
  topic, not a credential, and it is skipped anyway. The fix for that is
  visibility (`--include-path` for one named file, reported every run), never a
  shorter word list.
