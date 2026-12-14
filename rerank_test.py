"""Cross-encoder re-ranking experiment. Measured before adoption.

Baseline (bi-encoder cosine, top-4): file hit@1 86%, passage@1 71%, passage@4 71%.
The re-ranker only reorders candidates that cosine already found: retrieval is
still the gate, so a passage that cosine never returns cannot be rescued.

Run: .venv/bin/python rerank_test.py [model]

Repaired 2026-12-14: embedded the query without the bge instruction, so the
verdict quoted in the README and AGENTS.md invariant 2 was measured on a
different query path than `ask` uses. It now calls rag.embed_query. Re-running
is what makes the recorded numbers describe the shipped path.
"""
import sys
import time
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

import rag

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Xenova/ms-marco-MiniLM-L-6-v2"
CANDS = 20

embedder = TextEmbedding(rag.MODEL, threads=rag.THREADS)
reranker = TextCrossEncoder(MODEL, threads=rag.THREADS)
con = rag.connect()
rows, mat = rag.load_matrix(con)

cases = []
for line in Path("eval.tsv").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    cells = line.split("\t")
    cases.append((cells[0], cells[1].strip(), (cells[2].strip().lower() if len(cells) > 2 else "")))

print(f"model {MODEL}, {CANDS} candidates\n")
ranks_before, ranks_after, files_after, times = [], [], [], []
for question, expected, phrase in cases:
    if expected == "-":
        continue
    q = rag.embed_query(embedder, question)
    sims = mat @ q
    cand = np.argsort(-sims)[:CANDS]

    def rank_of(order, phrase_level):
        for i, ix in enumerate(order):
            path_ok = any(w in rows[ix][3] for w in expected.split(","))
            if not path_ok:
                continue
            if phrase_level:
                if phrase and phrase in rows[ix][1].lower():
                    return i + 1
                continue
            return i + 1
        return None

    before = rank_of(cand, True)
    t0 = time.time()
    scores = list(reranker.rerank(question, [rows[ix][1] for ix in cand]))
    dt = time.time() - t0
    order = [cand[i] for i in np.argsort(-np.array(scores))]
    after = rank_of(order, True)
    fafter = rank_of(order, False)
    ranks_before.append(before)
    ranks_after.append(after)
    files_after.append(fafter)
    times.append(dt)
    print(f"  before {str(before):>5}  after {str(after):>5}  file {str(fafter):>5}  "
          f"{dt:4.1f}s  {question[:58]}")

def pct(xs, k):
    return sum(1 for r in xs if r and r <= k) / len(xs)

print(f"\npassage@1  {pct(ranks_before, 1):.0%} -> {pct(ranks_after, 1):.0%}")
print(f"passage@4  {pct(ranks_before, 4):.0%} -> {pct(ranks_after, 4):.0%}")
print(f"file  @1   {sum(1 for r in files_after if r == 1) / len(files_after):.0%} (after)")
print(f"rerank time per query: mean {np.mean(times):.1f}s  max {np.max(times):.1f}s")
