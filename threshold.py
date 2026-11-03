"""Re-derive the abstention threshold from the pooled eval set.

The gate refuses when the top cosine score is below a threshold. Two ways to be
wrong: refusing a question the corpus answers (false refusal — the user is told
their notes lack something they contain) and passing a control (false accept —
the model is invited to answer from unrelated excerpts).

Prints the full trade-off curve rather than picking a number silently.
"""
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

import rag

embedder = TextEmbedding(rag.MODEL, threads=rag.THREADS)
con = rag.connect()
rows, mat = rag.load_matrix(con)

pos, neg = [], []
for line in Path("eval_all.tsv").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    cells = line.split("\t")
    q = next(iter(embedder.query_embed([cells[0]]))).astype(np.float32)
    best = float((mat @ q).max())
    (neg if cells[1].strip() == "-" else pos).append(best)

pos, neg = np.array(pos), np.array(neg)
print(f"{len(pos)} answerable (min {pos.min():.3f}, median {np.median(pos):.3f})")
print(f"{len(neg)} controls    (max {neg.max():.3f}, median {np.median(neg):.3f})\n")
print(" threshold  false-refusals   false-accepts   total   (of "
      f"{len(pos)} / {len(neg)})")
best_row = None
for t in np.arange(0.55, 0.76, 0.01):
    fr = int((pos < t).sum())
    fa = int((neg >= t).sum())
    total = fr + fa
    if best_row is None or total < best_row[1]:
        best_row = (t, total, fr, fa)
    print(f"   {t:.2f}       {fr:3d}            {fa:3d}          {total:3d}")

t, total, fr, fa = best_row
print(f"\nbest separation at {t:.2f}: {fr} false refusals, {fa} false accepts")
print(f"current default is {rag.MIN_SCORE}: "
      f"{int((pos < rag.MIN_SCORE).sum())} false refusals, "
      f"{int((neg >= rag.MIN_SCORE).sum())} false accepts")
print("\noverlap is " + ("NONE — a clean threshold exists"
                         if pos.min() > neg.max() else
                         f"REAL: the lowest answerable ({pos.min():.3f}) is below the "
                         f"highest control ({neg.max():.3f})"))
