"""Scratch experiment: heading-prefixed chunks vs plain chunks.

Saves vectors so variants can be re-scored without re-embedding.
Ground truth is matched against the full document path, never the basename.

Repaired 2026-12-14: `q, exp = line.split("\t")` unpacked eval.tsv into two
columns when it has three plus a comment header, so the script died on
ValueError before measuring anything. It also embedded the query without the
bge instruction; it now goes through rag.embed_query like `ask` does. The
recorded 62% -> 75% heading-prefix figures predate the prefix, so a re-run will
not reproduce them exactly -- that is the prefix's ~0.02 score shift, not a
regression.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

import rag

WORK = Path("/home/de/Work")
CACHE = Path(__file__).with_name("exp_vecs.npz")


def heading_chunks(path: Path):
    """Split on markdown headings first, then by rag.chunk_text inside each."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = []
    for part in re.split(r"\n(?=#{1,4} )", text):
        m = re.match(r"(#{1,4}) (.+)", part)
        head = m.group(2).strip() if m else ""
        body = part.split("\n", 1)[-1] if m else part
        for c in rag.chunk_text(body):
            out.append((f"Document: {path.name}. Section: {head}.\n\n{c}", c))
    return out


def build():
    files = [p for p in sorted(rag.iter_files(WORK))
             if "gods-eye-view" not in str(p)]
    paths, texts, docs = [], [], []
    for p in files:
        for embed_text, shown in heading_chunks(p):
            paths.append(str(p))
            texts.append(embed_text)
            docs.append(shown)
    return np.array(paths), texts, docs


def embed(texts):
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        if list(z["texts"]) == texts:
            print("vectors loaded from cache")
            return z["vecs"]
    m = TextEmbedding(rag.MODEL, threads=2)
    t0 = time.time()
    vecs = np.vstack(list(m.embed(texts, batch_size=16))).astype(np.float32)
    print(f"embedded {len(texts)} chunks in {time.time() - t0:.0f}s")
    np.savez(CACHE, texts=np.array(texts, dtype=object), vecs=vecs)
    return vecs


def score(vecs, paths):
    m = TextEmbedding(rag.MODEL, threads=2)
    pos, neg = [], []
    for line in Path("eval.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        q, exp = cells[0], cells[1].strip()
        v = rag.embed_query(m, q)
        sims = vecs @ v
        order = np.argsort(-sims)
        if exp.strip() == "-":
            neg.append(float(sims[order[0]]))
            continue
        want = [w.strip() for w in exp.split(",")]
        rank = next((i + 1 for i, ix in enumerate(order)
                     if any(w in paths[ix] for w in want)), None)
        pos.append((q, rank))
    hits = [r for _, r in pos if r]
    return (sum(1 for _, r in pos if r == 1) / len(pos),
            len(hits) / len(pos),
            sum(1 / r for r in hits) / len(pos),
            float(np.mean(neg)), pos)


if __name__ == "__main__":
    paths, texts, docs = build()
    print(f"{len(texts)} chunks from {len(set(paths))} files")
    vecs = embed(texts)
    h1, h4, mrr, neg, detail = score(vecs, paths)
    print(f"hit@1 {h1:.0%}  hit@4 {h4:.0%}  MRR {mrr:.3f}  neg-mean {neg:.3f}")
    for q, r in detail:
        print(f"  {('rank %d' % r) if r else 'MISS':<8} {q[:70]}")
