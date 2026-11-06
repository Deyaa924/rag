#!/usr/bin/env python3
"""Rerank A/B on the prompt index: does the cross-encoder put the right act first?

Reproduces the measurement behind `find_prompt.py` defaulting to rerank
(commit d904d24): act-level hit@1 for plain cosine versus the cross-encoder,
over the answerable rows of `eval_prompts.tsv`.

The TSV's third column is a passage-level phrase, too weak to say which *prompt*
came first, so the expected act per question is listed here. Questions are read
from the TSV: a new row without an `ACTS` entry fails loudly instead of quietly
shrinking the denominator.

Read-only — the index is opened `mode=ro` and nothing is written.

    .venv/bin/python eval_rerank.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from find_prompt import MODEL, RERANK_MODEL, THREADS, act_name, pick_db

CANDIDATES = 12  # the same pool find_prompt.py reranks

# question -> the act that must rank first for a hit
ACTS = {
    "how should I grade student assignments fairly": "Course Assignment Grader",
    "prompt for a high-converting SaaS landing page": "SaaS Landing Page Builder",
    "prompt for search engine optimisation advice": "SEO specialist",
    "prompt to analyse stock market trends": "Stock Market Analysis Expert",
    "build an interactive quiz with HTML5 and CSS3": "Interactive Quiz",
    "persistent memory assistant across conversations": "Memxus Memory - Stop repeating yourself to AI",
    "corporate ID photo from an uploaded image": "Image",
    "how do I debug a Flutter map SDK issue": "Handle the bug in feature",
}


def cases() -> list[tuple[str, str]]:
    """Answerable rows of eval_prompts.tsv, paired with their expected act."""
    path = Path(__file__).resolve().parent / "eval_prompts.tsv"
    out: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        question = parts[0].strip()
        expected_file = parts[1].strip() if len(parts) > 1 else ""
        if expected_file == "-":
            continue  # control: a refusal case, not a retrieval case
        if question not in ACTS:
            raise SystemExit(
                f"eval_rerank: no expected act for {question!r} — add it to ACTS"
            )
        out.append((question, ACTS[question]))
    return out


def main() -> int:
    db = pick_db(None)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT c.text, c.vec, c.ctx, d.path FROM chunks c JOIN docs d ON d.id = c.doc_id"
    ).fetchall()
    if not rows:
        print(f"eval_rerank: {db.name} is empty", file=sys.stderr)
        return 1

    matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    names = [act_name(r[2], r[3]) for r in rows]
    embedder = TextEmbedding(MODEL, threads=THREADS)
    reranker = TextCrossEncoder(RERANK_MODEL, threads=THREADS)

    print(f"{len(rows):,} chunks in {db.name}\n")
    print(f"{'question':48} {'cosine':32} {'rerank':32}")
    cosine_hits = rerank_hits = 0
    for question, expected in cases():
        q = next(iter(embedder.query_embed([question]))).astype(np.float32)
        scores = matrix @ q

        order = np.argsort(-scores)
        cosine_first = names[order[0]]

        pool = order[:CANDIDATES]
        rr = list(reranker.rerank(question, [rows[i][0] for i in pool]))
        rerank_first = names[pool[int(np.argmax(rr))]]

        cosine_ok = cosine_first == expected
        rerank_ok = rerank_first == expected
        cosine_hits += cosine_ok
        rerank_hits += rerank_ok
        print(
            f"{question[:46]:48} "
            f"{('OK  ' if cosine_ok else 'miss') + cosine_first[:26]:32} "
            f"{('OK  ' if rerank_ok else 'miss') + rerank_first[:26]:32}"
        )

    total = len(cases())
    print(f"\nact-level hit@1  cosine {cosine_hits}/{total}   rerank {rerank_hits}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
