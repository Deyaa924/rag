#!/usr/bin/env python3
"""Find prompts in the local prompts.chat index.

    find-prompt "code review"           # top 3, act name + preview
    find-prompt "churn analysis" -k 5
    find-prompt "translate" --full      # whole prompt text

Uses the same embedding model and index format as ~/Work/rag, but reads the
chunks table directly so it can print the prompt's *name* — the chunk context
carries "Section: <act>", which `rag.py search` does not surface.

Prefers prompts.db (full corpus) and falls back to prompts-pilot.db.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import textwrap
from pathlib import Path

RAG = Path.home() / "Work/rag"
MODEL = "BAAI/bge-small-en-v1.5"
THREADS = 2
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
SECTION_RE = re.compile(r"Section:\s*([^\n]+)")


def pick_db(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    for name in ("prompts.db", "prompts-pilot.db"):
        candidate = RAG / name
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "find-prompt: no prompt index found. Build one with:\n"
        "  cd ~/Work/rag && .venv/bin/python rag.py --db prompts.db index "
        "--root ~/Work/docs/prompts/md --exclude ''"
    )


def act_name(ctx: str, fallback: str) -> str:
    match = SECTION_RE.search(ctx or "")
    if match:
        return match.group(1).strip().rstrip(".")
    return Path(fallback).stem



def csv_lookup() -> dict[str, str]:
    """act -> full prompt, from the CSV. The chunks overlap, so stitching them
    duplicates paragraphs; the CSV is the exact source."""
    import csv
    path = Path.home() / "Work/docs/prompts/prompts.chat.csv"
    if not path.is_file():
        return {}
    csv.field_size_limit(10**9)
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return {(row.get("act") or "").strip(): (row.get("prompt") or "").strip()
                for row in csv.DictReader(handle)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search the prompts.chat index.")
    parser.add_argument("query", nargs="+", help="what the prompt should do")
    parser.add_argument("-k", type=int, default=3, help="how many results (default 3)")
    parser.add_argument("--db", default=None, help="index file (default: auto)")
    parser.add_argument("--full", action="store_true", help="print the whole prompt")
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=True,
                        help="reorder the top 12 by a cross-encoder (default)")
    parser.add_argument("--no-rerank", dest="rerank", action="store_false",
                        help="plain cosine order; faster, and rank 1 is less reliable")
    parser.add_argument("--chars", type=int, default=220, help="preview length (default 220)")
    args = parser.parse_args(argv)

    question = " ".join(args.query)
    db = pick_db(args.db)
    if not db.is_file():
        print(f"find-prompt: no such index: {db}", file=sys.stderr)
        return 1

    try:
        import numpy as np
        from fastembed import TextEmbedding
    except ImportError:
        print("find-prompt: run this with ~/Work/rag/.venv/bin/python", file=sys.stderr)
        return 1

    lookup = csv_lookup() if args.full else {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT c.text, c.vec, c.ctx, d.path FROM chunks c JOIN docs d ON d.id = c.doc_id"
    ).fetchall()
    if not rows:
        print(f"find-prompt: {db.name} is empty", file=sys.stderr)
        return 1

    embedder = TextEmbedding(MODEL, threads=THREADS)
    query = next(iter(embedder.query_embed([question]))).astype(np.float32)
    matrix = np.vstack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
    scores = matrix @ query
    if args.rerank:
        # Cross-encoder over the best 12 by cosine, mirroring rag.py's
        # RERANK_CANDS: cheap enough to keep, and it separates near-duplicates
        # that the embedding cannot.
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        cand = np.argsort(-scores)[:12]
        reranker = TextCrossEncoder(RERANK_MODEL, threads=THREADS)
        pairs = [((rows[i][0] or ""), float(scores[i])) for i in cand]
        order = list(reranker.rerank(question, [t for t, _ in pairs]))
        ranked = sorted(zip(order, cand), key=lambda pair: -float(pair[0]))
        best = [int(i) for _, i in ranked]
    else:
        # Fetch a wider pool than k: one prompt is several chunks, and the top
        # k chunks are often the same prompt repeated.
        best = np.argsort(-scores)[: max(1, args.k) * 8]

    # One prompt is often several chunks; show each prompt once, at its best score.
    picked: list[tuple[float, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index in best:
        text, _, ctx, path = rows[index]
        name = act_name(ctx, path)
        doc = ctx.split(". Section:")[0].replace("Document:", "").strip() if ctx else path
        if (doc, name) in seen:
            continue
        seen.add((doc, name))
        picked.append((float(scores[index]), name, ctx, text))
        if len(picked) >= max(1, args.k):
            break

    print(f"{len(rows):,} chunks in {db.name}\n")
    for rank, (score, name, ctx, text) in enumerate(picked, 1):
        print(f"{rank}. {name}   [{score:.3f}]")
        if args.full:
            body = lookup.get(name) or " ".join((text or "").split())
            print(textwrap.indent(body.strip(), "   "))
        else:
            body = " ".join((text or "").split())
            print(textwrap.indent(textwrap.fill(body[: args.chars] + ("…" if len(body) > args.chars else ""), 96), "   "))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
