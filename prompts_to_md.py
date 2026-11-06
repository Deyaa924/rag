#!/usr/bin/env python3
"""Convert prompts.chat's CSV into sharded Markdown that rag.py can index.

rag.py indexes only .md/.txt and skips files over 1 MB, so the corpus has to be
split: one file would be silently ignored and the index would look empty.

Each prompt becomes a `## <act>` section, which the chunker turns into one
retrievable unit whose heading context is the prompt's name — exactly what a
"find me a prompt about X" query needs.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

csv.field_size_limit(10**9)

SHARD_BYTES = 700_000  # comfortably under rag.py's 1 MB file cap


def clean(text: str) -> str:
    return " ".join((text or "").split())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CSV -> sharded Markdown for rag.py")
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--shard-bytes", type=int, default=SHARD_BYTES)
    args = parser.parse_args(argv)

    if not args.csv.is_file():
        print(f"prompts-to-md: no such file: {args.csv}", file=sys.stderr)
        return 1

    rows = list(csv.DictReader(args.csv.open(newline="", encoding="utf-8", errors="replace")))
    if not rows:
        print("prompts-to-md: the CSV holds no rows", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("prompts-*.md"):
        stale.unlink()

    shard: list[str] = []
    size = 0
    written = 0
    index = 0
    total_prompts = 0

    def flush() -> None:
        nonlocal shard, size, index
        if not shard:
            return
        index += 1
        path = args.out / f"prompts-{index:02d}.md"
        path.write_text("".join(shard), encoding="utf-8")
        print(f"  {path.name}: {len(shard)} prompts, {size/1024:.0f} KB")
        shard = []
        size = 0

    for row in rows:
        act = clean(row.get("act", "")) or "Untitled"
        body = (row.get("prompt") or "").strip()
        # Prompts carry their own Markdown headings. Left alone, rag.py's
        # heading-aware chunker splits on them and the chunk's "section" becomes
        # the inner heading ("Execution Reminders") instead of the prompt name.
        # Escaping keeps the text readable and invisible to the chunker.
        body = "\n".join(
            re.sub(r"^(#+)", lambda m: "\\" + "\\".join(m.group(1)), line)
            for line in body.splitlines()
        )
        if not body:
            continue
        section = f"## {act}\n\n{body}\n\n"
        encoded = len(section.encode("utf-8"))
        if size + encoded > args.shard_bytes:
            flush()
        shard.append(section)
        size += encoded
        total_prompts += 1
        written += encoded

    flush()
    print(f"prompts-to-md: {total_prompts} prompts, {index} shards, {written/1024/1024:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
