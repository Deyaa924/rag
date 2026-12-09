"""Merge the four eval files into one canonical file with a source column.

Kept as a script rather than done by hand so the merge is auditable and can be
re-run if a set changes. The old files stay in git history.
"""
from pathlib import Path

HERE = Path(__file__).parent
SOURCES = [
    ("eval.tsv", "tuned"),
    ("eval_assistant.tsv", "blind"),
    ("eval_assistant3.tsv", "blind"),
    ("eval_assistant4.tsv", "assisted"),
    ("eval_paraphrase.tsv", "paraphrase"),
    ("eval_user.tsv", "user"),
    ("eval_user2.tsv", "user"),
    ("eval_user3.tsv", "user"),
    ("eval_user4.tsv", "user"),
]

rows = []
for name, source in SOURCES:
    for line in (HERE / name).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        question, expected = cells[0].strip(), cells[1].strip()
        phrase = cells[2].strip() if len(cells) > 2 else ""
        seen = sum(1 for r in rows if r[0].lower() == question.lower())
        if seen:
            question = f"{question}"          # duplicate questions are kept:
        rows.append((question, expected, phrase, source))   # they differ by source

out = [
    "# Canonical evaluation set. Columns: question | expected file(s) or '-' | phrase | source",
    "# source: tuned  = written with the passages already read (optimistic)",
    "#         blind  = written from file titles only (realistic)",
    "#         user   = the user's own questions",
    "# '-' in column 2 marks a control: the correct behaviour is to refuse.",
]
for q, e, p, s in rows:
    out.append(f"{q}\t{e}\t{p}\t{s}")
(HERE / "eval_all.tsv").write_text("\n".join(out) + "\n", encoding="utf-8")

pos = sum(1 for r in rows if r[1] != "-")
print(f"{len(rows)} rows -> eval_all.tsv  ({pos} answerable, {len(rows) - pos} controls)")
from collections import Counter
for source, n in Counter(r[3] for r in rows).items():
    print(f"  {source:<6} {n}")
