"""Does decomposing a multi-part question beat one whole-question embedding?

Idea borrowed from memless (github.com/loayabdalslam/memless): rank passages per
sub-question, then merge, so multi-document questions can match both halves.
Measured 2026-12-10 against this corpus. Result: REJECTED -- the whole-question
embedding hits as well or better on every case tested.

  eval rows (the two multi-file rows that MISS today):
    "What did the audit find, and what still needs checking?"
      whole: MISS. expected REPORT.md ranks 14 (0.643), NEEDS-VALIDATION.md 72
      parts: also MISS -- "What did the audit find" still retrieves AUDIT.md
    "How do the voice loop and the Telegram bot hand work to each other?"
      whole: MISS. voice-loop/README.md ranks 62, telegram README.md 26
      (correctly NOT split: "the voice loop and the Telegram bot" is a list)

  well-specified ad-hoc multi-part questions:
    backup tool + passphrase: whole hits BOTH files; part 1 hits none
    database + CPU threads:   whole hits the file;      part 1 hits none
    media guard + handoff:    whole misses; part 1 hits AUDIT.md

The real blocker for the two eval rows is not their shape:
  1. the corpus holds three "audit" documents and the question names none of
     them -- it is underspecified, not badly embedded;
  2. every chunk embeds "Document: <filename>" in its heading prefix, so
     AUDIT.md -- the file NAMED audit -- wins any question containing the
     word. The prefix that lifted hit@1 from 62% to 75% is also a collision
     magnet for filename-shaped questions.

Re-run with:  .venv/bin/python decompose_test.py
"""
import sys

import numpy as np
import rag

QWORDS = ("what", "how", "why", "which", "when", "who", "where", "is", "does",
          "do", "can", "did")

EVAL_ROWS = [
    ("What did the audit find, and what still needs checking?",
     ["security-audit/herm-bot/run-1/REPORT.md",
      "security-audit/herm-bot/run-1/NEEDS-VALIDATION.md"]),
    ("How do the voice loop and the Telegram bot hand work to each other?",
     ["voice-loop/README.md", "telegram-opencode-bot/README.md"]),
]

ADHOC_ROWS = [
    ("What backup tool do we use, and where is the backup passphrase stored?",
     ["herm-backup/README.md", "NEXT-SESSION.md"]),
    ("Which database did we settle on, and which CPU thread count generates "
     "tokens fastest?", ["data-viz/README.md", "voice-loop/LOCAL-LLM.md"]),
    ("What does the outbound media guard protect against, and how does the "
     "voice loop hand work to opencode?", ["AUDIT.md", "voice-loop/README.md"]),
]


def split_parts(q):
    """Split on ', and ' / ' and ' only if the right half opens a question,
    so 'the voice loop and the Telegram bot' is a list and stays whole."""
    low = q.lower()
    for sep in (", and ", " and "):
        i = low.find(sep)
        if i < 0:
            continue
        left = q[:i].rstrip().rstrip(",").strip()
        right = q[i + len(sep):].strip()
        if right.lower().split()[0].strip(",?") in QWORDS and len(left.split()) >= 3:
            return [left, right]
    return None


def main():
    e = rag.TextEmbedding(rag.MODEL, threads=rag.THREADS)
    con = rag.connect()
    rows, mat = rag.load_matrix(con)
    paths = [r[3] for r in rows]

    def rank(q, wanted, k=4):
        v = rag.embed_query(e, q)
        order = np.argsort(-(mat @ v))
        top = order[:k]
        hit = next((i + 1 for i, idx in enumerate(top)
                    if any(w in paths[idx] for w in wanted)), None)
        full = next((i + 1 for i, idx in enumerate(order)
                     if any(w in paths[idx] for w in wanted)), None)
        return hit, full

    for label, tests in (("eval multi-file rows", EVAL_ROWS),
                         ("well-specified ad-hoc", ADHOC_ROWS)):
        print(f"== {label}")
        for q, wanted in tests:
            w4, wfull = rank(q, wanted)
            parts = split_parts(q)
            line = f"   whole: {'rank ' + str(w4) if w4 else 'MISS':<9}"
            if w4 is None and wfull:
                line += f" (best rank {wfull})"
            print(f"   {q[:66]}")
            print(f"   {line}")
            if parts:
                for j, p in enumerate(parts):
                    p4, _ = rank(p, wanted)
                    print(f"      part{j + 1} {'rank ' + str(p4) if p4 else 'MISS':<9} {p[:44]!r}")
            else:
                print("      (not split: list, not two questions)")
        print()


if __name__ == "__main__":
    main()
