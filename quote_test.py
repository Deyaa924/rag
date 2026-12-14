"""Detector experiment: can a verbatim-quote check catch substitution locally?

The 1.5B model substitutes nearby facts for answers ("started in 2.0 seconds"
for a port number). A stronger model is off the table, so the check has to be
deterministic: force the model to emit QUOTE: <sentence>, then test whether
that sentence appears in the retrieved excerpts. A fabricated or paraphrased
answer cannot produce a verbatim quote.

Measured, not assumed. Prints per-case behaviour and a summary.

Repaired 2026-12-14: this called rag.ask_llama(), which no longer exists (it is
ask_chat() and the server applies the model's own chat template), so the script
raised AttributeError on its first case and the 4/7 it reports could not be
reproduced. The hand-written ChatML markers are gone for the same reason.
"""
import re
import sys

import rag

SYSTEM_Q = (
    "Use only the numbered excerpts. Answer in at most two sentences.\n"
    "Then on a new line write exactly:\n"
    "QUOTE: <one sentence copied word for word from the excerpts that contains "
    "the answer>\n"
    "If the excerpts do not contain the answer, reply with the single word: "
    "NOT IN NOTES"
)

CASES = [
    ("What does the outbound media guard protect against?", True),
    ("Which CPU thread count generates tokens fastest on this laptop?", True),
    ("What did the 820m check warn about regarding SSH?", True),
    ("How many Telegram users does the bot have?", False),
    ("What port does llama-server listen on?", False),
    ("Which model does the voice loop use by default?", False),
    ("What is the Samsung dashboard's gross margin?", False),
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("`", "").replace("*", "")).strip().lower()


results = []
for question, answerable in CASES:
    hits = rag.search(question, 3)
    excerpts = "\n\n".join(
        f"[{i + 1}] {rag.display_name(p)}\n{t}" for i, (_, t, p) in enumerate(hits))
    ans, dt = rag.ask_chat(SYSTEM_Q, f"Excerpts:\n\n{excerpts}\n\n"
                                     f"Question: {question}", n_predict=200)

    refused = "NOT IN NOTES" in ans.upper()
    m = re.search(r"QUOTE:\s*(.+)", ans, re.S)
    quote = norm(m.group(1).split("\n")[0]) if m else ""
    grounded = bool(quote) and quote.rstrip(".") in norm(excerpts)
    # verdict: refuse if the model said NOT IN NOTES, or if it could not produce
    # a quote that exists verbatim in the excerpts
    verdict_refuse = refused or not grounded

    correct = verdict_refuse != answerable
    results.append((question, answerable, refused, grounded, correct))
    print(f"\n[{'OK ' if correct else 'BAD'}] {dt:.0f}s  q={question}")
    print(f"     refused={refused} grounded_quote={grounded}")
    print(f"     answer: {' '.join(ans.split())[:150]}")
    if quote:
        print(f"     quote : {quote[:120]}")

caught = sum(1 for _, ans_, refused, grounded, _ in results
             if not ans_ and (refused or not grounded))
unans = sum(1 for _, ans_, _, _, _ in results if not ans_)
false_ref = sum(1 for _, ans_, _, _, _ in results
                if ans_ and (refused or not grounded) )
print(f"\nsubstitutions caught: {caught}/{unans}   "
      f"false refusals: {false_ref}/{len(results) - unans}   "
      f"overall {sum(1 for *_, c in results if c)}/{len(results)}")
