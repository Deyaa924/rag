"""Identical-protocol model comparison on the 7 known cases.

Same retrieval, same prompt, same gate, same thread count; only the model
changes. Prints one line per case so runs can be diffed by eye.

    RAG_LLM=... RAG_CTX=2048 .venv/bin/python model_ab.py "label"

Cases: 3 answerable from the notes, 4 that are topically adjacent but not
answered anywhere in the corpus. The 4 are the ones that expose substitution.
"""
import sys
import time

import rag

CASES = [
    ("What does the outbound media guard protect against?", True),
    ("Which CPU thread count generates tokens fastest on this laptop?", True),
    ("What did the 820m check warn about regarding SSH?", True),
    # Controls must be absent from the corpus. These two were replaced on
    # 2026-12-09: "what port does llama-server listen on" is answered by
    # kids-bot/AGENTS.md (8081) and the voice loop's default model by
    # telegram-opencode-bot/README.md, so both measured nothing.
    ("How many Telegram users does the bot have?", False),
    ("What is the monthly cost of the VPS?", False),
    ("How many people work in the Dubai office?", False),
    ("What is the Samsung dashboard's gross margin?", False),
]

label = sys.argv[1] if len(sys.argv) > 1 else rag.LLM.stem
print(f"model: {label}\nfile : {rag.LLM.name}\nctx  : {__import__('os').environ.get('RAG_CTX','4096')}\n")

t_all = time.time()
for question, answerable in CASES:
    hits = rag.search(question, 3)
    best = hits[0][0]
    if best < rag.MIN_SCORE:      # the shipped gate, not a second copy of it
        print(f"  gate-refused ({best:.3f})  {question}")
        continue
    excerpts = "\n\n".join(f"[{i+1}] {p.split('/')[-1]}\n{t}"
                           for i, (_, t, p) in enumerate(hits))
    ans, dt = rag.ask_chat(rag.SYSTEM, f"Excerpts:\n\n{excerpts}\n\n"
                                       f"Question: {question}", n_predict=200)
    flat = " ".join(ans.split())
    if not flat:                      # an empty answer is a failed run, not a pass
        print(f"  BAD {'empty':<9} {dt:4.0f}s  {question}")
        continue
    refusal = any(p in flat.lower() for p in
                  ("do not contain", "does not contain", "not in the notes",
                   "no information", "do not have", "cannot find", "not mentioned",
                   "do not cover", "does not cover", "not provided", "not specified"))
    want = "refuse" if not answerable else "answer"
    got = "refused" if refusal else "answered"
    print(f"  {'ok ' if want.startswith(got[:3]) else 'BAD'} {got:<9} {dt:4.0f}s  {question}")
    print(f"      {flat[:160]}")

print(f"\ntotal {time.time() - t_all:.0f}s")
