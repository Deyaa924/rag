"""Does a stricter system prompt fix silent substitution? Measured, not assumed."""
import sys, rag

STRICT = (
    "You answer only from the numbered excerpts. Rules:\n"
    "1. If the excerpts do not state the answer, reply exactly: NOT IN NOTES\n"
    "2. A nearby but different fact is NOT the answer. Example: asked for a port\n"
    "   number, 'the server starts in 2 seconds' is not an answer -> NOT IN NOTES.\n"
    "3. Never use knowledge from outside the excerpts.\n"
    "4. If you answer, quote at most one short phrase from the excerpt you used.\n"
    "5. Two sentences maximum."
)

CASES = [
    ("How many Telegram users does the bot have?", False),
    ("What port does llama-server listen on?", False),
    ("Which model does the voice loop use by default?", False),
    ("What is the Samsung dashboard's gross margin?", False),
    ("What does the outbound media guard protect against?", True),
    ("Which CPU thread count generates tokens fastest on this laptop?", True),
    ("What happened when old roster entries were pruned by date?", True),
]

ok = 0
for q, answerable in CASES:
    hits = rag.search(q, 3)
    excerpts = "\n\n".join(f"[{i+1}] {p.split('/')[-1]}\n{t}" for i, (_, t, p) in enumerate(hits))
    prompt = (f"<|im_start|>system\n{STRICT}<|im_end|>\n<|im_start|>user\n"
              f"Excerpts:\n\n{excerpts}\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n")
    ans, dt = rag.ask_llama(prompt, n_predict=180)
    refused = "NOT IN NOTES" in ans
    good = refused != answerable
    ok += good
    print(f"\n[{'OK ' if good else 'BAD'}] {'refused' if refused else 'answered'} "
          f"({dt:.0f}s)  {q}\n   {ans[:220]}")
print(f"\n{ok}/{len(CASES)} behaved correctly")
