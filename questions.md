# Questions I would actually ask

Two halves, scored separately — never merged.

## Yours (missing)

One per line, plain language, no numbering. Phrase them the way you would say
them out loud; that is what the embeddings see. 8–10 is plenty. Include a couple
you expect it to fail, and any question you would *want* it to refuse.

## Mine (written, blind)

`eval_assistant.tsv` — 8 questions I wrote from file titles only, on documents I
never opened, plus 3 controls. Phrase-verified with `grep`, then scored.

Result, so you know what the exercise is for:

| set | file hit@4 | passage@4 |
| --- | --- | --- |
| questions written by someone who had read the passages | 86% | 71% |
| blind questions on unread documents | **62%** | **38%** |

That gap is why yours matter. I had predicted my blind set would score *higher*
from vocabulary leakage; it scored far lower, which means the earlier 86% was
measuring my familiarity with the corpus, not the retriever's usefulness to you.

---

I will, for each of your questions:

1. find the passage that actually answers it, if any exists;
2. verify the phrase I score against is really in that file (`grep`, not memory);
3. show you the question → file → phrase mapping for approval;
4. only then run it as a test.

Anything I cannot map honestly gets marked as a control, not forced onto a file.


---

