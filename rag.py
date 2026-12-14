#!/usr/bin/env python3
"""Minimal, fully local RAG over a folder of text files.

Pipeline
    index : walk -> filter -> chunk -> embed -> store (sqlite)
    search: embed question -> cosine top-k -> show chunks
    ask   : search -> build prompt -> llama.cpp -> answer + sources

Design choices, and why:
  * Embeddings come from fastembed (onnxruntime, CPU). No torch: this box has
    2 cores and no GPU, and torch would be a ~800 MB download to run a 33 MB
    model.
  * Vectors are stored as raw float32 blobs in sqlite. At a few thousand chunks
    a full numpy dot product is microseconds; a vector DB would be ceremony.
  * Chunks are packed from whole paragraphs, never mid-sentence. Splitting a
    sentence in half is the single most common cause of "RAG ignored my file".
  * The prompt tells the model to answer only from the excerpts, and the score
    gate refuses clearly-unrelated questions before any model runs. Measured
    limits: the instruction alone did NOT stop invention with the 1.5B (3 of 4
    adjacent questions answered with a substituted fact). An earlier note here
    said the 3B refuses those while answering every answerable question; the
    wider control set does not support that, which is why the default is now
    the 2B (see the LLM comment below). The gate filters off-topic, not
    on-topic-but-unanswered.

Usage
    .venv/bin/python rag.py index
    .venv/bin/python rag.py search "how does the media guard work"
    .venv/bin/python rag.py ask "how does the media guard work"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path("/home/de/Work")
DB = Path(__file__).with_name("rag.db")
MODEL = "BAAI/bge-small-en-v1.5"   # 384-dim, ~33 MB ONNX, strong for its size

# The query log is resolved at call time from the database in use, by
# log_path(). It used to be a module constant computed from the import-time DB,
# so `rag.py --db ge.db ask ...` appended to the log beside the *default* index
# while the rows it described lived in ge.db -- exactly the two-corpus workflow
# the README documents. index.lock and llama.lock already followed DB because
# they are computed at call time; this makes the log do the same. --log still
# overrides it outright.
LOG_OVERRIDE: Path | None = None

# bge-v1.5 takes an instruction on the QUERY side only (s2p retrieval: queries
# get the sentence, passages get nothing). Measured 2026-12-09 on the 44
# answerable questions: hit@1 45% -> 50%, file@4 70% -> 73%, MRR 0.553 -> 0.587,
# passage@4 unchanged. It shifts every score down ~0.02 -- positives and
# controls alike -- so the gate moves with it, 0.63 -> 0.62, and abstention
# errors stay at 1 false refusal / 8 false accepts. Costs nothing to apply:
# no re-index, because the documents are embedded exactly as before.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS = 900                   # ~200-250 tokens
# Chunks shorter than this are dropped as noise, and they used to be dropped in
# silence: a section whose whole body is "Use 8797." indexed to nothing, which
# is exactly the shape of fact a notes corpus is full of. The floor is a
# recall decision, not a credential safeguard, so it is a flag and every index
# run reports what it dropped. Lowered to 1 on 2026-12-14 with the full rebuild
# that re-measured every number in the README: terse facts ("Use 8797.") are
# exactly what a notes corpus holds, and the external review measured that the
# 40-char floor dropped them to nothing. rag-next kept 40 by default; the
# mechanism is theirs, the default is the report's.
MIN_CHUNK_CHARS = 1
SHOW_SKIP_PATHS = 5                 # how many examples the skip summary prints
MAX_FILE_BYTES = 1_000_000          # skip data dumps; they're not prose
THREADS = 2                         # measured: 3.82 ch/s vs 3.10 at the default 4
                                    # (HT costs more than it pays on 2 cores)

LLAMA = Path.home() / ".local/opt/llamacpp-b11827/llama-b11827/llama-cli"
# Default is Qwen3.5-2B, measured 2026-12-09 on the 19 eval controls: it refused
# 5 of the 8 that clear the gate, against 1 of 8 for the 1.5B and 3 of 8 for the
# 3B, at 46 s per answer against 42 s and 96 s. It therefore replaces the 3B as
# the default AND the 1.5B as the fast model -- one model instead of two.
# RAG_LLM still overrides it; the old 3B comment claimed 0 fabricated answers on
# 4 questions, which the wider control set does not support.
LLM = Path(os.environ.get(
    "RAG_LLM",
    Path.home() / ".local/share/llm-models/Qwen3.5-2B-Q4_K_M.gguf"))
CTX = os.environ.get("RAG_CTX", "2048")   # our prompts are ~900 tokens

# Optional cross-encoder re-ranking. Off by default and measured twice:
#  - 19-question set, top-12 candidates, heading context included: passage@4
#    42% -> 53%, hit@1 63% -> 68%. Leaving the heading out dropped it to 47%,
#    so headings are part of the deal.
#  - 29-question set (after the blind batch was doubled): hit@1 59% -> 62%,
#    file@4 83% -> 76%, passage@4 52% -> 52%. The gain did not survive.
# It costs ~8 s per query on this CPU, the gate runs before it (so refusals stay
# fast and cannot be turned into answers), and it stays opt-in so a bigger set
# can settle it later. RAG_RERANK_MODEL overrides the model.
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_CANDS = 12     # 12 keeps most of the gain at ~half the cost of 20
_reranker = None

SKIP_DIRS = {".venv", "node_modules", ".git", "backups", "__pycache__",
             ".mypy_cache", ".pytest_cache"}
# `rag` used to be skipped here, which left the index with no document about
# itself: "how is the abstention threshold derived" retrieved a security-audit
# report and refused. Measured before removing it -- the highest similarity
# between any of the 15 eval controls and rag/README.md+AGENTS.md is 0.658,
# under the 0.67 gate, so indexing our own notes opens no false-accept hole.

# The abstention threshold, measured against eval_all.tsv on this corpus.
# Re-derived 2026-12-14 on the repaired tree (44 answerable, 19 controls,
# 5,426 chunks, query prefix, floor 1): 0.62 costs 2 false refusals and 9
# false accepts. The in-sample minimum is 0.64/0.65 at 3 and 7 -- a trade of
# one more refusal for two fewer accepts, not the strict win that would justify
# churning the default (one question on this set is 2.3 points, and the sweep
# is fitted and scored on the same 63 rows). History: 2026-12-09 measured
# 1/8 at 0.62 on the 5,032-chunk tree; the 2026-11-04 subset gave 0.67 = 3/3.
# Separation is still not clean: lowest answerable 0.590, highest control
# 0.763. Re-run threshold.py when the corpus, the eval set or the model changes.
MIN_SCORE = 0.62
# Default exclusion, measured: gods-eye-view alone was 2,027 of 2,551 chunks
# (79%) and dropping it lifted hit@1 from 50% to 62% on the eval set. The clone
# itself was deleted from ~/Work on 2026-11-03; the entry stays so that a
# re-clone (`git clone …gods-eye-view`) cannot silently swamp the index again.
# NEXT-SESSION-ARCHIVE is a session log, not documentation: the 2026-11-03 one
# is 55 KB (~62 chunks, ~10% of the corpus) and competes with project prose.
# repro-zip and data-model/artifacts-* are working copies of the same data-model
# documents -- 183 chunks of near-duplicates at the 982-chunk measurement.
# verify-zip2 was a 34 KB truncated copy of data-model/README.md, so half the
# top-4 excerpt slots were the same paragraph twice (measurement 2026-11-04).
# learn-harness-engineering is a third-party clone (walkinglabs, its own
# LICENSE) that arrived on 2026-11-13. On 2026-12-09 it held 1,812 of the
# 2,135 files the walker saw but the index did not -- excluding it is what keeps
# a re-index from turning a 74-doc corpus into one about someone else's repo.
# docs/prompts/ already has its own index: prompts.db (15 docs, 18,802 chunks)
# with find_prompt.py as the reader. Re-embedding it here would add 18,978
# chunks of prompt library that compete with the notes for every top-4 slot.
# tries/ is declared scratch in ~/Work/AGENTS.md. The trailing slash matters:
# a bare "tries" also matches entries.md and properties.md.
EXCLUDE = ("gods-eye-view", "NEXT-SESSION-ARCHIVE", ".verify", ".inbox",
           ".scaffold", "repro-zip", "data-model/artifacts-", "verify-zip2",
           "learn-harness-engineering", "docs/prompts/", "tries/")
SKIP_NAME_HINTS = ("secret", "credential", "password", ".env", "id_rsa",
                   "token", ".pem", ".key")
EXTS = {".md", ".txt"}

SYSTEM = (
    "You are a local assistant answering from excerpts of the user's own notes. "
    "Use only the excerpts. If they do not contain the answer, say plainly that "
    "the notes do not cover it. Never invent. Two or three sentences."
)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
def iter_files(root: Path, exclude: tuple[str, ...] = (),
               skips: list[tuple[Path, str]] | None = None,
               include: frozenset[str] = frozenset()):
    """Yield indexable files, appending (path, reason) to `skips` for the rest.

    Every decision that keeps a file out of the index is recorded here, because
    a silent omission is indistinguishable from an empty note. `include` holds
    realpath()s of files the credential filter would skip; it is the deliberate
    per-file override, so it can only ever name one path, never a pattern.
    """
    def note(p: Path, reason: str) -> None:
        if skips is not None:
            skips.append((p, reason))

    for dirpath, dirnames, filenames in os.walk(root):
        keep = []
        for d in dirnames:
            if d in SKIP_DIRS:
                continue                       # .git/.venv noise, not a note
            here = Path(dirpath) / d
            hit = next((e for e in exclude if e in str(here)), None)
            if hit:
                note(here, f"excluded path: {hit}")
                continue
            keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() not in EXTS:
                continue                       # not a text note; nothing lost
            hit = next((e for e in exclude if e in str(p)), None)
            if hit:
                note(p, f"excluded path: {hit}")
                continue
            low = name.lower()
            hint = next((h for h in SKIP_NAME_HINTS if h in low), None)
            if hint and os.path.realpath(str(p)) not in include:
                note(p, f"name-hint: {hint}")
                continue
            try:
                size = p.stat().st_size
            except OSError as e:
                note(p, f"unreadable: {e.__class__.__name__}")
                continue
            if size > MAX_FILE_BYTES:
                note(p, f"over {MAX_FILE_BYTES // 1000} KB ({size // 1000} KB)")
                continue
            yield p


def chunk_text(text: str, size: int = CHUNK_CHARS,
               min_chars: int = MIN_CHUNK_CHARS,
               dropped: list[str] | None = None) -> list[str]:
    """Pack whole paragraphs into chunks of <= size chars.

    A paragraph longer than `size` is split on sentence ends; only then, on
    whitespace. The last paragraph of a chunk carries into the next one as
    overlap, so an answer straddling a boundary is still retrievable.

    Chunks at or under `min_chars` are dropped; pass a list as `dropped` to
    collect them, so an index run can say what it discarded instead of losing
    it quietly.
    """
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    def flush():
        nonlocal cur, cur_len
        if cur:
            chunks.append("\n\n".join(cur))
            # overlap: start the next chunk with the last paragraph
            cur, cur_len = ([cur[-1]], len(cur[-1])) if len(cur) > 1 else ([], 0)

    for para in paras:
        if len(para) > size:
            flush()
            for piece in split_long(para, size):
                chunks.append(piece)
            continue
        if cur_len + len(para) + 2 > size:
            flush()
        cur.append(para)
        cur_len += len(para) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    out = []
    for c in chunks:                 # enforce the ceiling set by hard_split()
        out.extend(hard_split(c, size) if len(c) > size else [c])
    kept = []
    for c in out:
        if len(c.strip()) > min_chars:
            kept.append(c)
        elif dropped is not None:
            dropped.append(c.strip())
    return kept


def split_long(para: str, size: int) -> list[str]:
    out, buf = [], ""
    for sent in para.replace("\n", " ").split(". "):
        piece = sent + (". " if not sent.endswith(".") else " ")
        if len(buf) + len(piece) > size and buf:
            out.append(buf.strip())
            buf = piece
        else:
            buf += piece
    if buf.strip():
        out.append(buf.strip())
    return out


def hard_split(text: str, size: int) -> list[str]:
    """Cut anything still over `size` at a word boundary.

    split_long() splits on ". ", which minified JS and long single sentences
    do not contain -- the worst chunk indexed before this was 6,095 chars
    against a 900 target. This is the ceiling, not the strategy.
    """
    parts = []
    while len(text) > size:
        cut = text.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size              # no usable space: cut mid-word, but bounded
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def section_chunks(path: Path, min_chars: int = MIN_CHUNK_CHARS,
                   dropped: list[str] | None = None) -> list[tuple[str, str]]:
    """Return (text_to_embed, text_to_show) pairs.

    Each chunk carries 'Document: <name>. Section: <heading>.' before its body
    when embedded. Measured on this corpus: hit@1 62% -> 75%. The body alone is
    often a table of numbers with no topical words in it; the heading supplies
    the topic. The prefix is not shown in answers, to keep the prompt small.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    out = []
    for part in re.split(r"\n(?=#{1,4} )", text):
        m = re.match(r"(#{1,4}) (.+)", part)
        head = m.group(2).strip() if m else ""
        body = part.split("\n", 1)[-1] if m else part
        for c in chunk_text(body, min_chars=min_chars, dropped=dropped):
            out.append((f"Document: {path.name}. Section: {head}.\n\n{c}", c))
    return out


def connect(db: Path | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(db or DB)
    con.execute("""CREATE TABLE IF NOT EXISTS docs(
        id INTEGER PRIMARY KEY, path TEXT UNIQUE, mtime REAL, nchunks INTEGER,
        hash TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS chunks(
        id INTEGER PRIMARY KEY, doc_id INTEGER, ord INTEGER,
        text TEXT, ctx TEXT, vec BLOB)""")
    # Which embedding model built these vectors. Without it, swapping the ONNX
    # revision or the fastembed version mixes old and new vectors silently and
    # every score shifts with nothing on screen to explain it.
    con.execute("""CREATE TABLE IF NOT EXISTS meta(
        key TEXT PRIMARY KEY, value TEXT)""")
    # Migration for indexes built before hashing existed: NULL hash means
    # "unknown", which forces that file to be re-embedded exactly once.
    try:
        con.execute("ALTER TABLE docs ADD COLUMN hash TEXT")
    except sqlite3.OperationalError:
        pass
    return con


def stamp_model(con: sqlite3.Connection) -> None:
    """Record the model and vector width this index was built with."""
    dim = con.execute("SELECT length(vec) FROM chunks LIMIT 1").fetchone()
    rows = [("model", MODEL), ("dim", str(dim[0] // 4) if dim else "?")]
    con.executemany("INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value", rows)


def check_model(con: sqlite3.Connection) -> None:
    """Warn, do not fail, when the vectors on disk came from another model.

    A warning rather than an exit: the index is still readable, and a person
    who knows what they are doing may want the scores anyway. Silence is the
    one thing this must not be.
    """
    try:
        meta = dict(con.execute("SELECT key, value FROM meta"))
    except sqlite3.OperationalError:
        return                                  # pre-meta index; stamp on next run
    built = meta.get("model")
    if built and built != MODEL:
        print(f"warning: index was built with {built}, this run uses {MODEL} — "
              f"scores from mixed vectors mean nothing. Re-run `index --rebuild`.",
              file=sys.stderr)


def file_hash(p: Path) -> str:
    """Content hash, not mtime.

    mtime lies: a restored backup, a git checkout, or `touch` all change it
    without changing the text, and an editor that preserves mtime would hide a
    real edit. 1.1 MB of source hashes in milliseconds.
    """
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def embed_doc(con, embedder, p: Path, chunks, doc_id: int | None, digest: str):
    """Embed one file and replace its rows. Commits once, after the swap."""
    vecs = list(embedder.embed([ctx for ctx, _ in chunks], batch_size=16))
    if doc_id is None:
        doc_id = con.execute(
            "INSERT INTO docs(path, mtime, nchunks, hash) VALUES(?,?,?,?)",
            (str(p), p.stat().st_mtime, len(chunks), digest)).lastrowid
    else:
        con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        con.execute("UPDATE docs SET mtime=?, nchunks=?, hash=? WHERE id=?",
                    (p.stat().st_mtime, len(chunks), digest, doc_id))
    con.executemany(
        "INSERT INTO chunks(doc_id, ord, text, ctx, vec) VALUES(?,?,?,?,?)",
        [(doc_id, i, text, ctx, np.asarray(v, dtype=np.float32).tobytes())
         for i, ((ctx, text), v) in enumerate(zip(chunks, vecs))])


def _index_lock():
    """Exclusive lock for the duration of an index run.

    Without it, two runs take the same "which files are missing" snapshot and
    the loser dies on `UNIQUE constraint failed: docs.path` — which is exactly
    what happened on 2026-11-03 when a background run and a manual one
    overlapped. `ask` already locks the model; the index had no equivalent.
    """
    import fcntl

    fh = open(DB.with_name("index.lock"), "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another index run holds the lock — waiting…", flush=True)
        fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def report_skips(skips: list[tuple[Path, str]],
                 short: list[tuple[Path, str]],
                 min_chars: int = MIN_CHUNK_CHARS) -> None:
    """Say what did not reach the index, and why.

    This is the whole point of the change it belongs to: the walker and the
    chunker were careful, and silent. A file that is missing from the index
    looks exactly like a note that says nothing, so an omission the user cannot
    see is an omission they cannot correct.
    """
    if not skips and not short:
        print("nothing skipped: every eligible file went in")
        return
    if skips:
        groups: dict[str, list[Path]] = {}
        for p, reason in skips:
            groups.setdefault(reason, []).append(p)
        print(f"\nnot indexed: {len(skips)} path(s)")
        for reason, paths in sorted(groups.items()):
            print(f"  {len(paths):4d}  {reason}")
            for p in paths[:SHOW_SKIP_PATHS]:
                print(f"        {p}")
            if len(paths) > SHOW_SKIP_PATHS:
                print(f"        … and {len(paths) - SHOW_SKIP_PATHS} more")
    if short:
        files = len({p for p, _ in short})
        print(f"\ndropped {len(short)} chunk(s) at or under {min_chars} chars"
              f" from {files} file(s) — `--min-chunk-chars 0` keeps them:")
        # Counts and paths only. The chunk text is note content, and index
        # output ends up in terminals, scrollback and pasted logs; a report of
        # what was skipped must not be a copy of what was skipped.
        for p, text in short[:SHOW_SKIP_PATHS]:
            print(f"        {p} ({len(text)} chars)")
        if len(short) > SHOW_SKIP_PATHS:
            print(f"        … and {len(short) - SHOW_SKIP_PATHS} more")


def cmd_index(args) -> None:
    embedder = TextEmbedding(MODEL, threads=THREADS)
    exclude = tuple(e for e in (args.exclude or "").split(",") if e)
    include = frozenset(os.path.realpath(p) for p in (args.include_path or ()))
    min_chars = args.min_chunk_chars

    if include:
        print("override: indexing paths the credential filter would skip.\n"
              "  Their text reaches the model prompt and the answers recorded "
              f"in {log_path().name}.")
        for p in sorted(include):
            print(f"  {p}")

    lock = _index_lock()
    try:
        if args.rebuild or not DB.exists():
            full_build(embedder, args.root, exclude,
                       include=include, min_chars=min_chars)
        else:
            incremental_update(embedder, args.root, exclude,
                               include=include, min_chars=min_chars)
    finally:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def full_build(embedder, root: str, exclude: tuple[str, ...],
               *, include: frozenset[str] = frozenset(),
               min_chars: int = MIN_CHUNK_CHARS) -> None:
    # Build into a side file and swap on success. Committing per file means a
    # killed run leaves a *partial* index; writing to a temp file means the old
    # index stays usable until the new one is complete, and os.replace is
    # atomic, so a reader never sees a half-written DB.
    tmp = DB.with_name(DB.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    con = connect(tmp)
    # Stamp the corpus root this database belongs to. incremental_update
    # refuses to prune against a different root (see the guard there).
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('root', ?)",
                (str(Path(root).resolve()),))
    con.commit()

    t0 = time.time()
    skips: list[tuple[Path, str]] = []
    short: list[tuple[Path, str]] = []
    pending: list[tuple[Path, list[tuple[str, str]]]] = []
    for p in sorted(iter_files(Path(root), exclude, skips, include)):
        dropped: list[str] = []
        try:
            ch = section_chunks(p, min_chars=min_chars, dropped=dropped)
        except OSError:
            skips.append((p, "unreadable"))
            continue
        short.extend((p, t) for t in dropped)
        if ch:
            pending.append((p, ch))
        elif not dropped:        # dropped chunks are already named above
            skips.append((p, "no indexable text"))

    total_chunks = sum(len(c) for _, c in pending)
    print(f"{len(pending)} files -> {total_chunks} chunks "
          f"({time.time() - t0:.1f}s to read+chunk)")

    t1 = time.time()
    done = 0
    for p, chunks in pending:
        embed_doc(con, embedder, p, chunks, None, file_hash(p))
        con.commit()          # per file: a kill loses one file, not the run
        done += len(chunks)
        print(f"\r  embedded {done}/{total_chunks} chunks "
              f"({done / max(time.time() - t1, 1e-9):.1f}/s)  {p.name[:40]:<40}",
              end="", flush=True)
    stamp_model(con)
    con.commit()
    con.close()
    os.replace(tmp, DB)
    print(f"\nindexed in {time.time() - t0:.1f}s -> {DB} "
          f"({DB.stat().st_size / 1e6:.1f} MB)")
    report_skips(skips, short, min_chars)


def incremental_update(embedder, root: str, exclude: tuple[str, ...],
                       *, include: frozenset[str] = frozenset(),
                       min_chars: int = MIN_CHUNK_CHARS) -> None:
    """Re-embed only files whose content changed; drop files that vanished."""
    t0 = time.time()
    con = connect()
    # A database belongs to one corpus, and removal here means "not seen in
    # this walk" -- so a run with a narrower --root would delete the entire
    # rest of the index. That is exactly how the 2026-12-13 run lost every
    # real document. Refuse a root change instead; --rebuild replaces the
    # corpus on purpose, and --db is the documented way to keep a second one.
    stored = con.execute("SELECT value FROM meta WHERE key='root'").fetchone()
    root_abs = str(Path(root).resolve())
    if stored and stored[0] != root_abs:
        sys.exit(f"this index is tied to {stored[0]}; refusing to prune "
                 f"against {root_abs}. Use --rebuild to replace the corpus, "
                 "or --db to index a different one.")
    if not stored:                     # legacy database built before the stamp
        con.execute("INSERT OR REPLACE INTO meta(key, value) "
                    "VALUES('root', ?)", (root_abs,))
        con.commit()
    known = {path: (doc_id, digest) for doc_id, path, digest
             in con.execute("SELECT id, path, hash FROM docs")}

    skips: list[tuple[Path, str]] = []
    short: list[tuple[Path, str]] = []
    seen: set[str] = set()
    new = changed = unchanged = removed = chunks_done = 0
    for p in sorted(iter_files(Path(root), exclude, skips, include)):
        key = str(p)
        seen.add(key)
        digest = file_hash(p)
        doc_id, old = known.get(key, (None, None))
        if doc_id is not None and old == digest:
            unchanged += 1
            continue
        dropped: list[str] = []
        try:
            chunks = section_chunks(p, min_chars=min_chars, dropped=dropped)
        except OSError:
            skips.append((p, "unreadable"))
            continue
        short.extend((p, t) for t in dropped)
        if not chunks:                    # file became empty: treat as removal
            if doc_id is not None:
                con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                con.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
                con.commit()
                removed += 1
            continue
        embed_doc(con, embedder, p, chunks, doc_id, digest)
        con.commit()
        chunks_done += len(chunks)
        if doc_id is None:
            new += 1
        else:
            changed += 1
        print(f"\r  {p.name[:50]:<50} {len(chunks):4d} chunks", end="", flush=True)

    for doc_id, path in con.execute("SELECT id, path FROM docs").fetchall():
        if path not in seen:
            con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            con.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            removed += 1
    con.commit()

    stamp_model(con)
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"\n{unchanged} unchanged, {changed} updated, {new} new, {removed} removed"
          f" — {chunks_done} chunks embedded in {time.time() - t0:.1f}s"
          f" (index: {total} chunks, {DB.stat().st_size / 1e6:.1f} MB)")
    report_skips(skips, short, min_chars)


# --------------------------------------------------------------------------- #
# retrieve
# --------------------------------------------------------------------------- #
def load_matrix(con: sqlite3.Connection):
    check_model(con)
    rows = con.execute("""SELECT c.id, c.text, c.vec, d.path
                          FROM chunks c JOIN docs d ON d.id = c.doc_id
                          ORDER BY c.id""").fetchall()
    if not rows:
        sys.exit("index is empty: run `rag.py index` first")
    mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    return rows, mat


def embed_query(embedder, question: str) -> np.ndarray:
    """Embed a question with bge's retrieval instruction, as the model expects.

    One helper so the prefix cannot be applied in two places and forgotten in
    the third: search, search_reranked and eval must all embed the same way, or
    a gate measured in eval would not describe what `ask` does.
    """
    return next(iter(embedder.query_embed([QUERY_PREFIX + question]))).astype(np.float32)


def search(question: str, k: int = 4):
    embedder = TextEmbedding(MODEL, threads=THREADS)
    q = embed_query(embedder, question)
    con = connect()
    rows, mat = load_matrix(con)
    sims = mat @ q                      # vectors are L2-normalised by fastembed
    best = np.argsort(-sims)[:k]
    return [(float(sims[i]), rows[i][1], rows[i][3]) for i in best]


def get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _reranker = TextCrossEncoder(RERANK_MODEL, threads=THREADS)
    return _reranker


def search_reranked(question: str, k: int = 4, min_score: float | None = None):
    """Cosine recall over RERANK_CANDS, then reorder by a cross-encoder.

    Returns (hits, best_cosine) separately on purpose. The gate must judge the
    best cosine score -- what retrieval actually found -- not the score of
    whatever survived re-ranking, or demoting the strongest match would turn an
    answerable question into a refusal.

    `min_score` short-circuits: when retrieval already knows the answer is a
    refusal, the cross-encoder is never loaded. Most junk questions take that
    path, so they stay as fast as they are without this flag.
    """
    embedder = TextEmbedding(MODEL, threads=THREADS)
    q = embed_query(embedder, question)
    con = connect()
    rows, mat = load_matrix(con)
    sims = mat @ q
    cand = np.argsort(-sims)[:RERANK_CANDS]
    best_cosine = float(sims[cand[0]])
    plain = [(float(sims[i]), rows[i][1], rows[i][3]) for i in cand[:k]]
    if min_score is not None and best_cosine < min_score:
        return plain, best_cosine
    ctx = dict(con.execute("SELECT id, coalesce(ctx, '') FROM chunks"))
    # Heading context goes in: without it the model judges a fragment with its
    # subject removed and passage@4 measures 47% instead of 53%.
    scores = list(get_reranker().rerank(
        question, [f"{ctx[rows[i][0]]} {rows[i][1]}" for i in cand]))
    order = [cand[i] for i in np.argsort(-np.asarray(scores))][:k]
    return [(float(sims[i]), rows[i][1], rows[i][3]) for i in order], best_cosine


def cmd_search(args) -> None:
    t0 = time.time()
    hits = search(args.question, args.k)
    print(f"retrieved in {time.time() - t0:.2f}s\n")
    for score, text, path in hits:
        head = " ".join(text.split())[:140]
        print(f"{score:5.3f}  {path}")
        print(f"       {head}…\n")


# --------------------------------------------------------------------------- #
# generate
# --------------------------------------------------------------------------- #
def free_port() -> int:
    """Ask the OS for an unused port.

    The old code always used 8797. Two concurrent `ask` calls then raced: the
    second server failed to bind and its request was served by the first
    process's server, so its answer died when that process exited. Binding to
    port 0 and reading the number back removes the race.
    """
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_server(payload: dict, endpoint: str) -> tuple[dict, float]:
    """Start llama-server, POST one request, stop it. Returns (json, seconds).

    llama-cli in this build always drops into conversation mode: it prints the
    banner, echoes the prompt and the perf line into stdout, and no
    --no-conversation flag exists here. The server returns clean JSON instead,
    and it is the same binary the voice loop already uses. Cost: measured 1.8 s
    to load the model per question, which is cheap next to the 1.7 GB a
    persistent server would hold on an 8 GB machine.
    """
    import fcntl
    import urllib.request

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = str(LLAMA).replace("llama-cli", "llama-server")

    # One server at a time. Each holds 1,716 MB resident; three concurrent
    # calls (measured) survived on this 8 GB machine at ~100 s each, which is
    # luck, not design. Serialising costs a queue and removes the OOM path.
    lock = open(DB.with_name("llama.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    proc = subprocess.Popen(
        [server, "-m", str(LLM), "-c", CTX,
         "-t", str(THREADS),
         "--host", "127.0.0.1", "--port", str(port), "--no-webui",
         "--no-warmup", "-ngl", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        for _ in range(120):                       # up to ~60 s
            try:
                with urllib.request.urlopen(base + "/health", timeout=1):
                    break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("llama-server did not become healthy in 60 s")

        req = urllib.request.Request(base + endpoint,
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.loads(r.read())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # A server that ignores SIGTERM must not turn a good answer into a
            # traceback: kill it, reap what we can, and keep the answer.
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return data, time.time() - t0


def ask_chat(system: str, user: str, n_predict: int = 220) -> tuple[str, float]:
    """One chat completion, templated by the server for whichever model is loaded.

    Hand-written ChatML only works for Qwen-shaped models. Gemma, Llama and
    friends each have their own turn markers, and feeding them the wrong ones
    makes a good model look bad. The server applies the GGUF's own template.
    """
    data, dt = _run_server({
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": n_predict, "temperature": 0.2, "cache_prompt": False,
        # Gemma 4 E2B is a reasoning model: it emits reasoning_content first and
        # will spend the whole token budget there, returning empty content
        # (measured: 171 of 200 tokens on thinking). Models without this flag
        # ignore it.
        "chat_template_kwargs": {"enable_thinking": False},
    }, "/v1/chat/completions")
    try:
        content = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError):
        sys.exit(f"unexpected server response: {str(data)[:300]}")
    return content.strip(), dt


def display_name(path: str) -> str:
    """The last two path components, for the prompt.

    `Path(p).name` made three different README.md files indistinguishable to
    the model, which is a citation it cannot resolve. The file name spoken in
    extractive mode stays a basename: it is read aloud, not cited.
    """
    parts = Path(path).parts
    return "/".join(parts[-2:]) if len(parts) > 1 else Path(path).name


def cmd_ask(args) -> None:
    if args.rerank:
        hits, best = search_reranked(args.question, args.k,
                                     min_score=args.min_score)
    else:
        hits = search(args.question, args.k)
        best = hits[0][0]
    sources = [{"score": round(s, 4), "path": p} for s, _, p in hits]

    # Diagnostics go to stderr so stdout stays usable by a caller (ask.sh).
    def diag(*a):
        print(*a, file=sys.stderr)

    diag("Sources:")
    for s in sources:
        diag(f"  {s['score']:5.3f}  {s['path']}")

    # Abstention gate. Measured on this corpus with eval.tsv: in-corpus answers
    # scored >= 0.695, junk questions <= 0.541, and a question about a folder
    # that is not indexed scored 0.630. Without this gate the 1.5B model
    # cheerfully answers from its own weights ("Ulaanbaatar") or invents a
    # source list, because it does not reliably obey "use only the excerpts".
    # Re-measure this number if the corpus or the embedding model changes.
    if best < args.min_score:
        msg = (f"No confident match (best {best:.3f} < {args.min_score}). "
               f"The notes do not appear to cover this, so I am not asking the "
               f"model — it would answer from memory or invent sources.")
        log_query(args, sources, best, refused=True, answer=None, seconds=0.0)
        if args.json:
            print(json.dumps({"refused": True, "top_score": round(best, 4),
                              "reason": msg, "sources": sources}))
        else:
            diag("\n" + msg)
        sys.exit(3)                      # 3 = refused, so a caller can fall back

    # Extractive mode: speak a chunk, generate nothing. The only mode in which
    # fabrication is impossible rather than unlikely, which matters because the
    # 1.5B model substitutes nearby facts (measured: 3 of 4 adjacent questions)
    # and no local check separates that from a real answer.
    if args.quote:
        # Best-scoring chunk wins. A "skip tables" heuristic was tried here and
        # made things worse: it reached past a relevant table to a lower-ranked
        # irrelevant chunk. Relevance beats readability -- the speech filter
        # below drops table rows, and the file name is spoken either way.
        score, text, path = hits[0]
        # Keep line breaks: ask.sh's speech filter strips table rows and heading
        # marks by line, and collapsing them here defeats it.
        text = "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())
        if len(text) > 600:                  # keep it speakable, cut on a sentence
            cut = max(text.rfind(". ", 0, 600), text.rfind("? ", 0, 600),
                      text.rfind("! ", 0, 600))
            text = text[:cut + 1] if cut > 200 else text[:600] + "…"
        name = Path(path).name
        log_query(args, sources, score, refused=False,
                  answer=f"{text} ({name})", seconds=0.0, extractive=True)
        if args.json:
            print(json.dumps({"refused": False, "extractive": True,
                              "answer": f"{text} ({name})", "seconds": 0.0,
                              "top_score": round(score, 4), "sources": sources}))
        else:
            print(f"{text}\n\n[{name} — quoted, not generated]")
        return

    excerpts = "\n\n".join(
        f"[{i + 1}] {display_name(p)}\n{t}" for i, (_, t, p) in enumerate(hits))
    diag(f"\nThinking locally ({Path(LLM).name})…")
    answer, dt = ask_chat(SYSTEM, f"Excerpts:\n\n{excerpts}\n\n"
                                  f"Question: {args.question}")
    log_query(args, sources, best, refused=False, answer=answer, seconds=dt)
    if args.json:
        print(json.dumps({"refused": False, "answer": answer,
                          "seconds": round(dt, 1), "top_score": round(best, 4),
                          "sources": sources}))
    else:
        print(f"{answer}\n\n[{dt:.0f}s local generation]")


def cmd_eval(args) -> None:
    """Retrieval scorecard, at file level and at passage level, per source.

    Column 2 is the file that contains the answer; column 3 is a phrase the
    winning passage must contain; column 4 is where the question came from
    (tuned / blind / user). Reporting per source matters because those sets are
    not equally hard: `tuned` was written with the passages already read and
    scored 86%, `blind` scored 38% on the same retriever.

    Negative rows (`-`): questions with no answer in the corpus. They must come
    back weak, or the retriever is just guessing.
    """
    embedder = TextEmbedding(MODEL, threads=THREADS)
    con = connect()
    rows, mat = load_matrix(con)

    pos, neg = [], []
    for line in Path(args.file).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        question, expected = cells[0], cells[1]
        phrase = cells[2].strip().lower() if len(cells) > 2 else ""
        source = cells[3].strip() if len(cells) > 3 else "?"
        q = embed_query(embedder, question)
        sims = mat @ q
        order = np.argsort(-sims)[: args.k]
        if expected.strip() == "-":
            neg.append((question, float(sims[order[0]]), source))
            continue
        wanted = [w.strip() for w in expected.split(",")]
        rank = next((i + 1 for i, idx in enumerate(order)
                     if any(w in rows[idx][3] for w in wanted)), None)
        passage = None
        if phrase:
            passage = next((i + 1 for i, idx in enumerate(order)
                            if any(w in rows[idx][3] for w in wanted)
                            and phrase in rows[idx][1].lower()), None)
        pos.append((question, rank, passage, phrase, float(sims[order[0]]), source))

    if args.quiet:
        pass
    else:
        print(f"{len(pos)} answerable questions, top-{args.k} chunks searched\n")
        for q, rank, passage, phrase, best, _src in pos:
            mark = f"rank {rank}" if rank else "MISS"
            pm = ""
            if phrase:
                pm = f"passage {passage}" if passage else "passage MISS"
            print(f"  {mark:<10} {pm:<12} (top {best:.3f})  {q}")

    def summary(rows_pos, label):
        hits = [r for _, r, _, _, _, _ in rows_pos]
        phrased = [p for _, _, p, phrase, _, _ in rows_pos if phrase]
        if not hits:
            return
        line = (f"{label:<8} n={len(hits):<3} hit@1 "
                f"{sum(1 for r in hits if r == 1) / len(hits):4.0%}  "
                f"file@{args.k} {sum(1 for r in hits if r) / len(hits):4.0%}  "
                f"MRR {sum(1 / r for r in hits if r) / len(hits):.3f}")
        if phrased:
            line += (f"  passage@{args.k} "
                     f"{sum(1 for p in phrased if p) / len(phrased):4.0%}")
        print(line)

    print()
    summary(pos, "all")
    for src in sorted({s for *_, s in pos}):
        summary([r for r in pos if r[-1] == src], src)

    if neg:
        print("\ncontrols (must score low — above the gate is a false accept):")
        for q, best, src in neg:
            print(f"  top score {best:.3f}  [{src}]  {q}")
        print(f"  mean {np.mean([b for _, b, _ in neg]):.3f}  "
              f"max {max(b for _, b, _ in neg):.3f}  "
              f"vs positives mean {np.mean([b for *_, b, _ in pos]):.3f}")


def log_path() -> Path:
    """The query log for this run: beside the database in use, unless --log.

    Named for the database when it is not the default, so a second corpus
    (`--db ge.db`) cannot append its questions to the first one's training set.
    The default keeps the historical `queries.jsonl` name: that file is not
    regenerable, so it does not get renamed under anyone.
    """
    if LOG_OVERRIDE:
        return LOG_OVERRIDE
    if DB.name == "rag.db":
        return DB.with_name("queries.jsonl")
    return DB.with_name(f"{DB.stem}.queries.jsonl")


def log_query(args, sources, top_score, *, refused, answer, seconds,
              extractive=False):
    """Append one record to the query log.

    This is the cheapest form of "learning": it costs nothing, changes no
    behaviour, and turns ordinary use into the labelled pairs a re-ranker or a
    LoRA would need later. A local model cannot be trained on 7 examples; it
    can be trained on 300 that accumulated by itself.

    Never raises: a logging failure must not swallow a real answer.
    """
    if getattr(args, "no_log", False) or os.environ.get("RAG_LOG", "1") == "0":
        return
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "question": args.question,
        "refused": refused,
        "extractive": extractive,
        "top_score": round(top_score, 4),
        "sources": [s["path"] for s in sources],
        "answer": answer,
        "seconds": round(seconds, 1),
        "model": Path(LLM).name,
        "ctx": CTX,
        # Ties the row to a corpus state: the notes are private, so a score can
        # never be re-derived from the tree, but two rows can be told apart.
        "corpus": _fingerprint(),
        "label": None,
    }
    log = log_path()
    try:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"warning: could not write {log}: {e}", file=sys.stderr)


def _read_log() -> list[dict]:
    log = log_path()
    if not log.exists():
        return []
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def cmd_review(args) -> None:
    """Show logged questions, newest last, with an index for `label`."""
    recs = _read_log()
    if not recs:
        sys.exit(f"no log yet at {log_path()}")
    shown = 0
    for i, r in enumerate(recs, 1):
        if args.unlabeled and r.get("label"):
            continue
        mark = r.get("label") or ("refused" if r["refused"] else "—")
        src = Path(r["sources"][0]).name if r.get("sources") else "-"
        ans = " ".join((r.get("answer") or "").split())[:90]
        print(f"{i:4d}  {mark:<8} {r['top_score']:5.3f}  {src:<22} {r['question'][:60]}")
        if ans:
            print(f"                                          {ans}")
        shown += 1
    total = len(recs)
    labelled = sum(1 for r in recs if r.get("label"))
    print(f"\n{shown} shown, {total} logged, {labelled} labelled")


def cmd_label(args) -> None:
    """Mark one record good/bad. Rewrites the file in place."""
    recs = _read_log()
    if not 1 <= args.index <= len(recs):
        sys.exit(f"index must be between 1 and {len(recs)}")
    if args.verdict not in ("good", "bad", "skip"):
        sys.exit("verdict must be good, bad or skip")
    recs[args.index - 1]["label"] = None if args.verdict == "skip" else args.verdict
    log = log_path()
    tmp = log.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                   encoding="utf-8")
    os.replace(tmp, log)
    print(f"{args.index}: {args.verdict}  {recs[args.index - 1]['question'][:60]}")


def cmd_stats(args) -> None:
    con = connect()
    docs, chunks = con.execute("SELECT COUNT(*) FROM docs").fetchone()[0], \
        con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"{docs} documents, {chunks} chunks, db {DB.stat().st_size / 1e6:.1f} MB")
    fp = corpus_fingerprint(con)
    print(f"corpus fingerprint: {fp['docs']} docs / {fp['chunks']} chunks / "
          f"paths sha256 {fp['paths_sha256']}")
    for path, n in con.execute(
            "SELECT path, nchunks FROM docs ORDER BY nchunks DESC LIMIT 10"):
        print(f"  {n:5d}  {path}")


def corpus_fingerprint(con: sqlite3.Connection) -> dict:
    """A cheap identity for the corpus an index was built from.

    Every score in the README was measured on private notes, so a reader can
    never re-derive it. The doc count, the chunk count and a hash of the sorted
    path list at least answer the question that matters after a re-index: is
    this the same corpus those numbers describe?
    """
    import hashlib
    paths = [r[0] for r in con.execute("SELECT path FROM docs ORDER BY path")]
    digest = hashlib.sha256("\n".join(paths).encode()).hexdigest()[:12]
    return {"docs": len(paths),
            "chunks": con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "paths_sha256": digest}


def _fingerprint() -> str | None:
    """Fingerprint of the index in use, or None. Never raises into a log write."""
    if not DB.exists():
        return None
    try:
        con = connect()
        try:
            fp = corpus_fingerprint(con)
        finally:
            con.close()
        return f"{fp['docs']}d/{fp['chunks']}c/{fp['paths_sha256']}"
    except Exception:
        return None


def main() -> None:
    global DB, LOG_OVERRIDE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(DB),
                    help="index file (keep separate corpora in separate files)")
    ap.add_argument("--log", default=None,
                    help="query log path (default: queries.jsonl beside rag.db, "
                         "<stem>.queries.jsonl beside any other --db)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--exclude", default=",".join(EXCLUDE),
                   help="comma-separated path fragments to skip")
    p.add_argument("--rebuild", action="store_true",
                   help="ignore existing hashes and rebuild the whole index")
    p.add_argument("--min-chunk-chars", type=int, default=MIN_CHUNK_CHARS,
                   help="drop chunks at or under this length (default 1 since "
                        "2026-12-14; 40 was the old floor; 0 keeps every chunk)")
    p.add_argument("--include-path", action="append", metavar="PATH",
                   help="index this exact path even if its name trips the "
                        "credential filter (repeatable; logged in the run "
                        "summary and in the answers it feeds)")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=4)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--min-score", type=float, default=MIN_SCORE,
                   help="below this best-match score, refuse instead of asking the model")
    p.add_argument("--json", action="store_true",
                   help="emit one JSON object; exit 3 when refused")
    p.add_argument("--quote", action="store_true",
                   help="extractive mode: return the best passage verbatim, no generation")
    p.add_argument("--rerank", action="store_true",
                   help="reorder the top candidates with a local cross-encoder "
                        "(~8 s; better passage selection, gate unchanged)")
    p.add_argument("--no-log", action="store_true",
                   help="do not append this question to queries.jsonl")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval")
    p.add_argument("--file", default=str(Path(__file__).with_name("eval_all.tsv")))
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--quiet", action="store_true", help="summary only")
    p.set_defaults(func=cmd_eval)

    sub.add_parser("stats").set_defaults(func=cmd_stats)

    p = sub.add_parser("review")
    p.add_argument("--unlabeled", action="store_true",
                   help="only rows without a verdict yet")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("label")
    p.add_argument("index", type=int, help="row number from `review`")
    p.add_argument("verdict", choices=["good", "bad", "skip"])
    p.set_defaults(func=cmd_label)

    args = ap.parse_args()
    DB = Path(args.db)
    if args.log:
        LOG_OVERRIDE = Path(args.log)
    args.func(args)


if __name__ == "__main__":
    main()
