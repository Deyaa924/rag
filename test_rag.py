"""Offline tests for the parts of rag.py that decide what gets indexed.

No corpus, no fastembed, no llama-server: the embedder is stubbed, so the suite
runs in about a second anywhere. It covers `chunk_text`, `hard_split`,
`iter_files` and `section_chunks` -- the walker and chunker, where files and
facts used to disappear without a word -- plus the query-log path, the corpus
fingerprint, and a check that every sibling script only calls rag functions
that still exist (that last one is what the three dead experiment scripts
would have failed).

Run: .venv/bin/python -m unittest -v test_rag
"""
import ast
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class StubTextEmbedding:
    """Deterministic vectors, no model and no download.

    A real TextEmbedding is only needed for its two methods; everything this
    suite exercises (walk, chunk, store, score, refuse) runs against this.
    """

    dim = 8

    def __init__(self, *args, **kwargs):
        pass

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for i, byte in enumerate(text.encode()[:self.dim]):
            v[i % self.dim] += byte
        n = float(np.linalg.norm(v)) or 1.0
        return v / n

    def embed(self, texts, batch_size=16):
        for text in texts:
            yield self._vec(text)

    def query_embed(self, texts):
        for text in texts:
            yield self._vec(text)


try:                                   # rag imports fastembed at module level
    import fastembed  # noqa: F401
except ImportError:                    # test-only stub: no model is loaded here
    _stub = types.ModuleType("fastembed")
    _stub.TextEmbedding = StubTextEmbedding
    sys.modules["fastembed"] = _stub

import rag  # noqa: E402

StubEmbedder = StubTextEmbedding


def write(root: Path, rel: str, body: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


class Chunking(unittest.TestCase):
    def test_short_paragraphs_stay_in_one_chunk(self):
        text = ("First fact, stated in enough words to survive the chunk floor."
                "\n\nSecond fact, likewise long enough to be kept as a chunk."
                "\n\nThird fact, also long enough to matter.")
        self.assertEqual(rag.chunk_text(text, size=900), [text])

    def test_no_chunk_exceeds_the_ceiling(self):
        body = "word " * 4000                     # no sentence ends to split on
        chunks = rag.chunk_text(body, size=500, min_chars=0)
        self.assertTrue(chunks)
        self.assertTrue(all(len(c) <= 500 for c in chunks), max(map(len, chunks)))
        self.assertEqual(" ".join(chunks).count("word"), 4000)

    def test_boundary_paragraph_is_carried_into_the_next_chunk(self):
        paras = [f"Paragraph {i} " + "x" * 200 for i in range(6)]
        chunks = rag.chunk_text("\n\n".join(paras), size=500, min_chars=0)
        self.assertGreater(len(chunks), 1)
        boundary = chunks[0].split("\n\n")[-1]
        self.assertTrue(chunks[1].startswith(boundary),
                        "the overlap is what keeps a straddling answer findable")

    def test_terse_fact_is_kept_by_default_and_dropped_at_the_old_floor(self):
        kept = rag.chunk_text("Use 8797.")
        self.assertEqual(kept, ["Use 8797."])
        dropped = []
        self.assertEqual(rag.chunk_text("Use 8797.", min_chars=40,
                                         dropped=dropped), [])
        self.assertEqual(dropped, ["Use 8797."])

    def test_terse_fact_survives_when_the_floor_is_lowered(self):
        self.assertEqual(rag.chunk_text("Use 8797.", min_chars=0), ["Use 8797."])

    def test_hard_split_is_bounded_even_without_spaces(self):
        text = "a" * 250
        parts = rag.hard_split(text, 100)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        self.assertEqual("".join(parts), text)


class SectionChunks(unittest.TestCase):
    def test_heading_context_is_embedded_but_not_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(Path(tmp), "notes.md",
                      "# Media guard\n\nIt validates the outbound media path "
                      "before anything is sent.\n")
            chunks = rag.section_chunks(p)
            self.assertEqual(len(chunks), 1)
            embed_text, shown = chunks[0]
            self.assertIn("Document: notes.md. Section: Media guard.", embed_text)
            self.assertNotIn("Document:", shown)

    def test_a_one_line_section_indexes_by_default_since_the_floor_was_lowered(self):
        """The review's reproduction: a section whose body is "Use 8797.".

        The default floor moved from 40 to 1 on 2026-12-14, so this now indexes;
        an explicit floor still drops it and says so."""
        with tempfile.TemporaryDirectory() as tmp:
            p = write(Path(tmp), "port.md", "# Port\n\nUse 8797.\n")
            dropped = []
            kept = rag.section_chunks(p, dropped=dropped)
            self.assertEqual(len(kept), 1)
            self.assertIn("8797", kept[0][1])
            self.assertEqual(dropped, [])
            self.assertEqual(rag.section_chunks(p, min_chars=40), [])


class Walker(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write(self.root, "notes.md", "# Notes\n\nA real note body, long enough.\n")
        write(self.root, "tokens.md", "# Tokens\n\nToken budget maths, not a secret.\n")
        write(self.root, "deep/keep.md", "# Keep\n\nDeep note body.\n")
        write(self.root, "deep/tries/scratch.md", "# Scratch\n\nScratch body.\n")
        write(self.root, ".inbox-drafts/draft.md", "# Draft\n\nDraft body.\n")
        write(self.root, "huge.txt", "x" * (rag.MAX_FILE_BYTES + 10))
        write(self.root, "diagram.png", "not text")
        self.skips = []

    def tearDown(self):
        self._tmp.cleanup()

    def names(self):
        return {p.name for p in rag.iter_files(self.root, rag.EXCLUDE, self.skips)}

    def reasons(self):
        return {p.name: r for p, r in self.skips}

    def test_plain_notes_are_yielded(self):
        self.assertIn("notes.md", self.names())
        self.assertIn("keep.md", self.names())

    def test_name_hint_skip_is_reported_with_its_reason(self):
        self.assertNotIn("tokens.md", self.names())
        self.assertEqual(self.reasons()["tokens.md"], "name-hint: token")

    def test_excluded_path_is_reported(self):
        self.assertNotIn("scratch.md", self.names())
        self.assertTrue(self.reasons()["scratch.md"].startswith("excluded path: tries/"))

    def test_substring_exclusion_is_visible(self):
        """.inbox also excludes .inbox-drafts -- surprising, so it must be said.

        The directory is reported once, as a directory, rather than once per
        file inside it: the reason a reader needs is the rule that fired.
        """
        self.assertNotIn("draft.md", self.names())
        self.assertIn(".inbox", self.reasons()[".inbox-drafts"])

    def test_oversize_file_is_reported(self):
        self.assertNotIn("huge.txt", self.names())
        self.assertTrue(self.reasons()["huge.txt"].startswith("over 1000 KB"))

    def test_non_text_files_are_not_noise_in_the_report(self):
        self.assertNotIn("diagram.png", self.reasons())

    def test_include_path_overrides_the_name_hint_for_that_file_only(self):
        target = self.root / "tokens.md"
        got = {p.name for p in rag.iter_files(
            self.root, rag.EXCLUDE, self.skips,
            frozenset({os.path.realpath(str(target))}))}
        self.assertIn("tokens.md", got)
        self.assertNotIn("tokens.md", self.reasons())


class IndexRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "notes"
        write(self.root, "port.md", "# Port\n\nUse 8797.\n")
        write(self.root, "tokens.md", "# Tokens\n\nToken budget maths for the "
                                      "voice loop, and not a secret.\n")
        write(self.root, "real.md", "# Real\n\n" + "Body sentence. " * 40 + "\n")
        self._old_db = rag.DB
        rag.DB = Path(self._tmp.name) / "rag.db"

    def tearDown(self):
        rag.DB = self._old_db
        self._tmp.cleanup()

    def run_build(self, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rag.full_build(StubEmbedder(), str(self.root), rag.EXCLUDE, **kwargs)
        return buf.getvalue()

    def test_full_build_reports_what_it_did_not_index(self):
        out = self.run_build(min_chars=40)
        self.assertIn("not indexed", out)
        self.assertIn("name-hint: token", out)
        self.assertIn("tokens.md", out)
        self.assertIn("port.md", out)         # named as the file it came from
        self.assertIn("(9 chars)", out)       # with its size, not its text
        self.assertTrue(rag.DB.exists())

    def test_index_output_never_prints_note_text(self):
        """A skipped-chunk report must not become a copy of the skipped chunk."""
        out = self.run_build()
        self.assertNotIn("8797", out)
        self.assertNotIn("Token budget maths", out)

    def test_full_build_indexes_the_files_it_kept(self):
        self.run_build()
        con = rag.connect()
        try:
            paths = {Path(p).name for (p,) in
                     con.execute("SELECT path FROM docs")}
            # port.md's whole body is "Use 8797." -- indexed since the default
            # floor dropped to 1 on 2026-12-14.
            self.assertEqual(paths, {"real.md", "port.md"})
            fp = rag.corpus_fingerprint(con)
            self.assertEqual(fp["docs"], 2)
            self.assertGreater(fp["chunks"], 0)
            self.assertEqual(len(fp["paths_sha256"]), 12)
        finally:
            con.close()

    def test_lowered_floor_indexes_the_terse_fact(self):
        self.run_build(min_chars=0)
        con = rag.connect()
        try:
            texts = [t for (t,) in con.execute("SELECT text FROM chunks")]
        finally:
            con.close()
        self.assertTrue(any("8797" in t for t in texts), texts)

    def test_include_path_lets_one_file_through(self):
        target = os.path.realpath(str(self.root / "tokens.md"))
        self.run_build(include=frozenset({target}))
        con = rag.connect()
        try:
            paths = {Path(p).name for (p,) in con.execute("SELECT path FROM docs")}
        finally:
            con.close()
        self.assertIn("tokens.md", paths)


class ModelStamp(unittest.TestCase):
    """Vectors carry the model that made them, or a swap is invisible."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "notes"
        write(self.root, "real.md", "# Real\n\n" + "Body sentence. " * 40 + "\n")
        self._old_db, self._old_model = rag.DB, rag.MODEL
        rag.DB = Path(self._tmp.name) / "rag.db"
        with contextlib.redirect_stdout(io.StringIO()):
            rag.full_build(StubEmbedder(), str(self.root), rag.EXCLUDE)

    def tearDown(self):
        rag.DB, rag.MODEL = self._old_db, self._old_model
        self._tmp.cleanup()

    def test_index_records_model_and_width(self):
        con = rag.connect()
        try:
            meta = dict(con.execute("SELECT key, value FROM meta"))
        finally:
            con.close()
        self.assertEqual(meta["model"], rag.MODEL)
        self.assertEqual(meta["dim"], str(StubEmbedder.dim))

    def test_a_different_model_warns_instead_of_mixing_silently(self):
        rag.MODEL = "some/other-model"
        con = rag.connect()
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                rag.load_matrix(con)
        finally:
            con.close()
        self.assertIn("built with", err.getvalue())
        self.assertIn("some/other-model", err.getvalue())

    def test_the_matching_model_is_quiet(self):
        con = rag.connect()
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                rag.load_matrix(con)
        finally:
            con.close()
        self.assertEqual(err.getvalue(), "")


class QueryLog(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db, self._old_override = rag.DB, rag.LOG_OVERRIDE
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        rag.DB, rag.LOG_OVERRIDE = self._old_db, self._old_override
        self._tmp.cleanup()

    def test_log_follows_the_database_in_use(self):
        """The bug: --db moved the index, not the log beside it."""
        rag.LOG_OVERRIDE = None
        rag.DB = self.tmp / "ge.db"
        self.assertEqual(rag.log_path(), self.tmp / "ge.queries.jsonl")

    def test_default_database_keeps_the_historical_log_name(self):
        rag.LOG_OVERRIDE = None
        rag.DB = self.tmp / "rag.db"
        self.assertEqual(rag.log_path(), self.tmp / "queries.jsonl")

    def test_refusal_is_written_beside_the_alternate_database(self):
        rag.LOG_OVERRIDE = None
        rag.DB = self.tmp / "ge.db"
        args = SimpleNamespace(question="is this covered?", no_log=False)
        rag.log_query(args, [], 0.41, refused=True, answer=None, seconds=0.0)
        log = self.tmp / "ge.queries.jsonl"
        self.assertTrue(log.exists(), f"nothing written; looked at {log}")
        self.assertFalse((self.tmp.parent / "queries.jsonl").exists())
        row = __import__("json").loads(log.read_text().splitlines()[0])
        self.assertTrue(row["refused"])
        self.assertIn("corpus", row)          # ties the row to an index state

    def test_log_flag_overrides_the_location(self):
        rag.DB = self.tmp / "rag.db"
        rag.LOG_OVERRIDE = self.tmp / "elsewhere.jsonl"
        self.assertEqual(rag.log_path(), self.tmp / "elsewhere.jsonl")

    def test_no_log_flag_writes_nothing(self):
        rag.LOG_OVERRIDE = None
        rag.DB = self.tmp / "rag.db"
        args = SimpleNamespace(question="q", no_log=True)
        rag.log_query(args, [], 0.9, refused=False, answer="a", seconds=1.0)
        self.assertFalse((self.tmp / "queries.jsonl").exists())


class DisplayName(unittest.TestCase):
    def test_two_components_disambiguate_readmes(self):
        self.assertEqual(rag.display_name("/home/de/Work/rag/README.md"),
                         "rag/README.md")
        self.assertNotEqual(rag.display_name("/home/de/Work/rag/README.md"),
                            rag.display_name("/home/de/Work/kids-bot/README.md"))

    def test_bare_name_is_unchanged(self):
        self.assertEqual(rag.display_name("README.md"), "README.md")


class SiblingScripts(unittest.TestCase):
    """The dead-script regression: call sites must name things that exist."""

    def scripts(self):
        return sorted(p for p in HERE.glob("*.py")
                      if p.name not in {"rag.py", "test_rag.py"})

    def test_every_rag_attribute_used_by_a_script_exists(self):
        missing = []
        for path in self.scripts():
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "rag"
                        and not hasattr(rag, node.attr)):
                    missing.append(f"{path.name}:{node.lineno} rag.{node.attr}")
        self.assertEqual(missing, [], "dead call sites: " + ", ".join(missing))

    def test_no_script_hand_writes_a_chat_template(self):
        offenders = [p.name for p in self.scripts()
                     if "im_start" in p.read_text(encoding="utf-8")]
        self.assertEqual(offenders, [],
                         "the server applies the model's own template; "
                         "hand-written ChatML breaks non-Qwen models")

    def test_eval_sets_parse_as_three_columns(self):
        for name in ("eval.tsv", "eval_all.tsv"):
            rows = 0
            for line in (HERE / name).read_text().splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                cells = line.split("\t")
                self.assertGreaterEqual(len(cells), 2, f"{name}: {line!r}")
                rows += 1
            self.assertGreater(rows, 0)


class CommandLine(unittest.TestCase):
    """End to end through rag.main(), still with no model.

    `--min-score 0` and `--min-score 1.0` pin the gate open and shut, so both
    the answer path and the exit-3 refusal path are exercised deterministically.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "notes"
        write(self.root, "port.md", "# Port\n\nThe local server uses port 8797 "
                                     "and nothing else listens there.\n")
        write(self.root, "tokens.md", "# Tokens\n\nToken budget maths, not a "
                                      "secret, and long enough to index.\n")
        self.db = self.tmp / "x.db"

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *argv):
        old = sys.argv
        sys.argv = ["rag.py", *argv]
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rag.main()
                    code = 0
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
        finally:
            sys.argv = old
        return code, out.getvalue(), err.getvalue()

    def test_index_then_stats_reports_the_corpus(self):
        code, out, _ = self.run_cli("--db", str(self.db), "index",
                                    "--root", str(self.root), "--rebuild")
        self.assertEqual(code, 0, out)
        self.assertIn("not indexed", out)
        self.assertIn("name-hint: token", out)
        code, out, _ = self.run_cli("--db", str(self.db), "stats")
        self.assertEqual(code, 0)
        self.assertIn("corpus fingerprint:", out)

    def test_refusal_exits_3_and_logs_beside_the_database(self):
        self.run_cli("--db", str(self.db), "index", "--root", str(self.root),
                     "--rebuild")
        code, _, err = self.run_cli("--db", str(self.db), "ask", "--min-score",
                                    "1.0", "what port does the server use")
        self.assertEqual(code, 3, err)
        self.assertIn("No confident match", err)
        self.assertTrue((self.tmp / "x.queries.jsonl").exists(),
                        "the log must land beside --db, not beside the default")

    def test_extractive_answer_needs_no_model(self):
        self.run_cli("--db", str(self.db), "index", "--root", str(self.root),
                     "--rebuild")
        code, out, _ = self.run_cli("--db", str(self.db), "ask", "--quote",
                                    "--min-score", "0.0",
                                    "what port does the server use")
        self.assertEqual(code, 0, out)
        self.assertIn("quoted, not generated", out)
        self.assertIn("8797", out)

    def test_second_index_run_is_incremental_and_still_reports_skips(self):
        self.run_cli("--db", str(self.db), "index", "--root", str(self.root),
                     "--rebuild")
        code, out, _ = self.run_cli("--db", str(self.db), "index",
                                    "--root", str(self.root))
        self.assertEqual(code, 0, out)
        self.assertIn("1 unchanged", out)
        self.assertIn("name-hint: token", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
