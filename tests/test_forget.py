"""Forgetting a project: nothing learned from it is left in the store or beside it, and nothing else is touched."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from tess_memory import cli
from tess_memory.checkpoints import DistillationCheckpoints
from tess_memory.config import Config, DataStore
from tess_memory.forget import forget_project
from tess_memory.ingest import ingest
from tess_memory.locks import IngestionBusy, ingestion_lock
from tess_memory.model_usage import source_namespace
from tess_memory.principals import Principal
from tess_memory.readers import content_key
from tess_memory.source_journal import SourceJournal, SourceRevision
from tess_memory.store import MemoryRow, MemoryStore
from test_codex import append
from test_incremental_ingest import Backend

DESCRIPTOR = "test:forget:4"
# One word each, found nowhere else: what is looked for in every table and in the bytes of every file.
ALPHA, BETA = "Quillfeather", "Marrowstone"
ORCHARD, HARBOUR = "orchardgate-works", "harbourline-works"  # two projects, by names that are found nowhere else either
SHARED = DistillationCheckpoints.shared_key("model", "system", "the same request, word for word")
NOW = "2026-08-20T09:00:00+00:00"


def text_of(path: Path, *, index: bool = True) -> str:
    """Every value of every table of a database, as text (packed reader states unpacked).
    Without `index`, the tables the search index keeps for itself are left out: merging it rearranges them."""
    found = []
    with contextlib.closing(sqlite3.connect(path)) as db:
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
            if not index and table.startswith("memories_fts_"):
                continue
            for row in db.execute(f'SELECT * FROM "{table}"'):
                for value in row:
                    if isinstance(value, bytes):
                        try:
                            value = zlib.decompress(value).decode()
                        except zlib.error:
                            value = value.decode("latin-1")
                    found.append(str(value))
    return "\n".join(found).lower()


def count(path: Path, sql: str, *args) -> int:
    with contextlib.closing(sqlite3.connect(path)) as db:
        return db.execute(sql, args).fetchone()[0]


class TextEmbedder:
    """A different vector for each text, the same for the same text."""
    descriptor = DESCRIPTOR

    def embed_passages(self, texts):
        return np.asarray([np.frombuffer(hashlib.sha256(text.encode()).digest()[:16], dtype=np.uint32) % 1000
                           for text in texts], dtype=np.float32)

    def embed_query(self, query):
        return self.embed_passages([query])[0]


class ForgetProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cfg = Config(data_dir=self.root / "memory")
        self.cfg.ensure_dirs()
        self.store = MemoryStore(self.cfg.db_path)
        self.addCleanup(self.store.close)
        self.store.assert_embedder(DESCRIPTOR)
        self.journal = SourceJournal(self.cfg.data_dir / "source-cache.db")
        self.cache = DistillationCheckpoints(self.cfg.data_dir / "distillation-cache.db")
        self.cache.put(SHARED, {"summary": "the same request, word for word"})
        self.vectors = 0

    def vector(self) -> np.ndarray:
        self.vectors += 1
        return np.asarray([self.vectors, 2, 3, 4], dtype=np.float32)

    def learn(self, project: str, session_id: str, word: str, ended: str = "2026-08-12T10:01:00+00:00") -> list[int]:
        """What ingesting one session of a project leaves: in the store, and in the two caches beside it."""
        path = self.root / "sessions" / f"{session_id}.json"
        rows = [MemoryRow(level=level, kind=kind, content=f"{word} {level} of {session_id}", session_id=session_id,
                          project=project, ts=ended, vector=self.vector())
                for level, kind in (("chunk", "chunk"), ("memory", "decision"), ("session", "summary"))]
        with self.store.write_transaction():
            self.store.upsert_session(id=session_id, project=project, cwd=f"/work/{word}", title=f"{word} title",
                                      summary=f"{word} summary", outcome=f"{word} outcome", started_at=ended,
                                      ended_at=ended, n_user=1, n_assistant=1, source_path=str(path))
            ids = self.store.add_memories(rows)
            self.store.mark_file(str(path), 1.0, 10, session_id, "distilled")
            self.store.record_source(path=str(path), session_id=session_id, project=project, source_type="tess-core",
                                     signature="s", status="indexed", state={"note": word}, now=1.0, indexed=True)
            self.store.mark_aggregate_dirty("project", project)
        for file in (path, path.with_suffix("") / "full-transcript-with-tools.jsonl"):
            self.journal._save(f"reader of {file}", SourceRevision(
                path=str(file), device=1, inode=1, offset=0, digest="", observed_size=0, mtime_ns=0, ctime_ns=0),
                {"text": f"{word} as it was read"})
        namespace = source_namespace("tess-core", session_id)
        own = DistillationCheckpoints.key(namespace, "model", "system", f"{word} prompt of {session_id}")
        self.cache.put(own, {"summary": f"{word} as the model summed it up"})
        self.cache.pin(namespace, {own, SHARED})
        # Two vectors cached under the store's name for its embedder, one under another name for the same model.
        self.cache.save_passages([(content_key([DESCRIPTOR, row.content]), row.vector.tobytes()) for row in rows[:2]]
                                 + [(content_key(["another:forget:4", rows[2].content]), rows[2].vector.tobytes())])
        return ids

    def aggregate(self, level: str, content: str, *, project: str | None = None, ts: str | None = None) -> None:
        with self.store.write_transaction():
            self.store.add_memories([MemoryRow(level=level, kind=level, content=content, project=project, ts=ts, vector=self.vector())])

    def left(self, project: str) -> list[tuple]:
        return [tuple(row) for row in self.store.db.execute(
            "SELECT m.id, m.level, m.content, e.vector FROM memories m LEFT JOIN embeddings e ON e.memory_id=m.id "
            "WHERE m.project=? ORDER BY m.id", (project,))]

    def test_nothing_of_the_project_is_left_and_the_rest_is_as_it_was(self):
        self.learn("alpha", "a1", ALPHA)
        self.learn("alpha", "a2", ALPHA, ended="2026-08-19T10:01:00+00:00")
        self.learn("beta", "b1", BETA)
        self.aggregate("project", f"{ALPHA} profile", project="alpha")
        self.aggregate("project", f"{BETA} profile", project="beta")
        self.aggregate("digest", f"{ALPHA} and {BETA} in one week", ts="2026-08-10")
        self.aggregate("digest", f"{ALPHA} alone the week after", ts="2026-08-17")
        self.aggregate("digest", "A week neither worked in", ts="2026-08-03")
        with self.store.write_transaction():
            self.store.ensure_project("alpha", owner="sam")
            self.store.ensure_project("beta", owner="sam")
            for week in ("2026-08-10", "2026-08-17", "2026-08-03"):  # all three digests are up to date
                self.store.mark_aggregate_dirty("digest", week)
                self.store.acknowledge_aggregate("digest", week, 1, 1.0)
            self.store.db.execute("INSERT INTO visibility_events(ts, actor, target, visibility, detail) VALUES(?,?,?,?,?)",
                                  (NOW, "sam", "session:a1", "team", "3 rows"))
        self.cache.put("unfinished", {"summary": "a result no published session holds"})
        beta = self.left("beta")

        result = forget_project(self.cfg, self.store, "alpha")

        self.assertEqual({key: result[key] for key in ("sessions", "memories", "digests", "digest_weeks", "plan_items_kept")},
                         {"sessions": 2, "memories": 7, "digests": 2, "digest_weeks": ["2026-08-10", "2026-08-17"], "plan_items_kept": 0})
        self.assertEqual((result["readers"], result["cached_requests"], result["cached_vectors"]), (4, 2, 6))
        self.assertTrue(result["scrubbed"])
        # No table of any of the three files says the word, and no file has it in its bytes.
        for name in ("memory.db", "source-cache.db", "distillation-cache.db"):
            self.assertNotIn(ALPHA.lower(), text_of(self.cfg.data_dir / name), name)
            self.assertNotIn("alpha", text_of(self.cfg.data_dir / name), name)
        files = {file.name: file.read_bytes().lower() for file in self.cfg.data_dir.iterdir() if file.is_file()}
        for name, data in files.items():
            self.assertNotIn(ALPHA.lower().encode(), data, name)
        self.assertIn(BETA.lower().encode(), files["memory.db"])  # the same look does find what is there
        # Search no longer knows it, by word or by vector.
        self.assertEqual(self.store.fts_search(ALPHA), {})
        self.assertEqual(self.store.semantic_candidates(np.asarray([1, 2, 3, 4], dtype=np.float32), limit=9, project="alpha"), {})
        self.assertEqual(self.store.sessions_for_project("alpha"), [])
        self.assertIsNone(self.store.get_profile("alpha"))
        self.assertNotIn("alpha", {row["project"] for row in self.store.list_projects()})
        # The other project is as it was: rows, vectors, sessions, profile, bookkeeping, caches.
        self.assertEqual(self.left("beta"), beta)
        self.assertEqual(len(self.store.fts_search(BETA)), 4)
        self.assertEqual([row["id"] for row in self.store.sessions_for_project("beta")], ["b1"])
        self.assertEqual(self.store.source_progress(str(self.root / "sessions" / "b1.json"))["status"], "indexed")
        self.assertEqual(count(self.cfg.db_path, "SELECT COUNT(*) FROM projects WHERE key='beta'"), 1)
        self.assertEqual(count(self.cfg.data_dir / "source-cache.db", "SELECT COUNT(*) FROM readers"), 2)
        cached = self.cfg.data_dir / "distillation-cache.db"
        self.assertEqual(count(cached, "SELECT COUNT(*) FROM passages"), 3)
        self.assertEqual(count(cached, "SELECT COUNT(*) FROM pins"), 2)
        # A result another session holds as well is kept, and so is one that nothing can trace.
        self.assertIsNotNone(self.cache.get(SHARED))
        self.assertIsNotNone(self.cache.get("unfinished"))
        # The weeks it worked in have no digest and are queued; the week it did not is untouched.
        self.assertEqual([row["ts"] for row in self.store.get_digests()], ["2026-08-03"])
        pending = {(row["level"], row["scope"]) for row in self.store.pending_aggregates(float("inf"))}
        self.assertEqual(pending, {("digest", "2026-08-10"), ("digest", "2026-08-17"), ("project", "beta")})

    def test_results_no_session_holds_go_when_asked(self):
        self.learn("alpha", "a1", ALPHA)
        self.learn("beta", "b1", BETA)
        self.cache.put("unfinished", {"summary": f"{ALPHA}, from a session that was cut short"})
        result = forget_project(self.cfg, self.store, "alpha", unpinned=True)
        self.assertEqual(result["cached_requests"], 2)
        self.assertIsNone(self.cache.get("unfinished"))
        self.assertIsNotNone(self.cache.get(SHARED))  # the other project's session holds it
        self.assertNotIn(ALPHA.lower(), text_of(self.cfg.data_dir / "distillation-cache.db"))
        self.assertIn(BETA.lower(), text_of(self.cfg.data_dir / "distillation-cache.db"))

    def test_the_plan_is_authored_and_stays(self):
        self.learn("alpha", "a1", ALPHA)
        with self.store.write_transaction():
            item = self.store.plan_insert(project="alpha", kind="task", title="Order the long-lead valves", body="Authored.",
                                          parent_id=None, priority=0, tags=[], now=NOW)
            self.store.replace_plan_mirror(item, MemoryRow(level="plan", kind="task", content="Order the long-lead valves",
                                                           project="alpha", vector=self.vector()))
            self.store.ensure_project("alpha", owner="sam")
        result = forget_project(self.cfg, self.store, "alpha")
        self.assertEqual((result["sessions"], result["memories"], result["plan_items_kept"]), (1, 3, 1))
        self.assertEqual(self.store.plan_get(item)["title"], "Order the long-lead valves")
        self.assertEqual(len(self.store.fts_search("valves", project="alpha")), 1)
        self.assertEqual(self.store.fts_search(ALPHA), {})
        self.assertEqual(count(self.cfg.db_path, "SELECT COUNT(*) FROM projects WHERE key='alpha'"), 1)

    def test_images_and_dreams_recorded_for_it_go(self):
        self.learn("alpha", "a1", ALPHA)
        self.learn("beta", "b1", BETA)
        with self.store.write_transaction():
            for project, session_id, word in (("alpha", "a1", ALPHA), ("beta", "b1", BETA)):
                self.store.image_upsert(ref=f"image-{project}", project=project, session_id=session_id, path=f"/images/{word}.png",
                                        name=f"{word}.png", description=f"{word} drawing", sent_at=NOW, taken_at=None, facts={}, now=NOW)
                self.store.replace_image_mirror(f"image-{project}", MemoryRow(
                    level="image", kind="image", content=f"{word} drawing", project=project, session_id=session_id, vector=self.vector()))
                self.store.dream_upsert(ref=f"dream-{project}", project=project, title=f"{word} idea", gist=f"{word} gist",
                                        body=f"{word} body", topic_origin=None, question=None, origin_session_id=session_id,
                                        dream_session_id=None, importance="medium", status="new", sources=[], now=NOW)
                self.store.replace_dream_mirror(f"dream-{project}", MemoryRow(
                    level="dream", kind="dream", content=f"{word} idea", project=project, vector=self.vector()))
        result = forget_project(self.cfg, self.store, "alpha")
        self.assertEqual((result["images"], result["dreams"], result["memories"]), (1, 1, 5))
        self.assertIsNone(self.store.image_get("image-alpha"))
        self.assertIsNone(self.store.dream_get("dream-alpha"))
        self.assertIsNotNone(self.store.image_get("image-beta"))
        self.assertIsNotNone(self.store.dream_get("dream-beta"))
        self.assertNotIn(ALPHA.lower(), text_of(self.cfg.db_path))

    def test_a_search_is_not_served_vectors_cached_before_the_forgetting(self):
        self.learn("alpha", "a1", ALPHA)
        query = np.asarray([1, 2, 3, 4], dtype=np.float32)
        self.assertEqual(len(self.store.semantic_candidates(query, limit=9, project="alpha")), 3)
        forget_project(self.cfg, self.store, "alpha")
        self.assertEqual(self.store.semantic_candidates(query, limit=9, project="alpha"), {})
        # The key is used again, and its rows have changed exactly as often as the forgotten ones had.
        self.vectors = 50
        ids = self.learn("alpha", "a9", "Newcomer")
        self.assertEqual(set(self.store.semantic_candidates(query, limit=9, project="alpha")), set(ids))
        scores = self.store.semantic_candidates(query, limit=9, project="alpha")
        self.assertAlmostEqual(scores[ids[0]], float(np.dot([51, 2, 3, 4], query)))

    def test_an_ingester_at_work_is_not_disturbed(self):
        self.learn("alpha", "a1", ALPHA)
        with ingestion_lock(self.cfg.data_dir), self.assertRaises(IngestionBusy):
            forget_project(self.cfg, self.store, "alpha")
        self.assertEqual(len(self.store.fts_search(ALPHA)), 3)
        self.assertEqual(forget_project(self.cfg, self.store, "alpha")["sessions"], 1)

    def test_only_the_owner_of_the_store_may(self):
        self.learn("alpha", "a1", ALPHA)
        store = MemoryStore(self.cfg.db_path, principal=Principal("sam"))
        self.addCleanup(store.close)
        with self.assertRaises(PermissionError):
            forget_project(self.cfg, store, "alpha")
        self.assertEqual(len(self.store.fts_search(ALPHA)), 3)

    def test_a_project_the_store_does_not_know_removes_nothing(self):
        self.learn("beta", "b1", BETA)
        before = text_of(self.cfg.db_path, index=False)
        result = forget_project(self.cfg, self.store, "alpha")
        self.assertEqual({value for key, value in result.items() if key not in ("project", "digest_weeks", "scrubbed")}, {0})
        self.assertEqual(text_of(self.cfg.db_path, index=False), before)
        self.assertEqual(len(self.store.fts_search(BETA)), 3)
        with self.assertRaises(ValueError):
            forget_project(self.cfg, self.store, " ")

    def test_the_command_goes_ahead_only_on_yes(self):
        self.learn("alpha", "a1", ALPHA)
        self.learn("beta", "b1", BETA)
        with mock.patch.object(cli, "CONFIG", self.cfg):
            with contextlib.redirect_stderr(io.StringIO()) as said:
                self.assertEqual(cli.main(["forget", "alpha"]), 2)
            self.assertIn("--yes", said.getvalue())
            self.assertEqual(len(self.store.fts_search(ALPHA)), 3)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(cli.main(["forget", "alpha", "--yes"]), 0)
        self.assertEqual((json.loads(printed.getvalue())["sessions"], json.loads(printed.getvalue())["scrubbed"]), (1, True))
        self.assertEqual(self.store.fts_search(ALPHA), {})
        self.assertEqual(len(self.store.fts_search(BETA)), 3)


class ForgetAfterIngestionTests(unittest.TestCase):
    """With Tess Memory's own ingestion on both sides: what it wrote is what is removed, and it can go on from there."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.sources = {project: self.session(project, word) for project, word in ((ORCHARD, ALPHA), (HARBOUR, BETA))}
        self.cfg = Config(data_stores=list(self.sources.values()), data_dir=self.root / "memory", incremental_ingestion=True,
                          segment_chars=3000, segment_overlap=0, llm_workers=2, segment_workers=2, min_session_chars=0)
        self.store = MemoryStore(self.cfg.db_path)
        self.addCleanup(self.store.close)
        self.backend = Backend()

    def session(self, project: str, word: str) -> DataStore:
        """A Tess Core session of one task, in that task's own folder."""
        home = self.root / project / "sessions"
        home.mkdir(parents=True)
        (home / f"{project}-1.json").write_text(json.dumps({"id": f"{project}-1", "cwd": f"/work/{project}"}))
        body = home / f"{project}-1" / "full-transcript-with-tools.jsonl"
        body.parent.mkdir()
        body.write_text("")
        for index, (role, content) in enumerate([("user", f"Size the {word} pump. " * 8), ("assistant", f"The {word} pump is sized. " * 8)]):
            append(body, {"type": "message", "message_index": index, "role": role, "content": content})
        return DataStore(project, home, type="tess-core", project=project)

    def run_ingest(self):
        return ingest(self.cfg, self.store, TextEmbedder(), self.backend, refresh_aggregates=False)

    def more(self, project: str, word: str) -> None:
        """The session goes on: what ingestion kept of it is written again, and the old copy is left in the file."""
        body = self.sources[project].path / f"{project}-1" / "full-transcript-with-tools.jsonl"
        for index, (role, content) in enumerate([("user", f"Now the {word} motor. " * 8), ("assistant", f"The {word} motor is sized. " * 8)], 2):
            append(body, {"type": "message", "message_index": index, "role": role, "content": content})

    def traces(self, *words: str) -> dict[str, list[str]]:
        """Which of the words are still in which file of the store, in a table or anywhere in its bytes."""
        found = {}
        for file in sorted(self.cfg.data_dir.iterdir()):
            if file.is_file():
                data = file.read_bytes().lower()
                tables = text_of(file) if file.suffix == ".db" else ""
                left = [word for word in words if word.lower().encode() in data or word.lower() in tables]
                if left:
                    found[file.name] = left
        return found

    def test_what_ingestion_wrote_is_removed_and_ingestion_goes_on(self):
        self.assertEqual(self.run_ingest().distilled, 2)
        for project, word in ((ORCHARD, ALPHA), (HARBOUR, BETA)):
            self.more(project, word)
        self.assertEqual(self.run_ingest().distilled, 2)
        self.assertEqual(len(self.store.sessions_for_project(ORCHARD)), 1)
        self.assertTrue(self.store.fts_search(ALPHA))
        calls = len(self.backend.calls)

        # The task is gone from the host: its folder is no longer a source.
        self.cfg.data_stores = [self.sources[HARBOUR]]
        result = forget_project(self.cfg, self.store, ORCHARD)
        self.assertEqual((result["sessions"], result["readers"], result["scrubbed"]), (1, 2, True))
        self.assertGreater(result["cached_requests"], 0)
        self.assertGreater(result["cached_vectors"], 0)
        # Not its words, not its name, not the id of its session: in no table and nowhere in the bytes of any file.
        self.assertEqual(self.traces(ALPHA, ORCHARD, f"{ORCHARD}-1"), {})
        self.assertEqual(set(self.traces(BETA, HARBOUR)), {"memory.db", "source-cache.db", "distillation-cache.db"})
        self.assertTrue(self.store.fts_search(BETA))

        # Ingestion finds nothing new, reads nothing again, and asks the model nothing.
        again = self.run_ingest()
        self.assertEqual((again.distilled, again.model_calls, again.errors), (0, 0, 0))
        self.assertEqual(len(self.backend.calls), calls)
        self.assertEqual(self.store.sessions_for_project(ORCHARD), [])
        self.assertEqual(self.traces(ALPHA, ORCHARD), {})

    def test_without_the_scrub_the_rows_are_gone_and_the_bytes_are_not(self):
        self.assertEqual(self.run_ingest().distilled, 2)
        self.more(ORCHARD, ALPHA)
        self.assertEqual(self.run_ingest().distilled, 1)
        self.cfg.data_stores = [self.sources[HARBOUR]]
        result = forget_project(self.cfg, self.store, ORCHARD, scrub=False)
        self.assertEqual((result["sessions"], result["scrubbed"]), (1, False))
        self.assertEqual(self.store.fts_search(ALPHA), {})
        self.assertEqual(self.store.sessions_for_project(ORCHARD), [])
        self.assertIn("memory.db", self.traces(ALPHA, ORCHARD))  # which is what the scrub is for
        # Asking again, with it, finishes the work: there is nothing more to delete, and the files are written again.
        result = forget_project(self.cfg, self.store, ORCHARD)
        self.assertEqual((result["sessions"], result["scrubbed"]), (0, True))
        self.assertEqual(self.traces(ALPHA, ORCHARD), {})

    def test_a_reader_in_the_middle_of_a_search_delays_the_scrub_and_no_more(self):
        self.assertEqual(self.run_ingest().distilled, 2)
        self.cfg.data_stores = [self.sources[HARBOUR]]
        reader = MemoryStore(self.cfg.db_path, readonly=True)
        self.addCleanup(reader.close)
        with reader.read_snapshot():  # it holds the state it began with until it is done
            self.assertTrue(reader.fts_search(ALPHA))
            with mock.patch("tess_memory.forget.time.sleep"):
                result = forget_project(self.cfg, self.store, ORCHARD)
            self.assertEqual((result["sessions"], result["scrubbed"]), (1, False))
            self.assertEqual(self.store.fts_search(ALPHA), {})  # forgotten all the same
        self.assertEqual(reader.fts_search(ALPHA), {})
        self.assertTrue(forget_project(self.cfg, self.store, ORCHARD)["scrubbed"])
        self.assertEqual(self.traces(ALPHA, ORCHARD), {})

    def test_a_source_that_is_still_configured_is_read_in_again(self):
        self.assertEqual(self.run_ingest().distilled, 2)
        calls = len(self.backend.calls)
        forget_project(self.cfg, self.store, ORCHARD)
        self.assertEqual(self.store.sessions_for_project(ORCHARD), [])
        again = self.run_ingest()
        # Nothing was kept of it, so it is new: read, and paid for, as the first time.
        self.assertEqual((again.distilled, again.request_cache_hits), (1, 0))
        self.assertGreater(len(self.backend.calls), calls)
        self.assertEqual(len(self.store.sessions_for_project(ORCHARD)), 1)


if __name__ == "__main__":
    unittest.main()
