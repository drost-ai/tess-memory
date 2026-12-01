"""Dream records: authored background explorations, mirrored + embedded at
level='dream', searchable semantically even after sharing, and readable in full
with dream_get. Temp stores, synthetic embedder, zero network."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tess_memory import dreams, retrieval, server
from tess_memory.store import MemoryRow, MemoryStore

CHANNEL_BODY = (
    "### Structural Trade-offs\n"
    "A time-boxed nonexclusive reseller arrangement keeps Drost's brand visible "
    "and preserves direct customer handoff rights, whereas white-label OEM "
    "gives the partner distribution leverage without building Drost equity.\n\n"
    "### Open Questions\n"
    "- Does the partner commit to collected revenue milestones or only introductions?"
)
ANTICLONE_BODY = (
    "### Protecting Agent Traces\n"
    "A standard nonexclusive SaaS clause does not stop distillation on output "
    "trajectories. Carve IP misappropriation and model-training restrictions "
    "out of the general liability cap."
)


class SyntheticEmbedder:
    """Two dimensions: channel/reseller deals vs model-distillation/anti-cloning."""

    descriptor = "test:dreams:2"

    def _vector(self, text: str) -> np.ndarray:
        low = text.lower()
        c = 1.0 if any(w in low for w in ("reseller", "white-label", "distribution", "partner")) else 0.05
        a = 1.0 if any(w in low for w in ("distillation", "trajectories", "training", "synthetic-clone")) else 0.05
        return np.array([c, a], dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._vector(query)


class DreamRecordTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.db"
        self.store = MemoryStore(self.path)
        self.addCleanup(lambda: self.store.close())
        self.embedder = SyntheticEmbedder()
        from tess_memory.config import Config

        patched = mock.patch.object(retrieval, "CONFIG", Config(data_dir=Path(tmp.name)))
        patched.start()
        self.addCleanup(patched.stop)

    def session(self, session_id: str = "s-origin", project: str = "morpheus") -> None:
        self.store.upsert_session(
            id=session_id,
            project=project,
            title="Partnership brainstorm",
            summary="Discussed Kindo channel structure.",
            outcome="Open questions captured.",
            started_at="2026-11-29T20:00:00Z",
            ended_at="2026-11-29T21:00:00Z",
        )
        self.store.db.commit()

    def count(self, sql: str) -> int:
        return self.store.db.execute(sql).fetchone()[0]

    def test_dream_record_is_stored_whole_embedded_searchable_and_formatted_via_dream_get(self) -> None:
        self.session()
        saved = dreams.record_dream(
            self.store,
            self.embedder,
            ref="drost-kindo-channel-structure",
            title="Drost-Kindo Channel vs OEM Structure",
            gist="Time-boxed nonexclusive Drost-branded reseller beats white-label OEM.",
            body=CHANNEL_BODY,
            topic_origin="Dee asked how to structure a Kindo partnership without losing brand equity.",
            question="Reseller vs OEM vs JV trade-offs for Drost",
            origin_session_id="s-origin",
            dream_session_id="s-dream-1",
            importance="high",
            sources=[{"title": "SaaS Channel Guide", "url": "https://example.com/channel"}],
        )
        dreams.record_dream(
            self.store,
            self.embedder,
            ref="drost-kindo-anti-clone",
            title="Anti-Cloning & Trace Restrictions",
            gist="Bar training/distilling on Drost outputs and carve IP out of liability caps.",
            body=ANTICLONE_BODY,
            project="morpheus",
        )
        self.assertEqual((saved["project"], saved["status"], saved["embedded"]), ("morpheus", "unshared", True))

        hits = retrieval.search(self.store, self.embedder, "partner distribution deals", levels=("dream",))
        self.assertEqual(hits[0]["level"], "dream")
        self.assertEqual(hits[0]["dream_ref"], "drost-kindo-channel-structure")
        self.assertEqual(hits[0]["freshness"]["status"], "recorded_dream")
        self.assertIn("Origin session: s-origin", hits[0]["content"])
        self.assertIn("https://example.com/channel", hits[0]["content"])

        # Semantic recall even when literal words differ ("synthetic-clone" triggers vector dim 2).
        sem_hits = retrieval.search(self.store, self.embedder, "synthetic-clone protection", levels=("dream",))
        self.assertEqual(sem_hits[0]["dream_ref"], "drost-kindo-anti-clone")

        # Also surfaces in general search across all levels.
        all_hits = retrieval.search(self.store, self.embedder, "white-label OEM reseller")
        self.assertTrue(any(h["level"] == "dream" for h in all_hits))

        # Linked to origin session and readable whole via MCP dream_get.
        linked = self.store.dreams_for_session("s-origin")
        self.assertEqual([r["ref"] for r in linked], ["drost-kindo-channel-structure"])

        with mock.patch.object(server, "_get_store", return_value=self.store):
            rendered = server.dream_get("drost-kindo-channel-structure")
            missing = server.dream_get("nonexistent")
        self.assertIn("# Dream `drost-kindo-channel-structure`", rendered)
        self.assertIn(CHANNEL_BODY, rendered)
        self.assertIn("[SaaS Channel Guide](https://example.com/channel)", rendered)
        self.assertIn("No dream record 'nonexistent'", missing)

    def test_status_transition_keeps_semantic_vector_intact_without_reembedding(self) -> None:
        calls = [0]

        class CountingEmbedder(SyntheticEmbedder):
            def embed_passages(self, texts: list[str]) -> np.ndarray:
                calls[0] += 1
                return super().embed_passages(texts)

        emb = CountingEmbedder()
        dreams.record_dream(
            self.store,
            emb,
            ref="dream-1",
            title="Channel Trade-offs",
            body=CHANNEL_BODY,
            project="morpheus",
        )
        self.assertEqual(calls[0], 1)
        self.assertTrue(dreams.set_dream_status(self.store, ref="dream-1", status="shared"))
        self.assertEqual(calls[0], 1)  # zero extra embedding calls on status change
        self.assertEqual(dreams.get_dream(self.store, "dream-1")["status"], "shared")
        self.assertEqual([d["ref"] for d in dreams.list_dreams(self.store, status="unshared")], [])
        self.assertEqual([d["ref"] for d in dreams.list_dreams(self.store, status="shared")], ["dream-1"])

        # Shared dream remains semantically searchable forever.
        hits = retrieval.search(self.store, emb, "partner distribution", levels=("dream",))
        self.assertEqual(hits[0]["dream_ref"], "dream-1")

    def test_many_dreams_from_one_origin_session_are_not_capped_by_per_session_cap(self) -> None:
        self.session()
        for idx in range(8):
            dreams.record_dream(
                self.store,
                self.embedder,
                ref=f"dream-{idx}",
                title=f"Exploration {idx}",
                body=f"{CHANNEL_BODY}\nAngle {idx}.",
                origin_session_id="s-origin",
            )
        hits = retrieval.search(self.store, self.embedder, "reseller white-label", levels=("dream",), limit=20)
        self.assertEqual(len(hits), 8)

    def test_reingesting_origin_session_never_touches_dream_records(self) -> None:
        self.session()
        dreams.record_dream(
            self.store,
            self.embedder,
            ref="dream-keep",
            title="Keep Me",
            body=CHANNEL_BODY,
            origin_session_id="s-origin",
        )
        with self.store.write_transaction():
            self.store.replace_session_rows(
                "s-origin",
                [MemoryRow(level="memory", kind="fact", content="Discussed terms.", session_id="s-origin", project="morpheus")],
            )
        with self.store.write_transaction():
            self.store.delete_session_memories("s-origin")
        self.assertIsNotNone(dreams.get_dream(self.store, "dream-keep"))
        self.assertEqual(len(retrieval.search(self.store, self.embedder, "reseller", levels=("dream",))), 1)

    def test_apply_cli_and_pre_dream_migration(self) -> None:
        from tess_memory import cli

        # Test pre-dream_records schema migration.
        self.store.close()
        db = sqlite3.connect(self.path)
        db.executescript(
            "DROP INDEX idx_memories_dream; ALTER TABLE memories DROP COLUMN dream_ref; DROP TABLE dream_records;"
        )
        db.close()
        self.store = MemoryStore(self.path)

        results = dreams.apply(
            self.store,
            self.embedder,
            [
                {"op": "record", "ref": "d-1", "title": "First", "body": CHANNEL_BODY, "project": "morpheus"},
                {"op": "status", "ref": "d-1", "status": "shared"},
                {"op": "record", "ref": "bad slug", "title": "Bad", "body": "x"},
                {"op": "remove", "ref": "d-1"},
            ],
        )
        self.assertEqual([r["ok"] for r in results], [True, True, False, True])
        self.assertEqual(self.count("SELECT COUNT(*) FROM dream_records"), 0)

        # CLI apply + search.
        self.store.close()
        stdin_lines = (
            json.dumps({"op": "record", "ref": "d-cli", "title": "CLI Dream", "body": ANTICLONE_BODY, "project": "morpheus"})
            + "\n"
            + json.dumps({"op": "status", "ref": "d-cli", "status": "shared"})
            + "\n"
        )
        out = io.StringIO()
        with mock.patch.object(cli, "CONFIG", mock.Mock(db_path=self.path, ensure_dirs=lambda: None)), mock.patch(
            "tess_memory.embed.make_embedder", return_value=self.embedder
        ), mock.patch("sys.stdin", io.StringIO(stdin_lines)), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["dreams", "apply"]), 0)
        applied = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(applied[0]["embedded"], True)
        self.assertEqual(applied[1]["updated"], True)

        search_out = io.StringIO()
        with mock.patch.object(cli, "CONFIG", mock.Mock(db_path=self.path, ensure_dirs=lambda: None)), mock.patch(
            "tess_memory.embed.make_embedder", return_value=self.embedder
        ), contextlib.redirect_stdout(search_out):
            self.assertEqual(cli.main(["dreams", "search", "synthetic-clone", "--limit", "5"]), 0)
        found = [json.loads(line) for line in search_out.getvalue().splitlines()]
        self.assertEqual(found[0]["ref"], "d-cli")
        self.store = MemoryStore(self.path)


if __name__ == "__main__":
    unittest.main()
