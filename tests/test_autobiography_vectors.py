"""Hybrid semantic + FTS5 search on AutobiographyStore with strict audience isolation."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from mcp.server.mcpserver import MCPServer

from tess_memory import cli
from tess_memory.autobiography import AutobiographyStore, PersonalPrincipal
from tess_memory.autobiography_config import PersonalConfig
from tess_memory.autobiography_index import embed_records
from tess_memory.autobiography_server import register_personal_tools
from tess_memory.config import Config


class SyntheticPersonalEmbedder:
    """Three semantic dimensions: ADHD/stimulants, surgery/recovery, and partnerships."""

    descriptor = "test:autobio:3"

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        adhd = 1.0 if any(w in low for w in ("adhd", "stimulant", "vyvanse", "adderall", "focus-med")) else 0.0
        surg = 1.0 if any(w in low for w in ("sinus", "surgery", "codeine", "post-op")) else 0.0
        deal = 1.0 if any(w in low for w in ("kindo", "reseller", "partnership")) else 0.0
        if adhd == 0.0 and surg == 0.0 and deal == 0.0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([adhd, surg, deal], dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class AutobiographyVectorTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_path = self.root / "memory.db"
        self.emb = SyntheticPersonalEmbedder()
        self.principal = PersonalPrincipal("dee", "morpheus", role="author", session_id="s-1")

    def test_semantic_search_finds_vyvanse_record_from_adhd_query_with_zero_shared_words(self) -> None:
        store = AutobiographyStore(self.db_path, self.principal, embedder=self.emb)
        self.addCleanup(store.close)

        vyvanse_id = store.update(
            expected_revision=0,
            segment="Experiences",
            title="Morning Vyvanse vs Adderall comparison",
            body="Dee noted smooth morning focus on Vyvanse compared with sharper afternoon drop-off on Adderall.",
            reason="Record medication experience.",
            idempotency_key="med-1",
        )["edits"][0]["record_id"]
        store.update(
            expected_revision=0,
            segment="Experiences",
            title="Sinus post-op day 20",
            body="Stopped codeine with clear head.",
            reason="Post-op milestone.",
            idempotency_key="surg-1",
        )

        # Zero shared words ("ADHD stimulant history" shares 0 tokens with "Vyvanse" / "Adderall")!
        res = store.search("ADHD stimulant history")
        self.assertEqual(res["mode"], "hybrid")
        self.assertEqual([r["id"] for r in res["records"]], [vyvanse_id])

        # Nonsense query with 0 semantic similarity and 0 lexical overlap returns empty!
        empty = store.search("quantum banana submarine")
        self.assertEqual(empty["records"], [])

    def test_audience_isolation_lifecycle_retirement_and_erasure_remove_vectors(self) -> None:
        op_principal = PersonalPrincipal("dee", "morpheus", role="operator", session_id="op-1")
        store = AutobiographyStore(self.db_path, op_principal, embedder=self.emb)
        self.addCleanup(store.close)

        rid = store.update(
            expected_revision=0,
            segment="Experiences",
            title="Vyvanse dosage note",
            body="Private Vyvanse history.",
            reason="Authored.",
            idempotency_key="priv-1",
        )["edits"][0]["record_id"]

        # Another audience must NEVER see owner's vector hits!
        guest = AutobiographyStore(
            self.db_path,
            replace(op_principal, audience="guest", role="reader"),
            embedder=self.emb,
        )
        self.addCleanup(guest.close)
        self.assertEqual(guest.search("ADHD stimulant")["records"], [])

        # Transitioning to outdated removes the vector and hides from semantic search.
        store.transition(rid, expected_revision=1, state="outdated", reason="Superseded", idempotency_key="out-1")
        self.assertEqual(store.search("ADHD stimulant")["records"], [])
        self.assertEqual(store.db.execute("SELECT COUNT(*) FROM autobio_embeddings").fetchone()[0], 0)

        # Re-create and test operator erase.
        rid2 = store.update(
            expected_revision=0,
            segment="Experiences",
            title="Adderall afternoon note",
            body="Afternoon stimulant note.",
            reason="Authored.",
            idempotency_key="priv-2",
        )["edits"][0]["record_id"]
        self.assertEqual(len(store.search("ADHD")["records"]), 1)
        store.erase(rid2, expected_revision=1)
        self.assertEqual(store.search("ADHD")["records"], [])
        self.assertEqual(store.db.execute("SELECT COUNT(*) FROM autobio_embeddings").fetchone()[0], 0)

    def test_batch_backfill_and_cli_autobio_embed_for_preexisting_lexical_records(self) -> None:
        # 1. Create records WITHOUT an embedder (simulating pre-existing ~160 records in memory.db)
        lexical_store = AutobiographyStore(self.db_path, self.principal)
        rid = lexical_store.update(
            expected_revision=0,
            segment="Experiences",
            title="Vyvanse switch",
            body="Switched from Adderall to Vyvanse last spring.",
            reason="Historical record.",
            idempotency_key="hist-1",
        )["edits"][0]["record_id"]
        self.assertEqual(lexical_store.search("ADHD stimulant")["records"], [])
        lexical_store.close()

        # 2. Run CLI `tess-memory autobio-embed`
        cfg = Config(
            data_dir=self.root,
            personal=PersonalConfig(enabled=True, owner="dee", agent="morpheus"),
        )
        out = io.StringIO()
        with mock.patch.object(cli, "CONFIG", cfg), mock.patch(
            "tess_memory.embed.make_embedder", return_value=self.emb
        ), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["autobio-embed"]), 0)
        stats = json.loads(out.getvalue())
        self.assertEqual((stats["ok"], stats["embedded"], stats["total_active"]), (True, 1, 1))

        # 3. Verify MCP autobiography_search now finds it semantically!
        service = MCPServer("personal-test")
        get_store = register_personal_tools(service, cfg, principal=self.principal, embedder=self.emb)
        self.addCleanup(lambda: get_store().close())
        tools = {t.name: t for t in service._tool_manager.list_tools()}
        mcp_res = tools["autobiography_search"].fn(query="ADHD medication history")
        self.assertTrue(mcp_res["ok"])
        self.assertEqual(mcp_res["result"]["mode"], "hybrid")
        self.assertEqual(mcp_res["result"]["records"][0]["id"], rid)

        # Re-running embed_records is a 0-work idempotent no-op when all revisions are current.
        again = embed_records(get_store(), self.emb)
        self.assertEqual(again["embedded"], 0)


if __name__ == "__main__":
    unittest.main()
