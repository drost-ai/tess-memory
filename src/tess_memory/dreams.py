"""Dream records: deep first-person explorations recorded by an agent's host.

When an agent (such as Morpheus in Tess Agent) runs a background Dream Cycle
to research, think through, and synthesize topics sparked in recent chats, the
host records the full untruncated writeup here. Like a plan item or an image
record, a dream record is authored rather than derived from a session
transcript: re-ingesting a session never touches it.

Every write mirrors the record into the retrieval index (``level='dream'``,
``kind='dream'``) and embeds it with the store's configured embedding model,
so ``search_memory`` finds dream explorations semantically forever — even
after they move from ``unshared`` to ``shared`` or ``retired``. Calling
``dream_get`` returns the complete markdown writeup, provenance, and sources.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any

from .embed import Embedder
from .store import MemoryRow, MemoryStore

MAX_TITLE = 240
MAX_GIST = 400
MAX_BODY = 32_000
_INDEX_CONTENT_CAP = 16_000
MAX_SOURCES_BYTES = 32 * 1024

VALID_STATUSES = ("unshared", "shared", "retired")
VALID_IMPORTANCE = ("high", "normal", "low")
_IMPORTANCE_WEIGHT = {"high": 0.80, "normal": 0.65, "low": 0.45}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _text(value: Any, limit: int = 2_000) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text[:limit] or None


def _normalize_sources(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("sources must be a list of {title, url} objects")
    out: list[dict[str, str]] = []
    for entry in raw[:24]:
        if not isinstance(entry, dict):
            raise ValueError("each source must be an object")
        title = " ".join(str(entry.get("title") or "").split())[:200]
        url = " ".join(str(entry.get("url") or "").split())[:1_000]
        if title or url:
            out.append({"title": title, "url": url})
    if len(json.dumps(out, ensure_ascii=False).encode()) > MAX_SOURCES_BYTES:
        raise ValueError("sources is too large")
    return out


def render_for_index(record) -> str:
    """Self-contained text mirrored into FTS + vectors for one dream record.

    Intentionally excludes mutable ``status`` so transitioning a dream from
    ``unshared`` to ``shared`` or ``retired`` keeps its semantic vector valid
    without re-calling the embedding provider.
    """
    head = [f"dream {record['ref']}", record["title"]]
    if record["created_at"]:
        head.append(f"dreamt {record['created_at'][:10]}")
    lines = ["[" + " | ".join(head) + "]"]
    if record["origin_session_id"]:
        lines.append(f"Origin session: {record['origin_session_id']}")
    if record["dream_session_id"]:
        lines.append(f"Dream session: {record['dream_session_id']}")
    if record["topic_origin"]:
        lines.append(f"Spark: {record['topic_origin']}")
    if record["question"]:
        lines.append(f"Question: {record['question']}")
    if record["gist"]:
        lines.append(f"Gist: {record['gist']}")
    lines.append(record["body"])
    sources = json.loads(record["sources"] or "[]")
    if sources:
        src_lines = [
            f"- {s.get('title') or s.get('url')}: {s.get('url')}" if s.get("url") else f"- {s.get('title')}"
            for s in sources
            if isinstance(s, dict) and (s.get("title") or s.get("url"))
        ]
        if src_lines:
            lines.append("Sources:\n" + "\n".join(src_lines))
    lines.append(f"(Call dream_get('{record['ref']}') for full dream record and live status.)")
    return "\n".join(lines)[:_INDEX_CONTENT_CAP]


def _mirror(store: MemoryStore, record) -> MemoryRow:
    importance = _IMPORTANCE_WEIGHT.get(str(record["importance"] or "normal"), 0.65)
    row = MemoryRow(
        level="dream",
        kind="dream",
        content=render_for_index(record),
        importance=importance,
        project=record["project"],
        ts=record["created_at"] or record["updated_at"],
    )
    store.replace_dream_mirror(record["ref"], row)
    return row


def _embed(store: MemoryStore, embedder: Embedder | None, record, row: MemoryRow) -> bool:
    if embedder is None or not store.embedder_matches(embedder.descriptor):
        return False
    try:
        vector = embedder.embed_passages([row.content])[0]
        return store.attach_dream_embedding(record["ref"], row, vector, embedder.descriptor)
    except Exception as exc:  # noqa: BLE001 — a failed embed must not block the write
        print(
            f"[dreams] embedding failed for {record['ref']} ({exc}); keyword-only until recorded again",
            file=sys.stderr,
        )
        return False


def record_dream(
    store: MemoryStore,
    embedder: Embedder | None,
    *,
    ref: str,
    title: str,
    body: str,
    gist: str | None = None,
    project: str | None = None,
    topic_origin: str | None = None,
    question: str | None = None,
    origin_session_id: str | None = None,
    dream_session_id: str | None = None,
    importance: str | None = "normal",
    status: str | None = "unshared",
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Add or update a dream record and mirror + embed it into ``memories``."""
    ref = (ref or "").strip()
    if not ref or len(ref) > 200 or any(c.isspace() for c in ref):
        raise ValueError("ref is the dream_id slug: 1 to 200 characters, no spaces")
    clean_title = _text(title, MAX_TITLE)
    if not clean_title:
        raise ValueError("title is required")
    clean_body = (body or "").strip()[:MAX_BODY]
    if not clean_body:
        raise ValueError("body is required")
    clean_gist = _text(gist, MAX_GIST) or (" ".join(clean_body.split())[:280])
    clean_importance = str(importance or "normal").strip().lower()
    if clean_importance not in VALID_IMPORTANCE:
        raise ValueError(f"importance must be one of {', '.join(VALID_IMPORTANCE)}")
    clean_status = str(status or "unshared").strip().lower()
    if clean_status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {', '.join(VALID_STATUSES)}")
    clean_sources = _normalize_sources(sources)
    origin_sid = _text(origin_session_id, 200)
    dream_sid = _text(dream_session_id, 200)
    with store.write_transaction():
        session = (
            store.db.execute("SELECT project FROM sessions WHERE id=?", (origin_sid,)).fetchone()
            if origin_sid
            else None
        )
        filed = (session["project"] if session and session["project"] else None) or _text(project, 200)
        if filed and not store.can_write_project(filed):
            raise PermissionError(f"no access to project '{filed}'")
        store.dream_upsert(
            ref=ref,
            project=filed,
            title=clean_title,
            gist=clean_gist,
            body=clean_body,
            topic_origin=_text(topic_origin, 600),
            question=_text(question, 1_000),
            origin_session_id=origin_sid,
            dream_session_id=dream_sid,
            importance=clean_importance,
            status=clean_status,
            sources=clean_sources,
            now=_now(),
        )
        record = store.dream_get(ref)
        row = _mirror(store, record)
    embedded = _embed(store, embedder, record, row)
    return {**as_dict(record), "embedded": embedded}


def set_dream_status(store: MemoryStore, *, ref: str, status: str) -> bool:
    """Update a dream's lifecycle status while keeping its semantic mirror intact."""
    clean_ref = (ref or "").strip()
    clean_status = str(status or "").strip().lower()
    if clean_status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {', '.join(VALID_STATUSES)}")
    with store.write_transaction():
        return store.dream_set_status(clean_ref, clean_status, _now())


def remove_dream(store: MemoryStore, ref: str) -> bool:
    """Delete a dream record and its retrieval-index mirror."""
    with store.write_transaction():
        return store.dream_delete((ref or "").strip())


def get_dream(store: MemoryStore, ref: str) -> dict[str, Any] | None:
    record = store.dream_get((ref or "").strip())
    return as_dict(record) if record is not None else None


def list_dreams(
    store: MemoryStore,
    *,
    project: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    if status is not None and status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {', '.join(VALID_STATUSES)}")
    rows = store.dream_list(project=project, status=status, limit=limit)
    return [as_dict(r) for r in rows]


def as_dict(record) -> dict[str, Any]:
    keys = (
        "ref",
        "project",
        "title",
        "gist",
        "body",
        "topic_origin",
        "question",
        "origin_session_id",
        "dream_session_id",
        "importance",
        "status",
        "created_at",
        "updated_at",
    )
    return {
        **{key: record[key] for key in keys},
        "sources": json.loads(record["sources"] or "[]"),
    }


def format_dream(dream: dict[str, Any]) -> str:
    """Format one dream record in full markdown for ``dream_get``."""
    meta = [f"status: {dream['status']}", f"importance: {dream['importance']}"]
    if dream.get("project"):
        meta.append(f"project: {dream['project']}")
    if dream.get("created_at"):
        meta.append(f"dreamt: {dream['created_at'][:16]}")
    lines = [
        f"# Dream `{dream['ref']}` — {dream['title']}",
        " | ".join(meta),
    ]
    prov = []
    if dream.get("origin_session_id"):
        prov.append(f"Origin session: `{dream['origin_session_id']}`")
    if dream.get("dream_session_id"):
        prov.append(f"Dream session: `{dream['dream_session_id']}`")
    if prov:
        lines.append(" | ".join(prov))
    if dream.get("topic_origin"):
        lines.append(f"\n**Spark:** {dream['topic_origin']}")
    if dream.get("question"):
        lines.append(f"**Question explored:** {dream['question']}")
    if dream.get("gist"):
        lines.append(f"**Gist:** {dream['gist']}")
    lines.append("\n## Exploration & Findings\n" + str(dream["body"]))
    sources = dream.get("sources") or []
    if sources:
        src_lines = [
            f"- [{s['title']}]({s['url']})"
            if s.get("title") and s.get("url")
            else f"- {s.get('url') or s.get('title')}"
            for s in sources
            if isinstance(s, dict) and (s.get("title") or s.get("url"))
        ]
        if src_lines:
            lines.append("\n## Sources\n" + "\n".join(src_lines))
    return "\n".join(lines)


def apply(
    store: MemoryStore,
    embedder: Embedder | None,
    operations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply a host's dream operations in order: ``record``, ``status``, or ``remove``."""
    results: list[dict[str, Any]] = []
    for operation in operations:
        ref = operation.get("ref") if isinstance(operation, dict) else None
        try:
            if not isinstance(operation, dict) or operation.get("op") not in ("record", "status", "remove"):
                raise ValueError("op is 'record', 'status', or 'remove'")
            op = operation["op"]
            if op == "remove":
                results.append({"ref": ref, "ok": True, "removed": remove_dream(store, str(ref or ""))})
                continue
            if op == "status":
                updated = set_dream_status(
                    store,
                    ref=str(ref or ""),
                    status=str(operation.get("status") or ""),
                )
                results.append(
                    {"ref": ref, "ok": True, "updated": updated, "status": operation.get("status")}
                )
                continue
            fields = {
                key: operation.get(key)
                for key in (
                    "ref",
                    "title",
                    "body",
                    "gist",
                    "project",
                    "topic_origin",
                    "question",
                    "origin_session_id",
                    "dream_session_id",
                    "importance",
                    "status",
                    "sources",
                )
            }
            saved = record_dream(store, embedder, **fields)
            results.append(
                {
                    "ref": saved["ref"],
                    "ok": True,
                    "project": saved["project"],
                    "status": saved["status"],
                    "embedded": saved["embedded"],
                }
            )
        except (ValueError, PermissionError, TypeError) as refused:
            results.append({"ref": ref, "ok": False, "error": str(refused)})
    return results
