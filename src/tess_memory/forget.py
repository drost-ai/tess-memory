"""Forget a project: take out of a store everything it learned from that project.

Ingestion only adds. A host that lets a person delete a piece of work needs the
opposite as well: afterwards no search, no profile and no digest may still know
of it, and the material must be gone from the files, not just unreachable.

What goes

- from ``memory.db`` (``MemoryStore.forget_project``): the project's sessions;
  every row made from them (chunks, memories, summaries) with its vector and its
  search entry; the project's profile; the images and dreams recorded for it; the
  record of its source files. A weekly digest that covered one of its sessions is
  removed and queued, so the next refresh writes it again from what is left.
- from ``source-cache.db``: the parsed state kept of each of its source files.
- from ``distillation-cache.db``: the model results pinned for its sessions, and
  the vectors cached for the text of its rows.

Deleting a row frees its place in the file and leaves the bytes there, and a
row that was rewritten while its session grew has left older copies behind in
the same way. So each of the three files is then written again from what is
still in it: the search index is merged, the database is vacuumed, and its
write-ahead log is folded in and emptied. After that the material is not in the
files at all. ``scrub=False`` leaves this out: it takes about as long as copying
the store, and needs that much free space while it runs. The result says whether
it was done (``scrubbed``): a reader that is in the middle of a search can hold
the log back for a moment, and calling again finishes it.

What stays

- The source files. They are the host's. While they are still under a configured
  data store the next ingestion reads them in again: remove them, or take the
  project out of the data stores, before or after forgetting it.
- The plan. It is authored, not learned, and nothing deletes it. A project that
  has plan items keeps them (the result says how many).
- Model results that no session pins. A result is pinned when its session is
  published; one that was cut short before that (the call budget ran out, a
  request failed) leaves results filed under a hash, which nothing can trace to
  a project. They are kept for the session's next attempt and go when the cache
  is next pruned. ``unpinned=True`` removes every such result in the store now:
  nothing of the forgotten project can then be left, and unfinished sessions of
  other projects pay for those requests again.
- Bookkeeping with nothing of the content in it: usage receipts name a session
  id, a phase and a hash.
- The personal autobiography, where a host uses it, has its own removal
  (``personal_registers``).

Nothing here calls a model. It runs under the ingestion lock, so it never runs
beside an ingester; ``IngestionBusy`` means one has the store, and to try again.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .config import Config
from .locks import ingestion_lock
from .model_usage import source_namespace
from .readers import content_key
from .store import MemoryStore

# Source types whose cached requests are filed under their own name; the others share the empty one.
_NAMESPACES = ("codex", "")


def forget_project(cfg: Config, store: MemoryStore, project: str, *, scrub: bool = True, unpinned: bool = False) -> dict:
    """Forget `project` in the store `cfg` describes. `store` is that store, open for writing.

    Returns counts of what was removed, and `scrubbed`. Forgetting a project the store does
    not know removes nothing and is not an error (with `scrub`, the files are still written
    again, which is how a scrub that could not finish is finished).
    """
    with ingestion_lock(cfg.data_dir):
        store.db.commit()
        found = store.forget_project(project)
        sources, contents, vectors = found.pop("sources"), found.pop("contents"), set(found.pop("vectors"))
        session_ids = {*found.pop("session_ids"), *(source["session_id"] for source in sources if source["session_id"])}
        kinds = {*_NAMESPACES, *(source["source_type"] or "" for source in sources)}
        namespaces = {source_namespace(kind, session_id) for session_id in session_ids for kind in kinds}
        descriptor = store.get_meta("embedder")
        passages = {content_key([descriptor, content]) for content in contents} if descriptor else set()
        found["readers"], readers_clean = _forget_readers(cfg.data_dir / "source-cache.db", sources, scrub)
        found["cached_requests"], found["cached_vectors"], cache_clean = _forget_cached(
            cfg.data_dir / "distillation-cache.db", namespaces, passages, vectors, scrub, unpinned)
        found["scrubbed"] = bool(scrub) and readers_clean and cache_clean
        if scrub:
            with store.lock:
                store.db.commit()
                # The index marks a deleted row and keeps its words until its segments are next merged: merge them now.
                store.db.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
                store.db.commit()
                found["scrubbed"] = _rewrite(store.db) and found["scrubbed"]
    return found


def _rewrite(db: sqlite3.Connection) -> bool:
    """Write the database again from what is in it, and empty its write-ahead log. False if that
    could not be finished now: another connection was writing, or a reader held the log back."""
    patience = db.execute("PRAGMA busy_timeout").fetchone()[0]
    try:
        db.execute("VACUUM")
        db.execute("PRAGMA busy_timeout=200")  # a reader is waited for a few seconds in all, not that long at every try
        for _ in range(8):
            busy = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if not busy or not busy[0]:
                return True
            time.sleep(0.2)
    except sqlite3.OperationalError:
        pass
    finally:
        db.execute(f"PRAGMA busy_timeout={int(patience)}")
    return False


def _forget_readers(path: Path, sources: list[dict], scrub: bool) -> tuple[int, bool]:
    """The state kept of each source file, and of the files beside it that belong to the same
    session (a session written as `<id>.json` keeps its transcript under `<id>/`)."""
    if not path.is_file():
        return 0, True
    exact = {source["path"] for source in sources}
    under = tuple({str(Path(source["path"]).with_suffix("")) + "/" for source in sources}
                  | {source["path"].rstrip("/") + "/" for source in sources})
    removed = 0
    with closing(sqlite3.connect(path, timeout=30)) as db:
        with db:
            for key, revision in db.execute("SELECT key, revision FROM readers").fetchall() if sources else ():
                try:
                    source = json.loads(revision).get("path") or ""
                except (ValueError, AttributeError):
                    continue
                if source in exact or source.startswith(under):
                    removed += db.execute("DELETE FROM readers WHERE key=?", (key,)).rowcount
        return removed, _rewrite(db) if scrub else True


def _forget_cached(path: Path, namespaces: set[str], passages: set[str], vectors: set[bytes],
                   scrub: bool, unpinned: bool) -> tuple[int, int, bool]:
    """The model results pinned for the sessions (unless another session's work pins the same
    result, word for word), and the vectors cached for the text of the rows.

    A cached vector is filed under the embedder's name and the text. The name the store recorded
    can differ from today's for the same model (a provider profile that was renamed), so the cache
    is also searched for the vectors themselves: the store and the cache keep the same bytes."""
    if not path.is_file():
        return 0, 0, True
    requests = cached = 0
    with closing(sqlite3.connect(path, timeout=30)) as db:
        with db:
            keys = set()
            for namespace in namespaces:
                keys |= {row[0] for row in db.execute("SELECT key FROM pins WHERE namespace=?", (namespace,))}
                db.execute("DELETE FROM pins WHERE namespace=?", (namespace,))
            for key in keys:
                if db.execute("SELECT 1 FROM pins WHERE key=? LIMIT 1", (key,)).fetchone() is None:
                    requests += db.execute("DELETE FROM checkpoints WHERE key=?", (key,)).rowcount
            if unpinned:
                requests += db.execute("DELETE FROM checkpoints WHERE key NOT IN (SELECT key FROM pins)").rowcount
            db.execute("DELETE FROM checkpoint_access WHERE key NOT IN (SELECT key FROM checkpoints)")
            for key in passages:
                cached += db.execute("DELETE FROM passages WHERE key=?", (key,)).rowcount
            if vectors:
                same = [key for key, vector in db.execute("SELECT key, vector FROM passages") if bytes(vector) in vectors]
                for key in same:
                    cached += db.execute("DELETE FROM passages WHERE key=?", (key,)).rowcount
        return requests, cached, _rewrite(db) if scrub else True
