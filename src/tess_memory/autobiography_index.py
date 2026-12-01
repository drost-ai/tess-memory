"""Recoverable lexical + optional semantic vector projection for AutobiographyStore."""
from __future__ import annotations

import re
import sqlite3
import sys
import time

import numpy as np

from .autobiography import PersonalError
from .store import vector_space

_EMBED_TEXT_CAP = 16_000
_SEMANTIC_FLOOR = 0.20


def _render_for_embedding(segment: str, title: str, body: str) -> str:
    return f"[{segment}] {title}\n{body}"[:_EMBED_TEXT_CAP]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm) if norm > 1e-9 else arr


def _norm_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def index_record(store, record_id):
    revision = None
    active_payload = None
    try:
        with store.transaction():
            record = store._get(record_id)
            revision = record['revision']
            store.db.execute('DELETE FROM autobio_search WHERE record_id=?', (record_id,))
            if record['state'] == 'active':
                store.db.execute(
                    'INSERT INTO autobio_search(record_id,body) VALUES(?,?)',
                    (record_id, record['title'] + '\n' + record['body']),
                )
                active_payload = (record['segment'], record['title'], record['body'])
            else:
                store.db.execute('DELETE FROM autobio_embeddings WHERE record_id=?', (record_id,))
            store.db.execute('INSERT OR REPLACE INTO autobio_index_state VALUES(?,?)', (record_id, revision))
            store.db.execute('DELETE FROM autobio_index_errors WHERE record_id=?', (record_id,))
    except (sqlite3.Error, PersonalError) as exc:
        if revision is not None:
            try:
                with store.transaction():
                    head = store._head(record_id)
                    if head['revision'] == revision:
                        old = store.db.execute(
                            'SELECT attempts FROM autobio_index_errors WHERE record_id=? AND revision=?',
                            (record_id, revision),
                        ).fetchone()
                        attempts = (old[0] if old else 0) + 1
                        store.db.execute(
                            'INSERT OR REPLACE INTO autobio_index_errors VALUES(?,?,?,?,?,?)',
                            (
                                record_id,
                                revision,
                                attempts,
                                type(exc).__name__,
                                store.clock() + min(86400, 300 * 2 ** min(attempts, 8)),
                                store.clock(),
                            ),
                        )
            except (sqlite3.Error, PersonalError):
                pass
        return False

    if active_payload is not None:
        emb = store._resolve_embedder()
        if emb is not None:
            try:
                text = _render_for_embedding(*active_payload)
                vec = _l2_normalize(emb.embed_passages([text])[0])
                space = vector_space(emb.descriptor)
                with store.transaction():
                    cur = store.db.execute(
                        'SELECT revision, state FROM autobio_records WHERE id=?',
                        (record_id,),
                    ).fetchone()
                    if cur is not None and cur['revision'] == revision and cur['state'] == 'active':
                        store.db.execute(
                            'INSERT OR REPLACE INTO autobio_embeddings(record_id, revision, space, vector) VALUES(?,?,?,?)',
                            (record_id, revision, space, vec.tobytes()),
                        )
            except Exception as exc:  # noqa: BLE001 — never fail authored/FTS indexing on embedding error
                print(f"[autobiography] embedding skipped for {record_id} ({exc})", file=sys.stderr)
    return True


def embed_records(store, embedder, *, record_ids: list[str] | None = None, batch_size: int = 32) -> dict:
    """Batch-embed active personal records missing a current vector for ``embedder``."""
    p = store.principal
    space = vector_space(embedder.descriptor)
    with store.snapshot():
        params: list = [space, p.owner, p.agent, p.audience]
        id_clause = ''
        if record_ids:
            clean_ids = [str(rid).strip() for rid in record_ids if str(rid).strip()]
            if not clean_ids:
                return {'embedded': 0, 'total_active': 0, 'space': space}
            id_clause = f" AND r.id IN ({','.join('?' for _ in clean_ids)})"
            params.extend(clean_ids)
        total_active = store.db.execute(
            "SELECT COUNT(*) FROM autobio_records r WHERE r.owner=? AND r.agent=? AND r.audience=? AND r.state='active'",
            (p.owner, p.agent, p.audience),
        ).fetchone()[0]
        rows = store.db.execute(
            "SELECT r.id, r.revision, r.segment, r.title, rev.body "
            "FROM autobio_records r "
            "JOIN autobio_revisions rev ON rev.record_id=r.id AND rev.revision=r.revision "
            "LEFT JOIN autobio_embeddings e ON e.record_id=r.id AND e.revision=r.revision AND e.space=? "
            f"WHERE r.owner=? AND r.agent=? AND r.audience=? AND r.state='active' AND e.record_id IS NULL{id_clause} "
            "ORDER BY r.updated DESC, r.id",
            params,
        ).fetchall()

    pending = [dict(r) for r in rows]
    embedded = 0
    step = max(1, int(batch_size))
    for offset in range(0, len(pending), step):
        batch = pending[offset : offset + step]
        texts = [_render_for_embedding(item['segment'], item['title'], item['body']) for item in batch]
        vectors = embedder.embed_passages(texts)
        with store.transaction():
            for item, raw_vec in zip(batch, vectors, strict=True):
                cur = store.db.execute(
                    'SELECT revision, state FROM autobio_records WHERE id=?',
                    (item['id'],),
                ).fetchone()
                if cur is None or cur['revision'] != item['revision'] or cur['state'] != 'active':
                    continue
                vec = _l2_normalize(raw_vec)
                store.db.execute(
                    'INSERT OR REPLACE INTO autobio_embeddings(record_id, revision, space, vector) VALUES(?,?,?,?)',
                    (item['id'], item['revision'], space, vec.tobytes()),
                )
                embedded += 1
    return {'embedded': embedded, 'pending_seen': len(pending), 'total_active': total_active, 'space': space}


def search_records(store, query, *, segment=None, limit=12):
    tokens = re.findall(r'\w+', str(query), flags=re.UNICODE)[:16]
    capped_limit = max(1, min(int(limit), 50))
    if not tokens and not str(query or '').strip():
        return {'records': [], 'mode': 'lexical', 'index': index_status(store)}

    p = store.principal
    audience_sql, aud_args = p.audience_sql('r')
    bm25_scores: dict[str, float] = {}
    if tokens:
        expression = ' OR '.join('"' + t + '"' for t in tokens)
        with store.transaction(write=False):
            rows = store.db.execute(
                f'''SELECT r.id, f.rank AS rank FROM autobio_search f
                    JOIN autobio_records r ON r.id=f.record_id
                    JOIN autobio_index_state i ON i.record_id=r.id AND i.revision=r.revision
                    WHERE autobio_search MATCH ? AND r.owner=? AND r.agent=? AND {audience_sql} AND r.state='active'
                    AND (? IS NULL OR r.segment=?) ORDER BY rank, r.id LIMIT ?''',
                (expression, p.owner, p.agent, *aud_args, segment, segment, max(capped_limit * 3, 36)),
            ).fetchall()
            bm25_scores = {r['id']: -float(r['rank']) for r in rows}

    sem_scores: dict[str, float] = {}
    used_vectors = False
    emb = store._resolve_embedder()
    if emb is not None and str(query or '').strip():
        space = vector_space(emb.descriptor)
        with store.transaction(write=False):
            vec_rows = store.db.execute(
                f'''SELECT r.id, e.vector FROM autobio_embeddings e
                    JOIN autobio_records r ON r.id=e.record_id AND r.revision=e.revision
                    WHERE e.space=? AND r.owner=? AND r.agent=? AND {audience_sql} AND r.state='active'
                    AND (? IS NULL OR r.segment=?)''',
                (space, p.owner, p.agent, *aud_args, segment, segment),
            ).fetchall()
        if vec_rows:
            try:
                qv = _l2_normalize(emb.embed_query(str(query)))
                ids = [r['id'] for r in vec_rows]
                mat = np.vstack([np.frombuffer(r['vector'], dtype=np.float32) for r in vec_rows])
                if mat.shape[1] == qv.shape[0]:
                    used_vectors = True
                    sims = mat @ qv
                    order = np.argsort(-sims)[: max(capped_limit * 3, 36)]
                    for idx in order:
                        rid = ids[int(idx)]
                        sim = float(sims[int(idx)])
                        if sim >= _SEMANTIC_FLOOR or rid in bm25_scores:
                            sem_scores[rid] = sim
            except Exception as exc:  # noqa: BLE001 — degrade cleanly to lexical hits
                print(f"[autobiography] semantic query failed ({exc}); falling back to lexical", file=sys.stderr)

    pool = set(bm25_scores) | set(sem_scores)
    mode = 'hybrid' if used_vectors else 'lexical'
    if not pool:
        return {'records': [], 'mode': mode, 'index': index_status(store)}

    if sem_scores and bm25_scores:
        sem_n = _norm_scores(sem_scores)
        bm25_n = _norm_scores(bm25_scores)
        ranked = sorted(
            pool,
            key=lambda rid: (-(0.65 * sem_n.get(rid, 0.0) + 0.35 * bm25_n.get(rid, 0.0)), rid),
        )[:capped_limit]
    elif sem_scores:
        ranked = sorted(sem_scores, key=lambda rid: (-sem_scores[rid], rid))[:capped_limit]
    else:
        ranked = sorted(bm25_scores, key=lambda rid: (-bm25_scores[rid], rid))[:capped_limit]

    with store.transaction(write=False):
        return {
            'records': [store._get(rid) for rid in ranked],
            'mode': mode,
            'index': index_status(store),
        }


def index_status(store, *, limit=20):
    p = store.principal
    with store.snapshot():
        rows = store.db.execute(
            '''SELECT r.id AS record_id,r.revision,i.revision AS indexed_revision,
            e.error,e.attempts,e.retry_after FROM autobio_records r
            LEFT JOIN autobio_index_state i ON i.record_id=r.id
            LEFT JOIN autobio_index_errors e ON e.record_id=r.id AND e.revision=r.revision
            WHERE r.owner=? AND r.agent=? AND r.audience=? AND (i.revision IS NULL OR i.revision!=r.revision OR (r.state='active' AND NOT EXISTS(SELECT 1 FROM autobio_search f WHERE f.record_id=r.id)))
            ORDER BY r.updated,r.id LIMIT ?''',
            (p.owner, p.agent, p.audience, max(1, min(int(limit), 100))),
        ).fetchall()
        count = store.db.execute(
            '''SELECT COUNT(*) FROM autobio_records r LEFT JOIN autobio_index_state i ON i.record_id=r.id
            WHERE r.owner=? AND r.agent=? AND r.audience=? AND (i.revision IS NULL OR i.revision!=r.revision OR (r.state='active' AND NOT EXISTS(SELECT 1 FROM autobio_search f WHERE f.record_id=r.id)))''',
            (p.owner, p.agent, p.audience),
        ).fetchone()[0]
        return {
            'state': 'pending' if count else 'current',
            'pending_count': count,
            'pending': [dict(r) for r in rows],
            'repair': 'automatic bounded maintenance or operator repair-index; exact reads remain available',
        }


def repair_index(store, *, limit=16, retry_now=False, max_seconds=2):
    store.principal.require('operator', 'extractor', 'dream')
    if retry_now:
        store.principal.require('operator')
    deadline = time.monotonic() + min(10, max(.01, float(max_seconds)))
    p = store.principal
    with store.snapshot():
        rows = store.db.execute(
            '''SELECT r.id FROM autobio_records r LEFT JOIN autobio_index_state i ON i.record_id=r.id
            LEFT JOIN autobio_index_errors e ON e.record_id=r.id AND e.revision=r.revision
            WHERE r.owner=? AND r.agent=? AND r.audience=? AND (i.revision IS NULL OR i.revision!=r.revision OR (r.state='active' AND NOT EXISTS(SELECT 1 FROM autobio_search f WHERE f.record_id=r.id)))
            AND (? OR e.retry_after IS NULL OR e.retry_after<=?) ORDER BY COALESCE(e.updated,0),r.updated,r.id LIMIT ?''',
            (p.owner, p.agent, p.audience, bool(retry_now), store.clock(), max(1, min(int(limit), 100))),
        ).fetchall()
    attempted = repaired = 0
    for row in rows:
        if time.monotonic() >= deadline:
            break
        attempted += 1
        repaired += bool(index_record(store, row[0]))
    return {'attempted': attempted, 'repaired': repaired, 'index': index_status(store), 'model_calls': 0}
