"""Semantic cache on plain Redis (used when REDIS_URL is set).

Each entry is a hash holding the query embedding (float32 bytes) and the
answer. Lookup is a linear scan over a small capped set of recent entries,
which is fine up to a few thousand entries and avoids needing RediSearch.
If this ever needs to scale, swap in an HNSW index; the interface stays the same.
"""
import hashlib
import json
import time
from typing import Optional

import numpy as np
import redis

from .cache_scope import collection_of, scope_for
from .config import settings

_r = redis.Redis.from_url(settings.redis_url)

INDEX_KEY = "semcache:index"
MAX_ENTRIES = 2000


def _key(scope: str, q: str) -> str:
    h = hashlib.sha1(f"{scope}|{q}".encode()).hexdigest()
    return f"semcache:{h}"


def lookup(qvec: np.ndarray, strategy: str, mode: str, tenant: str | None = None,
           collection: str = "scifact", version: str = "") -> Optional[dict]:
    keys = _r.zrevrange(INDEX_KEY, 0, MAX_ENTRIES - 1)
    if not keys:
        return None

    pipe = _r.pipeline()
    for k in keys:
        pipe.hmget(k, "vec", "scope")
    rows = pipe.execute()

    scope = scope_for(strategy, mode, tenant, collection, version).encode()
    best, best_key = -1.0, None
    for k, (raw, sc) in zip(keys, rows, strict=True):
        if raw is None or sc != scope:
            continue  # expired, another tenant or another retrieval config
        v = np.frombuffer(raw, dtype=np.float32)
        sim = float(np.dot(qvec, v))  # both L2-normalised
        if sim > best:
            best, best_key = sim, k

    if best_key is None or best < settings.cache_threshold:
        return None

    payload = _r.hget(best_key, "payload")
    if payload is None:
        return None
    out = json.loads(payload)
    out["cache_similarity"] = round(best, 4)
    return out


def store(query: str, qvec: np.ndarray, strategy: str, mode: str, payload: dict,
          tenant: str | None = None, collection: str = "scifact", version: str = "") -> None:
    scope = scope_for(strategy, mode, tenant, collection, version)
    key = _key(scope, query)
    pipe = _r.pipeline()
    pipe.hset(
        key,
        mapping={
            "vec": qvec.astype(np.float32).tobytes(),
            "scope": scope,
            "payload": json.dumps(payload),
        },
    )
    pipe.expire(key, settings.cache_ttl_seconds)
    pipe.zadd(INDEX_KEY, {key: time.time()})
    pipe.zremrangebyrank(INDEX_KEY, 0, -(MAX_ENTRIES + 1))
    pipe.execute()


def clear() -> int:
    keys = _r.zrange(INDEX_KEY, 0, -1)
    if keys:
        _r.delete(*keys)
    _r.delete(INDEX_KEY)
    return len(keys)


def clear_collection(collection: str) -> int:
    keys = _r.zrange(INDEX_KEY, 0, -1)
    pipe = _r.pipeline()
    for k in keys:
        pipe.hget(k, "scope")
    scopes = pipe.execute()
    stale = [k for k, sc in zip(keys, scopes, strict=True) if sc and collection_of(sc.decode()) == collection]
    if stale:
        _r.delete(*stale)
        _r.zrem(INDEX_KEY, *stale)
    return len(stale)


def client() -> redis.Redis:
    """Shared connection, also used by the rate limiter."""
    return _r
