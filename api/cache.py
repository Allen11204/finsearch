"""Redis cache for reranked results and RAG answers.

If Redis isn't reachable the API still works, it just computes every time.
"""
import hashlib
import json

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from config import INDEX_NAME, LLM_MODEL, REDIS_HOST, REDIS_PORT, RERANK_MODEL, get_client
from rag.answer import SYSTEM_PROMPT

TTL_SECONDS = 7 * 24 * 60 * 60

# Short timeouts and no retries: a missing Redis must not slow requests down
client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    socket_connect_timeout=0.3,
    socket_timeout=1,
    retry=Retry(NoBackoff(), 0),
)
opensearch = get_client()


def data_version():
    # Changes when the index is rebuilt or passages are added, so old results aren't served
    row = opensearch.cat.indices(index=INDEX_NAME, params={"h": "uuid,docs.count", "format": "json"})[0]
    return f'{row["uuid"]}:{row["docs.count"]}'


def make_key(method, query, params):
    # method + normalized query + filters (README), plus everything else that changes the result
    parts = {
        "query": " ".join(query.lower().split()),
        "params": params,
        "data": data_version(),
        "models": [RERANK_MODEL, LLM_MODEL],
        "prompt": SYSTEM_PROMPT,
    }
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
    return f"finsearch:{method}:{digest}"


def fetch(method, query, compute, **params):
    """Return (value, status). status: HIT, MISS, or OFF (Redis unreachable)."""
    key = make_key(method, query, params)
    try:
        stored = client.get(key)
    except redis.RedisError:
        return compute(), "OFF"
    if stored is not None:
        return json.loads(stored), "HIT"

    value = compute()   # errors propagate, so failures are never cached
    try:
        client.set(key, json.dumps(value), ex=TTL_SECONDS)
    except redis.RedisError:
        pass
    return value, "MISS"
