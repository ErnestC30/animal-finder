from functools import partial

import fakeredis
import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from animal_finder import cache
from animal_finder.agents.feature_agent import SearchFilters
from animal_finder.cache import HISTORY_MAX_RUNS, SESSION_TTL_SECONDS, RedisCache

pytestmark = pytest.mark.anyio


@pytest.fixture
def redis_cache(monkeypatch) -> RedisCache:
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        cache.redis, "Redis", partial(fakeredis.FakeAsyncRedis, server=server)
    )
    return RedisCache()


async def test_features_are_stored_under_prefixed_key(redis_cache):
    await redis_cache.store_features("abc", SearchFilters().model_dump_json())

    assert await redis_cache.client.exists("features:abc")
    assert not await redis_cache.client.exists("abc")
    assert 0 < await redis_cache.client.ttl("features:abc") <= 60 * 60


async def test_retrieve_features_reads_prefixed_key(redis_cache):
    await redis_cache.store_features("abc", SearchFilters().model_dump_json())

    assert await redis_cache.retrieve_features("abc") == SearchFilters()
    assert await redis_cache.retrieve_features("other") is None


async def test_clear_session_features_deletes_prefixed_key(redis_cache):
    await redis_cache.store_features("abc", SearchFilters().model_dump_json())
    await redis_cache.client.set("abc", "unrelated")

    await redis_cache.clear_session_features("abc")

    assert not await redis_cache.client.exists("features:abc")
    assert await redis_cache.client.exists("abc")


async def test_get_cache_returns_shared_instance_until_closed(redis_cache, monkeypatch):
    monkeypatch.setattr(cache, "_cache", None)

    first = cache.get_cache()
    assert cache.get_cache() is first

    await cache.close_cache()
    assert cache.get_cache() is not first


def _run(prompt: str, reply: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content=prompt)]),
        ModelResponse(parts=[TextPart(content=reply)]),
    ]


def _prompts(history: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in history
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


async def test_append_run_round_trips_history_in_order(redis_cache):
    await redis_cache.append_run("abc", _run("first", "one"))
    await redis_cache.append_run("abc", _run("second", "two"))

    history = await redis_cache.load_history("abc")

    assert len(history) == 4
    assert _prompts(history) == ["first", "second"]
    assert history[-1].parts[0].content == "two"
    assert await redis_cache.load_history("other") == []


async def test_append_run_keeps_only_latest_runs(redis_cache):
    for i in range(HISTORY_MAX_RUNS + 3):
        await redis_cache.append_run("abc", _run(f"p{i}", f"r{i}"))

    prompts = _prompts(await redis_cache.load_history("abc"))

    assert len(prompts) == HISTORY_MAX_RUNS
    assert prompts[0] == "p3"
    assert prompts[-1] == f"p{HISTORY_MAX_RUNS + 2}"


async def test_append_run_sets_ttl_on_history_and_features(redis_cache):
    await redis_cache.store_features("abc", SearchFilters().model_dump_json())
    await redis_cache.client.expire("features:abc", 5)

    await redis_cache.append_run("abc", _run("p", "r"))

    assert 5 < await redis_cache.client.ttl("history:abc") <= SESSION_TTL_SECONDS
    assert 5 < await redis_cache.client.ttl("features:abc") <= SESSION_TTL_SECONDS


async def test_drop_last_run_removes_only_latest_run(redis_cache):
    await redis_cache.append_run("abc", _run("first", "one"))
    await redis_cache.append_run("abc", _run("second", "two"))

    await redis_cache.drop_last_run("abc")

    assert _prompts(await redis_cache.load_history("abc")) == ["first"]


async def test_clear_session_deletes_features_and_history(redis_cache):
    await redis_cache.store_features("abc", SearchFilters().model_dump_json())
    await redis_cache.append_run("abc", _run("p", "r"))
    await redis_cache.append_run("other", _run("p", "r"))

    await redis_cache.clear_session("abc")

    assert not await redis_cache.client.exists("features:abc", "history:abc")
    assert await redis_cache.load_history("other") != []
