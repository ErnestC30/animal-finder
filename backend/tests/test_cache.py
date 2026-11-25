from functools import partial

import fakeredis
import pytest

from animal_finder import cache
from animal_finder.agents.feature_agent import SearchFilters
from animal_finder.cache import RedisCache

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
