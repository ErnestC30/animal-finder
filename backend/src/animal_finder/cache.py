from dataclasses import dataclass

import redis.asyncio as redis
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from animal_finder.agents.feature_agent import SearchFilters

# how long per-session state (features, history) lives after its last write
SESSION_TTL_SECONDS = 60 * 60
# number of most recent agent runs kept in a session's message history
HISTORY_MAX_RUNS = 20


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: float
    retry_after: float


class RedisCache:
    FEATURES_PREFIX = "features:"
    HISTORY_PREFIX = "history:"

    def __init__(self, host="localhost", port=6379):
        self.client = redis.Redis(host=host, port=port)
        self._token_bucket = self.client.register_script(TOKEN_BUCKET_LUA)

    def _features_key(self, session_id: str) -> str:
        return f"{self.FEATURES_PREFIX}{session_id}"

    def _history_key(self, session_id: str) -> str:
        return f"{self.HISTORY_PREFIX}{session_id}"

    async def clear_session_features(self, session_id: str):
        await self.client.delete(self._features_key(session_id))

    async def clear_session(self, session_id: str):
        """Deletes all state for the session: cached features and message history."""
        await self.client.delete(
            self._features_key(session_id), self._history_key(session_id)
        )

    async def load_history(self, session_id: str) -> list[ModelMessage]:
        """Returns the session's message history, oldest run first."""
        runs = await self.client.lrange(self._history_key(session_id), 0, -1)
        return [
            message
            for run in runs
            for message in ModelMessagesTypeAdapter.validate_json(run)
        ]

    async def append_run(
        self,
        session_id: str,
        messages: list[ModelMessage],
        features: SearchFilters | None = None,
        reset_features: bool = False,
    ):
        """
        Appends one agent run's messages to the session's history and commits the
        feature changes the run made, in a single transaction.

        - `features`: replaces the session's stored features
        - `reset_features` (with no `features`): deletes the stored features
        - neither: keeps the stored features and refreshes their TTL so the history
          and features keys expire together

        Each list element holds a whole run, so trimming to HISTORY_MAX_RUNS never
        separates a tool call from its result.
        """
        history_key = self._history_key(session_id)
        features_key = self._features_key(session_id)
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.rpush(history_key, ModelMessagesTypeAdapter.dump_json(messages))
            pipe.ltrim(history_key, -HISTORY_MAX_RUNS, -1)
            pipe.expire(history_key, SESSION_TTL_SECONDS)
            if features is not None:
                pipe.set(
                    features_key, features.model_dump_json(), ex=SESSION_TTL_SECONDS
                )
            elif reset_features:
                pipe.delete(features_key)
            else:
                pipe.expire(features_key, SESSION_TTL_SECONDS)
            await pipe.execute()

    async def drop_last_run(self, session_id: str):
        """Removes the most recent run, e.g. before retrying it."""
        await self.client.rpop(self._history_key(session_id))

    async def retrieve_features(self, session_id: str) -> SearchFilters | None:
        features = await self.client.get(self._features_key(session_id))

        if features:
            return SearchFilters.model_validate_json(features)

    async def store_features(self, session_id: str, serialized_features: str):
        await self.client.set(
            self._features_key(session_id),
            serialized_features,
            ex=SESSION_TTL_SECONDS,
        )

    async def consume_token(
        self, key: str, capacity: int, refill_rate: float, cost: int = 1
    ) -> RateLimitResult:
        """
        Takes `cost` tokens from the bucket at `key` if it has enough.
        Raises redis.RedisError if Redis is unreachable.
        """
        allowed, remaining, retry_after = await self._token_bucket(
            keys=[key], args=[capacity, refill_rate, cost]
        )
        return RateLimitResult(
            allowed=bool(allowed),
            remaining=float(remaining),
            retry_after=float(retry_after),
        )

    async def aclose(self):
        await self.client.aclose()


_cache: RedisCache | None = None


def get_cache() -> RedisCache:
    global _cache
    if _cache is None:
        _cache = RedisCache()
    return _cache


async def close_cache():
    global _cache
    if _cache is not None:
        await _cache.aclose()
        _cache = None


# Token bucket, run atomically in Redis so concurrent requests can't both spend the
# same token. The bucket is a hash of `tokens` (float) and `ts` (last update, seconds).
# KEYS[1] = bucket key; ARGV = capacity, refill rate (tokens/sec), cost.
# Returns {allowed (0/1), remaining tokens, seconds until `cost` tokens are available}.
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])

-- use the Redis clock so every API worker agrees on the time
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000

local bucket = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(bucket[1]) or capacity
local ts = tonumber(bucket[2]) or now

tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)

local allowed = 0
local retry_after = 0
if tokens >= cost then
    tokens = tokens - cost
    allowed = 1
else
    retry_after = (cost - tokens) / rate
end

redis.call('HSET', key, 'tokens', tostring(tokens), 'ts', tostring(now))
-- an idle bucket refills completely in capacity/rate seconds, so it can be dropped after that
redis.call('EXPIRE', key, math.ceil(capacity / rate) * 2)

-- tostring: Redis truncates Lua numbers to integers in replies
return {allowed, tostring(tokens), tostring(retry_after)}
"""
