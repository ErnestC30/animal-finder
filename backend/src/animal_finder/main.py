import asyncio
import uuid

import logging
import logfire
from contextlib import asynccontextmanager
from collections.abc import AsyncIterable
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from fastapi import FastAPI, Depends, Cookie, Response, status
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Annotated
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from animal_finder.config import get_app_settings
from animal_finder.database import sessionmanager, get_db

from animal_finder.agents.chat_agent import initialize_chat_agent, ChatDeps
from animal_finder.cache import close_cache, get_cache
from animal_finder.embedder import get_embedder
from animal_finder.rate_limit import RateLimit
from animal_finder.tools import compact_for_history

"""
USEFUL LINKS:
https://fastapi.tiangolo.com/tutorial/server-sent-events/#sse-with-post
- fastapi implementation of POST request -> SSE response
https://developer.mozilla.org/en-US/docs/Web/API/EventSource 
- how to consume SSE response in frontend
https://pydantic.dev/docs/ai/core-concepts/output/#streamed-results
"""

load_dotenv()


logfire.configure()
logfire.instrument_httpx()
logfire.instrument_pydantic_ai()
logging.basicConfig(handlers=[logfire.LogfireLoggingHandler()], level=logging.INFO)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # before application starts
    logger.info("performing startup process...")
    sessionmanager.init()
    yield
    # after application ends
    await sessionmanager.close()
    await close_cache()


app = FastAPI(lifespan=lifespan)
logfire.instrument_fastapi(app)

if get_app_settings().trusted_proxies:
    # rewrites request.client from X-Forwarded-For, but only when the direct peer is a
    # trusted proxy, so clients can't spoof their IP to dodge the rate limit
    app.add_middleware(
        ProxyHeadersMiddleware, trusted_hosts=get_app_settings().trusted_proxies
    )

# rejects with 429 (over the limit) or 503 (Redis down) before the stream starts
chat_rate_limit = RateLimit(
    "chat",
    capacity=get_app_settings().rate_limit_capacity,
    refill_rate=get_app_settings().rate_limit_refill_rate,
)


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/health")
async def health_check():
    """
    health check for the API
    - returns 200 when the API is up and the database is reachable
    - returns 503 when the database cannot be reached
    """
    try:
        async with sessionmanager.connect() as conn:
            await conn.execute(text("SELECT 1"))
        database = "ok"
    except Exception as e:
        logfire.error("health check: database unreachable", error=str(e))
        database = "unavailable"

    healthy = database == "ok"
    return JSONResponse(
        status_code=(
            status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content={
            "status": "ok" if healthy else "degraded",
            "checks": {"api": "ok", "database": database},
        },
    )


# the cookie name is read once at import, so changing COOKIE_KEY needs a restart
SessionCookie = Annotated[str | None, Cookie(alias=get_app_settings().cookie_key)]


def get_session_id(
    response: Response,
    session_id: SessionCookie = None,
) -> str:
    """
    Returns the caller's session id, issuing a new session_id cookie if absent.

    This must be a dependency: a generator endpoint's body only runs once streaming
    starts, after FastAPI has copied the injected response's headers, so a cookie
    set inside the endpoint itself would be dropped.
    """
    if not session_id:
        session_id = str(uuid.uuid4())
        settings = get_app_settings()
        response.set_cookie(
            key=settings.cookie_key,
            value=session_id,
            httponly=settings.cookie_httponly,
            samesite=settings.cookie_samesite,
            secure=settings.cookie_secure,
        )
    return session_id


@app.post("/session/reset", status_code=status.HTTP_204_NO_CONTENT)
async def reset_session(
    response: Response,
    session_id: SessionCookie = None,
) -> None:
    """
    Ends the caller's session: drops cached search filters and message history, and
    deletes the cookie.
    The next /chat/stream request is issued a fresh session_id.
    """
    if session_id:
        try:
            await get_cache().clear_session(session_id)
        except Exception:
            # non-fatal: the cached session state also expires via TTL
            logger.exception("failed to clear session cache")

    settings = get_app_settings()
    response.delete_cookie(
        key=settings.cookie_key,
        httponly=settings.cookie_httponly,
        samesite=settings.cookie_samesite,
        secure=settings.cookie_secure,
    )


class ChatRequest(BaseModel):
    prompt: str = Field(
        min_length=get_app_settings().prompt_min_length,
        max_length=get_app_settings().prompt_max_length,
    )
    # replaces the session's last successful run instead of adding a new one
    retry: bool = False


@app.post(
    "/chat/stream",
    response_class=EventSourceResponse,
    dependencies=[Depends(chat_rate_limit)],
)
async def stream_chat(
    body: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    session_id: Annotated[str, Depends(get_session_id)],
) -> AsyncIterable[ServerSentEvent]:
    """
    main flow:
    - user gives a description of an animal they are trying to find
    - the chat agent will collect the list of features (include / exclude x feature) in json format as well as formatting
        the features into a more concise format
        - not sure if the json formatting part should be broken up as a tool call to another agent or not...
    - pass the formatted text to an embedder via tool call
    - pass the embedded vector to database to retrieve top x results, should also try to retrieve the full text of best result
        - maybe split this up into two parts (have a tool that retrieve full text for specified animal)
    - reformat this into a message showing the top animal, matching description points, and other animals that may be related

    SSE protocol (each `data` field is JSON-encoded):
    - `message` events (no `event:` line): the full reply text so far, so the client
      replaces rather than appends
    - `error` event: the run failed; data is a user-facing error string
    - `done` event: the run finished successfully; a stream that closes without
      `done` was cut short
    """
    deps = ChatDeps(db=db, embedder=get_embedder(), session_id=session_id)
    agent = initialize_chat_agent()
    cache = get_cache()

    try:
        if body.retry:
            await cache.drop_last_run(session_id)
        history = await cache.load_history(session_id)
    except Exception:
        # non-fatal: answer without earlier context rather than failing the turn
        logger.exception("failed to load chat history")
        history = []

    try:
        async with agent.run_stream(
            body.prompt, deps=deps, message_history=history
        ) as result:
            async for text in result.stream_text():
                yield ServerSentEvent(data=text)
        logger.debug("chat run messages: %s", result.all_messages())
    except asyncio.CancelledError:
        # the client disconnected (e.g. the user pressed Stop); let cancellation propagate
        logger.info("chat stream cancelled by client")
        raise
    except Exception:
        logger.exception("chat stream failed")
        yield ServerSentEvent(
            event="error", data="Something went wrong while generating a reply."
        )
        return

    # only completed runs are saved; errored or cancelled runs never reach here, so
    # their history and the feature changes staged in deps are both discarded
    try:
        await cache.append_run(
            session_id,
            compact_for_history(result.new_messages()),
            features=deps.pending_features,
            reset_features=deps.features_reset,
        )
    except Exception:
        logger.exception("failed to save chat history")

    yield ServerSentEvent(event="done", data="")
