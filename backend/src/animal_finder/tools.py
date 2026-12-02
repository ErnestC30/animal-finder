import logging
from dataclasses import replace
from typing import Any, Literal

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_core import to_jsonable_python
from sqlalchemy import select
from pydantic import BaseModel, Field


from animal_finder.agents.feature_agent import (
    initialize_features_agent,
    FeaturesOutput,
    SearchFilters,
)
from animal_finder.agents.rerank_agent import initialize_rerank_agent
from animal_finder.cache import get_cache
from animal_finder.models import Animal
from animal_finder.agents.dependencies import ChatDeps

"""
might want to seperate tools into their own files
"""

logger = logging.getLogger(__name__)

# Number of candidates pulled from the vector search and passed to the reranker
CANDIDATE_POOL = 12
# Number of animals returned after reranking (best match + 5 related)
RERANK_TOP_K = 6
# Minimum rerank score (0-10) an animal needs to be returned after reranking
RERANK_SCORE_THRESHOLD = 7
# Maximum number of partial name matches considered by lookup_animal
LOOKUP_MATCH_LIMIT = 5


class AnimalData(BaseModel):
    id: int
    name: str
    text: str
    distance: float
    rerank_score: float | None = None
    rerank_reason: str | None = None

    def __repr__(self) -> str:
        truncated_text = self.text[:40] + "..." if len(self.text) > 40 else self.text

        return (
            f"AnimalData(id={self.id!r}, "
            f"name={self.name!r}, "
            f"text={truncated_text!r}, "
            f"distance={self.distance!r}, "
            f"rerank_score={self.rerank_score!r}, "
            f"rerank_reason={self.rerank_reason!r})"
        )


def _build_rerank_prompt(
    query: str, filters: SearchFilters | None, candidates: list[AnimalData]
) -> str:
    """Build the reranker prompt. Candidate text is passed in full, without truncation."""
    filters = filters or SearchFilters()
    candidate_lines = "\n\n".join(
        f"id: {animal.id} | name: {animal.name} | text: {animal.text}"
        for animal in candidates
    )

    return (
        f"Search query: {query}\n\n"
        f"Included features: {filters.include}\n"
        f"Excluded features: {filters.exclude}\n\n"
        f"Candidates:\n{candidate_lines}"
    )


async def _rerank_animals(
    query: str,
    filters: SearchFilters | None,
    candidates: list[AnimalData],
    score_threshold: float = RERANK_SCORE_THRESHOLD,
) -> list[AnimalData]:
    """
    Rerank retrieved candidates with the rerank agent, drop any without a score or
    scored below score_threshold, and return the top RERANK_TOP_K.
    Falls back to the unfiltered distance ordering (top RERANK_TOP_K) if reranking
    fails or returns no valid ids.
    """
    if not candidates:
        return []
    fallback = candidates[:RERANK_TOP_K]

    try:
        agent = initialize_rerank_agent()
        result = await agent.run(_build_rerank_prompt(query, filters, candidates))
    except Exception:
        logger.exception("reranking failed, falling back to distance ordering")
        return fallback

    by_id = {animal.id: animal for animal in candidates}
    reranked: list[AnimalData] = []
    seen: set[int] = set()

    for ranked in result.output.ranked:
        # Drop ids that were not retrieved and duplicate ids
        if ranked.id not in by_id or ranked.id in seen:
            continue
        seen.add(ranked.id)
        reranked.append(
            by_id[ranked.id].model_copy(
                update={"rerank_score": ranked.score, "rerank_reason": ranked.reason}
            )
        )

    if not reranked:
        logger.info(
            "reranking returned no valid ids, falling back to distance ordering"
        )
        return fallback

    reranked.sort(key=lambda x: x.rerank_score, reverse=True)
    logger.info("reranked candidates before threshold filter: %r", reranked)
    filtered = [
        animal
        for animal in reranked
        if animal.rerank_score is not None and animal.rerank_score >= score_threshold
    ]
    return filtered[:RERANK_TOP_K]


async def _current_filters(deps: ChatDeps) -> SearchFilters | None:
    """
    The session's features as seen by this run: features staged earlier in the run
    take precedence over the committed features in the cache.
    """
    if deps.pending_features is not None or deps.features_reset:
        return deps.pending_features
    if not deps.session_id:
        return None
    return await get_cache().retrieve_features(deps.session_id)


async def _load_session_filters(deps: ChatDeps) -> SearchFilters | None:
    try:
        return await _current_filters(deps)
    except Exception:
        logger.exception("unable to load search filters for reranking")
        return None


async def retrieve_relevant_animals(
    ctx: RunContext[ChatDeps],
    query: str,
) -> list[AnimalData]:
    """
    Retrieve animals from the database using a formatted semantic-search query.
    Results are reranked and returned in order, with the best match first.
    """
    # Should add a filter for results > threshold value to be removed
    # Lower distance - more closely related

    embedding_result = await ctx.deps.embedder.embed_query(query)
    embedded_query = embedding_result.embeddings[0]

    # cosine distance: Animal.vector.cosine_distance()
    # dot product: Animal.vector.max_inner_product()

    q = (
        select(
            Animal.id,
            Animal.name,
            Animal.text,
            Animal.vector.cosine_distance(embedded_query).label("distance"),
        )
        .order_by("distance")
        .limit(CANDIDATE_POOL)
    )

    result = await ctx.deps.db.execute(q)
    animals = result.all()

    candidates = [
        AnimalData(
            id=animal.id, name=animal.name, text=animal.text, distance=animal.distance
        )
        for animal in animals
    ]

    logger.info("unranked candidates for query %r: %r", query, candidates)

    filters = await _load_session_filters(ctx.deps)

    return await _rerank_animals(query, filters, candidates)


async def extract_features(ctx: RunContext[ChatDeps], query: str) -> FeaturesOutput:
    """
    Extract important animal features from a given prompt into a structured format and returns a
    formatted query that can be used for document retrieval.
    """

    agent = initialize_features_agent()

    @agent.instructions
    async def current_search_features() -> str:
        features = await _current_filters(ctx.deps)
        if not features:
            return "There are no previous features to extract from. Start a new feature extraction."

        return (
            "These are the current features in the current session that the user is already searching for: \n"
            f"include: {features.include} \n"
            f"exclude: {features.exclude} \n"
            "Add new features from the current query to these existing features, and prioritize the current query"
            "if new features from the current query contradict the existing features."
        )

    result = await agent.run(query)
    output = result.output

    # staged only; committed to the cache by the caller once the whole run completes
    ctx.deps.pending_features = output.search_filters

    return output


async def search_new_animal(ctx: RunContext[ChatDeps], reason: str) -> None:
    """DESTRUCTIVE: permanently discards all features gathered so far in this session.
    Remove existing context in order to start a search for a new animal.
    `reason`: quote the user's words that signal a new search.
    """
    ctx.deps.pending_features = None
    ctx.deps.features_reset = True


class AnimalRecord(BaseModel):
    id: int
    name: str
    text: str | None = None


class AnimalLookup(BaseModel):
    status: Literal["found", "ambiguous", "not_found"]
    animal: AnimalRecord | None = None
    candidates: list[str] = Field(default_factory=list)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _typo_tolerance(value: str) -> int:
    """Edits allowed for a fuzzy match: none for very short words, where one edit
    already turns one animal into another ("cat" -> "bat")."""
    if len(value) <= 3:
        return 0
    if len(value) <= 6:
        return 1
    return 2


def _edit_distance(a: str, b: str, max_distance: int) -> int:
    """Levenshtein distance, giving up early once it is certain to exceed max_distance
    (returns max_distance + 1 in that case)."""
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        if min(current) > max_distance:
            return max_distance + 1
        previous = current
    return previous[-1]


def _is_close(query: str, target: str) -> bool:
    tolerance = _typo_tolerance(query)
    return _edit_distance(query, target, tolerance) <= tolerance


def _matches_words(query: str, name: str) -> bool:
    """Every query word matches a whole word of the name, allowing typos.
    Substrings never count, so "ant" does not match "Elephant"."""
    name_words = name.split()
    return all(
        any(_is_close(word, name_word) for name_word in name_words)
        for word in query.split()
    )


def _resolve_lookup(
    name: str, animals: list[AnimalRecord]
) -> tuple[str, list[AnimalRecord]]:
    """
    Resolve a name against the stored animals:
    - "found" (one animal): exact match only (ignoring case and spacing)
    - "ambiguous" (suggestions for the user to confirm): full names within the typo
      tolerance, closest first ("red kangeroo" -> "Red Kangaroo"), then whole-word
      matches, shortest first ("kangaroo" -> "Red Kangaroo", "Tree Kangaroo")
    - "not_found"
    """
    query = _normalize(name)
    exact = [animal for animal in animals if _normalize(animal.name) == query]
    if exact:
        return "found", exact[:1]

    tolerance = _typo_tolerance(query)
    typo_matches: list[tuple[int, AnimalRecord]] = []
    for animal in animals:
        distance = _edit_distance(query, _normalize(animal.name), tolerance)
        if distance <= tolerance:
            typo_matches.append((distance, animal))
    typo_matches.sort(key=lambda match: (match[0], match[1].name))

    word_matches = sorted(
        (a for a in animals if _matches_words(query, _normalize(a.name))),
        key=lambda a: (len(a.name), a.name),
    )

    suggestions: list[AnimalRecord] = []
    for animal in [animal for _, animal in typo_matches] + word_matches:
        if animal not in suggestions:
            suggestions.append(animal)
    if suggestions:
        return "ambiguous", suggestions[:LOOKUP_MATCH_LIMIT]
    return "not_found", []


async def lookup_animal(ctx: RunContext[ChatDeps], name: str) -> AnimalLookup:
    """
    Look up an animal stored in the database by name, to answer a question about it.
    `name`: the animal's common name in singular form (e.g. "Red Kangaroo").
    Returns status "found" with the animal's stored text, "ambiguous" with candidate
    names to confirm with the user, or "not_found" if the database has no such animal.
    """
    ctx.deps.animal_looked_up = True
    if not name.strip():
        return AnimalLookup(status="not_found")

    # names only: the matching is done in Python, so no Postgres extension is needed
    names = await ctx.deps.db.execute(select(Animal.id, Animal.name))
    animals = [AnimalRecord(id=row.id, name=row.name) for row in names.all()]
    status, matches = _resolve_lookup(name, animals)
    logger.info(
        "lookup_animal %r -> %s %r", name, status, [animal.name for animal in matches]
    )

    if status != "found":
        return AnimalLookup(
            status=status, candidates=[animal.name for animal in matches]
        )

    text = await ctx.deps.db.scalar(
        select(Animal.text).where(Animal.id == matches[0].id)
    )
    return AnimalLookup(
        status="found",
        animal=matches[0].model_copy(update={"text": text}),
    )


# Tools whose results carry full animal text, which is stripped before saving history
_TEXT_HEAVY_TOOLS = frozenset({retrieve_relevant_animals.__name__, lookup_animal.__name__})
OMITTED_TEXT = "[omitted from history; call 'lookup_animal' for the full text]"


def _strip_text(value: Any) -> Any:
    """Replaces every non-empty `text` field in a JSON-like value with OMITTED_TEXT."""
    if isinstance(value, dict):
        return {
            key: OMITTED_TEXT if key == "text" and item else _strip_text(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_strip_text(item) for item in value]
    return value


def compact_for_history(messages: list[ModelMessage]) -> list[ModelMessage]:
    """
    Returns a copy of a run's messages with the animal text removed from the results
    of the search and lookup tools, so saved history doesn't replay full descriptions
    on every later turn. Ids, names and rerank scores/reasons are kept, and the
    model's replies are untouched. The input messages are not modified.
    """

    def is_text_heavy(part) -> bool:
        return isinstance(part, ToolReturnPart) and part.tool_name in _TEXT_HEAVY_TOOLS

    compacted: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest) and any(map(is_text_heavy, message.parts)):
            parts = [
                replace(part, content=_strip_text(to_jsonable_python(part.content)))
                if is_text_heavy(part)
                else part
                for part in message.parts
            ]
            message = replace(message, parts=parts)
        compacted.append(message)
    return compacted
