from types import SimpleNamespace

import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from animal_finder.agents.chat_agent import initialize_chat_agent
from animal_finder.agents.dependencies import ChatDeps
from animal_finder.config import AgentSettings
from animal_finder.tools import (
    AnimalRecord,
    _edit_distance,
    _resolve_lookup,
    lookup_animal,
)

pytestmark = pytest.mark.anyio

RED = AnimalRecord(id=1, name="Red Kangaroo")
GREY = AnimalRecord(id=2, name="Eastern Grey Kangaroo")
TREE = AnimalRecord(id=3, name="Tree Kangaroo")
ELEPHANT = AnimalRecord(id=4, name="African Elephant")
BULLET_ANT = AnimalRecord(id=5, name="Bullet Ant")
CAT = AnimalRecord(id=6, name="Cat")
ALL = [RED, GREY, TREE, ELEPHANT, BULLET_ANT, CAT]
TEXTS = {1: "Red kangaroos eat grasses."}


def resolve(name: str, animals=ALL) -> tuple[str, list[str]]:
    status, matches = _resolve_lookup(name, animals)
    return status, [animal.name for animal in matches]


@pytest.mark.parametrize("query", ["red kangaroo", "  RED   Kangaroo ", "Red Kangaroo"])
def test_only_exact_matches_are_found(query):
    assert resolve(query) == ("found", ["Red Kangaroo"])


@pytest.mark.parametrize("query", ["red kangaro", "red kangeroo", "red kangaroos"])
def test_typos_are_suggested_not_found(query):
    status, names = resolve(query)
    assert status == "ambiguous"
    assert names[0] == "Red Kangaroo"


def test_typo_suggestions_come_before_word_matches_without_duplicates():
    rat = AnimalRecord(id=7, name="Tree Kangaroo Rat")
    # Tree Kangaroo is one edit away; both animals also match every query word
    assert resolve("tree kangaroos", [rat, TREE]) == (
        "ambiguous",
        ["Tree Kangaroo", "Tree Kangaroo Rat"],
    )


def test_substring_does_not_match():
    # "ant" is inside "Elephant" but is not one of its words
    assert resolve("ant", [ELEPHANT]) == ("not_found", [])


def test_short_names_need_an_exact_match():
    assert resolve("bat") == ("not_found", [])
    assert resolve("cat") == ("found", ["Cat"])


def test_whole_word_matches_are_ambiguous_not_found():
    assert resolve("ant") == ("ambiguous", ["Bullet Ant"])
    assert resolve("elephant") == ("ambiguous", ["African Elephant"])


def test_shared_word_lists_candidates_shortest_first():
    assert resolve("kangaroo") == (
        "ambiguous",
        ["Red Kangaroo", "Tree Kangaroo", "Eastern Grey Kangaroo"],
    )


def test_word_matches_tolerate_typos():
    assert resolve("kangaro")[0] == "ambiguous"


def test_unknown_animal_is_not_found():
    assert resolve("narwhal") == ("not_found", [])


def test_edit_distance_gives_up_past_the_limit():
    assert _edit_distance("kitten", "sitting", 3) == 3
    assert _edit_distance("ant", "elephant", 2) == 3


# --- tool ------------------------------------------------------------------


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeDb:
    """Serves the name listing and the text-by-id query."""

    def __init__(self, animals: list[AnimalRecord]):
        self.rows = [SimpleNamespace(id=a.id, name=a.name) for a in animals]
        self.queries = 0

    async def execute(self, statement):
        self.queries += 1
        return FakeResult(self.rows)

    async def scalar(self, statement):
        self.queries += 1
        animal_id = statement.whereclause.right.value
        return TEXTS[animal_id]


def make_deps(animals=ALL) -> ChatDeps:
    return ChatDeps(db=FakeDb(animals), embedder=None, session_id=None)


async def test_found_returns_stored_text():
    deps = make_deps()
    lookup = await lookup_animal(SimpleNamespace(deps=deps), "red kangaroo")
    assert lookup.status == "found"
    assert lookup.animal.name == "Red Kangaroo"
    assert lookup.animal.text == TEXTS[1]


async def test_ambiguous_does_not_load_text():
    deps = make_deps()
    lookup = await lookup_animal(SimpleNamespace(deps=deps), "kangaroo")
    assert lookup.status == "ambiguous"
    assert lookup.animal is None
    assert deps.db.queries == 1


async def test_blank_name_skips_the_database():
    deps = make_deps()
    lookup = await lookup_animal(SimpleNamespace(deps=deps), "   ")
    assert lookup.status == "not_found"
    assert deps.db.queries == 0


# --- chat agent wiring -----------------------------------------------------


async def test_chat_agent_answers_questions_via_lookup_without_touching_features():
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not returns:
            return ModelResponse(
                parts=[ToolCallPart("lookup_animal", {"name": "Red Kangaroo"})]
            )
        calls.extend(part.tool_name for part in returns)
        return ModelResponse(parts=[TextPart(returns[0].content.animal.text)])

    settings = AgentSettings(
        model="gemini-3.1-flash-lite", api_key="test", _env_file=None
    )
    agent = initialize_chat_agent(settings)
    deps = make_deps()

    with agent.override(model=FunctionModel(respond)):
        result = await agent.run("What does a red kangaroo eat?", deps=deps)

    assert calls == ["lookup_animal"]
    assert result.output == TEXTS[1]
    assert deps.pending_features is None
    assert deps.features_reset is False


async def test_search_tools_are_hidden_after_a_not_found_lookup():
    offered: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(sorted(tool.name for tool in info.function_tools))
        if len(offered) == 1:
            return ModelResponse(
                parts=[ToolCallPart("lookup_animal", {"name": "Possum"})]
            )
        return ModelResponse(parts=[TextPart("Possums are not in the database.")])

    settings = AgentSettings(
        model="gemini-3.1-flash-lite", api_key="test", _env_file=None
    )
    agent = initialize_chat_agent(settings)
    deps = make_deps()

    with agent.override(model=FunctionModel(respond)):
        await agent.run("tell me about possums", deps=deps)

    assert offered == [
        [
            "extract_features",
            "lookup_animal",
            "retrieve_relevant_animals",
            "search_new_animal",
        ],
        ["lookup_animal"],
    ]
    assert deps.pending_features is None
