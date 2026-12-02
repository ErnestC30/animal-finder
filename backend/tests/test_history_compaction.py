from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)

from animal_finder.tools import (
    OMITTED_TEXT,
    AnimalData,
    AnimalLookup,
    AnimalRecord,
    compact_for_history,
)

LONG_TEXT = "The red kangaroo is the largest of all kangaroos. " * 50


def _run() -> list:
    return [
        ModelRequest(parts=[UserPromptPart(content="big hopping animal")]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="retrieve_relevant_animals",
                    content=[
                        AnimalData(
                            id=1,
                            name="Red Kangaroo",
                            text=LONG_TEXT,
                            distance=0.1,
                            rerank_score=9,
                            rerank_reason="hops",
                        )
                    ],
                    tool_call_id="a",
                ),
                ToolReturnPart(
                    tool_name="lookup_animal",
                    content=AnimalLookup(
                        status="found",
                        animal=AnimalRecord(id=1, name="Red Kangaroo", text=LONG_TEXT),
                    ),
                    tool_call_id="b",
                ),
                ToolReturnPart(
                    tool_name="extract_features",
                    content={"text": "keep me"},
                    tool_call_id="c",
                ),
            ]
        ),
        ModelResponse(parts=[TextPart(content="It's a Red Kangaroo.")]),
    ]


def test_strips_animal_text_but_keeps_other_fields():
    messages = _run()
    compacted = compact_for_history(messages)

    search, lookup, other = compacted[1].parts
    assert search.content == [
        {
            "id": 1,
            "name": "Red Kangaroo",
            "text": OMITTED_TEXT,
            "distance": 0.1,
            "rerank_score": 9,
            "rerank_reason": "hops",
        }
    ]
    assert lookup.content["animal"]["text"] == OMITTED_TEXT
    assert lookup.content["status"] == "found"
    # other tools, the prompt and the reply are untouched
    assert other.content == {"text": "keep me"}
    assert compacted[0] is messages[0]
    assert compacted[2] is messages[2]


def test_does_not_mutate_input_and_round_trips():
    messages = _run()
    compacted = compact_for_history(messages)

    assert messages[1].parts[0].content[0].text == LONG_TEXT
    dumped = ModelMessagesTypeAdapter.dump_json(compacted)
    assert LONG_TEXT.encode() not in dumped
    assert ModelMessagesTypeAdapter.validate_json(dumped)


def test_not_found_lookup_is_unchanged():
    part = ToolReturnPart(
        tool_name="lookup_animal",
        content=AnimalLookup(status="ambiguous", candidates=["Red Kangaroo"]),
        tool_call_id="x",
    )
    [message] = compact_for_history([ModelRequest(parts=[part])])
    assert message.parts[0].content == {
        "status": "ambiguous",
        "animal": None,
        "candidates": ["Red Kangaroo"],
    }
