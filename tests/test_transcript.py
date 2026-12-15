import pytest
from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import TypeAdapter, ValidationError

from karotte.schemas.chat import Message
from karotte.schemas.scoring import Scoring
from karotte.schemas.transcript import (
    AnswersSubmittedEvent,
    ContextCompactedEvent,
    ErrorEvent,
    Event,
    MessageAddedEvent,
    MetadataEvent,
    ScoringEvent,
    TaskPreHookCompletedEvent,
    TokenUsageEvent,
    ToolCallCompletedEvent,
    Transcript,
    UnknownEvent,
)


@pytest.mark.parametrize(
    ("score", "problem"),
    [
        (float("nan"), "got nan"),
        (float("inf"), "got inf"),
        (-float("inf"), "got -inf"),
        (10**400, "too large"),
        (None, "got NoneType"),
        ("1", "got str"),
    ],
)
def test_unrepresentable_score_is_rejected_before_serialization(
    score: object, problem: str
) -> None:
    with pytest.raises(ValueError, match=f"finite.*{problem}"):
        Scoring(score, {}, True)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("score", [-2, 0.0, 1.75])
def test_finite_scores_round_trip(score: float) -> None:
    event = ScoringEvent(scoring=Scoring(score, {}, True))
    assert ScoringEvent.model_validate_json(event.model_dump_json()) == event


def test_retrieving_messages():
    transcript = Transcript(run_id="123")

    transcript.events.append(MessageAddedEvent(message=Message(content="Hello")))

    transcript.events.append(MessageAddedEvent(message=Message(content="World")))

    messages = transcript.messages

    assert messages == [Message(content="Hello"), Message(content="World")]


def test_retrieve_answers():
    transcript = Transcript(run_id="123")

    transcript.events.append(AnswersSubmittedEvent(answers={"a": "b"}))
    transcript.events.append(AnswersSubmittedEvent(answers={"a": "c"}))

    assert transcript.answers == {"a": "c"}


def test_error_event_backwards_compatibility():
    """Test that ErrorEvent without traceback field can be deserialized (backwards compatibility)."""
    # Simulate old ErrorEvent without traceback field
    error_event = ErrorEvent(
        exception_type="ValueError",
        message="Something went wrong",
    )

    assert error_event.exception_type == "ValueError"
    assert error_event.message == "Something went wrong"
    assert error_event.traceback is None


def test_error_event_with_traceback():
    """Test that ErrorEvent with traceback field works correctly."""
    error_event = ErrorEvent(
        exception_type="RuntimeError",
        message="Test error",
        traceback="Traceback (most recent call last):\n  File ...",
    )

    assert error_event.exception_type == "RuntimeError"
    assert error_event.message == "Test error"
    assert error_event.traceback == "Traceback (most recent call last):\n  File ..."


def test_token_usage_event():
    """Test that TokenUsageEvent can be created with all token types."""
    event = TokenUsageEvent(
        input_tokens=100,
        output_tokens=50,
        cache_read_tokens=200,
        cache_write_tokens=300,
    )

    assert event.type == "token_usage"
    assert event.input_tokens == 100
    assert event.output_tokens == 50
    assert event.cache_read_tokens == 200
    assert event.cache_write_tokens == 300


def test_token_usage_event_without_cache():
    """Test that TokenUsageEvent works without cache tokens."""
    event = TokenUsageEvent(
        input_tokens=100,
        output_tokens=50,
    )

    assert event.input_tokens == 100
    assert event.output_tokens == 50
    assert event.cache_read_tokens is None
    assert event.cache_write_tokens is None


def test_token_usage_is_the_agent_s_own_unless_tagged():
    assert TokenUsageEvent(input_tokens=1, output_tokens=1).source == "agent"
    old = TypeAdapter(Event).validate_python(
        {"type": "token_usage", "input_tokens": 1, "output_tokens": 1}
    )
    assert isinstance(old, TokenUsageEvent)
    assert old.source == "agent"


@pytest.mark.parametrize("source", ["subagent", "helper"])
def test_token_usage_can_come_from_a_subagent_or_helper(source: str):
    event = TokenUsageEvent.model_validate(
        {"input_tokens": 1, "output_tokens": 1, "source": source}
    )
    assert event.source == source


def test_token_usage_source_is_a_fixed_set():
    with pytest.raises(ValidationError):
        _ = TokenUsageEvent.model_validate(
            {"input_tokens": 1, "output_tokens": 1, "source": "title"}
        )


def test_pre_hook_event_round_trips_through_a_transcript():
    transcript = Transcript(
        run_id="r", events=[TaskPreHookCompletedEvent(metadata={"a": 1})]
    )

    [event] = Transcript.model_validate_json(transcript.model_dump_json()).events

    assert isinstance(event, TaskPreHookCompletedEvent)
    assert event.metadata == {"a": 1}


def test_untyped_metadata_event_still_parses():
    [event] = Transcript.model_validate(
        {"run_id": "r", "events": [{"metadata": {"a": 1}}]}
    ).events

    assert isinstance(event, MetadataEvent)
    assert event.metadata == {"a": 1}


def test_unknown_event_with_metadata_keeps_its_type():
    [event] = Transcript.model_validate(
        {"run_id": "r", "events": [{"type": "from_the_future", "metadata": {}}]}
    ).events

    assert isinstance(event, UnknownEvent)
    assert event.type == "from_the_future"


def test_unknown_event_type_is_kept_as_is():
    raw = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "from_the_future",
        "detail": {"n": 1},
    }

    transcript = Transcript.model_validate({"run_id": "r", "events": [raw]})

    [event] = transcript.events
    assert isinstance(event, UnknownEvent)
    assert transcript.model_dump(mode="json")["events"] == [raw]


def test_context_compacted_event_round_trips_through_a_transcript():
    stored = Transcript(run_id="r", events=[ContextCompactedEvent()]).model_dump(
        mode="json"
    )

    assert stored["events"][0]["type"] == "context_compacted"
    [event] = Transcript.model_validate(stored).events
    assert isinstance(event, ContextCompactedEvent)


def test_malformed_known_event_is_not_swallowed():
    with pytest.raises(ValidationError):
        TypeAdapter(Event).validate_python({"type": "message_added"})


def test_tool_call_result_is_stored_with_mcp_wire_keys():
    event = ToolCallCompletedEvent(
        tool_call_id="call_1",
        result=CallToolResult(
            content=[ImageContent(type="image", data="", mime_type="image/png")],
            structured_content={"a": 1},
            is_error=True,
        ),
    )

    stored = Transcript(run_id="r", events=[event]).model_dump(mode="json")
    result = stored["events"][0]["result"]

    assert result["isError"] is True
    assert result["structuredContent"] == {"a": 1}
    assert result["content"][0]["mimeType"] == "image/png"
    assert TypeAdapter(Event).validate_python(stored["events"][0]) == event


def test_tool_call_result_respects_dump_options():
    event = ToolCallCompletedEvent(
        tool_call_id="call_1",
        result=CallToolResult(content=[TextContent(type="text", text="x")]),
    )

    result = event.model_dump(mode="json", exclude_none=True)["result"]

    assert result == {
        "content": [{"type": "text", "text": "x"}],
        "isError": False,
        "resultType": "complete",
    }


def test_tool_call_result_written_before_mcp_2_loads():
    stored = {
        "type": "tool_call_completed",
        "tool_call_id": "call_1",
        "result": {
            "meta": {"b": 2},
            "content": [{"type": "text", "text": "x", "meta": {"a": 1}}],
            "structuredContent": {"k": "v"},
            "isError": True,
        },
    }

    event = TypeAdapter(Event).validate_python(stored)

    assert isinstance(event, ToolCallCompletedEvent)
    assert event.result.meta == {"b": 2}
    assert event.result.content[0].meta == {"a": 1}
    assert event.result.structured_content == {"k": "v"}
    assert event.result.is_error is True
