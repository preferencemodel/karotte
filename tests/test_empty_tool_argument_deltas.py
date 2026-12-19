"""A streamed tool call whose arguments begin with an empty fragment is still
a whole tool call.

The turns go through karotte's builtin source and the real litellm, against a
fake provider.
"""

import json
from typing import Any

import pytest
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    OpenAiResponsesToChatCompletionStreamIterator as Bridge,
)

from karotte.agents import empty_argument_deltas
from karotte.agents.builtin_source import BuiltinSource
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import MessageAddedEvent
from tests.conftest import Serve

_MODEL = "meta/muse-wonder-1.0"
_ARGUMENTS = '{"path": "a.txt"}'
_CALL = {
    "id": "fc_1",
    "type": "function_call",
    "status": "completed",
    "call_id": "call_1",
    "name": "read_file",
    "arguments": _ARGUMENTS,
}
_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1735689600,
    "model": "muse-wonder-1.0",
}
_READ_FILE: Any = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}


def _fragment(delta: str) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "item_id": "fc_1",
        "output_index": 0,
        "delta": delta,
    }


def _tool_call_stream(*argument_events: dict[str, Any]) -> bytes:
    events = [
        {
            "type": "response.created",
            "response": {**_RESPONSE, "status": "in_progress", "output": []},
        },
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**_CALL, "status": "in_progress", "arguments": ""},
        },
        *argument_events,
        {"type": "response.output_item.done", "output_index": 0, "item": _CALL},
        {
            "type": "response.completed",
            "response": {
                **_RESPONSE,
                "status": "completed",
                "output": [_CALL],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 20,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 30,
                },
            },
        },
    ]
    return b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event | {'sequence_number': i})}\n\n".encode()
        for i, event in enumerate(events)
    )


@pytest.fixture(autouse=True)
def retries_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream karotte cannot read fails its test at once."""

    def no_wait(*_: object) -> float:
        return 0

    monkeypatch.setattr("karotte.agents.builtin_source._retry_wait", no_wait)


async def _tool_call_arguments(stream: bytes, fake_provider: Serve) -> str:
    fake_provider(stream)
    config = EvaluationRunConfig(
        run_id="run", task_id="task", model=_MODEL, model_api_key="test_key"
    )
    messages = [Message(role="user", content="Read a.txt.")]
    (added,) = [
        event
        async for event in BuiltinSource(config).collect(messages, [_READ_FILE])
        if isinstance(event, MessageAddedEvent)
    ]
    assert added.message.tool_calls is not None
    (call,) = added.message.tool_calls
    assert call.function.name == "read_file"
    return call.function.arguments


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "argument_events",
    [
        pytest.param(
            [_fragment(""), _fragment('{"path":'), _fragment(' "a.txt"}')],
            id="before_the_first_fragment",
        ),
        pytest.param(
            [_fragment('{"path":'), _fragment(""), _fragment(' "a.txt"}')],
            id="between_fragments",
        ),
    ],
)
async def test_an_empty_argument_fragment_leaves_the_tool_call_whole(
    argument_events: list[dict[str, Any]], fake_provider: Serve
):
    stream = _tool_call_stream(*argument_events)

    assert await _tool_call_arguments(stream, fake_provider) == _ARGUMENTS


@pytest.mark.asyncio
async def test_a_tool_call_without_empty_fragments_is_unchanged(fake_provider: Serve):
    stream = _tool_call_stream(_fragment('{"path":'), _fragment(' "a.txt"}'))

    assert await _tool_call_arguments(stream, fake_provider) == _ARGUMENTS


def test_the_bridge_parser_is_where_litellm_keeps_it():
    assert empty_argument_deltas.accept_empty_argument_deltas()


def test_accepting_twice_wraps_the_parser_once():
    parser = Bridge.chunk_parser
    _ = empty_argument_deltas.accept_empty_argument_deltas()

    assert Bridge.chunk_parser is parser
