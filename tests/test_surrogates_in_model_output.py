"""Half of an emoji in the model's reply doesn't end the run.

JSON can carry a lone surrogate, but UTF-8 can't, so without escaping neither
the transcript nor the next request to the model could be encoded.
"""

from collections.abc import AsyncIterator
from typing import Any, final

import pytest
from litellm import CustomStreamWrapper as _CustomStreamWrapper
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ModelResponseStream,
    StreamingChoices,
)
from litellm.types.utils import Delta as LiteLlmDelta
from litellm.types.utils import Function as LiteLlmFunction

from karotte.agents.builtin_source import BuiltinSource
from karotte.backend_client import BackendClient
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import Event, MessageAddedEvent

_HALF = "\ud83d"
_ESCAPED = r"\ud83d"


@final
class _Stream(_CustomStreamWrapper):
    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self, deltas: list[LiteLlmDelta]
    ) -> None:
        self._deltas = deltas

    async def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
        for delta in self._deltas:
            yield ModelResponseStream(
                id="r1", model="m", choices=[StreamingChoices(index=0, delta=delta)]
            )


async def _reply(
    monkeypatch: pytest.MonkeyPatch, *deltas: LiteLlmDelta
) -> tuple[list[Event], Message]:
    async def acompletion(**_: Any) -> _Stream:
        return _Stream(list(deltas))

    monkeypatch.setattr("litellm.acompletion", acompletion)
    config = EvaluationRunConfig(
        run_id="r", task_id="t", model="claude-opus-5-6", model_api_key="k"
    )
    events = [
        event
        async for event in BuiltinSource(config).collect(
            [Message(role="user", content="hi")], []
        )
    ]
    message = next(e.message for e in events if isinstance(e, MessageAddedEvent))
    return events, message


def _assert_encodable(events: list[Event]) -> None:
    for event in events:
        _ = event.model_dump_json()


@pytest.mark.asyncio
async def test_text_and_reasoning(monkeypatch: pytest.MonkeyPatch):
    events, message = await _reply(
        monkeypatch,
        LiteLlmDelta(role="assistant", reasoning_content=f"think {_HALF}"),
        LiteLlmDelta(content=f"say {_HALF}"),
        LiteLlmDelta(content=" 😀"),
    )

    assert message.content == f"say {_ESCAPED} 😀"
    assert message.reasoning_content == f"think {_ESCAPED}"
    _assert_encodable(events)


@pytest.mark.asyncio
async def test_thinking_blocks_are_kept(monkeypatch: pytest.MonkeyPatch):
    events, message = await _reply(
        monkeypatch,
        LiteLlmDelta(
            role="assistant",
            reasoning_content=_HALF,
            thinking_blocks=[{"type": "thinking", "thinking": _HALF, "signature": ""}],
        ),
        LiteLlmDelta(
            thinking_blocks=[{"type": "thinking", "thinking": "", "signature": "sig"}]
        ),
        LiteLlmDelta(content="done"),
    )

    assert message.thinking_blocks
    assert message.thinking_blocks[0]["thinking"] == _ESCAPED
    assert message.thinking_blocks[0]["signature"] == "sig"
    _assert_encodable(events)


@pytest.mark.asyncio
async def test_tool_arguments(monkeypatch: pytest.MonkeyPatch):
    events, message = await _reply(
        monkeypatch,
        LiteLlmDelta(
            role="assistant",
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call_1",
                    type="function",
                    index=0,
                    function=LiteLlmFunction(
                        name="bash", arguments=f'{{"command": "echo {_HALF}"}}'
                    ),
                )
            ],
        ),
    )

    assert message.tool_calls
    assert message.tool_calls[0].id == "call_1"
    assert message.tool_calls[0].function.name == "bash"
    assert (
        message.tool_calls[0].function.arguments == f'{{"command": "echo {_ESCAPED}"}}'
    )
    _assert_encodable(events)


@pytest.mark.asyncio
async def test_message_from_the_backend(httpx_mock: Any):
    httpx_mock.add_response(
        content=rb'{"message": {"role": "assistant", "content": "say \ud83d"}}',
        headers={"Content-Type": "application/json"},
    )

    async with BackendClient("http://backend.test") as client:
        event = await client.get_message("r")

    assert event is not None
    assert event.message.content == f"say {_ESCAPED}"
    _assert_encodable([event])
