import json
import time
from collections.abc import AsyncGenerator, Sequence
from typing import Any, ClassVar, Literal, cast

from fastmcp import Client
from fastmcp.client import StreamableHttpTransport
from litellm.types.utils import Message as LiteLlmMessage
from loguru import logger
from mcp.types import CallToolResult, TextContent

from karotte.agents.agent import (
    BlockedTurnLimitReachedError,
    EmptyTurnLimitReachedError,
    RunContext,
    StepContextWindowLimitReachedError,
    StepTimeLimitReachedError,
    TurnLimitReachedError,
)
from karotte.agents.message_source import MessageSource
from karotte.agents.tool_results import tool_result_events
from karotte.schemas.chat import ChatCompletionMessageToolCall, Message
from karotte.schemas.transcript import (
    Event,
    MessageAddedEvent,
    TokenUsageEvent,
    ToolCallStartedEvent,
)
from karotte.truncation import truncate_middle


def _monotonic() -> float:
    """Wall-clock reference for step time limits; indirected for testability."""
    return time.monotonic()


MAX_CONSECUTIVE_EMPTY_TURNS = 3

EMPTY_TURN_NUDGE = (
    "Your last turn produced no message or tool call. Pick up "
    "where you left off. Do not apologize or recap. Break the remaining work "
    "into smaller pieces if necessary."
)

# Blocks can come several in a row before a reply gets through.
MAX_CONSECUTIVE_BLOCKED_TURNS = 10

# How much of the provider's reason the error shows.
MAX_BLOCK_REASON_CHARS = 2000

BLOCKED_TURN_NUDGE = (
    "Your last reply was blocked by the model provider's content filter and "
    "never reached the environment. Continue the task from where you left off."
)

# The MCP client can't send arguments nested about 255 levels deep, and trying
# leaves it unable to make any later call.
MAX_ARGUMENT_DEPTH = 200

SKIPPED_TOOL_CALL_RESULT = "Not run: the model provider blocked this reply."


class MessageLoopAgent:
    """Agent that drives turns from a `MessageSource` and executes the tool
    calls each message contains against the MCP client.

    Builtin and external agents differ only in their source; both reuse this
    loop. Events are yielded raw -- the runner applies transcript / run-state
    bookkeeping.
    """

    allows_student_mcp_access: ClassVar[bool] = False
    native_tool_names: ClassVar[frozenset[str]] = frozenset()
    supports_temperature: ClassVar[bool] = False
    applies_reasoning_effort: ClassVar[bool] = False
    supports_turn_limit: ClassVar[bool] = True

    def __init__(self, source: MessageSource) -> None:
        self._source: MessageSource = source
        self._turn_count: int = 0
        self._ctx: RunContext

    async def start(self, ctx: RunContext) -> None:
        self._ctx = ctx

    async def run_step(
        self,
        instructions: str,
        time_limit_seconds: float | None = None,
        on_time_limit: Literal["error", "score"] = "error",
        context_window_limit: int | None = None,
        on_context_window_limit: Literal["error", "score"] = "error",
    ) -> AsyncGenerator[Event]:
        deadline = (
            _monotonic() + time_limit_seconds
            if time_limit_seconds is not None
            else None
        )
        # Context-window length of the most recent turn (its reported input
        # tokens); 0 until the first turn reports usage.
        context_length = 0

        instructions_message = LiteLlmMessage(role="user", content=instructions)
        yield MessageAddedEvent(message=Message(**instructions_message.model_dump()))

        empty_turns = 0
        blocked_turns = 0

        while True:
            self._turn_count += 1
            turn_limit = self._ctx.config.turn_limit
            if turn_limit is not None and self._turn_count > turn_limit:
                msg = f"Turn limit of {turn_limit} reached."
                raise TurnLimitReachedError(msg)

            # Time can only be observed between turns; a turn already generating
            # is allowed to finish, so a step may overrun by up to one turn.
            if deadline is not None and _monotonic() >= deadline:
                if on_time_limit == "error":
                    msg = f"Time limit of {time_limit_seconds}s reached."
                    raise StepTimeLimitReachedError(msg)
                return

            # The context window is measured from the previous turn's usage, so
            # like the time limit a step may overrun by up to one turn.
            if (
                context_window_limit is not None
                and context_length >= context_window_limit
            ):
                if on_context_window_limit == "error":
                    msg = f"Context window limit of {context_window_limit} reached."
                    raise StepContextWindowLimitReachedError(msg)
                return

            message_event = None
            async for event in self._source.collect(
                self._ctx.transcript.messages, self._ctx.tools
            ):
                yield event
                if isinstance(event, MessageAddedEvent):
                    message_event = event
                elif isinstance(event, TokenUsageEvent):
                    context_length = event.input_tokens

            assert message_event is not None
            message = message_event.message

            if message_event.finish_reason == "length":
                logger.warning(
                    "Turn hit the output token limit: text={has_text}, tool_calls={n_tool_calls}",
                    has_text=_has_text(message),
                    n_tool_calls=len(message.tool_calls or []),
                )

            # litellm reports any provider block as "content_filter". The model
            # never got to reply, so ask again instead of ending the step.
            if message_event.finish_reason == "content_filter":
                blocked_turns += 1
                if blocked_turns > MAX_CONSECUTIVE_BLOCKED_TURNS:
                    msg = (
                        f"Provider blocked the model's reply "
                        f"{blocked_turns} turns in a row."
                    )
                    if message_event.raw:
                        reason = truncate_middle(
                            json.dumps(message_event.raw, default=str),
                            MAX_BLOCK_REASON_CHARS,
                        )
                        msg += f" Provider's reason for the last one: {reason}"
                    raise BlockedTurnLimitReachedError(msg)

                logger.warning(
                    "Blocked turn ({n} of {max} allowed in a row); asking the model again.",
                    n=blocked_turns,
                    max=MAX_CONSECUTIVE_BLOCKED_TURNS,
                )
                # Answer the blocked reply's tool calls without running them;
                # providers reject a history with unanswered ones.
                for tool_call in message.tool_calls or []:
                    yield MessageAddedEvent(
                        message=Message(
                            role="tool",
                            content=SKIPPED_TOOL_CALL_RESULT,
                            tool_call_id=tool_call.id,
                        )
                    )
                yield MessageAddedEvent(
                    message=Message(role="user", content=BLOCKED_TURN_NUDGE)
                )
                continue

            blocked_turns = 0

            if not message.tool_calls:
                truncated = message_event.finish_reason == "length" or bool(
                    (message.reasoning_content or "").strip()
                )
                if _has_text(message) or not truncated:
                    break

                empty_turns += 1
                if empty_turns > MAX_CONSECUTIVE_EMPTY_TURNS:
                    msg = (
                        f"Model produced neither text nor tool calls "
                        f"{empty_turns} turns in a row."
                    )
                    raise EmptyTurnLimitReachedError(msg)

                logger.warning(
                    "Empty turn ({n} of {max} allowed in a row); nudging the model.",
                    n=empty_turns,
                    max=MAX_CONSECUTIVE_EMPTY_TURNS,
                )
                yield MessageAddedEvent(
                    message=Message(role="user", content=EMPTY_TURN_NUDGE)
                )
                continue

            empty_turns = 0

            # Buffer the turn's tool events so the remaining counters can be
            # folded into its last tool result before any event is yielded.
            tool_events = [
                event
                async for event in _execute_tool_calls(
                    message.tool_calls, self._ctx.mcp_client
                )
            ]
            if deadline is not None and self._ctx.config.inject_time_remaining_counter:
                remaining = max(0.0, deadline - _monotonic())
                _append_time_remaining(tool_events, remaining)
            if (
                context_window_limit is not None
                and self._ctx.config.inject_context_remaining_counter
            ):
                remaining_context = max(0, context_window_limit - context_length)
                _append_context_remaining(tool_events, remaining_context)
            for event in tool_events:
                yield event

    async def stop(self) -> None:
        pass


def _has_text(message: Message) -> bool:
    """Whether the message carries any non-blank text for the reader.

    Reasoning doesn't count: a turn is just as stalled with it as without, and
    healthy tool-calling turns carry it too.
    """
    content = message.content
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            part.get("type") == "text" and str(part.get("text") or "").strip()
            for part in content
        )
    return False


def _append_time_remaining(events: list[Event], remaining_seconds: float) -> None:
    """Fold a remaining-time note into the last tool-result message of a turn."""
    note = f"Time remaining: {int(remaining_seconds)} seconds"
    for event in reversed(events):
        if isinstance(event, MessageAddedEvent):
            _append_text_content(event.message, note)
            return


def _append_context_remaining(events: list[Event], remaining_tokens: int) -> None:
    """Fold a remaining-context note into the last tool-result message of a turn."""
    note = f"Context remaining: {remaining_tokens}"
    for event in reversed(events):
        if isinstance(event, MessageAddedEvent):
            _append_text_content(event.message, note)
            return


def _append_text_content(message: Message, text: str) -> None:
    content = message.content
    if content is None:
        message.content = text
    elif isinstance(content, str):
        message.content = f"{content}\n\n{text}"
    else:
        content.append({"type": "text", "text": text})


async def _execute_tool_calls(
    tool_calls: Sequence[ChatCompletionMessageToolCall],
    mcp_client: Client[StreamableHttpTransport],
) -> AsyncGenerator[Event]:
    for tool_call in tool_calls:
        yield ToolCallStartedEvent(tool_call=tool_call)

        assert tool_call.function.name

        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except RecursionError:
            result = _reject_nested_too_deep(tool_call)
        except json.JSONDecodeError:
            # Sanitize the tool call arguments to prevent downstream API errors.
            # Some providers (e.g., TogetherAI) validate JSON in tool_call arguments
            # and reject requests containing malformed JSON.
            tool_call.function.arguments = json.dumps(
                {"_error": "malformed JSON in original arguments"}
            )
            result = _build_call_tool_result(
                result="Error: Invalid JSON in tool arguments",
                is_error=True,
            )
        except ValueError:
            # Python refuses to parse an integer of more than 4,300 digits.
            tool_call.function.arguments = json.dumps(
                {"_error": "original arguments contain a number that is too long"}
            )
            result = _build_call_tool_result(
                result="Error: Tool arguments contain a number that is too long",
                is_error=True,
            )
        else:
            if _nested_deeper_than(arguments, MAX_ARGUMENT_DEPTH):
                result = _reject_nested_too_deep(tool_call)
            elif _has_lone_surrogate(arguments):
                # The MCP client can't encode one as UTF-8, and trying ends the run.
                tool_call.function.arguments = json.dumps(
                    {"_error": "original arguments contain an unpaired surrogate"}
                )
                result = _build_call_tool_result(
                    result="Error: Tool arguments contain an unpaired surrogate escape "
                    + "(\\ud800 to \\udfff)",
                    is_error=True,
                )
            elif arguments is None or isinstance(arguments, dict):
                result = await mcp_client.call_tool_mcp(
                    tool_call.function.name, cast("dict[str, Any]", arguments)
                )
            else:
                # MCP only takes an object (or nothing) as tool arguments, and
                # rejects anything else before the call reaches the tool.
                tool_call.function.arguments = json.dumps(
                    {"_error": "original arguments are not a JSON object"}
                )
                result = _build_call_tool_result(
                    result="Error: Tool arguments must be a JSON object",
                    is_error=True,
                )

        completed, message = tool_result_events(tool_call.id, result)
        yield completed
        yield message


def _reject_nested_too_deep(tool_call: ChatCompletionMessageToolCall) -> CallToolResult:
    tool_call.function.arguments = json.dumps(
        {"_error": "original arguments are nested too deep"}
    )
    return _build_call_tool_result(
        result="Error: Tool arguments are nested too deep", is_error=True
    )


def _nested_deeper_than(value: Any, limit: int) -> bool:
    level = [value]
    for _ in range(limit + 1):
        level = [
            child
            for container in level
            if isinstance(container, dict | list)
            for child in (
                container.values() if isinstance(container, dict) else container
            )
        ]
        if not level:
            return False
    return True


def _has_lone_surrogate(value: Any) -> bool:
    try:
        _ = json.dumps(value, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        return True
    return False


def _build_call_tool_result(result: str, is_error: bool) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=result)],
        structured_content={"result": result},
        is_error=is_error,
    )
