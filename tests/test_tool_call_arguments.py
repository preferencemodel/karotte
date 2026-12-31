import json
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from fastmcp import Client, FastMCP
from fastmcp.client import StreamableHttpTransport
from fastmcp.client.transports.memory import FastMCPTransport

from karotte.agents.message_loop import (
    _execute_tool_calls,  # pyright: ignore[reportPrivateUsage]
)
from karotte.mcp_servers.http_mcp_server import HttpMcpServer
from karotte.schemas.chat import ChatCompletionMessageToolCall, Function
from karotte.schemas.transcript import Event, ToolCallCompletedEvent


@pytest_asyncio.fixture
async def mcp_client() -> AsyncGenerator[Client[FastMCPTransport]]:
    server = FastMCP("test")

    @server.tool
    def echo(text: str) -> str:
        return text

    @server.tool
    def ping() -> str:
        return "pong"

    async with Client(FastMCPTransport(server)) as client:
        yield client


async def _completed(
    tool_call: ChatCompletionMessageToolCall,
    client: Client[FastMCPTransport] | Client[StreamableHttpTransport],
) -> ToolCallCompletedEvent:
    events: list[Event] = [
        event
        async for event in _execute_tool_calls(
            [tool_call],
            client,  # pyright: ignore[reportArgumentType]
        )
    ]
    return next(e for e in events if isinstance(e, ToolCallCompletedEvent))


def _call(name: str, arguments: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id="call_1", type="function", function=Function(name=name, arguments=arguments)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    ["[]", "1", '"x"', json.dumps(json.dumps({"text": "hi"}))],
    ids=["list", "number", "string", "double_encoded_object"],
)
async def test_non_object_arguments_give_an_error_result(
    mcp_client: Client[FastMCPTransport], arguments: str
):
    tool_call = _call("echo", arguments)

    completed = await _completed(tool_call, mcp_client)

    assert completed.result.is_error
    assert isinstance(json.loads(tool_call.function.arguments), dict)


@pytest.mark.asyncio
async def test_invalid_json_gives_an_error_result(
    mcp_client: Client[FastMCPTransport],
):
    tool_call = _call("echo", '{"text": "hi"')

    completed = await _completed(tool_call, mcp_client)

    assert completed.result.is_error
    assert isinstance(json.loads(tool_call.function.arguments), dict)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "text"),
    [("echo", '{"text": "hi"}', "hi"), ("ping", "null", "pong"), ("ping", "", "pong")],
    ids=["object", "null", "empty"],
)
async def test_valid_arguments_still_call_the_tool(
    mcp_client: Client[FastMCPTransport], name: str, arguments: str, text: str
):
    completed = await _completed(_call(name, arguments), mcp_client)

    assert not completed.result.is_error
    assert completed.result.content[0].text == text  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        r'{"text": "\ud83d"}',
        r'{"text": "\ude00\ud83d"}',
        r'{"text": "s.replace(/[\ud800-\udbff]/g, 0)"}',
        r'{"text": [{"nested": "\ud83d"}]}',
        r'{"\ud83d": "hi"}',
        r'{"text": {"\ud83d": "hi"}}',
    ],
    ids=["high_half", "swapped_halves", "range", "nested", "key", "nested_key"],
)
async def test_unpaired_surrogates_give_an_error_result(
    mcp_client: Client[FastMCPTransport], arguments: str
):
    tool_call = _call("echo", arguments)

    completed = await _completed(tool_call, mcp_client)

    assert completed.result.is_error
    assert "_error" in json.loads(tool_call.function.arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        (r'{"text": "\ud83d\ude00"}', "\U0001f600"),
        ('{"text": "\U0001f600"}', "\U0001f600"),
        (r'{"text": "\\ud83d"}', r"\ud83d"),
    ],
    ids=["escaped_pair", "raw_emoji", "escaped_backslash"],
)
async def test_other_unicode_arguments_reach_the_tool(
    mcp_client: Client[FastMCPTransport], arguments: str, text: str
):
    completed = await _completed(_call("echo", arguments), mcp_client)

    assert not completed.result.is_error
    assert completed.result.content[0].text == text  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_unpaired_surrogate_does_not_break_the_connection(
    characterization_mcp_server: HttpMcpServer,
):
    """The in-memory transport passes on a surrogate in a string, but HTTP can't encode it."""
    url = characterization_mcp_server.config.client_url
    async with Client(StreamableHttpTransport(url)) as client:
        _ = await client.call_tool("register_tools", {"tools": ["echo"]})

        rejected = await _completed(_call("echo", r'{"text": "\ud83d"}'), client)
        completed = await _completed(_call("echo", '{"text": "hi"}'), client)

    assert rejected.result.is_error
    assert not completed.result.is_error


def _nested(depth: int) -> str:
    return '{"text":' * depth + "1" + "}" * depth


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        '{"text":' * 200_000,
        _nested(200_000),
        _nested(201),
        '{"text":' + "[" * 200 + "1" + "]" * 200 + "}",
        "[" * 200_000,
    ],
    ids=["unclosed", "closed", "just_over", "lists", "unclosed_list"],
)
async def test_arguments_nested_too_deep_give_an_error_result(
    mcp_client: Client[FastMCPTransport], arguments: str
):
    tool_call = _call("echo", arguments)

    completed = await _completed(tool_call, mcp_client)

    assert completed.result.is_error
    assert "_error" in json.loads(tool_call.function.arguments)


@pytest.mark.asyncio
async def test_arguments_nested_up_to_the_limit_reach_the_tool(
    mcp_client: Client[FastMCPTransport],
):
    tool_call = _call("echo", _nested(200))

    _ = await _completed(tool_call, mcp_client)

    assert "_error" not in json.loads(tool_call.function.arguments)


@pytest.mark.asyncio
async def test_a_number_that_is_too_long_gives_an_error_result(
    mcp_client: Client[FastMCPTransport],
):
    """Python refuses to parse an integer of more than 4,300 digits."""
    tool_call = _call("echo", '{"text": ' + "9" * 5000 + "}")

    completed = await _completed(tool_call, mcp_client)

    assert completed.result.is_error
    assert completed.result.content[0].text == (  # pyright: ignore[reportAttributeAccessIssue]
        "Error: Tool arguments contain a number that is too long"
    )
    assert json.loads(tool_call.function.arguments) == {
        "_error": "original arguments contain a number that is too long"
    }
