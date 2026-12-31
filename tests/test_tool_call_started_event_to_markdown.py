import json

import pytest

from karotte.schemas.chat import ChatCompletionMessageToolCall, Function
from karotte.schemas.transcript import ToolCallStartedEvent
from karotte.transcript_markdown import (
    convert_tool_call_started_event_to_markdown,
)


def _tool_call_started(name: str, arguments: str) -> ToolCallStartedEvent:
    return ToolCallStartedEvent(
        tool_call=ChatCompletionMessageToolCall(
            id="test_id",
            function=Function(name=name, arguments=arguments),
            type="function",
        )
    )


def test_tool_call_with_invalid_json_does_not_crash():
    """Test that tool calls with invalid JSON arguments are handled gracefully."""
    tool_call = ChatCompletionMessageToolCall(
        id="test_id",
        function=Function(
            name="bash",
            arguments='{"command": "cat > /wor',  # Invalid JSON - unclosed string
        ),
        type="function",
    )
    event = ToolCallStartedEvent(tool_call=tool_call)

    # This should not raise JSONDecodeError
    result = convert_tool_call_started_event_to_markdown(event)

    assert "bash" in result
    assert "Invalid" in result or "Error" in result


@pytest.mark.parametrize(
    "arguments",
    ["[]", '"ls"', "1", "[" * 200_000, '{"timeout": ' + "9" * 5000 + "}"],
    ids=["list", "string", "number", "nested_too_deep", "number_too_long"],
)
def test_tool_call_with_non_object_arguments_does_not_crash(arguments: str):
    """Test that tool calls whose arguments don't parse to a JSON object are shown as invalid."""
    result = convert_tool_call_started_event_to_markdown(
        _tool_call_started("bash", arguments)
    )

    assert "bash" in result
    assert "Invalid arguments" in result
    assert arguments in result


def test_tool_call_with_null_arguments_is_shown_like_empty_arguments():
    """Test that null arguments are shown as no arguments, the same as {}."""
    result = convert_tool_call_started_event_to_markdown(
        _tool_call_started("ping", "null")
    )

    assert result == convert_tool_call_started_event_to_markdown(
        _tool_call_started("ping", "{}")
    )


@pytest.mark.parametrize(
    "arguments",
    ['{"restart": true, "command": null}', '{"command": ["ls"]}'],
    ids=["null_command", "list_command"],
)
def test_bash_call_with_non_string_command_does_not_crash(arguments: str):
    """Test that bash calls whose command is not a string still show their arguments."""
    result = convert_tool_call_started_event_to_markdown(
        _tool_call_started("bash", arguments)
    )

    for key in json.loads(arguments):
        assert f"**{key}**" in result


def test_bash_call_with_python_command_is_shown_as_python():
    """Test that a `python -c` command is shown in a python code block."""
    result = convert_tool_call_started_event_to_markdown(
        _tool_call_started("bash", json.dumps({"command": "python -c 'print(1)'"}))
    )

    assert "```python\npython -c 'print(1)'\n```" in result


def test_submit_answers_with_non_dict_argument_does_not_crash():
    """Test that submit_answers with non-dict arguments returns early with error."""
    tool_call = ChatCompletionMessageToolCall(
        id="test_id",
        function=Function(
            name="submit_answers",
            arguments='"not an object"',  # A string, not a dict
        ),
        type="function",
    )
    event = ToolCallStartedEvent(tool_call=tool_call)

    # This should not raise AttributeError
    result = convert_tool_call_started_event_to_markdown(event)

    assert "Submitting Answers" in result
    assert "Invalid answer format" in result


def test_submit_answers_with_string_answers_value_does_not_crash():
    """Test that submit_answers handles the case where answers value is a string (double-serialized)."""
    tool_call = ChatCompletionMessageToolCall(
        id="test_id",
        function=Function(
            name="submit_answers",
            arguments='{"answers": "{\\"solution\\": \\"some text\\"}"}',
        ),
        type="function",
    )
    event = ToolCallStartedEvent(tool_call=tool_call)

    # This should not raise AttributeError
    result = convert_tool_call_started_event_to_markdown(event)

    assert "Submitting Answers" in result
    assert "Invalid answer format" in result


def test_a_lone_surrogate_in_the_arguments_is_escaped():
    event = ToolCallStartedEvent(
        tool_call=ChatCompletionMessageToolCall(
            id="test_id",
            function=Function(name="bash", arguments=r'{"command": "echo \ud83d"}'),
            type="function",
        )
    )

    assert r"echo \ud83d" in convert_tool_call_started_event_to_markdown(event)
