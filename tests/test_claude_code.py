"""Tests for the Claude Code CLI agent: its config, argv and env, and the
`--output-format stream-json` -> transcript-event adapter, driven by a two-step
`claude -p` log (tests/resources/claude_code/)."""

import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from karotte.agents import cli_agent_types
from karotte.agents.claude_code import ClaudeCodeAgent
from karotte.agents.claude_code.adapter import StreamParser, UsageLedger, parse_stream
from karotte.agents.claude_code.agent import project_dir_name
from karotte.agents.cli_agent import AGENTS_BIN_DIR
from karotte.providers import PROXY_PLACEHOLDER_KEY
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import (
    ContextCompactedEvent,
    Event,
    MessageAddedEvent,
    TokenUsageEvent,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)

_FIXTURES = Path(__file__).parent / "resources" / "claude_code"

_SELF_HOSTED = "hosted_vllm/Qwen/Qwen3-8B"


def _lines(name: str) -> list[str]:
    return (_FIXTURES / name).read_text().splitlines()


def _agent(**kwargs: object) -> ClaudeCodeAgent:
    config = EvaluationRunConfig.model_validate(
        {
            "run_id": "r",
            "task_id": "t",
            "model": "claude-sonnet-5-5",
            "model_api_key": "sk-ant-real",
            **kwargs,
        }
    )
    return ClaudeCodeAgent(config)


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class TestClaudeCodeAgent:
    def test_is_registered(self):
        assert cli_agent_types()["claude-code"] is ClaudeCodeAgent

    def test_install_pins_version_and_checksums(self):
        script = " ".join(ClaudeCodeAgent.install())
        assert f"claude-code-releases/{ClaudeCodeAgent.version}/linux-" in script
        assert "sha256sum -c" in script
        assert f"{AGENTS_BIN_DIR}/claude" in script

    def test_reads_the_prompt_from_stdin(self):
        assert ClaudeCodeAgent.prompt_input == "stdin"

    def test_argv_creates_then_resumes_one_session(self):
        agent = _agent(turn_limit=7, reasoning_effort="max")
        first = agent._argv("x", None)  # pyright: ignore[reportPrivateUsage]
        assert first[:2] == [f"{AGENTS_BIN_DIR}/claude", "-p"]
        assert "x" not in first
        assert _value(first, "--model") == "claude-sonnet-5-5"
        assert _value(first, "--output-format") == "stream-json"
        assert "--include-partial-messages" in first
        assert _value(first, "--thinking-display") == "summarized"
        assert _value(first, "--permission-mode") == "bypassPermissions"
        assert _value(first, "--max-turns") == "7"
        assert _value(first, "--effort") == "max"
        assert "--strict-mcp-config" in first
        assert (
            _value(first, "--disallowedTools") == "WebSearch,WebFetch,AskUserQuestion"
        )
        session_id = _value(first, "--session-id")

        agent._step_index = 1  # pyright: ignore[reportPrivateUsage]
        second = agent._argv("x", None)  # pyright: ignore[reportPrivateUsage]
        assert "--session-id" not in second
        assert _value(second, "--resume") == session_id

    def test_argv_omits_unset_limits_and_effort(self):
        argv = _agent()._argv("x", None)  # pyright: ignore[reportPrivateUsage]
        assert "--max-turns" not in argv
        assert "--effort" not in argv

    def test_strips_a_provider_prefix_from_the_model(self):
        argv = _agent(model="anthropic/claude-sonnet-5-5")._argv("x", None)  # pyright: ignore[reportPrivateUsage]
        assert _value(argv, "--model") == "claude-sonnet-5-5"

    def test_mcp_config_points_at_the_tool_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: None)
        agent = _agent()
        agent._write_config()  # pyright: ignore[reportPrivateUsage]
        config_path = Path(
            _value(agent._argv("x", None), "--mcp-config")  # pyright: ignore[reportPrivateUsage]
        )
        assert config_path.parent == tmp_path / ".claude_home"
        server = json.loads(config_path.read_text())["mcpServers"]["karotte"]
        assert server == {"type": "http", "url": agent.mcp_url}

    def test_reads_a_finished_subagent_s_log_from_its_session(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        workdir = tmp_path.resolve() / "work.dir"
        monkeypatch.setenv("KAROTTE_WORKDIR", str(workdir))
        agent = _agent()
        logs = (
            workdir
            / ".claude_home"
            / "projects"
            / re.sub(r"[^a-zA-Z0-9]", "-", str(workdir))
            / agent._session_id  # pyright: ignore[reportPrivateUsage]
            / "subagents"
        )
        logs.mkdir(parents=True)
        name = f"agent-{_FOREGROUND_TASK}.jsonl"
        _ = (logs / name).write_text((_FIXTURES / "subagent_logs" / name).read_text())
        parse = agent._line_parser("x")  # pyright: ignore[reportPrivateUsage]
        lines = _lines("subagent_foreground.ndjson")
        events = [e for i, line in enumerate(lines) for e in parse(line, i)]
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    @pytest.mark.parametrize(
        ("cwd", "folder"),
        [
            ("/workdir", "-workdir"),
            ("/w/é/zzzzzzzzzz", "-w---zzzzzzzzzz"),
            ("/w/" + "x" * 197, "-w-" + "x" * 197),
            ("/w/" + "x" * 198, "-w-" + "x" * 197 + "-qvwt6v"),
            ("/w/\N{GRINNING FACE}/" + "y" * 200, "-w----" + "y" * 194 + "-7ltq2t"),
        ],
    )
    def test_project_folder_is_named_like_claude_code_names_it(
        self, cwd: str, folder: str
    ):
        assert project_dir_name(cwd) == folder

    def test_a_task_id_cannot_point_outside_the_session(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        (tmp_path / "secret.jsonl").write_text("{}\n")
        agent = _agent()
        assert list(agent._subagent_log("../../../../../secret")) == []  # pyright: ignore[reportPrivateUsage]

    def test_counts_unreported_calls_over_all_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        agent = _agent()
        events: list[Event] = []
        for name in ("subagents_step_0.ndjson", "subagents_step_1.ndjson"):
            parse = agent._line_parser("x")  # pyright: ignore[reportPrivateUsage]
            events += [e for i, line in enumerate(_lines(name)) for e in parse(line, i)]
        assert _summed(_usage(events)) == _claudes_total("subagents_step_1.ndjson")

    def test_env_points_claude_at_its_home_and_model_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://proxy:4000/")
        env = _agent()._env()  # pyright: ignore[reportPrivateUsage]
        assert env["CLAUDE_CONFIG_DIR"].endswith(".claude_home")
        assert env["ANTHROPIC_BASE_URL"] == "http://proxy:4000"
        assert env["ANTHROPIC_API_KEY"] == "sk-ant-real"
        assert env["DISABLE_AUTOUPDATER"] == "1"
        assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    def test_mcp_tools_are_listed_upfront(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://proxy:4000/")
        env = _agent()._env()  # pyright: ignore[reportPrivateUsage]
        assert env["ENABLE_TOOL_SEARCH"] == "false"

    def test_background_work_is_waited_on(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://proxy:4000/")
        env = _agent()._env()  # pyright: ignore[reportPrivateUsage]
        assert env["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] == "0"

    @pytest.mark.asyncio
    async def test_start_without_proxy_forwards_and_withholds_the_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("KAROTTE_PROXY_URL", raising=False)
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: None)
        agent = _agent()
        await agent.start(MagicMock())
        try:
            env = agent._env()  # pyright: ignore[reportPrivateUsage]
            assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
            assert env["ANTHROPIC_API_KEY"] == PROXY_PLACEHOLDER_KEY
            assert "sk-ant-real" not in env.values()
        finally:
            await agent.stop()

    @pytest.mark.asyncio
    async def test_a_self_hosted_model_reaches_its_server_through_the_forwarder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://vllm:8000")
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: None)
        agent = _agent(model=_SELF_HOSTED, model_api_key="server-key")
        await agent.start(MagicMock())
        try:
            forwarder = agent._forwarder  # pyright: ignore[reportPrivateUsage]
            assert forwarder is not None
            assert forwarder.upstream == "http://vllm:8000"
            env = agent._env()  # pyright: ignore[reportPrivateUsage]
            assert env["ANTHROPIC_BASE_URL"] == forwarder.url
            assert env["ANTHROPIC_API_KEY"] == PROXY_PLACEHOLDER_KEY
            argv = agent._argv("x", None)  # pyright: ignore[reportPrivateUsage]
            assert _value(argv, "--model") == "Qwen/Qwen3-8B"
        finally:
            await agent.stop()

    @pytest.mark.asyncio
    async def test_a_self_hosted_model_without_a_proxy_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("KAROTTE_PROXY_URL", raising=False)
        monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
        monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: None)
        agent = _agent(model=_SELF_HOSTED)
        with pytest.raises(ValueError, match="KAROTTE_PROXY_URL"):
            await agent.start(MagicMock())

    def test_only_a_self_hosted_model_points_the_model_aliases_at_itself(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://vllm:8000")
        monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
        hosted = _agent(model=_SELF_HOSTED)._env()  # pyright: ignore[reportPrivateUsage]
        claude = _agent()._env()  # pyright: ignore[reportPrivateUsage]
        assert hosted["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "Qwen/Qwen3-8B"
        assert hosted["CLAUDE_CODE_SUBAGENT_MODEL"] == "Qwen/Qwen3-8B"
        assert "ANTHROPIC_DEFAULT_HAIKU_MODEL" not in claude

    def test_only_a_self_hosted_model_is_called_without_a_thinking_request(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://vllm:8000")
        monkeypatch.delenv("MAX_THINKING_TOKENS", raising=False)
        hosted = _agent(model=_SELF_HOSTED)._env()  # pyright: ignore[reportPrivateUsage]
        claude = _agent()._env()  # pyright: ignore[reportPrivateUsage]
        assert hosted["MAX_THINKING_TOKENS"] == "0"
        assert "MAX_THINKING_TOKENS" not in claude

    def test_only_a_self_hosted_model_is_called_without_an_effort(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://vllm:8000")
        monkeypatch.delenv("CLAUDE_CODE_EFFORT_LEVEL", raising=False)
        hosted = _agent(model=_SELF_HOSTED)
        claude = _agent(reasoning_effort="max")
        assert hosted._env()["CLAUDE_CODE_EFFORT_LEVEL"] == "unset"  # pyright: ignore[reportPrivateUsage]
        assert "--effort" not in hosted._argv("x", None)  # pyright: ignore[reportPrivateUsage]
        assert "CLAUDE_CODE_EFFORT_LEVEL" not in claude._env()  # pyright: ignore[reportPrivateUsage]

    def test_reports_the_error_claude_ended_the_step_with(self):
        agent = _agent()
        parse = agent._line_parser("hi")  # pyright: ignore[reportPrivateUsage]
        assert agent._reported_error() is None  # pyright: ignore[reportPrivateUsage]
        result = {
            "type": "result",
            "subtype": "success",
            "is_error": True,
            "result": "API Error: 400 thinking is not supported",
        }
        _ = list(parse(json.dumps(result), 0))
        assert (
            agent._reported_error()  # pyright: ignore[reportPrivateUsage]
            == "API Error: 400 thinking is not supported"
        )

    def test_end_of_output_keeps_the_unfinished_response_and_its_results(self):
        agent = _agent()
        parse = agent._line_parser("x")  # pyright: ignore[reportPrivateUsage]
        # Cut after two tool calls have run, before the response's message_stop.
        for i, line in enumerate(_lines("step_0.ndjson")[:100]):
            _ = list(parse(line, i))
        ended = list(agent._output_ended())  # pyright: ignore[reportPrivateUsage]
        (message,) = _messages(ended, "assistant")
        assert message.message.content
        assert message.message.reasoning_content
        calls = [c.id for c in message.message.tool_calls or []]
        assert len(calls) == 2
        assert [
            e.tool_call.id for e in ended if isinstance(e, ToolCallStartedEvent)
        ] == calls
        assert [
            e.tool_call_id for e in ended if isinstance(e, ToolCallCompletedEvent)
        ] == calls
        assert list(agent._output_ended()) == []  # pyright: ignore[reportPrivateUsage]

    def test_end_of_output_before_any_content_keeps_only_the_usage(self):
        agent = _agent()
        parse = agent._line_parser("x")  # pyright: ignore[reportPrivateUsage]
        start = {
            "type": "stream_event",
            "event": {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 5}},
            },
        }
        _ = list(parse(json.dumps(start), 0))
        ended = list(agent._output_ended())  # pyright: ignore[reportPrivateUsage]
        assert not [e for e in ended if isinstance(e, MessageAddedEvent)]
        (usage,) = [e for e in ended if isinstance(e, TokenUsageEvent)]
        assert usage.input_tokens == 5

    def test_end_of_output_after_a_finished_response_adds_nothing(self):
        agent = _agent()
        parse = agent._line_parser("x")  # pyright: ignore[reportPrivateUsage]
        for i, line in enumerate(_lines("step_0.ndjson")):
            _ = list(parse(line, i))
        assert list(agent._output_ended()) == []  # pyright: ignore[reportPrivateUsage]


def _messages(events: list[Event], role: str) -> list[MessageAddedEvent]:
    return [
        e for e in events if isinstance(e, MessageAddedEvent) and e.message.role == role
    ]


class TestParseStream:
    def test_one_message_per_model_response(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        assistant = _messages(events, "assistant")
        assert len(assistant) == 3
        assert assistant[-1].message.content
        assert "42" in str(assistant[-1].message.content)

    def test_tool_calls_pair_with_their_results(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        started = [e.tool_call for e in events if isinstance(e, ToolCallStartedEvent)]
        completed = [e for e in events if isinstance(e, ToolCallCompletedEvent)]
        assert [c.function.name for c in started] == [
            "mcp__karotte__add",
            "Read",
            "Bash",
            "Write",
        ]
        assert [c.tool_call_id for c in completed] == [c.id for c in started]
        assert json.loads(started[0].function.arguments) == {"a": 17, "b": 25}

    def test_tool_calls_follow_the_message_that_makes_them(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        first_call = next(
            i for i, e in enumerate(events) if isinstance(e, ToolCallStartedEvent)
        )
        first_assistant = next(
            i
            for i, e in enumerate(events)
            if isinstance(e, MessageAddedEvent) and e.message.role == "assistant"
        )
        assert first_assistant < first_call

    def test_results_that_arrive_mid_response_follow_their_calls(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        started = {
            e.tool_call.id: i
            for i, e in enumerate(events)
            if isinstance(e, ToolCallStartedEvent)
        }
        for i, e in enumerate(events):
            if isinstance(e, ToolCallCompletedEvent):
                assert started[e.tool_call_id] < i

    def test_an_image_result_keeps_its_bytes_only_in_the_message(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        completed = [e for e in events if isinstance(e, ToolCallCompletedEvent)]
        image_result = completed[1].result.content[0]
        assert image_result.type == "image"
        assert image_result.data == ""
        tool_messages = _messages(events, "tool")
        part = tool_messages[1].message.content[0]  # pyright: ignore[reportOptionalSubscript]
        assert part["image_url"]["url"].startswith("data:image/png;base64,iVBOR")  # pyright: ignore[reportArgumentType]

    def test_a_result_with_text_and_an_image_keeps_both(self):
        record = {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "text", "text": "caption"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "QUJD",
                                },
                            },
                        ],
                    }
                ],
            },
        }
        events = list(parse_stream([json.dumps(record)]))
        (completed,) = [e for e in events if isinstance(e, ToolCallCompletedEvent)]
        assert [
            b.model_dump(include={"type", "data"}) for b in completed.result.content
        ] == [
            {"type": "text"},
            {"type": "image", "data": ""},
        ]
        (message,) = _messages(events, "tool")
        assert message.message.content == [
            {"type": "text", "text": "caption"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]

    def test_usage_is_reported_once_per_response_and_adds_up_to_claudes_total(
        self,
    ):
        lines = _lines("step_0.ndjson")
        total = json.loads(lines[-1])["usage"]
        events = list(parse_stream(lines))
        usage = [e for e in events if isinstance(e, TokenUsageEvent)]
        assert len(usage) == 3
        assert sum(u.output_tokens for u in usage) == total["output_tokens"]
        assert sum(u.input_tokens for u in usage) == (
            total["input_tokens"]
            + total["cache_read_input_tokens"]
            + total["cache_creation_input_tokens"]
        )
        assert not any(u.estimated for u in usage)

    def test_usage_input_includes_cache_buckets(self):
        events = list(parse_stream(_lines("step_1.ndjson")))
        (usage,) = [e for e in events if isinstance(e, TokenUsageEvent)]
        assert usage.input_tokens > 0
        assert usage.cache_read_tokens is not None
        assert usage.cache_write_tokens is not None
        assert usage.input_tokens >= usage.cache_read_tokens + usage.cache_write_tokens

    def test_resumed_step_answers_from_the_session(self):
        events = list(parse_stream(_lines("step_1.ndjson")))
        (answer,) = _messages(events, "assistant")
        assert answer.message.content == "42"

    def test_keeps_the_thinking_summary(self):
        events = list(parse_stream(_lines("step_0.ndjson")))
        first, *rest = _messages(events, "assistant")
        assert first.message.reasoning_content
        assert "7 × 11 × 13" in first.message.reasoning_content
        assert all(m.message.reasoning_content is None for m in rest)

    def test_compaction_comes_before_the_summary(self):
        lines = [
            _COMPACTING,
            _COMPACTED,
            _COMPACT_BOUNDARY,
            _SUMMARY,
        ]

        events = list(parse_stream(lines))

        assert [type(e) for e in events] == [ContextCompactedEvent, MessageAddedEvent]
        summary = events[1]
        assert isinstance(summary, MessageAddedEvent)
        assert summary.message.role == "user"
        assert str(summary.message.content).startswith("This session is being")

    def test_compaction_mid_response_follows_the_held_results(self):
        lines = [
            _stream_event({"type": "message_start", "message": {"usage": {}}}),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "Bash",
                                "input": {"command": "ls"},
                            }
                        ]
                    },
                }
            ),
            json.dumps(
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": "a.txt",
                            }
                        ]
                    },
                }
            ),
            _COMPACTING,
            _COMPACT_BOUNDARY,
            _SUMMARY,
            _stream_event({"type": "message_stop"}),
        ]

        events = list(parse_stream(lines))

        assert [type(e) for e in events] == [
            MessageAddedEvent,
            TokenUsageEvent,
            ToolCallStartedEvent,
            ToolCallCompletedEvent,
            MessageAddedEvent,
            ContextCompactedEvent,
            MessageAddedEvent,
        ]
        assert [e.message.role for e in _messages(events, "user")] == ["user"]

    def test_skips_malformed_lines_and_subagent_messages(self):
        subagent = json.dumps(
            {
                "type": "assistant",
                "parent_tool_use_id": "toolu_1",
                "message": {"id": "m", "content": [{"type": "text", "text": "x"}]},
            }
        )
        odd_id = json.dumps(
            {
                "type": "assistant",
                "parent_tool_use_id": "toolu_1",
                "message": {"id": ["m"], "usage": {"input_tokens": 1}},
            }
        )
        assert list(parse_stream(["not json", "[1]", subagent, odd_id, ""])) == []


def _subagent_log(task_id: str) -> list[str]:
    path = _FIXTURES / "subagent_logs" / f"agent-{task_id}.jsonl"
    return path.read_text().splitlines() if path.exists() else []


def _parse(
    name: str, ledger: UsageLedger | None = None, *, logs: bool = True
) -> list[Event]:
    parse = StreamParser(_subagent_log if logs else None, ledger or UsageLedger())
    return [e for i, line in enumerate(_lines(name)) for e in parse(line, i)]


def _usage(events: list[Event], source: str | None = None) -> list[TokenUsageEvent]:
    return [
        e
        for e in events
        if isinstance(e, TokenUsageEvent) and source in (None, e.source)
    ]


def _summed(usage: list[TokenUsageEvent]) -> tuple[int, int, int, int]:
    return (
        sum(u.input_tokens for u in usage),
        sum(u.output_tokens for u in usage),
        sum(u.cache_read_tokens or 0 for u in usage),
        sum(u.cache_write_tokens or 0 for u in usage),
    )


def _claudes_total(name: str) -> tuple[int, int, int, int]:
    """Claude Code's own running total for the session, from the step's last
    `result` line, in transcript terms."""
    (result,) = [
        json.loads(line) for line in _lines(name)[-1:] if '"type":"result"' in line
    ]
    models = result["modelUsage"].values()
    cache_read = sum(m["cacheReadInputTokens"] for m in models)
    cache_write = sum(m["cacheCreationInputTokens"] for m in models)
    return (
        sum(m["inputTokens"] for m in models) + cache_read + cache_write,
        sum(m["outputTokens"] for m in models),
        cache_read,
        cache_write,
    )


def _logged_subagent_total(*task_ids: str) -> tuple[int, int, int, int]:
    final: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        for line in _subagent_log(task_id):
            record = json.loads(line)
            if record["type"] == "assistant":
                final[record["message"]["id"]] = record["message"]["usage"]
    cache_read = sum(u["cache_read_input_tokens"] for u in final.values())
    cache_write = sum(u["cache_creation_input_tokens"] for u in final.values())
    return (
        sum(u["input_tokens"] for u in final.values()) + cache_read + cache_write,
        sum(u["output_tokens"] for u in final.values()),
        cache_read,
        cache_write,
    )


_BACKGROUND_TASK = "ac516d9bce2c4ffd3"
_FOREGROUND_TASK = "a672780334727480c"


class TestSubagentUsage:
    def test_subagent_lines_add_no_messages(self):
        events = _parse("subagents_step_0.ndjson")
        texts = [m.message.content for m in _messages(events, "assistant")]
        assert not any("hello world" in (t or "") for t in texts[:-1])
        assert len(_messages(events, "assistant")) == 3

    def test_subagent_calls_are_counted_as_they_stream(self):
        lines = _lines("subagents_step_0.ndjson")
        done = next(i for i, line in enumerate(lines) if "task_notification" in line)
        parse = StreamParser()
        events = [e for i, line in enumerate(lines[:done]) for e in parse(line, i)]
        live = _usage(events, "subagent")
        assert len(live) == 2
        assert all(u.input_tokens > 0 for u in live)

    def test_a_finished_subagent_is_counted_from_its_log(self):
        events = _parse("subagents_step_0.ndjson")
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _BACKGROUND_TASK
        )

    def test_a_subagent_response_missing_from_stdout_is_counted_from_its_log(self):
        events = _parse("subagent_foreground.ndjson")
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    def test_what_no_line_reports_is_a_helper_call(self):
        events = _parse("subagents_step_0.ndjson")
        (helper,) = _usage(events, "helper")
        assert (helper.input_tokens, helper.output_tokens) == (1210, 19)
        assert _summed(_usage(events)) == _claudes_total("subagents_step_0.ndjson")

    def test_without_helper_calls_there_is_no_helper_usage(self):
        events = _parse("subagent_foreground.ndjson")
        assert _usage(events, "helper") == []
        assert _summed(_usage(events)) == _claudes_total("subagent_foreground.ndjson")

    def test_claudes_total_runs_over_resumed_steps(self):
        ledger = UsageLedger()
        events = _parse("subagents_step_0.ndjson", ledger)
        events += _parse("subagents_step_1.ndjson", ledger)
        assert _summed(_usage(events)) == _claudes_total("subagents_step_1.ndjson")

    def test_without_its_log_the_total_still_adds_up(self):
        events = _parse("subagent_foreground.ndjson", logs=False)
        assert _summed(_usage(events)) == _claudes_total("subagent_foreground.ndjson")

    def test_no_helper_usage_while_a_subagent_is_still_running(self):
        lines = [
            line
            for line in _lines("subagent_foreground.ndjson")
            if "task_notification" not in line
        ]
        parse = StreamParser(_subagent_log, UsageLedger())
        events = [e for i, line in enumerate(lines) for e in parse(line, i)]
        assert _usage(events, "helper") == []

    def test_a_response_logged_after_the_subagent_finished_is_still_a_subagent_s(
        self,
    ):
        reads: list[str] = []

        def late_log(task_id: str) -> list[str]:
            reads.append(task_id)
            lines = _subagent_log(task_id)
            return lines[:-1] if len(reads) == 1 else lines

        parse = StreamParser(late_log, UsageLedger())
        lines = _lines("subagent_foreground.ndjson")
        events = [e for i, line in enumerate(lines) for e in parse(line, i)]
        assert _usage(events, "helper") == []
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    def test_a_subagent_finished_in_a_step_without_a_result_is_settled_next_step(
        self,
    ):
        reads: list[str] = []

        def late_log(task_id: str) -> list[str]:
            reads.append(task_id)
            lines = _subagent_log(task_id)
            return lines[:-1] if len(reads) == 1 else lines

        *lines, result = _lines("subagent_foreground.ndjson")
        ledger = UsageLedger()
        cut_short = StreamParser(late_log, ledger)
        events = [e for i, line in enumerate(lines) for e in cut_short(line, i)]
        events += cut_short.finish()
        events += StreamParser(late_log, ledger)(result, 0)
        assert _usage(events, "helper") == []
        assert _summed(_usage(events)) == _claudes_total("subagent_foreground.ndjson")
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    def test_a_subagent_still_running_when_its_step_ends_is_settled_next_step(self):
        *lines, result = _lines("subagent_foreground.ndjson")
        lines = [line for line in lines if "task_notification" not in line]
        ledger = UsageLedger()
        cut_short = StreamParser(_subagent_log, ledger)
        events = [e for i, line in enumerate(lines) for e in cut_short(line, i)]
        events += cut_short.finish()
        events += StreamParser(_subagent_log, ledger)(result, 0)
        assert _usage(events, "helper") == []
        assert _summed(_usage(events)) == _claudes_total("subagent_foreground.ndjson")
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    def test_a_subagent_still_running_when_the_last_step_ends_is_counted_from_its_log(
        self,
    ):
        *lines, _ = _lines("subagent_foreground.ndjson")
        lines = [line for line in lines if "task_notification" not in line]
        cut_short = StreamParser(_subagent_log, UsageLedger())
        events = [e for i, line in enumerate(lines) for e in cut_short(line, i)]
        events += cut_short.finish()
        assert _summed(_usage(events, "subagent")) == _logged_subagent_total(
            _FOREGROUND_TASK
        )

    def test_a_subagent_continued_in_a_later_step_is_not_counted_twice(self):
        ledger = UsageLedger()
        first = _parse("subagents_step_0.ndjson", ledger)
        continued = [
            json.dumps(
                {
                    "type": "system",
                    "subtype": "task_started",
                    "task_id": _BACKGROUND_TASK,
                    "task_type": "local_agent",
                }
            ),
            json.dumps(
                {
                    "type": "system",
                    "subtype": "task_notification",
                    "task_id": _BACKGROUND_TASK,
                    "status": "completed",
                }
            ),
        ]
        parse = StreamParser(_subagent_log, ledger)
        again = [e for i, line in enumerate(continued) for e in parse(line, i)]
        assert _usage(first, "subagent")
        assert _usage(again) == []

    def test_without_a_ledger_a_resumed_step_counts_only_its_own_calls(self):
        events = list(parse_stream(_lines("subagents_step_1.ndjson")))
        assert _usage(events, "helper") == []


_COMPACTING = json.dumps(
    {"type": "system", "subtype": "status", "status": "compacting", "session_id": "s"}
)
_COMPACTED = json.dumps(
    {
        "type": "system",
        "subtype": "status",
        "status": None,
        "compact_result": "success",
        "session_id": "s",
    }
)
_COMPACT_BOUNDARY = json.dumps(
    {
        "type": "system",
        "subtype": "compact_boundary",
        "uuid": "1f6a",
        "compact_metadata": {
            "trigger": "auto",
            "pre_tokens": 168412,
            "post_tokens": 11898,
            "cumulative_dropped_tokens": 156514,
            "duration_ms": 312006,
            "preserved_segment": {
                "head_uuid": "7eb1",
                "anchor_uuid": "2754",
                "tail_uuid": "e4bb",
            },
            "preserved_messages": {
                "anchor_uuid": "2754",
                "uuids": ["7eb1", "e4bb"],
                "all_uuids": ["7eb1", "e4bb"],
            },
        },
        "logical_parent_uuid": "e4bb",
        "session_id": "s",
    }
)
_SUMMARY = json.dumps(
    {
        "type": "user",
        "isSynthetic": True,
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "This session is being continued. Summary: ...",
                }
            ],
        },
    }
)


def _stream_event(event: dict[str, object]) -> str:
    return json.dumps({"type": "stream_event", "event": event})
