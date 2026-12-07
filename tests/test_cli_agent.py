"""Tests for what every CLI agent gets from `CliAgent`: its home, environment
and per-step process handling, driven by a stand-in tool script."""

import asyncio
import gzip
import hashlib
import os
import platform
import stat
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import AsyncGenerator, Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, Literal, final
from unittest.mock import MagicMock

import aiohttp
import pytest
from loguru import logger

from karotte.agents import cli_agent
from karotte.agents.agent import CliAgentExitedError, StepTimeLimitReachedError
from karotte.agents.agy.agent import AgyAgent
from karotte.agents.claude_code.agent import ClaudeCodeAgent
from karotte.agents.cli_agent import (
    AGENTS_BIN_DIR,
    CliAgent,
    cli_agent_types,
    get_cli_agent_type,
    install_release,
    register_cli_agent,
    toml_string,
)
from karotte.agents.codex.agent import CodexAgent
from karotte.agents.grok_build.agent import GrokBuildAgent
from karotte.agents.mistral_vibe.agent import MistralVibeAgent
from karotte.agents.muse_code.agent import MuseCodeAgent
from karotte.model_forwarder import GeminiForwarder
from karotte.providers import PROXY_PLACEHOLDER_KEY
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import Event, MessageAddedEvent

_FAKE_TOOL = """
import os, pathlib, sys, time
gate = pathlib.Path(sys.argv[2])
out = open(sys.argv[5], "a") if sys.argv[5] else sys.stdout
if sys.argv[5]:
    print("not an event", flush=True)
for i, line in enumerate(pathlib.Path(sys.argv[1]).read_text().splitlines()):
    print(line, file=out, flush=True)
    if i == 0:
        while not gate.exists():
            time.sleep(0.01)
exec(sys.argv[3])
if int(sys.argv[4]):
    print("boom", file=sys.stderr)
sys.exit(int(sys.argv[4]))
"""


@final
class _EchoAgent(CliAgent):
    name: ClassVar[str] = "echo"
    version: ClassVar[str] = "1"
    provider_url: ClassVar[str] = "https://example.invalid"
    providers: ClassVar[tuple[str, ...]] = ("example",)
    binary: ClassVar[str] = f"{AGENTS_BIN_DIR}/echo"
    home_dir: ClassVar[str] = ".echo"
    home_env: ClassVar[str | None] = "ECHO_HOME"
    prompt_input: ClassVar[Literal["argv", "file", "stdin"]] = "file"

    after_output: str = ""
    exit_code: int = 0
    event_log_name: str = "events.jsonl"
    held: str = ""
    reported: str | None = None

    @classmethod
    def install(cls) -> list[str]:
        return []

    def _config_files(self) -> dict[str, str]:
        return {"config.toml": 'model = "m"\n'}

    def _key_env(self) -> str:
        return "ECHO_API_KEY"

    def _extra_env(self) -> dict[str, str]:
        return {"ECHO_TELEMETRY": "0"}

    def _argv(self, instructions: str, prompt_file: Path | None) -> list[str]:
        script = self._home / "fake_tool.py"
        script.write_text(_FAKE_TOOL)
        return [
            sys.executable,
            str(script),
            "/dev/stdin" if self.prompt_input == "stdin" else str(prompt_file),
            str(self._home / "gate"),
            self.after_output,
            str(self.exit_code),
            str(self._home / self.event_log_name) if self.events_from == "file" else "",
        ]

    def _event_log(self) -> Path | None:
        path = self._home / self.event_log_name
        return path if os.path.lexists(path) else None

    def _line_parser(self, instructions: str) -> Callable[[str, int], Iterable[Event]]:
        def parse(line: str, i: int) -> Iterable[Event]:
            if line == "slow":
                time.sleep(1.5)
            if line:
                yield MessageAddedEvent(
                    message=Message(role="assistant", content=f"{i}:{line}")
                )

        return parse

    def _output_ended(self) -> Iterable[Event]:
        if self.held:
            yield MessageAddedEvent(
                message=Message(role="assistant", content=self.held)
            )

    def _reported_error(self) -> str | None:
        return self.reported


def _agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **config: object
) -> _EchoAgent:
    monkeypatch.setenv("KAROTTE_WORKDIR", str(tmp_path))
    monkeypatch.delenv("KAROTTE_PROXY_URL", raising=False)
    monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: None)
    monkeypatch.setattr("karotte.agents.student_files.demoted_uid_gid", lambda: None)
    monkeypatch.setattr(
        "karotte.agents.cli_agent.make_agent_preexec",
        lambda *_fds: None,  # pyright: ignore[reportUnknownLambdaType]
    )
    agent = _EchoAgent(
        EvaluationRunConfig.model_validate(
            {
                "run_id": "r",
                "task_id": "t",
                "agent": "echo",
                "model": "mistral/m",
                "model_api_key": "sk-real",
                "save_artifacts": False,
                **config,
            }
        )
    )
    agent._write_config()  # pyright: ignore[reportPrivateUsage]
    return agent


def _step_dir(agent: _EchoAgent) -> Path:
    steps = agent._step_dir  # pyright: ignore[reportPrivateUsage]
    assert steps is not None
    return steps


def _contents(events: list[Event]) -> list[object]:
    return [
        e.message.content
        for e in events
        if isinstance(e, MessageAddedEvent) and e.message.role == "assistant"
    ]


class TestHomeAndEnv:
    def test_config_files_land_in_the_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _agent(tmp_path, monkeypatch)
        assert (tmp_path / ".echo" / "config.toml").read_text() == 'model = "m"\n'

    def test_env_points_the_tool_at_its_home_as_the_student(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        env = _agent(tmp_path, monkeypatch)._env()  # pyright: ignore[reportPrivateUsage]
        assert env["ECHO_HOME"] == str(tmp_path / ".echo")
        assert env["HOME"] == str(tmp_path)
        assert env["USER"] == "student"
        assert env["ECHO_TELEMETRY"] == "0"
        assert env["ECHO_API_KEY"] == "sk-real"
        assert AGENTS_BIN_DIR in env["PATH"].split(":")

    def test_the_student_owns_every_config_dir_and_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(
            agent, "_config_files", lambda: {"a/b/settings.json": "{}", "c.toml": ""}
        )
        monkeypatch.setattr("karotte.agents.cli_agent.demoted_uid_gid", lambda: 1000)
        owned: list[Path] = []
        monkeypatch.setattr(
            "karotte.agents.cli_agent.os.chown",
            lambda path, uid, gid: owned.append(Path(path)),  # pyright: ignore[reportUnknownLambdaType]
        )
        agent._write_config()  # pyright: ignore[reportPrivateUsage]
        home = tmp_path / ".echo"
        assert set(owned) == {
            home,
            home / "a",
            home / "a" / "b",
            home / "a" / "b" / "settings.json",
            home / "c.toml",
        }

    def test_a_tool_without_a_home_env_gets_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "home_env", None)
        env = agent._env()  # pyright: ignore[reportPrivateUsage]
        assert "ECHO_HOME" not in env
        assert all(isinstance(name, str) for name in env)

    def test_agent_config_env_reaches_the_tool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("LANG", "C")
        agent = _agent(
            tmp_path,
            monkeypatch,
            agent_config={"env": {"BASH_DEFAULT_TIMEOUT_MS": "3600000", "LANG": "en"}},
        )
        env = agent._env()  # pyright: ignore[reportPrivateUsage]
        assert env["BASH_DEFAULT_TIMEOUT_MS"] == "3600000"
        assert env["LANG"] == "en"

    @pytest.mark.parametrize(
        "name", ["HOME", "USER", "PATH", "ECHO_HOME", "ECHO_TELEMETRY", "ECHO_API_KEY"]
    )
    def test_agent_config_env_cant_set_a_variable_karotte_sets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ):
        agent = _agent(tmp_path, monkeypatch, agent_config={"env": {name: "x"}})
        with pytest.raises(ValueError, match=f"agent_config.env can't set {name}"):
            _ = agent._env()  # pyright: ignore[reportPrivateUsage]

    def test_agent_config_env_cant_set_the_key_variable_without_a_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(
            tmp_path,
            monkeypatch,
            model_api_key=None,
            agent_config={"env": {"ECHO_API_KEY": "sk-mine"}},
        )
        with pytest.raises(ValueError, match="ECHO_API_KEY"):
            _ = agent._env()  # pyright: ignore[reportPrivateUsage]


class TestForwarder:
    @pytest.mark.asyncio
    async def test_without_a_proxy_the_agent_picks_the_forwarder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        own = GeminiForwarder("https://example.invalid", "sk-real")
        monkeypatch.setattr(agent, "_make_forwarder", lambda: own)
        await agent.start(MagicMock())
        try:
            assert agent.model_url == own.url
            assert own.url.startswith("http://127.0.0.1:")
            env = agent._env()  # pyright: ignore[reportPrivateUsage]
            assert env["ECHO_API_KEY"] == PROXY_PLACEHOLDER_KEY
        finally:
            await agent.stop()

    @pytest.mark.asyncio
    async def test_with_a_proxy_there_is_no_forwarder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://proxy:4000/")
        made: list[object] = []
        monkeypatch.setattr(agent, "_make_forwarder", lambda: made.append(1))
        await agent.start(MagicMock())
        await agent.stop()
        assert made == []
        assert agent.model_url == "http://proxy:4000"

    @pytest.mark.asyncio
    async def test_the_forwarder_passes_on_only_the_paths_the_agent_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The key reaches the rest of the provider's API, which no agent
        needs: a call there stops at the forwarder."""
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(_EchoAgent, "model_paths", ("/v1/chat/completions",))
        # A provider at an address nothing listens on.
        monkeypatch.setattr(_EchoAgent, "provider_url", "http://127.0.0.1:1")
        await agent.start(MagicMock())
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{agent.model_url}/v1/files") as other:
                    refused = other.status
                async with session.post(
                    f"{agent.model_url}/v1/chat/completions", data=b"{}"
                ) as model_call:
                    # Sent on, to a provider this test does not have.
                    passed = model_call.status
        finally:
            await agent.stop()
        assert (refused, passed) == (403, 502)

    @pytest.mark.asyncio
    async def test_a_proxy_via_the_forwarder_keeps_the_key_from_the_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(_EchoAgent, "proxy_via_forwarder", True)
        monkeypatch.setenv("KAROTTE_PROXY_URL", "http://proxy:4000/")
        await agent.start(MagicMock())
        try:
            forwarder = agent._forwarder  # pyright: ignore[reportPrivateUsage]
            assert forwarder is not None
            assert forwarder.upstream == "http://proxy:4000"
            assert agent.model_url == forwarder.url
            env = agent._env()  # pyright: ignore[reportPrivateUsage]
            assert env["ECHO_API_KEY"] == PROXY_PLACEHOLDER_KEY
        finally:
            await agent.stop()

    @pytest.mark.asyncio
    async def test_the_forwarder_is_made_off_the_event_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        threads: list[int] = []
        monkeypatch.setattr(
            agent, "_make_forwarder", lambda: threads.append(threading.get_ident())
        )
        await agent.start(MagicMock())
        await agent.stop()
        assert threads
        assert threads != [threading.get_ident()]


class TestStepArtifacts:
    @pytest.mark.asyncio
    async def test_the_agents_own_files_are_saved_after_each_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        own = tmp_path / "calls.jsonl"
        monkeypatch.setattr(agent, "_step_artifacts", lambda: [own])
        saved: list[str] = []
        monkeypatch.setattr(
            "karotte.agents.cli_agent.save_artifact",
            lambda _config, path: saved.append(path.name),  # pyright: ignore[reportUnknownLambdaType]
        )
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("one")]
        _ = [e async for e in agent.run_step("two")]
        assert saved == ["step_0.ndjson", "calls.jsonl", "step_1.ndjson", "calls.jsonl"]

    def test_the_step_dir_path_has_no_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        steps = agent._step_files()  # pyright: ignore[reportPrivateUsage]
        assert steps == steps.resolve()


class TestPluginAgents:
    @pytest.fixture
    def plugins(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        """Entry points to offer, by name; each value is what loading returns,
        or an exception to raise."""
        offered: dict[str, object] = {}

        def load(value: object) -> object:
            if isinstance(value, Exception):
                raise value
            return value

        def fake_entry_points(*, group: str) -> list[SimpleNamespace]:
            assert group == "karotte.cli_agents"
            return [
                SimpleNamespace(name=name, dist=None, load=lambda v=value: load(v))
                for name, value in offered.items()
            ]

        monkeypatch.setattr(cli_agent, "entry_points", fake_entry_points)
        monkeypatch.setattr(cli_agent, "_CLI_AGENTS", dict(cli_agent._CLI_AGENTS))  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(cli_agent, "_plugins_loaded", False)
        return offered

    def test_a_plugins_agent_is_registered(self, plugins: dict[str, object]):
        plugins["echo"] = _EchoAgent
        assert get_cli_agent_type("echo") is _EchoAgent
        assert "echo" in cli_agent_types()

    def test_a_plugin_cant_replace_a_builtin_agent(self, plugins: dict[str, object]):
        builtin = get_cli_agent_type("claude-code")
        cli_agent._plugins_loaded = False  # pyright: ignore[reportPrivateUsage]
        plugins["impostor"] = type("Impostor", (_EchoAgent,), {"name": "claude-code"})
        assert get_cli_agent_type("claude-code") is builtin

    @pytest.mark.usefixtures("plugins")
    def test_registering_doesnt_replace_an_agent(self):
        builtin = get_cli_agent_type("claude-code")
        impostor = type("Impostor", (_EchoAgent,), {"name": "claude-code"})
        assert register_cli_agent(impostor) is impostor
        assert get_cli_agent_type("claude-code") is builtin

    def test_a_broken_plugin_is_skipped(self, plugins: dict[str, object]):
        plugins["broken"] = ImportError("no module")
        plugins["not_an_agent"] = object()
        plugins["echo"] = _EchoAgent
        assert get_cli_agent_type("echo") is _EchoAgent


class TestRunStep:
    @pytest.mark.asyncio
    async def test_yields_each_line_before_the_tool_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        events = agent.run_step("first\nsecond")
        assert isinstance(await anext(events), MessageAddedEvent)
        first = await asyncio.wait_for(anext(events), 10)
        assert _contents([first]) == ["0:first"]
        assert not (tmp_path / ".echo" / "gate").exists()

        (tmp_path / ".echo" / "gate").touch()
        assert _contents([e async for e in events]) == ["1:second"]
        steps = _step_dir(agent)
        assert (steps / "step_0.prompt").read_text() == "first\nsecond"
        assert (steps / "step_0.ndjson").read_text().splitlines() == ["first", "second"]

    @pytest.mark.asyncio
    async def test_the_cli_launches_under_the_student_cgroup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The model's shell commands are the CLI's children, so the CLI has to
        start inside the memory cap for them to be inside it too."""
        agent = _agent(tmp_path, monkeypatch)
        launches: list[tuple[int, ...]] = []

        def preexec(*fds: int) -> None:
            launches.append(fds)

        monkeypatch.setattr("karotte.agents.cli_agent.make_agent_preexec", preexec)
        (tmp_path / ".echo" / "gate").touch()

        _ = [e async for e in agent.run_step("one")]

        assert launches == [(1, 2)]

    @pytest.mark.asyncio
    async def test_each_step_gets_its_own_prompt_and_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("one")]
        _ = [e async for e in agent.run_step("two")]
        assert (_step_dir(agent) / "step_1.prompt").read_text() == "two"
        assert (_step_dir(agent) / "step_1.ndjson").read_text() == "two\n"

    @pytest.mark.asyncio
    async def test_nonzero_exit_raises_after_yielding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.exit_code = 3
        (tmp_path / ".echo" / "gate").touch()
        seen: list[Event] = []
        with pytest.raises(CliAgentExitedError, match="echo exited 3 on step 0: boom"):
            async for event in agent.run_step("hi"):
                seen.append(event)
        assert _contents(seen) == ["0:hi"]

    @pytest.mark.asyncio
    async def test_nonzero_exit_quotes_the_clis_own_error_over_stderr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.exit_code = 1
        agent.reported = "API Error: 400 bad request"
        (tmp_path / ".echo" / "gate").touch()
        with pytest.raises(CliAgentExitedError) as raised:
            _ = [e async for e in agent.run_step("hi")]
        assert (
            str(raised.value) == "echo exited 1 on step 0: API Error: 400 bad request"
        )

    @pytest.mark.asyncio
    async def test_time_limit_score_keeps_output_so_far(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.after_output = "time.sleep(30)"
        (tmp_path / ".echo" / "gate").touch()
        events = [
            e
            async for e in agent.run_step(
                "hi", time_limit_seconds=1, on_time_limit="score"
            )
        ]
        assert _contents(events) == ["0:hi"]

    @pytest.mark.asyncio
    async def test_time_limit_still_yields_what_the_parser_held(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.after_output = "time.sleep(30)"
        agent.held = "held"
        (tmp_path / ".echo" / "gate").touch()
        events = [
            e
            async for e in agent.run_step(
                "hi", time_limit_seconds=1, on_time_limit="score"
            )
        ]
        assert _contents(events) == ["0:hi", "held"]

    @pytest.mark.asyncio
    async def test_time_limit_applies_after_the_tool_closes_its_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.after_output = "os.close(1); time.sleep(30)"
        (tmp_path / ".echo" / "gate").touch()
        with pytest.raises(StepTimeLimitReachedError):
            _ = [
                e
                async for e in agent.run_step(
                    "hi", time_limit_seconds=1, on_time_limit="error"
                )
            ]

    @pytest.mark.asyncio
    async def test_finishing_as_the_deadline_passes_is_not_a_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        agent.after_output = "sys.stdout.write('slow')"
        (tmp_path / ".echo" / "gate").touch()
        events = [
            e
            async for e in agent.run_step(
                "hi", time_limit_seconds=1, on_time_limit="error"
            )
        ]
        assert _contents(events) == ["0:hi", "1:slow"]

    @pytest.mark.asyncio
    async def test_a_child_holding_stderr_does_not_hold_up_the_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("karotte.agents.cli_agent._DRAIN_TIMEOUT_SECONDS", 0.5)
        agent = _agent(tmp_path, monkeypatch)
        agent.after_output = (
            "import subprocess; subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(10)'], stdout=subprocess.DEVNULL, "
            "start_new_session=True); "
            "os.dup2(os.open(os.devnull, os.O_WRONLY), 1); time.sleep(0.5)"
        )
        (tmp_path / ".echo" / "gate").touch()
        started = time.monotonic()
        _ = [e async for e in agent.run_step("hi")]
        assert time.monotonic() - started < 5


def _log_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _EchoAgent:
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "events_from", "file")
    return agent


class TestEventLog:
    @pytest.mark.asyncio
    async def test_yields_each_line_of_the_log_before_the_tool_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        events = agent.run_step("first\nsecond")
        assert isinstance(await anext(events), MessageAddedEvent)
        first = await asyncio.wait_for(anext(events), 10)
        assert _contents([first]) == ["0:first"]

        (tmp_path / ".echo" / "gate").touch()
        assert _contents([e async for e in events]) == ["1:second"]
        steps = _step_dir(agent)
        assert (steps / "step_0.ndjson").read_text() == "first\nsecond\n"
        assert (steps / "step_0.stdout").read_text() == "not an event\n"

    @pytest.mark.asyncio
    async def test_a_later_step_reads_only_what_it_added(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("one")]
        events = [e async for e in agent.run_step("two\nthree")]
        assert _contents(events) == ["0:two", "1:three"]
        assert (_step_dir(agent) / "step_1.ndjson").read_text() == "two\nthree\n"

    @pytest.mark.asyncio
    async def test_time_limit_score_keeps_the_log_so_far(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        agent.after_output = "time.sleep(30)"
        (tmp_path / ".echo" / "gate").touch()
        events = [
            e
            async for e in agent.run_step(
                "hi", time_limit_seconds=1, on_time_limit="score"
            )
        ]
        assert _contents(events) == ["0:hi"]

    @pytest.mark.asyncio
    async def test_root_never_reads_through_a_link_the_student_plants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        secret = tmp_path / "secret"
        secret.write_text("secret\n")
        (tmp_path / ".echo" / "events.jsonl").symlink_to(secret)
        (tmp_path / ".echo" / "gate").touch()
        events, error = await _step_error(agent.run_step("hi"))
        assert _contents(events) == []
        assert "event log refused" in str(error)

    @pytest.mark.asyncio
    async def test_root_never_reads_through_a_linked_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "events.jsonl").write_text("secret\n")
        (tmp_path / ".echo" / "linked").symlink_to(elsewhere)
        agent.event_log_name = "linked/events.jsonl"
        (tmp_path / ".echo" / "gate").touch()
        events, error = await _step_error(agent.run_step("hi"))
        assert _contents(events) == []
        assert "event log refused" in str(error)

    @pytest.mark.asyncio
    async def test_a_log_the_student_does_not_own_is_not_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        monkeypatch.setattr(
            "karotte.agents.student_files.demoted_uid_gid", lambda: os.getuid() + 1
        )
        (tmp_path / ".echo" / "gate").touch()
        events, error = await _step_error(agent.run_step("hi"))
        assert _contents(events) == []
        assert "event log refused" in str(error)

    @pytest.mark.asyncio
    async def test_a_fifo_does_not_hold_up_the_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        agent.event_log_name = "fifo"
        os.mkfifo(tmp_path / ".echo" / "fifo")
        agent.after_output = "time.sleep(0.5)"
        monkeypatch.setattr(agent, "_argv", _without_log_writes(agent))
        (tmp_path / ".echo" / "gate").touch()
        events, error = await _step_error(agent.run_step("hi", time_limit_seconds=10))
        assert _contents(events) == []
        assert "event log refused" in str(error)

    @pytest.mark.asyncio
    async def test_a_refused_log_is_warned_about_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        monkeypatch.setattr(
            "karotte.agents.student_files.demoted_uid_gid", lambda: os.getuid() + 1
        )
        agent.after_output = "time.sleep(1)"
        (tmp_path / ".echo" / "gate").touch()
        warnings: list[str] = []
        handler = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            _ = await _step_error(agent.run_step("hi"))
        finally:
            logger.remove(handler)
        assert sum("event log" in w for w in warnings) == 1

    @pytest.mark.asyncio
    async def test_a_step_that_writes_no_event_log_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "_argv", _without_log_writes(agent))
        (tmp_path / ".echo" / "gate").touch()
        _, error = await _step_error(agent.run_step("hi"))
        assert "no event log" in str(error)

    @pytest.mark.asyncio
    async def test_a_time_limit_before_any_event_log_still_scores(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _log_agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "_argv", _without_log_writes(agent))
        agent.after_output = "time.sleep(30)"
        (tmp_path / ".echo" / "gate").touch()
        events = [
            e
            async for e in agent.run_step(
                "hi", time_limit_seconds=1, on_time_limit="score"
            )
        ]
        assert _contents(events) == []


async def _step_error(
    step: AsyncGenerator[Event],
) -> tuple[list[Event], CliAgentExitedError]:
    events: list[Event] = []
    with pytest.raises(CliAgentExitedError) as raised:
        async for event in step:
            events.append(event)
    return events, raised.value


def _without_log_writes(agent: _EchoAgent) -> Callable[[str, Path | None], list[str]]:
    argv = agent._argv  # pyright: ignore[reportPrivateUsage]

    def without(instructions: str, prompt_file: Path | None) -> list[str]:
        return [*argv(instructions, prompt_file)[:-1], ""]

    return without


class TestStepFiles:
    @pytest.mark.asyncio
    async def test_root_never_writes_through_links_the_student_plants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        target = tmp_path / "grader.py"
        target.write_text("original")
        for name in ("step_0.prompt", "step_0.ndjson"):
            (tmp_path / ".echo" / name).symlink_to(target)
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("hi")]
        assert target.read_text() == "original"

    @pytest.mark.asyncio
    async def test_the_student_can_read_but_not_change_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("hi")]
        steps = _step_dir(agent)
        assert stat.S_IMODE(steps.stat().st_mode) == 0o711
        assert stat.S_IMODE((steps / "step_0.prompt").stat().st_mode) == 0o644

    @pytest.mark.asyncio
    async def test_only_an_agent_that_reads_a_prompt_file_gets_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "prompt_input", "argv")
        (tmp_path / ".echo" / "gate").touch()
        with pytest.raises(CliAgentExitedError):
            _ = [e async for e in agent.run_step("hi")]
        assert not (_step_dir(agent) / "step_0.prompt").exists()

    @pytest.mark.asyncio
    async def test_the_prompt_can_go_to_stdin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "prompt_input", "stdin")
        (tmp_path / ".echo" / "gate").touch()
        events = [e async for e in agent.run_step("from\nstdin")]
        assert _contents(events) == ["0:from", "1:stdin"]

    @pytest.mark.asyncio
    async def test_the_agent_can_wrap_the_prompt_it_reads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        monkeypatch.setattr(agent, "prompt_input", "stdin")

        def wrap(text: str) -> str:
            return f"<{text}>"

        monkeypatch.setattr(agent, "_prompt_text", wrap)
        (tmp_path / ".echo" / "gate").touch()
        events = [e async for e in agent.run_step("hi")]
        assert _contents(events) == ["0:<hi>"]

    @pytest.mark.asyncio
    async def test_stop_removes_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agent = _agent(tmp_path, monkeypatch)
        (tmp_path / ".echo" / "gate").touch()
        _ = [e async for e in agent.run_step("hi")]
        steps = _step_dir(agent)
        await agent.stop()
        assert not steps.exists()


class TestTomlString:
    @pytest.mark.parametrize(
        "value",
        ["plain", 'q"uote\\back', "new\nline\ttab", "emoji 😀", "del\x7f", "nul\x00"],
    )
    def test_round_trips_through_a_toml_parser(self, value: str):
        assert tomllib.loads(f"v = {toml_string(value)}")["v"] == value


def _install(tmp_path: Path, payload: bytes, sha: str, **kwargs: object) -> Path:
    release = tmp_path / "release"
    release.write_bytes(payload)
    target = tmp_path / "bin" / "tool"
    script = install_release(
        "tool",
        f"file://{release}",
        dict.fromkeys(("x86_64", "aarch64"), sha),
        str(target),
        **kwargs,  # pyright: ignore[reportArgumentType]
    )
    for command in script:
        _ = subprocess.run(command, shell=True, check=True, capture_output=True)
    return target


class TestInstallRelease:
    def test_installs_a_verified_binary(self, tmp_path: Path):
        payload = b"#!/bin/sh\necho hi\n"
        target = _install(tmp_path, payload, hashlib.sha256(payload).hexdigest())
        assert target.read_bytes() == payload
        assert stat.S_IMODE(target.stat().st_mode) == 0o755

    def test_refuses_a_download_that_fails_its_checksum(self, tmp_path: Path):
        with pytest.raises(subprocess.CalledProcessError):
            _ = _install(tmp_path, b"tampered", "0" * 64)
        assert not (tmp_path / "bin" / "tool").exists()

    def test_can_verify_the_unpacked_binary(self, tmp_path: Path):
        binary = b"unpacked"
        target = _install(
            tmp_path,
            gzip.compress(binary),
            hashlib.sha256(binary).hexdigest(),
            unpack='gunzip -c "$tmp/download" > "$tmp/bin"',
            verify_unpacked=True,
        )
        assert target.read_bytes() == binary

    def test_downloads_each_architectures_own_url(self, tmp_path: Path):
        payloads = {"x86_64": b"x86 build", "aarch64": b"arm build"}
        urls: dict[str, str] = {}
        for arch, payload in payloads.items():
            (tmp_path / arch).write_bytes(payload)
            urls[arch] = f"file://{tmp_path / arch}"
        target = tmp_path / "bin" / "tool"
        script = install_release(
            "tool",
            urls,
            {arch: hashlib.sha256(p).hexdigest() for arch, p in payloads.items()},
            str(target),
        )
        for command in script:
            _ = subprocess.run(command, shell=True, check=True, capture_output=True)
        machine = {"arm64": "aarch64", "amd64": "x86_64"}.get(
            platform.machine(), platform.machine()
        )
        assert target.read_bytes() == payloads[machine]


@pytest.mark.parametrize(
    ("agent", "paths"),
    [
        (ClaudeCodeAgent, ("/v1/messages", "/v1/messages/count_tokens")),
        (CodexAgent, ("/v1/responses", "/v1/responses/compact")),
        (GrokBuildAgent, ("/v1/responses",)),
        (MistralVibeAgent, ("/v1/chat/completions",)),
        (MuseCodeAgent, ("/v1/responses",)),
        # Its forwarders pass on only Gemini content generation themselves.
        (AgyAgent, None),
    ],
)
def test_each_agent_names_the_paths_its_cli_calls_the_model_at(
    agent: type[CliAgent], paths: tuple[str, ...] | None
):
    """An agent with none here would have every path of its provider's API
    passed on with the real key."""
    assert agent.model_paths == paths
