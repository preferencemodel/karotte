import asyncio
import importlib
import itertools
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, final, override

import litellm
import pytest
import pytest_asyncio

import karotte.load_tasks
from karotte import Step, Task
from karotte.hardware import (
    CONTAINER_RUN_ARGS_ENTRY_POINT_GROUP,
    DEFAULT_HARDWARE_ENTRY_POINT_GROUP,
    HARDWARE_LIMITS_ENTRY_POINT_GROUP,
)
from karotte.judges.regex_judge import RegexJudge
from karotte.mcp_servers.http_mcp_server import HttpMcpServer, run_server
from karotte.plugin_path import PLUGIN_PATH_ENV
from karotte.providers import SERVICE_TIER_ENV
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.http_mcp_server_config import HttpMcpServerConfig
from karotte.schemas.transcript import Transcript
from karotte.subprocess import (
    HARNESS_SECRET_ENTRY_POINT_GROUP,
    PLATFORM_TOOLING_ENTRY_POINT_GROUP,
    harness_secret_env,
    reset_harness_secret_env,
)
from karotte.tools.bash import _BashSession, bash  # pyright: ignore[reportPrivateUsage]
from karotte.update_env import INDEX_OVERRIDE_VARS

# The characterization env is an `environment` package that only the MCP server
# subprocess may import (via PYTHONPATH). Importing it in the test process (e.g.
# through test collection) would make `environment.tools` visible
# to in-process `discover_tools` calls.
collect_ignore = ["resources/characterization_env"]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if sys.platform == "linux" and os.geteuid() == 0:
        return
    skip = pytest.mark.skip(reason="needs Linux + root")
    for item in items:
        if "requires_root" in item.keywords:
            item.add_marker(skip)


class Step42(Step):
    @property
    @override
    def instructions(self) -> str:
        return "Step 42."

    @property
    @override
    def judge(self) -> RegexJudge:
        return RegexJudge([re.compile(r"answer.*\b42\b")])


class Step43(Step):
    @property
    @override
    def instructions(self) -> str:
        return "Step 43."

    @property
    @override
    def judge(self) -> RegexJudge:
        return RegexJudge([re.compile(r"answer.*\b43\b")])


@final
class TestTask(Task):
    __test__ = False
    id = "test-task"

    @property
    @override
    def system_prompt(self) -> str | None:
        return None

    @property
    @override
    def tools(self):
        return ["bash"]

    @property
    @override
    def steps(self):
        return [
            Step42(config=self.config),
            Step43(config=self.config),
        ]


# Each xdist worker hands out ports from its own block, below Linux's ephemeral
# range (32768+). A port from bind(0) is ephemeral: between closing the probe
# socket and the server binding it, another worker's probe or any outgoing
# connection can take it, and the server then fails with "address in use".
_FIRST_TEST_PORT = 20000
_PORTS_PER_WORKER = 300
_MAX_WORKERS = 40


def _worker_ports() -> Iterator[int]:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    index = int(worker.removeprefix("gw")) % _MAX_WORKERS
    start = _FIRST_TEST_PORT + index * _PORTS_PER_WORKER
    return itertools.cycle(range(start, start + _PORTS_PER_WORKER))


_ports = _worker_ports()


def find_free_port() -> int:
    """Find a free port on localhost that no other xdist worker hands out."""
    for _ in range(_PORTS_PER_WORKER):
        port = next(_ports)
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            try:
                s.bind(("", port))
            except OSError:
                continue
        return port
    raise RuntimeError("No free port in this worker's block")


_CHARACTERIZATION_ENV_DIR = Path(__file__).parent / "resources" / "characterization_env"


@pytest_asyncio.fixture
async def characterization_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[HttpMcpServer]:
    """A real MCP server subprocess that can discover the deterministic
    characterization tools via `environment.tools` on its PYTHONPATH."""
    existing = os.environ.get("PYTHONPATH")
    pythonpath = str(_CHARACTERIZATION_ENV_DIR)
    if existing:
        pythonpath = f"{pythonpath}{os.pathsep}{existing}"
    monkeypatch.setenv("PYTHONPATH", pythonpath)

    config = HttpMcpServerConfig(host="0.0.0.0", port=find_free_port())
    with run_server(config) as server:
        yield server


@pytest_asyncio.fixture(scope="function")
async def mcp_server() -> AsyncGenerator[HttpMcpServer]:
    free_port = find_free_port()
    config = HttpMcpServerConfig(host="0.0.0.0", port=free_port)

    with run_server(config) as server:
        yield server


@pytest_asyncio.fixture
async def bash_tool(monkeypatch: pytest.MonkeyPatch):
    # Production hardcodes the hardened absolute path /usr/bin/bash. That path
    # does not exist on every dev platform (e.g. macOS ships bash elsewhere and
    # its system /bin/bash is too old to import BASHOPTS from the environment),
    # so point the session at a real, modern bash when it is missing.
    if not Path(*_BashSession._command).exists():  # pyright: ignore[reportPrivateUsage]
        bash_path = shutil.which("bash")
        if bash_path is None:
            pytest.skip("no bash binary found on PATH")
        monkeypatch.setattr(_BashSession, "_command", [bash_path])

    tool = bash()
    try:
        yield tool
    finally:
        await tool.dispose()


@pytest.fixture
def transcript() -> Transcript:
    return Transcript(run_id="run_id")


@pytest.fixture
def sample_config():
    return EvaluationRunConfig(
        run_id="test_run",
        task_id="test-task",
        model="test_model",
        model_api_key="test_key",
        mcp_server_config=HttpMcpServerConfig(
            host="0.0.0.0",
            port=8080,
        ),
        transcript_file="out/transcript.json",
    )


@pytest.fixture
def test_task(sample_config: EvaluationRunConfig) -> TestTask:
    return TestTask(sample_config)


def install_fake_messages(
    monkeypatch: pytest.MonkeyPatch, messages: list[Message]
) -> None:
    """Provide `environment.fake_model.get_messages` the way a real env does."""
    module = ModuleType("environment.fake_model")
    module.get_messages = lambda _config: messages  # pyright: ignore[reportAttributeAccessIssue, reportUnknownLambdaType]
    monkeypatch.setitem(sys.modules, "environment.fake_model", module)


@pytest.fixture
def no_fake_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_messages(monkeypatch, [])


@pytest.fixture(autouse=True)
def fresh_confinement():
    """Sandbox detection and the confinement are cached per process, but tests
    flip the env var they are derived from."""
    from karotte.cgroups import (
        _student_groups,  # pyright: ignore[reportPrivateUsage]
    )
    from karotte.confinement import (
        _confinement_for,  # pyright: ignore[reportPrivateUsage]
        current_sandbox,
    )

    saved = os.environ.get("KAROTTE_SANDBOX")
    current_sandbox.cache_clear()
    _confinement_for.cache_clear()
    _student_groups.clear()
    yield
    if saved is None:
        os.environ.pop("KAROTTE_SANDBOX", None)
    else:
        os.environ["KAROTTE_SANDBOX"] = saved
    current_sandbox.cache_clear()
    _confinement_for.cache_clear()
    _student_groups.clear()


@pytest.fixture(autouse=True)
def _oom_score_to_a_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Tests call the student preexec in-process with setuid patched out; the
    real write would make pytest itself the first OOM victim."""
    monkeypatch.setattr(
        "karotte.subprocess.OOM_SCORE_ADJ", str(tmp_path / "oom_score_adj")
    )


@pytest.fixture(autouse=True)
def _websocket_ports_are_free(monkeypatch: pytest.MonkeyPatch):
    """Otherwise `karotte run` aborts when another test holds the default port."""

    def none_in_use(_ports: list[int]) -> list[int]:
        return []

    monkeypatch.setattr(
        importlib.import_module("karotte.cli.run"), "ports_in_use", none_in_use
    )


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch):
    """Fixture to set up test environment variables."""

    def get_task_loader_mock():
        def loader() -> list[type[Task]]:
            return [TestTask]

        return loader

    monkeypatch.setattr(karotte.load_tasks, "_get_task_loader", get_task_loader_mock)
    monkeypatch.setattr(karotte.load_tasks, "_environment_is_installed", lambda: True)
    for var in INDEX_OVERRIDE_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(SERVICE_TIER_ENV, raising=False)
    yield


@pytest.fixture
def assert_matches_golden() -> Callable[[str, Any], None]:
    """Compare data against tests/resources/golden/<name>, or rewrite it when
    UPDATE_GOLDEN is set."""

    def compare(name: str, data: Any) -> None:
        path = Path(__file__).parent / "resources" / "golden" / name
        if os.environ.get("UPDATE_GOLDEN"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2) + "\n")
        assert path.exists(), (
            f"Golden file {path} is missing. Generate it with UPDATE_GOLDEN=1."
        )
        assert data == json.loads(path.read_text()), (
            f"Behavior differs from golden file {name}. If the change is "
            "intentional, regenerate with UPDATE_GOLDEN=1 and review the diff."
        )

    return compare


@pytest.fixture(scope="session", name="resource_dir")
def resource_dir_fixture() -> Path:
    """Returns the path to the test resource directory.

    Returns:
        LocalPath: The resource directory path.
    """
    return Path(__file__).parent.joinpath("resources")


@pytest.fixture
def stalling_binary(tmp_path: Path) -> str:
    """An executable that hangs for 30s, to stand in for a stalled subprocess."""
    path = tmp_path / "stalling_binary"
    path.write_text("#!/bin/sh\nexec sleep 30\n")
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def hanging_open(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Make opening a given path hang, as a stalled FUSE or NFS open would."""
    real_open = os.open
    monkeypatch.setattr("karotte.demoted.OPEN_TIMEOUT_S", 0.3)

    def hang_on(path: Path) -> None:
        def fake_open(p: Any, *args: Any, **kwargs: Any) -> int:
            if os.fspath(p) == str(path):
                time.sleep(30)
            return real_open(p, *args, **kwargs)

        monkeypatch.setattr(os, "open", fake_open)

    return hang_on


def register_harness_secrets(monkeypatch: pytest.MonkeyPatch, **names: object) -> None:
    _register_subprocess_entry_points(
        monkeypatch, HARNESS_SECRET_ENTRY_POINT_GROUP, **names
    )


def register_platform_tooling_dirs(
    monkeypatch: pytest.MonkeyPatch, **names: object
) -> None:
    _register_subprocess_entry_points(
        monkeypatch, PLATFORM_TOOLING_ENTRY_POINT_GROUP, **names
    )


def _register_subprocess_entry_points(
    monkeypatch: pytest.MonkeyPatch, expected_group: str, **names: object
) -> None:
    def fake_entry_points(*, group: str) -> list[SimpleNamespace]:
        assert group == expected_group

        def loader(value: object) -> object:
            if isinstance(value, Exception):
                raise value
            return value

        return [
            SimpleNamespace(name=name, load=lambda v=value: loader(v))
            for name, value in names.items()
        ]

    monkeypatch.setattr("karotte.subprocess.entry_points", fake_entry_points)
    reset_harness_secret_env()


@pytest.fixture(scope="session")
def _real_harness_secrets() -> frozenset[str]:
    """Scanned before any test fakes ``os.stat`` or ``Path.read_text``."""
    reset_harness_secret_env()
    return harness_secret_env()


@pytest.fixture(autouse=True)
def _restore_harness_secrets(_real_harness_secrets: frozenset[str]) -> Iterator[None]:
    yield
    reset_harness_secret_env(_real_harness_secrets)


def register_hardware_plugins(
    monkeypatch: pytest.MonkeyPatch,
    *,
    default: dict[str, object] | None = None,
    limits: dict[str, object] | None = None,
    container_run_args: dict[str, object] | None = None,
) -> None:
    """Replace the installed hardware plugins; each dict maps entry point name to what it loads."""
    groups = {
        DEFAULT_HARDWARE_ENTRY_POINT_GROUP: default or {},
        HARDWARE_LIMITS_ENTRY_POINT_GROUP: limits or {},
        CONTAINER_RUN_ARGS_ENTRY_POINT_GROUP: container_run_args or {},
    }

    def loader(value: object) -> object:
        if isinstance(value, Exception):
            raise value
        return value

    def fake_entry_points(*, group: str) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name=name, load=lambda v=value: loader(v))
            for name, value in groups[group].items()
        ]

    monkeypatch.setattr("karotte.hardware.entry_points", fake_entry_points)


@pytest.fixture
def demoted_envs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str] | None]:
    """The ``env`` of every asyncio subprocess started, with a harness-only
    variable set that none of them may get."""
    monkeypatch.setenv(PLUGIN_PATH_ENV, "/root/.karotte-plugins/0")
    envs: list[dict[str, str] | None] = []
    create_subprocess_exec = asyncio.create_subprocess_exec

    async def recording(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        envs.append(kwargs.get("env"))
        return await create_subprocess_exec(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", recording)
    return envs


def assert_harness_env_withheld(envs: list[dict[str, str] | None]) -> None:
    assert envs
    for env in envs:
        assert env is not None and PLUGIN_PATH_ENV not in env


type Serve = Callable[[bytes], list[dict[str, Any]]]


@pytest.fixture
def fake_provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Serve]:
    """Answers every call with the given SSE stream; returns the request bodies."""
    servers: list[HTTPServer] = []

    def serve(stream: bytes) -> list[dict[str, Any]]:
        bodies: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                bodies.append(json.loads(self.rfile.read(n)))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self.wfile.write(stream)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()

        acompletion = litellm.acompletion

        async def to_server(**params: Any) -> Any:
            return await acompletion(
                **params, api_base=f"http://127.0.0.1:{server.server_port}"
            )

        monkeypatch.setattr("litellm.acompletion", to_server)
        return bodies

    yield serve
    for server in servers:
        server.shutdown()
