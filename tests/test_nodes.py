import os
import socket
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from karotte import nodes
from karotte.confinement import DISK_BUDGET_ENV_VAR, GIB
from karotte.container import NODE_KEY_ENV
from karotte.engine_runtime import EngineBackend
from karotte.hardware import HardwareLimits
from karotte.nodes import NODE_PEERS_ENV, start_head
from karotte.run_helpers import run_containerized
from karotte.runtime import RunStartError
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from tests.conftest import register_hardware_plugins


def _two_nodes(hardware: str) -> HardwareLimits | None:
    return HardwareLimits(nodes=2) if hardware == "cluster" else None


def _free(nbytes: int | None) -> Callable[[EngineBackend], int | None]:
    return lambda _backend: nbytes


@pytest.fixture(autouse=True)
def _plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    register_hardware_plugins(monkeypatch, limits={"a": _two_nodes})


def test_a_run_on_one_node_starts_no_nodes(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(NODE_PEERS_ENV, raising=False)
    assert start_head(None, [8001]) == []


@pytest.mark.parametrize(("hardware", "peers"), [("cluster", "a"), (None, "a,b")])
def test_node_0_refuses_a_launch_with_the_wrong_node_count(
    monkeypatch: pytest.MonkeyPatch, hardware: str | None, peers: str
):
    monkeypatch.setenv(NODE_PEERS_ENV, peers)
    with pytest.raises(RuntimeError, match="the launcher started"):
        _ = start_head(hardware, [8001])


def test_docker_runs_the_other_nodes_beside_node_0_and_stops_them(
    monkeypatch: pytest.MonkeyPatch, sample_config: EvaluationRunConfig
):
    monkeypatch.setenv(NODE_KEY_ENV, "key")
    monkeypatch.setattr(EngineBackend, "_free_disk_bytes", _free(100 * GIB))
    commands: list[list[str]] = []

    def record(command: list[str], **_: Any) -> MagicMock:
        commands.append(command)
        return MagicMock(returncode=0, stdout="")

    task = MagicMock(required_hardware="cluster")
    with (
        patch("karotte.engine_runtime.load_task", return_value=task),
        patch("karotte.engine_runtime.subprocess.run", record),
        patch("karotte.runtime.subprocess.run", record),
    ):
        run_containerized(
            sample_config, "docker", dev=False, log_file=None, parallel_runs=2
        )

    network = f"karotte_run_{sample_config.run_id}"
    worker = f"{network}_node1"
    peers = f"{NODE_PEERS_ENV}={network},{worker}"
    rm, create, start, head, stop, remove = commands
    assert rm == ["docker", "network", "rm", network]
    assert create == ["docker", "network", "create", network]
    assert start[:3] == ["docker", "run", "--detach"]
    assert start[-2:] == ["/root/.venv/bin/karotte", "node"]
    for command in (start, head):
        assert command[command.index("--network") + 1] == network
        assert peers in command
        assert f"{NODE_KEY_ENV}=key" in command
        # 80% of the free disk, split between 2 nodes of 2 runs.
        assert f"{DISK_BUDGET_ENV_VAR}={20 * GIB}" in command
    assert head[head.index("--name") + 1] == network
    assert head[head.index("--hostname") + 1] == "node-0"
    assert start[start.index("--hostname") + 1] == "node-1"
    assert "--publish" in head and "--publish" not in start
    assert stop == ["docker", "kill", worker]
    assert remove == ["docker", "network", "rm", network]


def test_a_node_docker_cannot_start_fails_the_run_and_is_cleaned_up(
    monkeypatch: pytest.MonkeyPatch, sample_config: EvaluationRunConfig
):
    monkeypatch.setenv(NODE_KEY_ENV, "key")
    monkeypatch.setattr(EngineBackend, "_free_disk_bytes", _free(None))
    commands: list[list[str]] = []

    def record(command: list[str], **_: Any) -> MagicMock:
        commands.append(command)
        failed = command[1:3] == ["run", "--detach"]
        return MagicMock(returncode=125 if failed else 0, stderr="no such image")

    task = MagicMock(required_hardware="cluster")
    with (
        patch("karotte.engine_runtime.load_task", return_value=task),
        patch("karotte.engine_runtime.subprocess.run", record),
        pytest.raises(RunStartError, match="no such image"),
    ):
        run_containerized(sample_config, "docker", dev=False, log_file=None)

    network = f"karotte_run_{sample_config.run_id}"
    assert commands[-2:] == [
        ["docker", "kill", f"{network}_node1"],
        ["docker", "network", "rm", network],
    ]


def test_several_nodes_need_openssh_in_the_image(monkeypatch: pytest.MonkeyPatch):
    def missing(name: str) -> str:
        raise FileNotFoundError(name)

    monkeypatch.setenv(NODE_PEERS_ENV, "a,b")
    monkeypatch.setattr(nodes, "trusted_binary", missing)
    with pytest.raises(RuntimeError, match="needs OpenSSH in the image"):
        _ = start_head("cluster", [8001])


def test_a_node_that_never_answers_ends_the_wait(monkeypatch: pytest.MonkeyPatch):
    def unresolved(*_: Any) -> None:
        raise OSError("Name or service not known")

    monkeypatch.setattr("karotte.nodes.socket.getaddrinfo", unresolved)
    with pytest.raises(nodes.NodesNotReadyError, match="Name or service not known"):
        _ = nodes._wait_for("b", time.monotonic())  # pyright: ignore[reportPrivateUsage]


def test_a_nodes_disk_share_is_capped_at_the_plugins_disk(
    monkeypatch: pytest.MonkeyPatch,
):
    register_hardware_plugins(
        monkeypatch,
        limits={"a": lambda _hw: HardwareLimits(nodes=2, disk_bytes=5 * GIB)},  # pyright: ignore[reportUnknownLambdaType]
    )
    monkeypatch.setattr(EngineBackend, "_free_disk_bytes", _free(100 * GIB))
    args = EngineBackend("docker")._node_args("r", "cluster", 1)  # pyright: ignore[reportPrivateUsage]
    assert f"{DISK_BUDGET_ENV_VAR}={5 * GIB}" in args


def test_a_login_gets_no_pid_namespace_of_its_own(monkeypatch: pytest.MonkeyPatch):
    """What it starts must outlive it, so it is the bare sshd behind the plain
    demotion, not a tool session's command."""
    started: list[tuple[str, object]] = []

    def popen(argv: list[str], *, preexec_fn: object, **_: Any) -> None:
        started.append((argv[0], preexec_fn))

    def sshd(name: str) -> str:
        return f"/usr/sbin/{name}"

    def demotion(*, join: object) -> str:
        del join
        return "demote"

    monkeypatch.setattr(nodes, "trusted_binary", sshd)
    monkeypatch.setattr(nodes, "make_preexec", demotion)
    monkeypatch.setattr("karotte.nodes.subprocess.Popen", popen)
    with socket.socket() as connection:
        _ = nodes._student_session(connection)  # pyright: ignore[reportPrivateUsage]
    assert started == [("/usr/sbin/sshd", "demote")]


def test_several_nodes_are_refused_on_gvisor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(NODE_PEERS_ENV, "a,b")
    monkeypatch.setattr(nodes, "network_needs_namespace", lambda: True)
    with pytest.raises(RuntimeError, match="gVisor can't run a task on several nodes"):
        _ = start_head("cluster", [8001])


def test_a_root_session_starts_with_the_harness_environment_but_no_secret(
    monkeypatch: pytest.MonkeyPatch,
):
    """sshd starts a session with no environment: a judge's python would lose
    PYTHONSAFEPATH and import from a directory the student can write."""
    monkeypatch.setattr(os, "environ", {
        "PYTHONSAFEPATH": "1",
        "PATH": "/opt/a b:/usr/bin",
        NODE_KEY_ENV: "key",
        "QUOTED": 'a"b',
        "LINES": "a\nb",
    })  # fmt: skip

    assert nodes._harness_env() == '"PYTHONSAFEPATH=1" "PATH=/opt/a b:/usr/bin"'  # pyright: ignore[reportPrivateUsage]
