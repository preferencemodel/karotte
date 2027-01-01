import io
import json
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, final
from unittest.mock import patch

import pytest
import typer

from karotte import boxd_runtime, vm_host
from karotte.boxd_runtime import (
    CONFIG_PATH,
    QUOTA_DIR,
    BoxdBackend,
    BoxdRuntimeError,
    ExecRelay,
    boxd_problems,
    build_image,
    ignore_patterns,
    machine_size,
    pack_context,
    run_boxd,
    snapshot_name,
)
from karotte.build import get_container_build_command, require_builder
from karotte.forwarded_env import EXIT_ON_RUN_ERROR_ENV_VAR
from karotte.hardware import HardwareLimits, VmSize
from karotte.runtime import Launch, RunStartError, get_engine, runtime_backend
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from tests.conftest import register_hardware_plugins

GIB = 1 << 30


def _config(**update: object) -> EvaluationRunConfig:
    return EvaluationRunConfig.model_validate(
        {
            "run_id": "boxd-test",
            "task_id": "example-task",
            "model": "claude-sonnet-5",
            "model_api_key": "sk-secret",
            **update,
        }
    )


def _size(cpus: int, gib: int) -> VmSize:
    return VmSize(
        cpus=cpus,
        sandbox_memory_bytes=gib * GIB,
        vm_memory_bytes=(gib + 1) * GIB,
        disk_bytes=None,
    )


class TestWiring:
    def test_build_runs_the_boxd_builder(self):
        assert get_container_build_command("boxd", "/env") == [
            sys.executable,
            "-m",
            "karotte.boxd_runtime",
            "build",
            "/env",
        ]

    def test_build_secrets_are_refused(self):
        with pytest.raises(typer.BadParameter, match="boxd"):
            get_container_build_command("boxd", "/env", build_secrets=["uv=f"])

    def test_no_builder_binary_needed(self):
        require_builder("boxd")

    def test_run_containerized_starts_a_machine(self):
        from karotte.run_helpers import run_containerized

        config = _config()
        with patch("karotte.boxd_runtime.run_boxd") as run:
            run_containerized(
                config, "boxd", dev=False, build_context="/env", parallel_runs=2
            )

        run.assert_called_once()
        assert run.call_args.args == (config,)
        assert run.call_args.kwargs["build_context"] == "/env"

    def test_clean_up_and_stop(self):
        from karotte.run_helpers import clean_up_old_containers, stop_containers

        with patch("karotte.boxd_runtime.clean_up_machines") as clean_up:
            clean_up_old_containers("boxd", ["batch-0", "batch-1"])
        clean_up.assert_called_once_with("batch-")
        with patch("karotte.boxd_runtime.stop_machines") as stop:
            stop_containers("boxd", ["batch-0"])
        stop.assert_called_once_with(["batch-0"])


class TestBackend:
    def test_boxd_is_registered(self):
        backend = runtime_backend("boxd")

        assert isinstance(backend, BoxdBackend)
        assert backend.engine is None
        with pytest.raises(ValueError, match="boxd"):
            _ = get_engine("boxd")

    def test_a_machine_that_cant_start_fails_only_its_run(self):
        assert issubclass(BoxdRuntimeError, RunStartError)

    def test_preflight_aborts_on_what_boxd_cant_do(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(boxd_runtime, "boxd_installed", lambda: True)
        launch = Launch(
            required_hardware=None,
            mounts=["/data:/data"],
            plugin_mounts=[],
            dev=False,
            keep_containers=False,
            prepare_only=False,
            proxy_url=None,
        )

        with pytest.raises(typer.Abort):
            runtime_backend("boxd").preflight(launch)

    def test_the_module_loads_the_boxd_client_only_when_used(self):
        code = (
            "import sys; import karotte.boxd_runtime;" + " print('boxd' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )

        assert result.stdout.strip() == "False"


class TestMachineSize:
    @pytest.mark.parametrize(
        ("cpus", "gib", "expected"),
        [
            (1, 2, (1, 4)),
            (2, 4, (2, 8)),
            (2, 7, (2, 8)),
            (2, 8, (4, 16)),
            (3, 4, (4, 16)),
            (8, 31, (8, 32)),
        ],
    )
    def test_the_smallest_machine_that_holds_the_vm(
        self, cpus: int, gib: int, expected: tuple[int, int]
    ):
        assert machine_size(_size(cpus, gib)) == expected

    def test_too_big(self):
        with pytest.raises(BoxdRuntimeError, match="8 vCPUs and 32 GiB"):
            machine_size(_size(16, 4))


def _gpu_passthrough(hardware: str) -> HardwareLimits | None:
    return HardwareLimits(passthrough=True) if hardware == "gpu" else None


class TestProblems:
    @pytest.fixture(autouse=True)
    def _boxd_installed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(boxd_runtime, "boxd_installed", lambda: True)
        register_hardware_plugins(monkeypatch, limits={"a": _gpu_passthrough})

    def _problems(self, **kwargs: Any) -> list[str]:
        args: dict[str, Any] = {
            "required_hardware": None,
            "mounts": False,
            "plugin_paths": False,
            "dev": False,
            "keep_containers": False,
            "prepare_only": False,
            "proxy_url": None,
            **kwargs,
        }
        return boxd_problems(**args)

    def test_a_plain_run_has_none(self):
        assert self._problems() == []

    @pytest.mark.parametrize(
        ("kwargs", "named"),
        [
            ({"required_hardware": "gpu"}, "gpu"),
            ({"mounts": True}, "--mount"),
            ({"plugin_paths": True}, "--plugin-path"),
            ({"dev": True}, "--dev"),
            ({"keep_containers": True}, "--keep-containers"),
            ({"prepare_only": True}, "--prepare-only"),
        ],
    )
    def test_unsupported_options(self, kwargs: dict[str, Any], named: str):
        problems = self._problems(**kwargs)
        assert len(problems) == 1 and named in problems[0]

    def test_without_boxd_installed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(boxd_runtime, "boxd_installed", lambda: False)
        assert "karotte[boxd]" in self._problems()[0]

    @pytest.mark.parametrize(
        ("addresses", "reachable"),
        [
            (["127.0.0.1"], False),
            (["10.1.2.3"], False),
            (["100.101.102.103"], False),
            (["203.0.114.5", "192.168.1.1"], False),
            (["8.8.8.8"], True),
        ],
    )
    def test_a_proxy_must_be_reachable_from_the_cloud(
        self,
        monkeypatch: pytest.MonkeyPatch,
        addresses: list[str],
        reachable: bool,
    ):
        monkeypatch.setattr(vm_host, "resolve", lambda *_: addresses)  # pyright: ignore[reportUnknownLambdaType]

        problems = self._problems(proxy_url="https://proxy.example:8443/v1")

        assert (problems == []) is reachable
        if not reachable:
            assert "--no-proxy" in problems[0]


class TestContext:
    @pytest.fixture
    def env(self, tmp_path: Path) -> Path:
        env = tmp_path / "env"
        for path in [
            "Containerfile",
            "src/environment/__init__.py",
            "src/environment/__pycache__/x.pyc",
            ".venv/bin/python",
            "notes.md",
            "docs/notes.md",
            "student_data/.gitkeep",
        ]:
            (env / path).parent.mkdir(parents=True, exist_ok=True)
            (env / path).write_text(path)
        return env

    def _packed(self, env: Path, tmp_path: Path) -> tuple[list[str], str]:
        archive = tmp_path / "context.tar.gz"
        digest = pack_context(env, archive)
        with tarfile.open(archive) as tar:
            return sorted(m.name for m in tar.getmembers() if m.isfile()), digest

    def test_leaves_out_what_the_dockerignore_does(self, env: Path, tmp_path: Path):
        (env / ".dockerignore").write_text("**/.venv\n**/__pycache__\n*.md\n")

        names, _ = self._packed(env, tmp_path)

        assert names == [
            ".dockerignore",
            "Containerfile",
            "docs/notes.md",
            "src/environment/__init__.py",
            "student_data/.gitkeep",
        ]

    def test_a_folder_of_ignored_files_still_goes(self, env: Path, tmp_path: Path):
        """The Containerfile can COPY it; Docker needs the folder to exist."""
        (env / ".dockerignore").write_text("student_data/.gitkeep\n")

        pack_context(env, tmp_path / "context.tar.gz")
        with tarfile.open(tmp_path / "context.tar.gz") as tar:
            members = {m.name: m for m in tar.getmembers()}

        assert members["student_data"].isdir()
        assert "student_data/.gitkeep" not in members

    def test_an_exception_sends_everything(self, env: Path, tmp_path: Path):
        """Docker in the machine applies the .dockerignore; the upload only
        leaves out what it surely would."""
        (env / ".dockerignore").write_text("**/.venv\n!.venv/bin/python\n")

        assert ignore_patterns(env) == []
        names, _ = self._packed(env, tmp_path)
        assert ".venv/bin/python" in names

    def test_the_containerfile_always_goes(self, env: Path, tmp_path: Path):
        """Docker reads it even when the .dockerignore names it."""
        (env / ".dockerignore").write_text("Containerfile\n.dockerignore\n")

        names, _ = self._packed(env, tmp_path)

        assert "Containerfile" in names and ".dockerignore" in names

    @pytest.mark.parametrize("line", ["[ab].md", "a/**b", "foo\\*"])
    def test_syntax_it_doesnt_follow_docker_on_sends_everything(
        self, env: Path, line: str
    ):
        (env / ".dockerignore").write_text(f"**/.venv\n{line}\n")

        assert ignore_patterns(env) == []

    def test_the_digest_follows_the_contents(self, env: Path, tmp_path: Path):
        _, before = self._packed(env, tmp_path)
        _, again = self._packed(env, tmp_path)
        (env / "src/environment/__init__.py").write_text("changed")
        _, after = self._packed(env, tmp_path)

        assert before == again != after

    def test_the_snapshot_is_per_environment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setattr(boxd_runtime, "owner", lambda: "me@laptop")

        first = snapshot_name(tmp_path / "a")

        assert first.startswith("karotte-") and len(first) == 24
        assert first == snapshot_name(tmp_path / "a") != snapshot_name(tmp_path / "b")


@final
class FakeStream:
    def __init__(self, chunks: list[tuple[bytes, bool]], exit_code: int) -> None:
        self.chunks = chunks
        self.exit_code: int | None = None
        self._final = exit_code

    def iter_chunks(self) -> Iterator[SimpleNamespace]:
        for data, is_stderr in self.chunks:
            yield SimpleNamespace(data=data, is_stderr=is_stderr)
        self.exit_code = self._final

    def write(self, data: bytes) -> None:
        del data

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *_exc: object) -> None:
        pass


@final
class SocketStream:
    """A stream_exec of socat: bytes to and from a TCP port on this host."""

    def __init__(self, port: int) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port))

    def iter_chunks(self) -> Iterator[SimpleNamespace]:
        while data := self.sock.recv(65536):
            yield SimpleNamespace(data=data, is_stderr=False)

    def write(self, data: bytes) -> None:
        self.sock.sendall(data)

    def __enter__(self) -> "SocketStream":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.sock.close()


class FakeNotFound(Exception):
    pass


class FakeBoxdError(Exception):
    pass


@final
class FakeMachines:
    def __init__(self, fake: "FakeBoxd") -> None:
        self.fake = fake
        self.files = SimpleNamespace(upload=self._upload)
        self.fs = SimpleNamespace(read_stream=self._read_stream)

    def create(self, name: str, **kwargs: Any) -> SimpleNamespace:
        self.fake.on_create()
        if self.fake.create_error is not None:
            raise self.fake.create_error
        machine = SimpleNamespace(
            id=f"id-{len(self.fake.created)}",
            name=name,
            labels=dict(kwargs.get("labels") or {}),
            kwargs=kwargs,
            resources=SimpleNamespace(vcpu=2, memory_bytes=8 * GIB),
            deleted=False,
            resized=None,
            auto_hibernate=None,
        )
        self.fake.created.append(machine)
        if self.fake.lost_reply is not None:
            raise self.fake.lost_reply
        return machine

    def set_auto_hibernate_timeout(self, machine_id: str, seconds: int) -> None:
        self._get(machine_id).auto_hibernate = seconds

    def set_delete_after(self, machine_id: str, seconds: int) -> None:
        if self.fake.renew_errors:
            raise self.fake.renew_errors.pop(0)
        self.fake.renewals.append((machine_id, seconds))
        self.fake.on_renew()

    def _get(self, machine_id: str) -> SimpleNamespace:
        return next(m for m in self.fake.created if m.id == machine_id)

    def wait_until_ready(self, machine_id: str, **_kwargs: Any) -> SimpleNamespace:
        return self._get(machine_id)

    def resize(self, machine_id: str, *, vcpu: int, memory: str) -> None:
        machine = self._get(machine_id)
        machine.resized = (vcpu, memory)
        machine.resources = SimpleNamespace(
            vcpu=vcpu, memory_bytes=int(memory.removesuffix("G")) * GIB
        )

    def exec(
        self, _machine_id: str, command: list[str], *, env: Any = None, **_kwargs: Any
    ) -> Any:
        script = command[-1]
        self.fake.scripts.append(script)
        self.fake.exec_envs.append(env)
        if self.fake.exec_error is not None:
            raise self.fake.exec_error
        for marker, (code, stdout) in self.fake.exec_answers.items():
            if marker in script:
                return SimpleNamespace(exit_code=code, stdout=stdout, stderr="")
        if f"tar -C {boxd_runtime.OUT_DIR} -cf - ." in script:
            self.fake.files[f"{boxd_runtime.WORK_DIR}/out.tar"] = self.fake.out_tar
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    def stream_exec(self, _machine_id: str, *, command: list[str], **_kwargs: Any):
        self.fake.streams.append(command)
        if command[0] == "socat":
            assert self.fake.relay_target is not None
            return SocketStream(self.fake.relay_target)
        self.fake.on_stream()
        return FakeStream(self.fake.output, self.fake.returncode)

    def delete(self, machine_id: str) -> None:
        self._get(machine_id).deleted = True

    def list(self, *, org: str | None, labels: dict[str, str]) -> list[Any]:
        assert org == "my-org"
        return [
            m
            for m in self.fake.created
            if not m.deleted and labels.items() <= m.labels.items()
        ]

    def _upload(self, _machine_id: str, path: str, data: bytes | str) -> int:
        self.fake.files[path] = data.encode() if isinstance(data, str) else data
        return len(self.fake.files[path])

    def _read_stream(self, _machine_id: str, path: str) -> Iterator[bytes]:
        data = self.fake.files[path]
        for start in range(0, len(data), 1000):
            yield data[start : start + 1000]
        if self.fake.read_error is not None:
            raise self.fake.read_error


@final
class FakeBoxd(ModuleType):
    """Records what karotte asks of boxd; it is the ``boxd`` module and its client."""

    def __init__(self) -> None:
        super().__init__("boxd")
        self.created: list[SimpleNamespace] = []
        self.machines = FakeMachines(self)
        self.snapshots = SimpleNamespace(get=self._get_snapshot, create=self._snapshot)
        self.versions: dict[str, int] = {}
        self.exec_envs: list[Any] = []
        self.lost_reply: BaseException | None = None
        self.on_create: Callable[[], object] = lambda: None
        self.errors = SimpleNamespace(
            NotFoundError=FakeNotFound, BoxdError=FakeBoxdError
        )
        self.saved: dict[str, str] = {}
        self.scripts: list[str] = []
        self.streams: list[list[str]] = []
        self.files: dict[str, bytes] = {}
        self.output: list[tuple[bytes, bool]] = [
            (b"line one\n", False),
            (b"\0", True),
            (b"line two\n", False),
        ]
        self.returncode = 0
        self.out_tar = _out_tar(lambda _tar: None)
        self.exec_answers: dict[str, tuple[int, str]] = {"losetup": (0, "1234\n")}
        self.exec_error: Exception | None = None
        self.create_error: Exception | None = None
        self.read_error: Exception | None = None
        self.relay_target: int | None = None
        self.on_stream: Callable[[], object] = lambda: None
        self.renewals: list[tuple[str, int]] = []
        self.renew_errors: list[Exception] = []
        self.on_renew: Callable[[], object] = lambda: None

    def _get_snapshot(self, name: str, *, org: str | None) -> SimpleNamespace:
        assert org == "my-org"
        if name not in self.saved:
            raise FakeNotFound(name)
        return SimpleNamespace(
            id=f"snap-{name}", version=self.versions.get(name, 1), status="ready"
        )

    def _snapshot(self, machine_id: str, name: str) -> SimpleNamespace:
        self.saved[name] = machine_id
        self.versions[name] = self.versions.get(name, 0) + 1
        return SimpleNamespace(version=self.versions[name])


def _out_tar(build: Callable[[tarfile.TarFile], None]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        build(tar)
    return buf.getvalue()


def _add_file(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeBoxd:
    fake = FakeBoxd()
    monkeypatch.setitem(sys.modules, "boxd", fake)
    monkeypatch.setattr(boxd_runtime, "_client", lambda: fake)
    monkeypatch.setattr(boxd_runtime, "owner", lambda: "me@laptop")
    monkeypatch.setattr(boxd_runtime, "_stopped", set())
    monkeypatch.setattr(boxd_runtime, "_leases", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("BOXD_ORG", "my-org")
    monkeypatch.delenv("LOGURU_LEVEL", raising=False)
    return fake


@pytest.fixture
def env_dir(tmp_path: Path) -> Path:
    env = tmp_path / "env"
    env.mkdir()
    (env / "Containerfile").write_text("FROM a\nRUN true\n")
    return env


class TestBuild:
    def test_a_first_build_saves_a_snapshot_and_deletes_its_machine(
        self, fake: FakeBoxd, env_dir: Path
    ):
        build_image(str(env_dir))

        [machine] = fake.created
        assert machine.kwargs["isolated"] is True
        assert machine.kwargs["org"] == "my-org"
        assert "from_snapshot" not in machine.kwargs
        assert machine.labels["karotte_role"] == "build"
        assert fake.saved == {snapshot_name(env_dir): machine.id}
        assert machine.deleted
        assert machine.kwargs["delete_after"] == 10 * 60
        assert not boxd_runtime._leases  # pyright: ignore[reportPrivateUsage]
        [nameservers] = [s for s in fake.scripts if "resolv.conf" in s]
        assert "daemon.json" in nameservers and "nameserver 1.1.1.1" in nameservers
        [build] = fake.streams
        assert "docker" in build and "build" in build

    def test_a_later_build_starts_from_the_snapshot(
        self, fake: FakeBoxd, env_dir: Path
    ):
        build_image(str(env_dir))
        (env_dir / "Containerfile").write_text("FROM b\n")

        build_image(str(env_dir))

        second = fake.created[1]
        assert second.kwargs["from_snapshot"] == snapshot_name(env_dir)
        assert len(fake.streams) == 2

    def test_an_unchanged_image_isnt_saved_again(self, fake: FakeBoxd, env_dir: Path):
        """A run writes its transcript into the context; docker builds nothing new."""
        build_image(str(env_dir))
        (env_dir / "out").mkdir()
        (env_dir / "out" / "transcript.json").write_text("{}")
        fake.saved.clear()
        fake.saved[snapshot_name(env_dir)] = "first"
        fake.exec_answers["docker images"] = (0, "sha256:same\n")

        build_image(str(env_dir))

        assert fake.saved == {snapshot_name(env_dir): "first"}
        assert len(fake.streams) == 2 and fake.created[1].deleted

    def test_the_context_stays_out_of_the_snapshot(self, fake: FakeBoxd, env_dir: Path):
        build_image(str(env_dir))

        cleaned = next(
            i
            for i, s in enumerate(fake.scripts)
            if f"rm -rf {boxd_runtime.WORK_DIR}/context &&" in s and "prune" in s
        )
        assert cleaned == len(fake.scripts) - 1, "the last step before the snapshot"
        assert fake.scripts[cleaned].endswith(
            "sudo systemctl stop docker.socket docker containerd && sync"
        ), "the snapshot holds Docker at rest"

    def test_a_snapshot_saved_since_is_built_again(self, fake: FakeBoxd, env_dir: Path):
        """Another org, region or computer may have saved over it."""
        build_image(str(env_dir))
        fake.versions[snapshot_name(env_dir)] += 1

        build_image(str(env_dir))

        assert len(fake.created) == 2

    def test_another_image_name_is_built_again(
        self, fake: FakeBoxd, env_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        build_image(str(env_dir))
        monkeypatch.setenv("KAROTTE_IMAGE", "other")

        build_image(str(env_dir))

        assert len(fake.created) == 2

    def test_an_unchanged_context_builds_nothing(self, fake: FakeBoxd, env_dir: Path):
        build_image(str(env_dir))

        build_image(str(env_dir))

        assert len(fake.created) == 1

    def test_a_failed_build_saves_nothing_and_deletes_its_machine(
        self, fake: FakeBoxd, env_dir: Path
    ):
        fake.returncode = 2

        with pytest.raises(BoxdRuntimeError, match="docker build failed"):
            build_image(str(env_dir))

        assert fake.saved == {}
        assert fake.created[0].deleted

    def test_after_a_failed_build_the_next_one_runs(
        self, fake: FakeBoxd, env_dir: Path
    ):
        build_image(str(env_dir))
        (env_dir / "Containerfile").write_text("FROM b\n")
        fake.returncode = 2
        with pytest.raises(BoxdRuntimeError):
            build_image(str(env_dir))
        fake.returncode = 0

        build_image(str(env_dir))

        assert len(fake.created) == 3


class TestRun:
    @pytest.fixture(autouse=True)
    def _task(self, monkeypatch: pytest.MonkeyPatch, fake: FakeBoxd, env_dir: Path):
        task = SimpleNamespace(required_hardware="cpu")
        monkeypatch.setattr(boxd_runtime, "load_task", lambda *_: task)  # pyright: ignore[reportUnknownLambdaType]
        limits = HardwareLimits(memory_bytes=8 * GIB, cpus=4, disk_bytes=50 * GIB)
        register_hardware_plugins(monkeypatch, limits={"a": lambda *_: limits})  # pyright: ignore[reportUnknownLambdaType]
        fake.saved[snapshot_name(env_dir)] = "builder"

    def _run(self, env_dir: Path, tmp_path: Path, **kwargs: Any) -> Path:
        transcript = tmp_path / "out" / "transcript.json"
        run_boxd(
            _config(
                transcript_file=str(transcript),
                websocket_config={"port": _free_port()},
            ),
            log_file=tmp_path / "run.log",
            build_context=str(env_dir),
            **kwargs,
        )
        return transcript

    def test_the_machine_comes_from_the_snapshot_sized_for_the_task(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        [machine] = fake.created
        assert machine.kwargs["from_snapshot"] == snapshot_name(env_dir)
        assert machine.kwargs["isolated"] is True
        assert machine.labels == {
            "karotte_run_id": "boxd-test",
            "karotte_owner": "me@laptop",
            "karotte_role": "run",
        }
        assert machine.resized == (4, "16G")
        assert machine.deleted

    def test_a_machine_of_the_right_size_is_not_resized(
        self,
        fake: FakeBoxd,
        env_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        limits = HardwareLimits(memory_bytes=4 * GIB, cpus=2)
        register_hardware_plugins(monkeypatch, limits={"a": lambda *_: limits})  # pyright: ignore[reportUnknownLambdaType]

        self._run(env_dir, tmp_path)

        assert fake.created[0].resized is None

    def test_the_run_reads_its_config_from_a_file(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        """The API key stays off every command line."""
        self._run(env_dir, tmp_path, proxy_url="https://proxy.example")

        written = json.loads(fake.files[f"{boxd_runtime.WORK_DIR}/run_config.json"])
        assert written["model_api_key"] == "sk-secret"
        assert written["transcript_file"] == "/out/transcript.json"
        commands = fake.scripts + [" ".join(s) for s in fake.streams]
        assert not any("sk-secret" in c for c in commands)
        [(create, env)] = [
            (s, e) for s, e in zip(fake.scripts, fake.exec_envs) if "docker create" in s
        ]
        assert f":{CONFIG_PATH}" in create
        assert f"run --config {CONFIG_PATH}" in create
        assert "--privileged" in create
        assert env == {
            "KAROTTE_SANDBOX": "vm",
            "KAROTTE_VM_LAUNCHER": "boxd",
            "KAROTTE_SANDBOX_MEMORY_BYTES": str(8 * GIB),
            "KAROTTE_DISK_BUDGET_BYTES": "1234",
            "ANTHROPIC_BASE_URL": "https://proxy.example",
            "KAROTTE_PROXY_URL": "https://proxy.example",
            EXIT_ON_RUN_ERROR_ENV_VAR: "1",
        }
        for var in env:
            assert f"--env {var} " in create
        assert "proxy.example" not in create, "values come from the exec's env"
        assert f"source={QUOTA_DIR}/mnt,target=/var/karotte_quota/mnt" in create

    def test_out_and_the_config_go_in_owned_by_root(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        """The machine's user can have the student's uid, and docker cp keeps the owner."""
        self._run(env_dir, tmp_path)

        [create] = [s for s in fake.scripts if "docker create" in s]
        steps = create.split(" && ")
        out_dir = boxd_runtime.OUT_DIR
        config = f"{boxd_runtime.WORK_DIR}/run_config.json"
        assert steps[0] == f"sudo install -d -m 0700 -o 0 -g 0 {out_dir}"
        assert f"--mount type=bind,source={out_dir},target=/out" in steps[1]
        copies = [step for step in steps if "docker cp" in step]
        assert copies == [
            f"sudo docker cp --quiet {config} karotte_run_boxd-test:{CONFIG_PATH}"
        ]
        assert steps.index(f"sudo chown 0:0 {config}") < steps.index(copies[0])

    def test_the_container_is_filtered_before_it_starts(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        filtered = next(i for i, s in enumerate(fake.scripts) if "DOCKER-USER" in s)
        created = next(i for i, s in enumerate(fake.scripts) if "docker create" in s)
        assert filtered < created
        rules = fake.scripts[filtered]
        assert rules.startswith("sudo systemctl start containerd docker && ")
        for net in ["169.254.0.0/16", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]:
            assert f"-d {net} -j REJECT" in rules
        assert "INPUT -i docker0 -j REJECT" in rules

    def test_the_quota_is_capped_at_the_plugins_disk_budget(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        [quota] = [s for s in fake.scripts if "losetup" in s]
        assert f'[ "$b" -gt {50 * GIB} ] && b={50 * GIB}' in quota
        assert "-N 1000000" in quota
        assert (
            f"sudo nsenter -t 1 -m mount $(sudo losetup --show -f {QUOTA_DIR}/quota.img)"
            in quota
        )

    def test_a_run_without_its_quota_doesnt_start(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        """The docs promise a quota filesystem; no silent fall back to the watchdog."""
        fake.exec_answers["losetup"] = (1, "")

        with pytest.raises(BoxdRuntimeError, match="failed in the machine"):
            self._run(env_dir, tmp_path)

        assert not any("docker create" in s for s in fake.scripts)
        assert fake.created[0].deleted

    def test_a_quota_script_without_a_size_stops_the_run(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.exec_answers["losetup"] = (0, "")

        with pytest.raises(BoxdRuntimeError, match="printed no size"):
            self._run(env_dir, tmp_path)

        assert fake.created[0].deleted

    def test_the_filter_and_quota_are_checked_right_before_the_start(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        """A reboot after they were set up would have taken both."""
        self._run(env_dir, tmp_path)

        [start] = [s[-1] for s in fake.streams if "--attach" in s[-1]]
        checks, _ = start.split("docker start --attach")
        assert "iptables -C INPUT -i docker0 -j REJECT" in checks
        assert "iptables -C DOCKER-USER -i docker0 -d 10.0.0.0/8 -j REJECT" in checks
        assert f"mountpoint -q {QUOTA_DIR}/mnt" in checks
        assert "exit 1" in checks

    def test_the_machine_never_sleeps_and_has_a_deadline(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        machine = fake.created[0]
        assert machine.kwargs["auto_suspend_timeout"] == 0
        assert machine.kwargs["idle_ignore_outbound"] is False
        assert machine.auto_hibernate == 0
        assert machine.kwargs["delete_after"] == 10 * 60

    def _wait_for_renewals(self, fake: FakeBoxd, count: int) -> None:
        deadline = time.monotonic() + 5
        while len(fake.renewals) < count and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_the_deletion_is_renewed_while_the_run_goes_on(
        self,
        fake: FakeBoxd,
        env_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A killed Karotte stops renewing, so boxd deletes the machine soon."""
        monkeypatch.setattr(boxd_runtime, "RENEW_SECONDS", 0.01)
        fake.on_stream = lambda: self._wait_for_renewals(fake, 2)

        self._run(env_dir, tmp_path)

        machine = fake.created[0]
        assert fake.renewals[:2] == [(machine.id, 10 * 60)] * 2
        time.sleep(0.05)
        count = len(fake.renewals)
        time.sleep(0.1)
        assert len(fake.renewals) == count
        assert not boxd_runtime._leases  # pyright: ignore[reportPrivateUsage]

    def test_a_failed_renewal_is_tried_again(
        self,
        fake: FakeBoxd,
        env_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(boxd_runtime, "RENEW_SECONDS", 0.01)
        fake.renew_errors = [FakeBoxdError("unavailable")]
        fake.on_stream = lambda: self._wait_for_renewals(fake, 1)

        self._run(env_dir, tmp_path)

        assert fake.renewals[0] == (fake.created[0].id, 10 * 60)

    def test_a_renewal_never_passes_the_deadline(
        self, fake: FakeBoxd, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(boxd_runtime, "RENEW_SECONDS", 0.01)
        stop = threading.Event()
        fake.on_renew = stop.set

        boxd_runtime._renew(fake, "id-0", stop, time.time() + 90)  # pyright: ignore[reportPrivateUsage]

        [(machine_id, seconds)] = fake.renewals
        assert machine_id == "id-0" and 0 < seconds <= 90

    def test_past_the_deadline_the_renewals_end_without_clearing_it(
        self, fake: FakeBoxd, monkeypatch: pytest.MonkeyPatch
    ):
        """Setting 0 would clear the timer and keep the machine for ever."""
        monkeypatch.setattr(boxd_runtime, "RENEW_SECONDS", 0.01)

        boxd_runtime._renew(fake, "id-0", threading.Event(), time.time() - 1)  # pyright: ignore[reportPrivateUsage]

        assert fake.renewals == []

    def test_a_machine_gone_ends_its_renewals(
        self, fake: FakeBoxd, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(boxd_runtime, "RENEW_SECONDS", 0.01)
        fake.renew_errors = [FakeNotFound("id-0")]
        renew = threading.Thread(
            target=boxd_runtime._renew,  # pyright: ignore[reportPrivateUsage]
            args=(fake, "id-0", threading.Event(), time.monotonic() + 3600),
        )

        renew.start()
        renew.join(timeout=5)

        assert not renew.is_alive()
        assert fake.renewals == []

    def test_a_create_that_lost_its_reply_leaves_no_machine(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.lost_reply = FakeBoxdError("connection reset")

        with pytest.raises(BoxdRuntimeError, match="connection reset"):
            self._run(env_dir, tmp_path)

        assert fake.created[0].deleted

    def test_a_run_stopped_while_its_machine_is_created_never_starts(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.on_create = lambda: boxd_runtime.stop_machines(["boxd-test"])

        with pytest.raises(BoxdRuntimeError, match="stopped"):
            self._run(env_dir, tmp_path)

        assert not any("--attach" in s[-1] for s in fake.streams)
        assert fake.created[0].deleted

    def test_a_machine_that_isnt_ready_in_time_fails_only_its_run(
        self,
        fake: FakeBoxd,
        env_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        def slow(*_args: Any, **_kwargs: Any) -> None:
            raise TimeoutError("machine id-0 did not reach 'running' within 180s")

        monkeypatch.setattr(fake.machines, "wait_until_ready", slow)

        with pytest.raises(BoxdRuntimeError, match="within 180s"):
            self._run(env_dir, tmp_path)

        assert fake.created[0].deleted

    @pytest.mark.usefixtures("fake")
    def test_output_goes_to_the_log_file_without_keepalives(
        self, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        assert (tmp_path / "run.log").read_text() == "line one\nline two\n"

    def test_out_comes_back_without_links(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        def build(tar: tarfile.TarFile) -> None:
            _add_file(tar, "./transcript.json", b"{}")
            _add_file(tar, "./boxd-test_artifacts/a.txt", b"artifact")
            link = tarfile.TarInfo("./escape")
            link.type = tarfile.SYMTYPE
            link.linkname = "/etc/passwd"
            tar.addfile(link)

        fake.out_tar = _out_tar(build)

        transcript = self._run(env_dir, tmp_path)

        out = transcript.parent
        assert transcript.read_text() == "{}"
        assert (out / "boxd-test_artifacts" / "a.txt").read_text() == "artifact"
        assert not (out / "escape").exists()

    @pytest.mark.parametrize(
        "name",
        ["../../escape.txt", "./artifacts/../../../escape.txt", "{outside}/escape.txt"],
    )
    def test_out_writes_nothing_outside_the_run_folder(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path, name: str
    ):
        outside = tmp_path / "outside"
        # /out is unpacked under the temp root, so a name that climbs two
        # levels up lands in it.
        temp_root = tmp_path / "temp"
        temp_root.mkdir()

        def build(tar: tarfile.TarFile) -> None:
            _add_file(tar, "./transcript.json", b"{}")
            _add_file(tar, name.format(outside=outside), b"planted")

        fake.out_tar = _out_tar(build)

        with patch.object(tempfile, "tempdir", str(temp_root)):
            transcript = self._run(env_dir, tmp_path)

        assert transcript.read_text() == "{}"
        planted = [
            p
            for p in tmp_path.rglob("escape.txt")
            if not p.is_relative_to(transcript.parent)
        ]
        assert planted == []

    def test_out_writes_nothing_through_links_on_the_host(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        outside = tmp_path / "outside.txt"
        _ = outside.write_text("mine")
        out = tmp_path / "out"
        out.mkdir()
        (out / "result.txt").symlink_to(outside)
        fake.out_tar = _out_tar(lambda tar: _add_file(tar, "./result.txt", b"planted"))

        _ = self._run(env_dir, tmp_path)

        assert outside.read_text() == "mine"
        assert (out / "result.txt").read_text() == "planted"

    def test_a_cut_short_out_fails_the_run_and_deletes_the_machine(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.out_tar = _out_tar(lambda tar: _add_file(tar, "./a.txt", b"x" * 5000))
        fake.read_error = FakeBoxdError("the stream was cut short")

        with pytest.raises(BoxdRuntimeError, match="cut short"):
            _ = self._run(env_dir, tmp_path)

        assert fake.created[0].deleted

    def test_a_character_split_between_chunks_is_kept(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        flag = "\N{CHEQUERED FLAG}".encode()
        fake.output = [(b"Result " + flag[:2], False), (flag[2:] + b" passed\n", False)]

        _ = self._run(env_dir, tmp_path)

        assert (
            tmp_path / "run.log"
        ).read_text() == "Result \N{CHEQUERED FLAG} passed\n"

    def test_a_failed_run_still_copies_out_and_deletes_the_machine(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.returncode = 1
        fake.out_tar = _out_tar(lambda tar: _add_file(tar, "./transcript.json", b"{}"))

        with pytest.raises(subprocess.CalledProcessError) as raised:
            self._run(env_dir, tmp_path)

        assert raised.value.returncode == 1
        assert (tmp_path / "out" / "transcript.json").exists()
        assert fake.created[0].deleted

    def test_the_machine_is_deleted_when_boxd_breaks(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.exec_error = FakeBoxdError("lost the machine")

        with pytest.raises(BoxdRuntimeError, match="lost the machine"):
            self._run(env_dir, tmp_path)

        assert fake.created[0].deleted

    def test_no_snapshot_says_to_build(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        fake.create_error = FakeNotFound("snapshot not found")

        with pytest.raises(BoxdRuntimeError, match="karotte build --runtime boxd"):
            self._run(env_dir, tmp_path)

    def test_an_exec_ending_without_karotte_removes_the_container(
        self, fake: FakeBoxd, env_dir: Path, tmp_path: Path
    ):
        self._run(env_dir, tmp_path)

        [start] = [s for s in fake.streams if "--attach" in s[-1]]
        assert "trap 'docker rm --force karotte_run_boxd-test" in start[-1]

    def test_stop_and_clean_up_touch_only_our_runs(self, fake: FakeBoxd):
        def machine(run_id: str, owner: str = "me@laptop") -> SimpleNamespace:
            return fake.machines.create(
                "m",
                labels={
                    "karotte_run_id": run_id,
                    "karotte_owner": owner,
                    "karotte_role": "run",
                },
            )

        mine = machine("batch-0")
        other_batch = machine("other-0")
        not_mine = machine("batch-1", owner="you@desktop")

        boxd_runtime.stop_machines(["batch-0"])
        assert mine.deleted and not other_batch.deleted

        mine_again = machine("batch-2")
        boxd_runtime.clean_up_machines("batch-")
        assert mine_again.deleted
        assert not other_batch.deleted and not not_mine.deleted


class TestExecRelay:
    def test_a_client_waits_for_the_machine_and_talks_to_its_port(self, fake: FakeBoxd):
        """The client connects before the machine exists, as the TUI does."""
        remote = socket.create_server(("127.0.0.1", 0))
        fake.relay_target = remote.getsockname()[1]
        relay = ExecRelay(_free_port())

        def echo() -> None:
            conn, _ = remote.accept()
            with conn:
                conn.sendall(conn.recv(1024).upper())

        server = threading.Thread(target=echo, daemon=True)
        server.start()
        try:
            with socket.create_connection(("127.0.0.1", relay.port)) as client:
                client.settimeout(10)
                client.sendall(b"hello")
                relay.connect_to(fake, "id-0")
                assert client.recv(1024) == b"HELLO"
        finally:
            relay.close()
            remote.close()

        assert fake.streams == [["socat", "-", f"TCP:127.0.0.1:{relay.port}"]]

    def test_closing_frees_the_port(self):
        port = _free_port()
        ExecRelay(port).close()
        ExecRelay(port).close()

    def test_port_in_use(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            with pytest.raises(BoxdRuntimeError, match="websocket"):
                ExecRelay(s.getsockname()[1])
