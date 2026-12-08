import importlib
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from karotte.schemas.evaluation_run_config import EvaluationRunConfig

Runtime = Literal[
    "podman",
    "docker",
    "docker:gvisor",
    "nerdctl",
    "apple-container",
    "firecracker",
    "modal",
    "boxd",
]
Engine = Literal["podman", "docker", "nerdctl", "container"]

_BACKENDS: dict[Runtime, str] = {
    "podman": "karotte.engine_runtime:EngineBackend",
    "docker": "karotte.engine_runtime:EngineBackend",
    "docker:gvisor": "karotte.engine_runtime:EngineBackend",
    "nerdctl": "karotte.engine_runtime:EngineBackend",
    "apple-container": "karotte.apple_container:AppleContainerBackend",
    "firecracker": "karotte.firecracker.backend:FirecrackerBackend",
    "modal": "karotte.modal_runtime:ModalBackend",
    "boxd": "karotte.boxd_runtime:BoxdBackend",
}
"""Each runtime's backend class, imported on first use since each backend module imports this one."""

IMAGE_ENV_VAR = "KAROTTE_IMAGE"
"""Names the image `run` builds and starts instead of `karotte`."""


def image_name() -> str:
    return os.environ.get(IMAGE_ENV_VAR) or "karotte"


class RunStartError(Exception):
    """A runtime couldn't start one run; the invocation's other runs go on."""


@dataclass(frozen=True)
class Launch:
    """What a host `karotte run` asks of its runtime."""

    required_hardware: str | None
    mounts: list[str]
    plugin_mounts: list[str]
    dev: bool
    keep_containers: bool
    prepare_only: bool
    proxy_url: str | None


class RuntimeBackend(ABC):
    def __init__(self, runtime: Runtime) -> None:
        self.runtime: Runtime = runtime

    @property
    @abstractmethod
    def engine(self) -> Engine | None:
        """The local engine that builds the image; ``None`` when it's built elsewhere."""

    def missing(self) -> str | None:
        """Why this machine lacks a client the runtime needs besides its engine."""
        return None

    def build_preflight(self) -> None:
        """Abort unless `karotte build` can use the runtime here."""

    @abstractmethod
    def build_command(
        self,
        build_context: str,
        tag: str,
        cache_from: Sequence[str],
        cache_to: Sequence[str],
        build_secrets: Sequence[str],
    ) -> list[str]: ...

    def preflight(self, launch: Launch) -> None:
        """Abort unless a host run with ``launch`` can start here."""
        del launch

    def pick_ports(
        self, run_configs: list["EvaluationRunConfig"]
    ) -> list["EvaluationRunConfig"] | None:
        """The configs with websocket ports this runtime picks, or ``None`` to
        use the configured ones."""
        del run_configs
        return None

    @abstractmethod
    def run(
        self,
        run_config: "EvaluationRunConfig",
        *,
        dev: bool,
        log_file: Path | None,
        keep_container: bool,
        build_context: str,
        mounts: list[str] | None,
        proxy_url: str | None,
        prepare_only: bool,
        parallel_runs: int,
    ) -> None:
        """Run one evaluation. Raises ``CalledProcessError`` when the run fails
        and ``RunStartError`` when it can't start."""

    @abstractmethod
    def stop(self, run_ids: list[str]) -> None:
        """Stop the runs with these exact IDs, ignoring any already gone."""

    @abstractmethod
    def clean_up(self, prefix: str) -> None:
        """Remove what runs whose IDs start with ``prefix`` left behind."""

    def copy_hint(self, run_id: str) -> str | None:
        """How to copy a kept run's workdir to the host, if it's kept as a container."""
        del run_id
        return None


class ContainerBackend(RuntimeBackend, ABC):
    """A runtime that starts each run with one local command."""

    @abstractmethod
    def run_command(
        self,
        run_config: "EvaluationRunConfig",
        *,
        dev: bool,
        keep_container: bool,
        build_context: str,
        mounts: list[str] | None,
        proxy_url: str | None,
        prepare_only: bool,
        parallel_runs: int,
    ) -> tuple[list[str], "EvaluationRunConfig"]:
        """The command, and the config as the run sees it."""

    def launch(
        self,
        command: list[str],
        run_config: "EvaluationRunConfig",
        check: bool,
        websocket_port: int | None,
        **popen_kwargs: Any,
    ) -> None:
        del run_config, websocket_port
        _ = subprocess.run(command, check=check, **popen_kwargs)

    def run(
        self,
        run_config: "EvaluationRunConfig",
        *,
        dev: bool,
        log_file: Path | None,
        keep_container: bool,
        build_context: str,
        mounts: list[str] | None,
        proxy_url: str | None,
        prepare_only: bool,
        parallel_runs: int,
    ) -> None:
        command, _ = self.run_command(
            run_config,
            dev=dev,
            keep_container=keep_container,
            build_context=build_context,
            mounts=mounts,
            proxy_url=proxy_url,
            prepare_only=prepare_only,
            parallel_runs=parallel_runs,
        )

        # A TTY breaks the TUI's log files.
        if log_file is None and sys.stdin.isatty():
            run_index = command.index("run") + 1
            command.insert(run_index, "--interactive")
            command.insert(run_index, "--tty")

        # Stopping is how a held env ends, so its non-zero exit isn't a failure.
        check = not prepare_only
        port = None if prepare_only else run_config.websocket_config.port
        if log_file:
            with open(log_file, "w") as f:
                self.launch(
                    command, run_config, check, port, stdout=f, stderr=subprocess.STDOUT
                )
        else:
            self.launch(command, run_config, check, port)


def runtime_backend(runtime: Runtime) -> RuntimeBackend:
    module, _, name = _BACKENDS[runtime].partition(":")
    backend: type[RuntimeBackend] = getattr(importlib.import_module(module), name)
    return backend(runtime)


def get_engine(runtime: Runtime) -> Engine:
    """The local container engine command of ``runtime``: ``docker`` for
    ``docker:gvisor`` and for ``firecracker``, whose image docker builds."""
    engine = runtime_backend(runtime).engine
    if engine is None:
        raise ValueError(
            f"The {runtime} runtime builds and runs without a local engine"
        )
    return engine
