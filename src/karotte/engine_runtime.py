"""The runtimes that run each run in a container of a local engine: podman,
docker, docker with gVisor, and nerdctl."""

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from loguru import logger

from karotte.abort import abort
from karotte.build import engine_build_command
from karotte.forwarded_env import sandbox_env
from karotte.hardware import container_run_args
from karotte.load_tasks import load_task
from karotte.runtime import ContainerBackend, Engine, Launch, Runtime, image_name
from karotte.schemas.evaluation_run_config import EvaluationRunConfig


class EngineBackend(ContainerBackend):
    def __init__(self, runtime: Runtime) -> None:
        super().__init__(runtime)
        engine = runtime.split(":")[0]
        assert engine in ("podman", "docker", "nerdctl")
        self._engine: Engine = cast(Engine, engine)

    @property
    def engine(self) -> Engine:
        return self._engine

    def build_command(
        self,
        build_context: str,
        tag: str,
        cache_from: Sequence[str],
        cache_to: Sequence[str],
        build_secrets: Sequence[str],
    ) -> list[str]:
        return engine_build_command(
            self.engine, build_context, tag, cache_from, cache_to, build_secrets
        )

    def preflight(self, launch: Launch) -> None:
        if self.runtime == "docker:gvisor":
            validate_gvisor_runtime()

    def run_command(
        self,
        run_config: EvaluationRunConfig,
        *,
        dev: bool,
        keep_container: bool,
        build_context: str,
        mounts: list[str] | None,
        proxy_url: str | None,
        prepare_only: bool,
        parallel_runs: int,
    ) -> tuple[list[str], EvaluationRunConfig]:
        task = load_task(run_config)
        command = [*self._engine_command(), "run"]

        if self.runtime == "docker:gvisor":
            command.extend(["--runtime=runsc", "--env", "KAROTTE_SANDBOX=gvisor"])
            # SYS_ADMIN lets student sessions be put in a PID namespace, which is
            # how they get reaped race-free before grading. Safe to add under
            # gVisor, which services syscalls in userspace rather than passing them
            # to the host kernel; eval pods add it for the same reason.
            command.append("--cap-add=SYS_ADMIN")
            # Without it, root can't read the student's /proc/<pid>/smaps under
            # gVisor, so the memory watchdog weighs nothing and never reaps.
            command.append("--cap-add=SYS_PTRACE")
        else:
            command.extend(["--env", "KAROTTE_SANDBOX=runc"])

        command.extend(["--security-opt", "seccomp=unconfined"])

        command.extend(
            [
                "--cap-add=NET_ADMIN",
                "--name",
                f"karotte_run_{run_config.run_id}",
            ]
        )

        # A held env streams no transcript, so don't pin the host websocket port
        # for the (indefinite) lifetime of the hold.
        if not prepare_only:
            command.extend(
                [
                    "--publish",
                    f"127.0.0.1:{run_config.websocket_config.port}:{run_config.websocket_config.port}",
                ]
            )

        if not keep_container:
            command.append("--rm")

        if dev:
            src_path = Path(build_context).absolute() / "src" / "environment"
            command.extend(
                [
                    "--mount",
                    f"type=bind,source={src_path},target=/root/.venv/lib/python3.12/site-packages/environment/",
                ]
            )

        for mount_spec in mounts or []:
            parts = mount_spec.split(":")
            source = str(Path(parts[0]).absolute())
            mount_arg = f"type=bind,source={source},target={parts[1]}"
            if len(parts) == 3 and parts[2] == "ro":
                mount_arg += ",readonly"
            command.extend(["--mount", mount_arg])

        command.extend(container_run_args(task, self.runtime))

        if run_config.transcript_file:
            file_path = Path(run_config.transcript_file).absolute()
            file_path.parent.mkdir(parents=True, exist_ok=True)
            _give_to_sudo_user(file_path.parent)
            command.extend(
                [
                    "--mount",
                    f"type=bind,source={file_path.parent},target=/out",
                ]
            )
            run_config = run_config.model_copy(
                update={"transcript_file": f"/out/{file_path.name}"}
            )

        if proxy_url:
            command.extend(["--env", f"ANTHROPIC_BASE_URL={proxy_url}"])
            # Generic proxy endpoint for CLI agents, which route their provider
            # through the same proxy (see MistralVibeAgent) rather than the
            # Anthropic-specific base URL the builtin loop uses.
            command.extend(["--env", f"KAROTTE_PROXY_URL={proxy_url}"])

        for var, value in sandbox_env(m.split(":")[1] for m in mounts or []).items():
            command.extend(["--env", f"{var}={value}"])

        command.append(
            f"localhost/{image_name()}" if self.engine == "podman" else image_name()
        )

        command.extend(
            [
                "/root/.venv/bin/karotte",
                "run",
                "--no-containerized",
                *(["--prepare-only"] if prepare_only else []),
                "--config",
                run_config.model_dump_json(),
            ]
        )

        return command, run_config

    def _engine_command(self) -> list[str]:
        # CI runners need sudo for the container runtime.
        return ["sudo", self.engine] if os.environ.get("CI") else [self.engine]

    def stop(self, run_ids: list[str]) -> None:
        names = [f"karotte_run_{run_id}" for run_id in run_ids]
        result = subprocess.run(
            [*self._engine_command(), "stop", *names], capture_output=True, text=True
        )
        if result.returncode != 0:
            logger.warning(
                f"Failed to stop containers: {result.stderr.strip() or 'unknown error'}"
            )

    def clean_up(self, prefix: str) -> None:
        engine = self._engine_command()
        name_filter = f"karotte_run_{prefix}"

        result = subprocess.run(
            [*engine, "ps", "-a", "--filter", f"name={name_filter}", "-q"],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.warning(
                f"Failed to list containers: {result.stderr.strip() or 'unknown error'}"
            )
            return

        container_ids = result.stdout.strip().split()

        if container_ids:
            rm_result = subprocess.run(
                [*engine, "rm", "--force", *container_ids],
                capture_output=True,
                text=True,
            )
            if rm_result.returncode != 0:
                logger.warning(
                    f"Failed to remove containers: {rm_result.stderr.strip() or 'unknown error'}"
                )

    def copy_hint(self, run_id: str) -> str | None:
        return f"{self.engine} cp karotte_run_{run_id}:/workdir/ ./out/"


def _give_to_sudo_user(path: Path) -> None:
    """Under sudo, hand the host output dir to the invoking user, since the container chowns outputs to its owner."""
    if os.geteuid() != 0 or "SUDO_UID" not in os.environ:
        return
    uid = int(os.environ["SUDO_UID"])
    gid = int(os.environ.get("SUDO_GID", uid))
    os.chown(path, uid, gid, follow_symlinks=False)


_DAEMON_JSON_PATH = Path("/etc/docker/daemon.json")

_BASE_RUNSC_ARGS = [
    "-net-raw",
    "--systrap-disable-syscall-patching",
    "-overlay2=none",
    "-file-access=shared",
    "-network=sandbox",
    "--net-disconnect-ok",
]

_GVISOR_SETUP_INSTRUCTIONS = """\
The docker:gvisor runtime requires runsc to be registered with specific \
arguments in the Docker daemon configuration.

Run the following commands to set it up:

```
sudo tee /etc/docker/daemon.json <<'EOF'
{{
    "runtimes": {{
        "runsc": {{
            "path": "{runsc}",
            "runtimeArgs": ["{args}"]
        }}
    }}
}}
EOF
```

Then reload the Docker daemon configuration:
```
sudo systemctl reload docker
```

runsc needs the gvisor-bin/ directory from its release next to it.
"""


def validate_gvisor_runtime(daemon_json_path: Path = _DAEMON_JSON_PATH) -> None:
    """Validate that runsc is installed and the Docker daemon is configured correctly.

    Aborts with setup instructions if the configuration is missing or incomplete.
    """

    required_args = _BASE_RUNSC_ARGS
    runsc = shutil.which("runsc")
    if not runsc:
        abort(
            "runsc (gVisor) is not installed. Install gvisor first:\n\n  https://gvisor.dev/docs/user_guide/install/"
        )
    instructions = _GVISOR_SETUP_INSTRUCTIONS.format(
        runsc=runsc, args='", "'.join(required_args)
    )

    if not daemon_json_path.exists():
        abort(f"{daemon_json_path} not found.\n\n" + instructions)

    try:
        config = json.loads(daemon_json_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        abort(f"Failed to read {daemon_json_path}: {e}\n\n" + instructions)

    runsc_config = config.get("runtimes", {}).get("runsc")
    if runsc_config is None:
        abort(
            f"runsc runtime is not registered in {daemon_json_path}.\n\n" + instructions
        )

    runtime_args = runsc_config.get("runtimeArgs", [])
    missing_args = [arg for arg in required_args if arg not in runtime_args]
    if missing_args:
        abort(
            f"runsc runtime in {daemon_json_path} is missing required arguments: {', '.join(missing_args)}\n\n"
            + instructions
        )
