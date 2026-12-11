"""Shared helpers for running containerized evaluations."""

import os
import socket
import stat
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pydantic
from loguru import logger

from karotte import Runtime
from karotte.abort import abort
from karotte.check_paths import split_loader_path
from karotte.confinement import (
    Confinement,
    Sandbox,
    current_sandbox,
    firewall_canaries,
    prepare_vm_guest,
    reachable_as,
)
from karotte.container import demoted_uid_gid, is_containerized
from karotte.model_spec import LITELLM_API_KEY_ENV, api_key_env_var, spec_for
from karotte.runtime import ContainerBackend, runtime_backend
from karotte.save_artifact import local_artifact_dir
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import ErrorEvent, TaskCompletedEvent
from karotte.task import Task
from karotte.transcript_streaming.stream_transcript_to_stdout import (
    stream_transcript_to_stdout,
)
from karotte.transcript_streaming.stream_transcript_to_websocket import (
    stream_transcript_to_websocket,
)

if TYPE_CHECKING:
    from karotte.evaluation_runner import EvaluationRunner


def parse_config(config: str, prepare_only: bool = False) -> EvaluationRunConfig:
    """Parse an EvaluationRunConfig from a JSON string or file path.

    When ``prepare_only`` is set, a missing model API key is allowed: a
    prepared env is held for inspection and never calls the model.
    """
    json_validation_error: pydantic.ValidationError | None = None
    try:
        return _resolve_api_keys(
            EvaluationRunConfig.model_validate_json(config), prepare_only
        )
    except pydantic.ValidationError as e:
        json_validation_error = e

    if not Path(config).is_file():
        error_msg = "Failed to load evaluation run configuration.\n"
        error_msg += f"Input: {config!r}\n\n"
        error_msg += "Validation errors:\n"
        for error in json_validation_error.errors():
            loc = ".".join(str(x) for x in error["loc"]) or "(root)"
            error_msg += f"  - {loc}: {error['msg']}\n"
        abort(error_msg)

    try:
        return _resolve_api_keys(
            EvaluationRunConfig.model_validate_json(Path(config).read_text()),
            prepare_only,
        )
    except pydantic.ValidationError:
        abort(
            "Failed to load evaluation run configuration. "
            + f"{config!r} does not contain a valid configuration."
        )


def key_env_var(key: str | None, model: str | None) -> str | None:
    """The env var an API key is read from: its ``$VAR`` reference, or
    ``model``'s key variable when the key is unset."""
    if key is None:
        return api_key_env_var(model) if model else None
    return key[1:] if key.startswith("$") else None


def _resolve_api_keys(
    run_config: EvaluationRunConfig, prepare_only: bool
) -> EvaluationRunConfig:
    run_config = _resolve_model_api_key(run_config, prepare_only)
    return _resolve_rubric_judge_api_key(run_config)


def _resolve_model_api_key(
    run_config: EvaluationRunConfig, prepare_only: bool
) -> EvaluationRunConfig:
    key = run_config.model_api_key
    if key is None and not run_config.calls_model:
        return run_config
    env_var = key_env_var(key, run_config.model)
    if env_var is None:
        return run_config
    if key is None:
        _warn_if_guessed(run_config.model, env_var, "model_api_key")
    value = os.environ.get(env_var)
    if value is None:
        if not run_config.calls_model or prepare_only:
            return run_config
        if key is None:
            abort(
                f"{env_var} is not set. karotte reads the API key for {run_config.model} from it; set it, or set model_api_key in the run config."
            )
        abort(
            f"The run config references {env_var!r} as the model API key, but it's not set as an environment variable."
        )
    return run_config.model_copy(update={"model_api_key": value})


def _resolve_key_ref(key: str, *, label: str) -> str | None:
    if not key.startswith("$"):
        return key
    env_var = key[1:]
    value = os.environ.get(env_var)
    if value is None:
        logger.warning(
            f"The run config references {env_var!r} as {label}, but it's not set."
        )
    return value


def _resolve_rubric_judge_api_key(
    run_config: EvaluationRunConfig,
) -> EvaluationRunConfig:
    """The run's key when the judge falls back to the run's model, else like the
    model key, but a missing key never aborts: most tasks have no rubric judge."""
    if run_config.rubric_judge_models or run_config.rubric_judge_api_keys is not None:
        return _resolve_rubric_judge_api_keys(run_config)
    key = run_config.rubric_judge_api_key
    model = run_config.resolved_rubric_judge_model
    if key is None and run_config.rubric_judge_model is None and model is not None:
        return run_config.model_copy(
            update={"rubric_judge_api_key": run_config.model_api_key}
        )
    env_var = key_env_var(key, model)
    if env_var is None:
        return run_config
    if key is None and model is not None:
        _warn_if_guessed(model, env_var, "rubric_judge_api_key")
    value = os.environ.get(env_var)
    if value is None and key is not None:
        logger.warning(
            f"The run config references {env_var!r} as the rubric judge API key, but it's not set."
        )
    return run_config.model_copy(update={"rubric_judge_api_key": value})


def _resolve_rubric_judge_api_keys(
    run_config: EvaluationRunConfig,
) -> EvaluationRunConfig:
    """Resolve per-model API keys for every configured rubric judge model."""
    primary = run_config.resolved_rubric_judge_model
    raw_keys = run_config.rubric_judge_api_keys or {}
    models = list(
        dict.fromkeys([*run_config.resolved_rubric_judge_models, *raw_keys.keys()])
    )
    run_model_provider = spec_for(run_config.model).provider
    run_model_key = (
        run_config.model_api_key
        if run_config.model_api_key is not None
        and not run_config.model_api_key.startswith("$")
        else None
    )

    resolved_keys: dict[str, str] = {}
    for model in models:
        value: str | None
        if (raw := raw_keys.get(model)) is not None:
            value = _resolve_key_ref(
                raw, label=f"the rubric judge API key for {model!r}"
            )
        elif model == primary and run_config.rubric_judge_api_key is not None:
            value = _resolve_key_ref(
                run_config.rubric_judge_api_key, label="the rubric judge API key"
            )
        elif run_model_key is not None and (
            model == run_config.model
            or (
                bool(run_model_provider)
                and spec_for(model).provider == run_model_provider
            )
        ):
            value = run_model_key
        else:
            env_var = api_key_env_var(model)
            if env_var is None:
                value = None
            else:
                _warn_if_guessed(model, env_var, "rubric_judge_api_keys")
                value = os.environ.get(env_var)
        if value is not None:
            resolved_keys[model] = value

    primary_key = resolved_keys.get(primary) if primary is not None else None
    return run_config.model_copy(
        update={
            "rubric_judge_api_key": primary_key,
            "rubric_judge_api_keys": resolved_keys,
        }
    )


def _warn_if_guessed(model: str, env_var: str, field: str) -> None:
    if spec_for(model).provider not in LITELLM_API_KEY_ENV:
        logger.warning(
            f"No known API key variable for {model!r}; using {env_var}. Set {field} in the run config to change it."
        )


def build_configs(run_config: EvaluationRunConfig, n: int) -> list[EvaluationRunConfig]:
    """Create n variations of a run configuration for parallel runs."""
    if n == 1:
        return [run_config]

    # Create n variations of the run configuration.
    # If the original websocket port is x, the first
    # run will use x, the second one x+1, and so on.
    return [
        run_config.model_copy(
            update={
                "run_id": f"{run_config.run_id}-{i}",
                "websocket_config": run_config.websocket_config.model_copy(
                    update={
                        "port": run_config.websocket_config.port + i,
                    }
                ),
                "transcript_file": f"{run_config.transcript_file.removesuffix('.json')}_{i}.json"
                if run_config.transcript_file
                else None,
            }
        )
        for i in range(n)
    ]


def run_containerized(
    run_config: EvaluationRunConfig,
    runtime: Runtime,
    dev: bool,
    log_file: Path | None = None,
    keep_container: bool = False,
    build_context: str = ".",
    mounts: list[str] | None = None,
    proxy_url: str | None = None,
    prepare_only: bool = False,
    parallel_runs: int = 1,
) -> None:
    """Run a single containerized evaluation.

    Args:
        run_config: The evaluation run configuration.
        runtime: Container runtime to use (podman or docker).
        dev: Whether to mount source code for development.
        log_file: If provided, redirect output to this file. Otherwise output to stdout.
        keep_container: If True, keep the container after run completes.
        build_context: Path to the build context directory.
        mounts: List of bind mount specs in "source:target[:ro]" format.
        proxy_url: If set, route API calls through this proxy URL.
        prepare_only: If True, the container prepares the env and holds it open
            instead of running the task.
        parallel_runs: How many runs are launched together; a VM runtime
            splits the host's free disk between them.
    """
    runtime_backend(runtime).run(
        run_config,
        dev=dev,
        log_file=log_file,
        keep_container=keep_container,
        build_context=build_context,
        mounts=mounts,
        proxy_url=proxy_url,
        prepare_only=prepare_only,
        parallel_runs=parallel_runs,
    )


def get_container_run_command(
    run_config: EvaluationRunConfig,
    runtime: Runtime,
    dev: bool,
    keep_container: bool,
    build_context: str = ".",
    mounts: list[str] | None = None,
    proxy_url: str | None = None,
    prepare_only: bool = False,
    parallel_runs: int = 1,
) -> tuple[list[str], EvaluationRunConfig]:
    """Build the command to run a container.

    Args:
        run_config: The evaluation run configuration.
        runtime: Container runtime to use (podman or docker).
        dev: Whether to mount environment source code from the build context for development.
        keep_container: If True, keep the container after run completes.
        build_context: Path to the build context directory.
        mounts: List of bind mount specs in "source:target[:ro]" format.
        proxy_url: If set, route API calls through this proxy URL.
        prepare_only: If True, the in-container invocation prepares the env and
            holds it open instead of running the task.
        parallel_runs: How many runs are launched together; see
            ``run_containerized``.

    Returns:
        A tuple of (command, updated_config). The config may be modified
        if transcript_file path needs to be transformed for container mount.
    """
    backend = runtime_backend(runtime)
    if not isinstance(backend, ContainerBackend):
        raise ValueError(f"The {runtime} runtime doesn't run a container command")
    return backend.run_command(
        run_config,
        dev=dev,
        keep_container=keep_container,
        build_context=build_context,
        mounts=mounts,
        proxy_url=proxy_url,
        prepare_only=prepare_only,
        parallel_runs=parallel_runs,
    )


def chown_outputs(run_config: EvaluationRunConfig) -> None:
    """Give the transcript and local artifacts to the owner of the directory they were written to.

    A rootful container would otherwise leave them owned by root on the host.
    """
    if not is_containerized():
        return
    outputs = [Path(run_config.transcript_file)] if run_config.transcript_file else []
    if (artifact_dir := local_artifact_dir()) is not None:
        outputs.append(artifact_dir)
    for output in outputs:
        try:
            _chown_tree(output)
        except OSError as e:
            logger.warning("Could not hand {} to the host user: {}", output, e)


def _chown_tree(path: Path) -> None:
    if not os.path.lexists(path):
        return
    owner = path.parent.stat()
    uid, gid = owner.st_uid, owner.st_gid
    os.chown(path, uid, gid, follow_symlinks=False)
    # fwalk holds directory fds, so swapping a directory for a symlink mid-walk can't redirect it.
    for _, dirs, files, dir_fd in os.fwalk(path, follow_symlinks=False):
        for name in dirs + files:
            os.chown(name, uid, gid, dir_fd=dir_fd, follow_symlinks=False)


def _set_up_runner(run_config: EvaluationRunConfig, task: Task) -> "EvaluationRunner":
    """Construct the evaluation runner and apply the in-container firewall.

    The websocket port is always blocked for the student user (ScoringEvents
    leak scoring/hints there). The MCP port is blocked too unless the selected
    agent runs in-container as the student and makes native MCP calls, in which
    case student access is required.
    """
    from karotte.evaluation_runner import EvaluationRunner

    # Before anything builds a confinement: it decides between cgroups and the
    # watchdog once.
    if current_sandbox() is Sandbox.VM:
        _ = prepare_vm_guest()
    runner = EvaluationRunner(run_config, task)

    blocked_ports = [run_config.websocket_config.port]
    allowed_hosts: list[str] = []
    if not runner.allows_student_mcp_access:
        blocked_ports.append(run_config.mcp_server_config.port)
    else:
        # A CLI agent runs as the student and reaches its model provider only
        # through the proxy. Allow the student to reach exactly that
        # endpoint.
        if proxy := os.environ.get("KAROTTE_PROXY_URL"):
            allowed_hosts = _resolve_host_ips(proxy)
            _pin_host(proxy, allowed_hosts)

    runner.network_firewall = _maybe_block_internet(
        blocked_ports=blocked_ports, allowed_ips=allowed_hosts
    )

    return runner


_RESOLVE_ATTEMPTS = 3
_RESOLVE_RETRY_SECONDS = 2.0


def _resolve_host_ips(url: str) -> list[str]:
    """IPv4 addresses the URL's host resolves to, for firewall allow rules.

    Retries a lookup that fails, then raises: without the addresses the
    firewall shuts the agent off from its model, and the run would fail later
    with nothing pointing here."""
    from urllib.parse import urlparse

    host = urlparse(url).hostname
    if not host:
        return []
    for attempt in range(1, _RESOLVE_ATTEMPTS + 1):
        try:
            infos = socket.getaddrinfo(host, None, family=socket.AF_INET)
        except OSError as exc:
            if attempt == _RESOLVE_ATTEMPTS:
                raise RuntimeError(
                    f"Could not resolve the model proxy host {host} ({exc}); the"
                    + " student firewall would block the agent from its model"
                ) from exc
            logger.warning(f"Could not resolve proxy host {host} ({exc}); retrying")
            time.sleep(_RESOLVE_RETRY_SECONDS)
            continue
        return sorted({str(info[4][0]) for info in infos})
    raise AssertionError("unreachable")


HOSTS_FILE = Path("/etc/hosts")


def _pin_host(url: str, ips: list[str]) -> None:
    """Write the URL's host and addresses to /etc/hosts, so the student can
    reach it by name without DNS: the firewall lets it reach no resolver."""
    from urllib.parse import urlparse

    host = urlparse(url).hostname
    if not host or not ips or not is_containerized():
        return
    try:
        existing = HOSTS_FILE.read_text()
    except OSError:
        existing = ""
    lines = [f"{ip} {host}" for ip in ips]
    missing = [line for line in lines if line not in existing.splitlines()]
    if not missing:
        return
    try:
        with HOSTS_FILE.open("a") as f:
            if existing and not existing.endswith("\n"):
                _ = f.write("\n")
            _ = f.write("\n".join(missing) + "\n")
    except OSError as exc:
        logger.warning(f"Could not pin {host} in {HOSTS_FILE}: {exc}")


async def run_in_process(
    run_config: EvaluationRunConfig, task: Task
) -> ErrorEvent | None:
    """Run the task in this process and return the error the run ended in, if any."""
    from karotte.schemas.transcript import Event as TaskEvent
    from karotte.transcript_streaming.stream_transcript_to_backend import (
        stream_transcript_to_backend,
    )

    runner = _set_up_runner(run_config, task)

    last_error: ErrorEvent | None = None
    final_status: str | None = None

    async with anyio.create_task_group() as tg:
        stdout_send, stdout_recv = anyio.create_memory_object_stream[TaskEvent]()
        websocket_send, websocket_recv = anyio.create_memory_object_stream[TaskEvent]()
        backend_send, backend_recv = None, None

        tg.start_soon(
            stream_transcript_to_websocket, run_config.websocket_config, websocket_recv
        )
        tg.start_soon(stream_transcript_to_stdout, stdout_recv)

        if run_config.backend_uri is not None:
            logger.info("Sending transcripts to the backend")
            backend_send, backend_recv = anyio.create_memory_object_stream[TaskEvent]()
            tg.start_soon(stream_transcript_to_backend, backend_recv, run_config)

        # Stream events to all outputs
        async for event in runner.run():
            if isinstance(event, ErrorEvent):
                last_error = event
            elif isinstance(event, TaskCompletedEvent):
                final_status = event.status
            await stdout_send.send(event)
            await websocket_send.send(event)
            if backend_send is not None:
                await backend_send.send(event)

        await stdout_send.aclose()
        await websocket_send.aclose()
        if backend_send is not None:
            await backend_send.aclose()

    return last_error if final_status == "error" else None


def prepared_sentinel_path(run_id: str) -> Path:
    """Path of the readiness marker written once an env is prepared and held.

    The marker exists only inside the container (check it with e.g.
    ``podman exec karotte_run_<run_id> test -f /tmp/karotte_prepared_<run_id>``),
    not on the host.
    """
    return Path(f"/tmp/karotte_prepared_{run_id}")


async def prepare_in_process(run_config: EvaluationRunConfig, task: Task) -> None:
    """Set up an env up to the step loop, then hold it open.

    Skips the agentic loop and all scoring, and produces no transcript /
    backend output. Once prepared, writes a readiness sentinel and
    idles until cancelled or killed; the sentinel is removed on the way out.
    """
    sentinel = prepared_sentinel_path(run_config.run_id)
    # A marker left behind by an earlier, killed hold must not signal
    # readiness while this run is still setting up.
    sentinel.unlink(missing_ok=True)

    runner = _set_up_runner(run_config, task)

    async for event in runner.prepare():
        logger.info("prepare: {}", type(event).__name__)

    sentinel.write_text(run_config.run_id)
    logger.info("Env prepared and held open. Ready marker: {}", sentinel)

    try:
        await anyio.sleep_forever()
    finally:
        sentinel.unlink(missing_ok=True)


def hold_prepared_env(run_config: EvaluationRunConfig, task: Task) -> None:
    """Prepare an env and hold it open until stopped.

    A ``KeyboardInterrupt`` (raised on Ctrl-C or SIGTERM) is the intended way to
    end a held session, so it exits cleanly (0) instead of propagating. Anything
    else, e.g. a setup failure, still exits non-zero.
    """
    try:
        anyio.run(prepare_in_process, run_config, task)
    except KeyboardInterrupt:
        logger.info("Held env stopped.")


def common_run_id_prefix(run_ids: list[str]) -> str:
    """Longest prefix shared by all run IDs in one invocation."""
    if not run_ids:
        return ""
    prefix = run_ids[0]
    for run_id in run_ids[1:]:
        while prefix and not run_id.startswith(prefix):
            prefix = prefix[:-1]
    return prefix


def ports_in_use(ports: list[int]) -> list[int]:
    """The ``ports`` something already listens on at 127.0.0.1."""
    taken: list[int] = []
    for port in ports:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                taken.append(port)
    return taken


def copy_hint(runtime: Runtime, run_id: str) -> str | None:
    """How to copy a kept container's workdir to the host."""
    return runtime_backend(runtime).copy_hint(run_id)


def stop_containers(runtime: Runtime, run_ids: list[str]) -> None:
    """Stop the containers for these exact run IDs, ignoring any already gone.

    Used to tear down foregrounded runs — including indefinitely-held
    ``--prepare-only`` envs — when the launching process is interrupted, so the
    blocking ``podman run`` returns instead of hanging.
    """
    runtime_backend(runtime).stop(run_ids)


def clean_up_old_containers(runtime: Runtime, run_ids: list[str]) -> None:
    """Stop and remove containers from a previous run of this invocation.

    Only containers whose names start with ``karotte_run_<prefix>`` are removed,
    where ``prefix`` is the longest common prefix of ``run_ids``. That lets
    separate invocations (different run-id prefixes) run in parallel without
    killing each other's containers.

    Args:
        runtime: Container runtime to use (podman or docker).
        run_ids: Run IDs for this invocation (e.g. from ``run_configs``).
    """
    runtime_backend(runtime).clean_up(common_run_id_prefix(run_ids))


def _maybe_block_internet(
    blocked_ports: list[int] | None = None,
    allowed_ips: list[str] | None = None,
) -> bool:
    """Firewall the student, then check it holds; returns whether the rules took.

    Refused rules already abort inside ``restrict_to_internal_network`` unless
    ``KAROTTE_FIREWALL_TOLERATE`` hands isolation to an outer harness. Where the
    rules can't be trusted (gVisor, the tolerate var, no container) that is
    logged; where they took, the student must fail to reach every canary, or
    the run stops."""
    sandbox = current_sandbox()
    took = Confinement(sandbox).restrict_to_internal_network(
        "student", blocked_ports=blocked_ports, allowed_ips=allowed_ips
    )
    if not took:
        if is_containerized():
            logger.warning(
                f"{sandbox}: the student firewall is not enforced; only the network namespace on student sessions, or the outer harness, isolates the student"
            )
        return False
    uid = demoted_uid_gid()
    if uid is None:
        return True
    reached = reachable_as(uid, firewall_canaries(allowed_ips or ()))
    if reached:
        raise RuntimeError(
            f"The student firewall took but the student reached {reached}; refusing to run"
        )
    logger.info("Student firewall checked: every canary was refused")
    return True


def harden_filesystem() -> list[Path]:
    """Take group and world write off the mount points this runtime left open.
    Returns the ones that changed.
    """
    return Confinement(current_sandbox()).harden_filesystem()


_SANITIZED_PATH_VARS = ("PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT")

_REEXEC_GUARD = "KAROTTE_LOADER_PATHS_SANITIZED"


def sanitize_paths_and_reexec() -> None:
    """Sanitize loader paths, then re-exec so glibc re-reads the cleaned values (it reads LD_LIBRARY_PATH only at exec).

    The guard, inherited by children, skips the redundant re-exec once an ancestor already cleaned the env.
    """
    if os.environ.get(_REEXEC_GUARD):
        return
    sanitize_paths()
    os.environ[_REEXEC_GUARD] = "1"
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def sanitize_paths() -> None:
    """
    Make sure there are no student-writable paths in PATH/LD_LIBRARY_PATH/LD_PRELOAD/LD_AUDIT env vars.

    Procedure:
    1) Split each env var into its constituent paths
    2) For each path, if it's NOT owned by root:root, or if it is world-writable, reject it. If it's a symlink, follow
       the link and check the target with the same rules. Then, check all parents of the path too with the same rules.
    3) Set the env var to the remaining paths.
    4) If the procedure actaully resulted in a different value, print a info log that shows what it was before, what
       it is after, and what was removed.
    """
    # Skip only for a local test runner, whose PATH some tests depend on. Never
    # skip inside a container: an eval run that happens to set CI must still have
    # student-writable entries stripped from the (root) server's PATH.
    if "CI" in os.environ and not is_containerized():
        logger.warning("Not running sanitize_paths() in CI (outside a container)")
        return

    for var in _SANITIZED_PATH_VARS:
        _sanitize_env_var(var)


def _sanitize_env_var(var: str) -> None:
    original_value = os.environ.get(var, "")
    if not original_value:
        return

    entries = split_loader_path(var, original_value)
    accepted: list[str] = []
    rejected: list[str] = []
    for entry in entries:
        if _is_safe_path_entry(entry):
            accepted.append(entry)
        else:
            rejected.append(entry)

    new_value = os.pathsep.join(accepted)
    if new_value == original_value:
        return

    if var == "PATH" and not new_value:
        # An empty PATH has implementation-defined behavior: execvp falls back
        # to a built-in default search path, and some shells/libcs treat the
        # empty string as a single empty component (i.e. the cwd) — the exact
        # thing this function exists to prevent. If every entry was rejected,
        # something is badly wrong with the container; refuse to continue.
        abort(
            f"PATH sanitization rejected every entry. Original: {original_value!r}; rejected: {os.pathsep.join(rejected)!r}"
        )

    os.environ[var] = new_value
    logger.debug(
        "Sanitized {}: removed {} student-writable entr{}.\n"
        + "  before:  {}\n"
        + "  after:   {}\n"
        + "  removed: {}",
        var,
        len(rejected),
        "y" if len(rejected) == 1 else "ies",
        original_value,
        new_value,
        os.pathsep.join(rejected),
    )


_MAX_SYMLINKS = 40  # Linux ELOOP threshold.


def _is_safe_path_entry(entry: str) -> bool:
    """Verify every directory traversed while resolving ``entry`` is root-owned and not world-writable.

    Walks the unresolved path component-by-component with ``lstat`` rather than calling
    ``Path.resolve()`` up front. The resolve-first approach misses cases like
    ``/student/bin -> /usr/local/bin``: the resolved chain (``/usr/local/bin`` and
    parents) looks safe, but ``/student`` is student-writable so they can repoint the
    symlink between our check and any subsequent ``exec``. Walking unresolved catches it.

    Symlinks are followed without checking the link's own metadata: on Linux the mode
    bits of a symlink are ignored and ``lchown``'d uid/gid don't gate access. What
    governs whether a symlink can be swapped is the *containing* directory, which we've
    already verified by the time we reach the link.
    """
    if not entry or not entry.startswith("/"):
        # Empty or relative entries (like "" or ".") let students inject binaries via cwd.
        return False

    pending: list[str] = [c for c in entry.split("/") if c and c != "."]
    current = "/"
    symlinks_followed = 0

    try:
        if not _is_safe_dir_stat(os.lstat(current)):
            return False
    except OSError:
        return False

    while pending:
        part = pending.pop(0)
        if part == "..":
            current = os.path.dirname(current) or "/"
            continue
        candidate = "/" + part if current == "/" else current + "/" + part
        try:
            st = os.lstat(candidate)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode):
            symlinks_followed += 1
            if symlinks_followed > _MAX_SYMLINKS:
                return False
            try:
                target = os.readlink(candidate)
            except OSError:
                return False
            target_parts = [c for c in target.split("/") if c and c != "."]
            if target.startswith("/"):
                current = "/"
            pending = target_parts + pending
        else:
            if not _is_safe_dir_stat(st):
                return False
            current = candidate

    return True


def _is_safe_dir_stat(st: os.stat_result) -> bool:
    return st.st_uid == 0 and st.st_gid == 0 and not (st.st_mode & stat.S_IWOTH)
