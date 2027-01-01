"""Run one karotte evaluation in a boxd machine: a cloud VM per run that runs
the environment's image with its own Docker, relays the websocket to 127.0.0.1
over an exec stream and copies /out back at the end.

`karotte build` builds the image in a machine and saves that machine as a
snapshot; each run starts a machine from the snapshot."""

import codecs
import contextlib
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import secrets
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, final

import typer
from loguru import logger

from karotte.abort import abort
from karotte.confinement import GIB, STUDENT_FILE_COUNT_LIMIT
from karotte.firecracker.network import BLOCKED_NETWORKS, PUBLIC_DNS
from karotte.hardware import VmSize, vm_size
from karotte.load_tasks import load_task
from karotte.runtime import Launch, RunStartError, RuntimeBackend, image_name
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.vm_host import (
    dockerignore_lines,
    extract_plain,
    guest_env,
    owner,
    proxy_problem,
    unsupported_flag_problems,
)

PREFIX = "karotte-"
ORG_ENV_VAR = "BOXD_ORG"

RUN_ID_LABEL = "karotte_run_id"
OWNER_LABEL = "karotte_owner"
ROLE_LABEL = "karotte_role"

KAROTTE_BIN = "/root/.venv/bin/karotte"
CONFIG_PATH = "/root/.karotte_run_config.json"
WORK_DIR = "/home/boxd/.karotte"
"""Karotte's files in the machine, outside the container."""
QUOTA_DIR = "/var/lib/karotte/quota"
"""The student's quota filesystem in the machine; the container sees its mount
where karotte looks for a pre-mounted quota."""
CONTAINER_QUOTA_MOUNT = "/var/karotte_quota/mnt"
OUT_DIR = "/var/lib/karotte/out"
"""The container's /out in the machine: root's, mode 0700."""

MACHINE_SIZES = ((1, 4), (2, 8), (4, 16), (8, 32))
"""boxd's machine sizes: vCPUs and GiB of memory."""
TIMEOUT_SECONDS = 24 * 60 * 60
"""boxd deletes a machine this long after its creation at most."""
LEASE_SECONDS = 10 * 60
"""While Karotte runs, it keeps the machine's deletion this far ahead, so a
machine whose Karotte was killed is deleted this long after."""
RENEW_SECONDS = 60
"""How often Karotte moves the deletion ahead."""
READY_TIMEOUT_SECONDS = 180
KEEPALIVE_SECONDS = 60
_FREE_DISK_FRACTION = 0.8

INSTALL_HINT = "Install the boxd client with `uv add 'karotte[boxd]'`, then set BOXD_API_KEY to a boxd API key."


UNSUPPORTED_FLAGS = frozenset(
    {"--mount", "--plugin-path", "--dev", "--keep-containers", "--prepare-only"}
)


class BoxdRuntimeError(RunStartError):
    pass


def boxd_installed() -> bool:
    return importlib.util.find_spec("boxd") is not None


def _boxd() -> Any:
    try:
        import boxd
    except ImportError as e:
        raise BoxdRuntimeError(
            f"The boxd runtime needs the boxd client. {INSTALL_HINT}"
        ) from e
    return boxd


def _client() -> Any:
    """A client for the key, region and API that BOXD_API_KEY, BOXD_REGION and BOXD_BASE_URL name."""
    return _boxd().Boxd()


def _org() -> str | None:
    return os.environ.get(ORG_ENV_VAR) or None


def machine_size(size: VmSize) -> tuple[int, int]:
    """The smallest boxd machine, in vCPUs and GiB, that holds the VM."""
    for vcpus, gib in MACHINE_SIZES:
        if vcpus >= size.cpus and gib * GIB >= size.vm_memory_bytes:
            return vcpus, gib
    raise BoxdRuntimeError(
        f"No boxd machine has {size.cpus} vCPUs and {size.vm_memory_bytes / GIB:.0f} GiB; the largest has 8 vCPUs and 32 GiB."
    )


def snapshot_name(context: Path) -> str:
    """The snapshot holding the image built from ``context`` on this computer."""
    key = f"{owner()}:{context.absolute()}".encode()
    return f"{PREFIX}{hashlib.sha256(key).hexdigest()[:16]}"


def _machine_name(role: str, label: str = "") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:24]
    parts = [role, slug, secrets.token_hex(3)]
    return PREFIX + "-".join(p for p in parts if p)


# --- the build context ---


def _pattern(line: str) -> re.Pattern[str]:
    """A .dockerignore line as a regex over slash-separated relative paths;
    a match on a folder covers everything in it."""
    path = posixpath.normpath(line).lstrip("/")
    out: list[str] = []
    i = 0
    while i < len(path):
        if path.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif path.startswith("**", i):
            out.append(".*")
            i += 2
        elif path[i] == "*":
            out.append("[^/]*")
            i += 1
        elif path[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(path[i]))
            i += 1
    return re.compile(f"{''.join(out)}(?:/.*)?")


def ignore_patterns(context: Path) -> list[re.Pattern[str]]:
    """What the upload may leave out. Docker in the machine applies the
    .dockerignore itself, so this only saves bytes: with an exception (``!``)
    in it, everything is sent."""
    lines = [
        stripped
        for line in dockerignore_lines(context)
        if (stripped := line.strip()) and not stripped.startswith("#")
    ]
    # Exceptions, and the syntax this matcher doesn't follow Docker on.
    if any(line.startswith("!") or _unusual(line) for line in lines):
        return []
    return [_pattern(line) for line in lines]


def _unusual(line: str) -> bool:
    return "[" in line or "\\" in line or re.search(r"\*\*(?!/|$)", line) is not None


ALWAYS_SENT = frozenset(
    {"Containerfile", "Containerfile.dockerignore", ".dockerignore"}
)
"""Docker reads these even when the .dockerignore names them."""


def pack_context(context: Path, archive: Path) -> str:
    """Write the build context to ``archive`` (gzipped tar) and return a digest
    of what's in it: paths, modes, link targets and contents."""
    patterns = ignore_patterns(context)

    def ignored(rel: str) -> bool:
        return rel not in ALWAYS_SENT and any(p.fullmatch(rel) for p in patterns)

    digest = hashlib.sha256()
    with tarfile.open(archive, "w:gz") as tar:
        for dirpath, dirnames, filenames in os.walk(context):
            base = Path(dirpath).relative_to(context)
            dirnames[:] = sorted(
                d for d in dirnames if not ignored((base / d).as_posix())
            )
            files = [f for f in filenames if not ignored((base / f).as_posix())]
            # Folders go in too: one whose files are all ignored must still exist.
            for name in sorted(dirnames + files):
                path = Path(dirpath) / name
                rel = (base / name).as_posix()
                info = path.lstat()
                digest.update(f"{rel}\0{info.st_mode:o}\0".encode())
                if path.is_symlink():
                    digest.update(os.readlink(path).encode())
                elif path.is_file():
                    with open(path, "rb") as f:
                        digest.update(hashlib.file_digest(f, "sha256").digest())
                tar.add(path, arcname=rel, recursive=False)
    return digest.hexdigest()


def _built_file(snapshot: str) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "karotte" / "boxd" / f"{snapshot}.json"


def _build_record(snapshot: Any, digest: str) -> str:
    """What makes a build skippable: the same context, image name and saved
    snapshot (its id differs per org and region; its version per save)."""
    return json.dumps(
        {
            "digest": digest,
            "image": image_name(),
            "snapshot": snapshot.id,
            "version": snapshot.version,
        },
        sort_keys=True,
    )


# --- talking to the machine ---


def _check(
    client: Any, machine_id: str, script: str, env: dict[str, str] | None = None
) -> str:
    """Run ``script`` in the machine; its stdout, or a ``BoxdRuntimeError``."""
    result = client.machines.exec(
        machine_id, ["sh", "-c", script], env=env, timeout=600
    )
    if result.exit_code != 0:
        detail = (result.stderr or result.stdout).strip()
        raise BoxdRuntimeError(
            f"`{script.splitlines()[0]}` failed in the machine (exit {result.exit_code}): {detail}"
        )
    return result.stdout


def _keepalive(command: Sequence[str]) -> list[str]:
    """``command``, writing a NUL to stderr every minute so a long quiet step
    keeps the exec stream busy."""
    script = (
        f"(while sleep {KEEPALIVE_SECONDS} </dev/null >/dev/null 2>&1; do printf '\\000' >&2; done) & k=$!; "
        + '"$@"; c=$?; kill "$k"; exit "$c"'
    )
    return ["sh", "-c", script, "sh", *command]


def _stream(client: Any, machine_id: str, command: list[str], out: IO[str]) -> int:
    """Run ``command`` in the machine, writing its stdout and stderr to ``out``
    as they come; its exit code."""
    # A character can be split between two chunks.
    decoders = {
        is_stderr: codecs.getincrementaldecoder("utf-8")(errors="replace")
        for is_stderr in (False, True)
    }
    with client.machines.stream_exec(
        machine_id, command=_keepalive(command), close_stdin=True
    ) as stream:
        for chunk in stream.iter_chunks():
            data = chunk.data.replace(b"\0", b"") if chunk.is_stderr else chunk.data
            if text := decoders[chunk.is_stderr].decode(data):
                out.write(text)
                out.flush()
        for decoder in decoders.values():
            if text := decoder.decode(b"", final=True):
                out.write(text)
        code = stream.exit_code
    return 1 if code is None else code


def _create(client: Any, role: str, labels: dict[str, str], **kwargs: Any) -> Any:
    """An isolated machine that never sleeps (a quiet run is still a run) and
    that boxd deletes :data:`LEASE_SECONDS` after Karotte stops renewing it,
    and :data:`TIMEOUT_SECONDS` after its creation at most. If the create
    doesn't return, the machine it may have made is deleted by its name."""
    name = _machine_name(role, labels.get(RUN_ID_LABEL, ""))
    labels = {OWNER_LABEL: owner(), ROLE_LABEL: role, **labels}
    try:
        machine = client.machines.create(
            name,
            org=_org(),
            isolated=True,
            labels=labels,
            auto_suspend_timeout=0,
            idle_ignore_outbound=False,
            delete_after=LEASE_SECONDS,
            **kwargs,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            for machine in _machines(client, {OWNER_LABEL: owner(), ROLE_LABEL: role}):
                if machine.name == name:
                    _delete(client, machine)
        raise
    try:
        client.machines.set_auto_hibernate_timeout(machine.id, 0)
    except BaseException:
        _delete(client, machine)
        raise
    stop = _leases[machine.id] = threading.Event()
    end = time.time() + TIMEOUT_SECONDS
    threading.Thread(
        target=_renew, args=(client, machine.id, stop, end), daemon=True
    ).start()
    return machine


_leases: dict[str, threading.Event] = {}
"""Stops the renewal of each machine's deletion, by machine id."""


def _renew(client: Any, machine_id: str, stop: threading.Event, end: float) -> None:
    """Moves the machine's deletion :data:`LEASE_SECONDS` ahead every
    :data:`RENEW_SECONDS` until ``stop`` is set, never past ``end``."""
    while not stop.wait(RENEW_SECONDS):
        seconds = min(LEASE_SECONDS, int(end - time.time()))
        if seconds <= 0:
            return  # The last renewal already set the deletion to ``end``.
        try:
            _ = client.machines.set_delete_after(machine_id, seconds)
        except _boxd().errors.NotFoundError:
            return
        except Exception as e:  # noqa: BLE001 - the next renewal tries again
            if not stop.is_set():
                logger.warning(f"Could not renew the boxd machine {machine_id}: {e}")


def _machines(client: Any, labels: dict[str, str]) -> list[Any]:
    return list(client.machines.list(org=_org(), labels=labels))


def _ready_snapshot(client: Any, name: str) -> Any | None:
    boxd = _boxd()
    try:
        snapshot = client.snapshots.get(name, org=_org())
    except boxd.errors.NotFoundError:
        return None
    return snapshot if snapshot.status == "ready" else None


def _wait_for_snapshot(
    client: Any, name: str, version: int | None, timeout: float = 600
) -> Any:
    """The snapshot once ``version`` (or a later one) is saved."""
    deadline = time.monotonic() + timeout
    while True:
        snapshot = client.snapshots.get(name, org=_org())
        if snapshot.status == "failed":
            raise BoxdRuntimeError(f"Saving the snapshot {name} failed")
        saved = version is None or (snapshot.version or 0) >= version
        if snapshot.status == "ready" and saved:
            return snapshot
        if time.monotonic() > deadline:
            raise BoxdRuntimeError(
                f"The snapshot {name} wasn't ready in {timeout:.0f}s"
            )
        time.sleep(1)


def _delete(client: Any, machine: Any) -> None:
    if stop := _leases.pop(machine.id, None):
        stop.set()
    try:
        client.machines.delete(machine.id)
    except _boxd().errors.NotFoundError:
        pass  # Already gone, e.g. stopped from another thread.
    except Exception as e:  # noqa: BLE001 - the run's own outcome matters more
        logger.warning(f"Could not delete the boxd machine {machine.name}: {e}")


# --- build ---


def nameservers_script(servers: Sequence[str]) -> str:
    """Points the machine and its Docker's containers at ``servers``."""
    code = (
        "import json, pathlib, sys; p = pathlib.Path('/etc/docker/daemon.json'); "
        + "c = json.loads(p.read_text()) if p.exists() else {}; c['dns'] = sys.argv[1:]; "
        + "p.write_text(json.dumps(c))"
    )
    resolv = "".join(f"nameserver {s}\\n" for s in servers)
    return " && ".join(
        [
            f"printf '{resolv}' | sudo tee /etc/resolv.conf.karotte >/dev/null",
            "sudo mv /etc/resolv.conf.karotte /etc/resolv.conf",
            shlex.join(["sudo", "python3", "-c", code, *servers]),
            "sudo systemctl restart docker",
        ]
    )


def build_image(build_context: str) -> None:
    """Build the image in a machine and save it as the environment's snapshot.
    A build starts from the last snapshot, so Docker's layer cache carries over."""
    client = _client()
    context = Path(build_context).absolute()
    name = snapshot_name(context)
    with tempfile.TemporaryDirectory(prefix="karotte-boxd-") as tmp:
        archive = Path(tmp) / "context.tar.gz"
        digest = pack_context(context, archive)
        built = _built_file(name)
        snapshot = _ready_snapshot(client, name)
        if (
            snapshot is not None
            and built.is_file()
            and built.read_text() == _build_record(snapshot, digest)
        ):
            print(f"The boxd snapshot {name} is up to date.")
            return
        machine = None
        try:
            if snapshot is not None:
                machine = _create(client, "build", {}, from_snapshot=name)
            else:
                machine = _create(client, "build", {})
            print(f"Building in boxd machine {machine.name} ({machine.id})")
            _ = client.machines.wait_until_ready(
                machine.id, timeout=READY_TIMEOUT_SECONDS
            )
            # The run's filter blocks private addresses, so its container
            # can't use a private resolver; the build uses the same ones.
            _ = _check(client, machine.id, nameservers_script(PUBLIC_DNS))
            _ = client.machines.files.upload(
                machine.id, f"{WORK_DIR}/context.tar.gz", archive.read_bytes()
            )
            _ = _check(
                client,
                machine.id,
                f"rm -rf {WORK_DIR}/context && mkdir -p {WORK_DIR}/context && "
                + f"tar -xzf {WORK_DIR}/context.tar.gz -C {WORK_DIR}/context && rm {WORK_DIR}/context.tar.gz",
            )
            image_id = f"docker images --quiet {shlex.quote(image_name())}"
            before = _check(client, machine.id, image_id).strip()
            code = _stream(
                client,
                machine.id,
                [
                    "docker",
                    "build",
                    "--progress=plain",
                    "--file",
                    f"{WORK_DIR}/context/Containerfile",
                    "--tag",
                    image_name(),
                    f"{WORK_DIR}/context",
                ],
                sys.stdout,
            )
            if code != 0:
                raise BoxdRuntimeError(f"docker build failed (exit {code})")
            after = _check(client, machine.id, image_id).strip()
            if snapshot is not None and after == before:
                print(f"The image in boxd snapshot {name} didn't change.")
            else:
                # The context stays out of the snapshot, and so out of every
                # run's machine. Docker is stopped so its files are at rest.
                _ = _check(client, machine.id, SNAPSHOT_PREP_SCRIPT)
                created = client.snapshots.create(machine.id, name)
                snapshot = _wait_for_snapshot(client, name, created.version)
                print(f"Saved the image in boxd snapshot {name}")
        except TimeoutError as e:
            raise BoxdRuntimeError(str(e)) from e
        finally:
            if machine is not None:
                _delete(client, machine)
    built.parent.mkdir(parents=True, exist_ok=True)
    _ = built.write_text(_build_record(snapshot, digest))


# --- run ---


def boxd_problems(
    *,
    required_hardware: str | None,
    mounts: bool,
    plugin_paths: bool,
    dev: bool,
    keep_containers: bool,
    prepare_only: bool,
    proxy_url: str | None,
) -> list[str]:
    """What stops a boxd run; empty when nothing does."""
    if not boxd_installed():
        return [f"The boxd runtime needs the boxd client. {INSTALL_HINT}"]
    problems: list[str] = []
    try:
        _ = machine_size(vm_size(required_hardware))
    except (ValueError, BoxdRuntimeError) as e:
        problems.append(str(e))
    problems += unsupported_flag_problems(
        "boxd",
        UNSUPPORTED_FLAGS,
        mount=mounts,
        plugin_path=plugin_paths,
        dev=dev,
        keep_containers=keep_containers,
        prepare_only=prepare_only,
    )
    if proxy_url and (problem := proxy_problem(proxy_url, "a boxd machine")):
        problems.append(problem)
    return problems


SNAPSHOT_PREP_SCRIPT = (
    f"rm -rf {WORK_DIR}/context && docker image prune --force >/dev/null && "
    + "sudo systemctl stop docker.socket docker containerd && sync"
)
"""Readies a build machine to be saved: the snapshot holds Docker stopped."""


def network_filter_script() -> str:
    """Starts Docker, which the snapshot holds stopped, and keeps the
    container off link-local and private addresses and off the machine
    itself, as `firecracker` does on the host."""
    lines = ["sudo systemctl start containerd docker"]
    lines += [
        f"sudo iptables -I DOCKER-USER -i docker0 -d {net} -j REJECT"
        for net in BLOCKED_NETWORKS
    ]
    lines += [
        "sudo iptables -I INPUT -i docker0 -j REJECT",
        "sudo iptables -I INPUT -i docker0 -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT",
    ]
    return " && ".join(lines)


def quota_script(disk_bytes: int | None) -> str:
    """Mounts the student's quota filesystem in the machine and prints its size:
    80% of the free disk, at most ``disk_bytes``."""
    cap = "" if disk_bytes is None else f'[ "$b" -gt {disk_bytes} ] && b={disk_bytes}; '
    return (
        f"b=$(( $(df --output=avail -B1 / | tail -1) * {int(_FREE_DISK_FRACTION * 10)} / 10 )); {cap}"
        + f"sudo mkdir -p -m 0700 {QUOTA_DIR}/mnt && "
        + f"sudo fallocate -l $b {QUOTA_DIR}/quota.img && "
        + f"sudo mkfs.ext4 -q -F -m 0 -N {STUDENT_FILE_COUNT_LIMIT} {QUOTA_DIR}/quota.img && "
        # Docker runs in init's mount namespace.
        + f"sudo nsenter -t 1 -m mount $(sudo losetup --show -f {QUOTA_DIR}/quota.img) {QUOTA_DIR}/mnt && "
        + "echo $b"
    )


def _container(run_config: EvaluationRunConfig) -> str:
    return f"karotte_run_{run_config.run_id}"


def create_script(run_config: EvaluationRunConfig, env: dict[str, str]) -> str:
    """Creates the run's container, with /out mounted from the machine, and
    puts its config in it. The
    values of ``env`` go in through the exec's environment, so they stay out
    of this script and of any error it raises; the API key is in the config,
    not in ``env``.

    The container is privileged: karotte inside it sets up the student's
    cgroups, quota and firewall as it does in a VM. The machine is the
    boundary."""
    port = run_config.websocket_config.port
    command = [
        "docker",
        "create",
        "--privileged",
        "--name",
        _container(run_config),
        "--publish",
        f"127.0.0.1:{port}:{port}",
        "--mount",
        f"type=bind,source={QUOTA_DIR}/mnt,target={CONTAINER_QUOTA_MOUNT}",
        "--mount",
        f"type=bind,source={OUT_DIR},target=/out",
    ]
    for var in env:
        command += ["--env", var]
    command += [
        image_name(),
        "sh",
        "-c",
        'exec "$0" "$@" 2>&1',
        KAROTTE_BIN,
        "run",
        "--config",
        CONFIG_PATH,
    ]
    name = _container(run_config)
    # The machine's user can have the student's uid, so what the container
    # gets is root's: /out, and the config (docker cp keeps the owner).
    return " && ".join(
        [
            f"sudo install -d -m 0700 -o 0 -g 0 {OUT_DIR}",
            shlex.join(command) + " >/dev/null",
            f"chmod 0600 {WORK_DIR}/run_config.json",
            f"sudo chown 0:0 {WORK_DIR}/run_config.json",
            f"sudo docker cp --quiet {WORK_DIR}/run_config.json {name}:{CONFIG_PATH}",
            f"sudo rm {WORK_DIR}/run_config.json",
        ]
    )


def _in_place_check() -> str:
    """Fails unless the filter and the quota are still in place: a reboot
    of the machine would have taken both."""
    rules = [
        f"sudo iptables -C DOCKER-USER -i docker0 -d {net} -j REJECT"
        for net in BLOCKED_NETWORKS
    ]
    rules += [
        "sudo iptables -C INPUT -i docker0 -j REJECT",
        f"sudo nsenter -t 1 -m mountpoint -q {QUOTA_DIR}/mnt",
    ]
    return (
        "{ "
        + " && ".join(rules)
        + "; } 2>/dev/null || { echo 'The network filter or the quota is gone from the machine; not starting the run.' >&2; exit 1; }; "
    )


def start_command(run_config: EvaluationRunConfig) -> list[str]:
    """Attaches to the run. If the exec ends without Karotte, the container
    goes too, so the run doesn't go on without anyone to collect it."""
    name = _container(run_config)
    script = (
        _in_place_check()
        + f"trap 'docker rm --force {name} >/dev/null 2>&1; exit 130' HUP TERM; "
        + f'docker start --attach {name} & p=$!; wait "$p"; c=$?; trap - HUP TERM; exit "$c"'
    )
    return ["sh", "-c", script]


def run_boxd(
    run_config: EvaluationRunConfig,
    *,
    log_file: Path | None = None,
    build_context: str = ".",
    proxy_url: str | None = None,
) -> None:
    """Run one evaluation in a boxd machine. Raises ``CalledProcessError``
    when the run fails and ``BoxdRuntimeError`` when boxd does."""
    boxd = _boxd()
    task = load_task(run_config)
    try:
        size = vm_size(task.required_hardware)
    except ValueError as e:
        raise BoxdRuntimeError(str(e)) from e
    vcpus, gib = machine_size(size)

    host_out: Path | None = None
    if run_config.transcript_file:
        transcript = Path(run_config.transcript_file).absolute()
        host_out = transcript.parent
        host_out.mkdir(parents=True, exist_ok=True)
        run_config = run_config.model_copy(
            update={"transcript_file": f"/out/{transcript.name}"}
        )

    argv = [KAROTTE_BIN, "run", "--config", CONFIG_PATH]
    snapshot = snapshot_name(Path(build_context).absolute())
    relay = ExecRelay(run_config.websocket_config.port)
    client = None
    machine = None
    try:
        client = _client()
        try:
            machine = _create(
                client,
                "run",
                {RUN_ID_LABEL: run_config.run_id},
                from_snapshot=snapshot,
            )
        except boxd.errors.NotFoundError as e:
            raise BoxdRuntimeError(
                f"No boxd snapshot {snapshot} for this environment. Run `karotte build --runtime boxd` first."
            ) from e
        _raise_if_stopped(run_config.run_id)
        machine = client.machines.wait_until_ready(
            machine.id, timeout=READY_TIMEOUT_SECONDS
        )
        resources = machine.resources
        if (resources.vcpu, resources.memory_bytes) != (vcpus, gib * GIB):
            _ = client.machines.resize(machine.id, vcpu=vcpus, memory=f"{gib}G")
            machine = client.machines.wait_until_ready(
                machine.id, timeout=READY_TIMEOUT_SECONDS
            )
        logger.info(
            f"Started boxd machine {machine.name} ({machine.id}): {vcpus} vCPUs, {gib} GiB"
        )

        _ = _check(client, machine.id, network_filter_script())
        quota = _check(client, machine.id, quota_script(size.disk_bytes)).split()
        if not quota or not quota[-1].isdigit():
            raise BoxdRuntimeError(f"The quota script printed no size: {quota}")
        disk_bytes = int(quota[-1])
        env = guest_env(
            "boxd",
            sandbox_memory_bytes=size.sandbox_memory_bytes,
            disk_bytes=disk_bytes,
            proxy_url=proxy_url,
        )
        _ = client.machines.files.upload(
            machine.id, f"{WORK_DIR}/run_config.json", run_config.model_dump_json()
        )
        _ = _check(client, machine.id, create_script(run_config, env), env=env)
        relay.connect_to(client, machine.id)
        _raise_if_stopped(run_config.run_id)

        with (
            open(log_file, "w")
            if log_file
            else contextlib.nullcontext(sys.stdout) as out
        ):
            returncode = _stream(client, machine.id, start_command(run_config), out)

        if host_out is not None:
            _copy_out(client, machine.id, host_out)
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, argv)
    except boxd.errors.BoxdError as e:
        raise BoxdRuntimeError(f"boxd: {e}") from e
    except TimeoutError as e:
        raise BoxdRuntimeError(f"boxd: {e}") from e
    finally:
        relay.close()
        if client is not None and machine is not None:
            _delete(client, machine)


def _copy_out(client: Any, machine_id: str, dest: Path) -> None:
    """Copy the container's /out into ``dest``: regular files and directories
    only, none of them outside ``dest``."""
    _ = _check(
        client, machine_id, f"sudo tar -C {OUT_DIR} -cf - . > {WORK_DIR}/out.tar"
    )
    with tempfile.TemporaryDirectory(prefix="karotte-boxd-out-") as tmp:
        local_tar = Path(tmp) / "out.tar"
        with open(local_tar, "wb") as file:
            for data in client.machines.fs.read_stream(
                machine_id, f"{WORK_DIR}/out.tar"
            ):
                _ = file.write(data)
        extract_plain(local_tar, dest)


# --- the websocket ---

_ACCEPT_POLL_SECONDS = 0.2


@final
class ExecRelay:
    """Listens on 127.0.0.1:port and forwards each connection to the same port
    in the machine named by :meth:`connect_to`, over an exec stream; clients
    connecting earlier wait."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._upstream: tuple[Any, str] | None = None
        self._ready = threading.Event()
        self._stopping = threading.Event()
        try:
            self._server = socket.create_server(("127.0.0.1", port))
        except OSError as e:
            raise BoxdRuntimeError(
                f"Cannot listen on 127.0.0.1:{port} for the websocket: {e}"
            ) from e
        # Closing a listener doesn't wake an accept() blocked on it (Linux).
        self._server.settimeout(_ACCEPT_POLL_SECONDS)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def connect_to(self, client: Any, machine_id: str) -> None:
        self._upstream = (client, machine_id)
        self._ready.set()

    def _serve(self) -> None:
        while not self._stopping.is_set():
            try:
                conn, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(None)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            self._forward(conn)
        finally:
            # Wakes the pump's recv, and tells the client the connection ended.
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            conn.close()

    def _forward(self, conn: socket.socket) -> None:
        while not self._ready.wait(_ACCEPT_POLL_SECONDS):
            if self._stopping.is_set():
                return
        assert self._upstream is not None
        client, machine_id = self._upstream
        try:
            with client.machines.stream_exec(
                machine_id, command=["socat", "-", f"TCP:127.0.0.1:{self.port}"]
            ) as stream:
                pump = threading.Thread(
                    target=_to_stream, args=(conn, stream), daemon=True
                )
                pump.start()
                for chunk in stream.iter_chunks():
                    if not chunk.is_stderr:
                        conn.sendall(chunk.data)
        except Exception as e:  # noqa: BLE001 - one client's failure ends only its connection
            logger.debug(f"Websocket relay connection ended: {e}")

    def close(self) -> None:
        self._stopping.set()
        self._thread.join(timeout=_ACCEPT_POLL_SECONDS * 4)
        self._server.close()


def _to_stream(conn: socket.socket, stream: Any) -> None:
    """The client's bytes to the stream; its end to the stream's stdin."""
    with contextlib.suppress(OSError, RuntimeError):
        while data := conn.recv(65536):
            stream.write(data)
    with contextlib.suppress(Exception):
        stream.write_eof()


# --- stopping and cleaning up ---


_stopped: set[str] = set()
"""Runs stopped in this process: a run whose machine was still being
created when :func:`stop_machines` looked ends before it starts."""


def _raise_if_stopped(run_id: str) -> None:
    if run_id in _stopped:
        raise BoxdRuntimeError(f"Run {run_id} was stopped")


def _our_machines(client: Any) -> list[Any]:
    return _machines(client, {OWNER_LABEL: owner(), ROLE_LABEL: "run"})


def stop_machines(run_ids: Sequence[str]) -> None:
    """Delete the machines of these runs; their launchers then return."""
    _stopped.update(run_ids)
    client = _client()
    for machine in _our_machines(client):
        if machine.labels.get(RUN_ID_LABEL) in run_ids:
            _delete(client, machine)


def clean_up_machines(prefix: str) -> None:
    """Delete this computer's machines left from runs of this invocation's prefix."""
    client = _client()
    for machine in _our_machines(client):
        if machine.labels.get(RUN_ID_LABEL, "").startswith(prefix):
            _delete(client, machine)


class BoxdBackend(RuntimeBackend):
    @property
    def engine(self) -> None:
        return None

    def missing(self) -> str | None:
        if boxd_installed():
            return None
        return f"The boxd runtime needs the boxd client. {INSTALL_HINT}"

    def build_command(
        self,
        build_context: str,
        tag: str,
        cache_from: Sequence[str],
        cache_to: Sequence[str],
        build_secrets: Sequence[str],
    ) -> list[str]:
        if build_secrets:
            raise typer.BadParameter(
                "The boxd runtime doesn't take build secrets yet.",
                param_hint="--build-secret",
            )
        if cache_from or cache_to:
            logger.warning(
                "boxd keeps the build cache in the environment's snapshot; ignoring the build cache options"
            )
        return [sys.executable, "-m", "karotte.boxd_runtime", "build", build_context]

    def preflight(self, launch: Launch) -> None:
        problems = boxd_problems(
            required_hardware=launch.required_hardware,
            mounts=bool(launch.mounts),
            plugin_paths=bool(launch.plugin_mounts),
            dev=launch.dev,
            keep_containers=launch.keep_containers,
            prepare_only=launch.prepare_only,
            proxy_url=launch.proxy_url,
        )
        if problems:
            abort("\n".join(problems))

    def run(
        self,
        run_config: EvaluationRunConfig,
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
        run_boxd(
            run_config,
            log_file=log_file,
            build_context=build_context,
            proxy_url=proxy_url,
        )

    def stop(self, run_ids: list[str]) -> None:
        stop_machines(run_ids)

    def clean_up(self, prefix: str) -> None:
        clean_up_machines(prefix)


def _main(args: list[str]) -> None:
    if len(args) != 2 or args[0] != "build":
        sys.exit("usage: python -m karotte.boxd_runtime build CONTEXT")
    try:
        build_image(args[1])
    except Exception as e:  # noqa: BLE001 - shown to whoever ran the build
        sys.exit(f"boxd image build failed: {e}")


if __name__ == "__main__":
    _main(sys.argv[1:])
