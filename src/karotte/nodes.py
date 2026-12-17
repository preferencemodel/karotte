"""A run on several nodes: sandboxes of their own on one private network.

The launcher starts ``karotte run`` on node 0 and ``karotte node`` on the
others, each with the same ``KAROTTE_NODE_PEERS`` and ``KAROTTE_NODE_KEY``.
Every node serves two OpenSSH channels: the student's on port 22, where each
session is the student under its confinement, and the harness's on
:data:`HARNESS_PORT`, as root and only to the node key. The node key also logs
the harness in as the student, so it depends on no file the student uses."""

from __future__ import annotations

import os
import pwd
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Thread

from loguru import logger
from pydantic import BaseModel

from karotte.confinement import get_confinement, network_needs_namespace
from karotte.container import NODE_KEY_ENV, demoted_uid_gid
from karotte.hardware import node_count
from karotte.subprocess import is_harness_secret_env, make_preexec, student_env
from karotte.trusted_bin import trusted_binary

NODE_PEERS_ENV = "KAROTTE_NODE_PEERS"
"""Comma-separated names of the run's nodes, node 0 first, each resolvable from every node."""

STUDENT_PORT = 22
HARNESS_PORT = 2222
START_TIMEOUT_SECONDS = 600
"""How long node 0 waits for the others to answer."""
_MAX_CONNECTIONS = 64
"""SSH connections node 0 opens at once while it starts the others."""

_DIR = Path("/etc/karotte/nodes")
_NODE_KEY = _DIR / "node_key"
_NODE_PUBLIC_KEY = _DIR / "node_key.pub"
_KNOWN_HOSTS = _DIR / "known_hosts"
_HARNESS_CONFIG = _DIR / "harness_sshd_config"
_STUDENT_KEY = _DIR / "student_key"
_STUDENT_PUBLIC_KEY = _DIR / "student_key.pub"
_STUDENT_HOST_KEY = _DIR / "student_host_key"
_STUDENT_CONFIG = _DIR / "student_sshd_config"
_SETUP = _DIR / "setup.json"
_READY = _DIR / "ready"
_SSH_CLIENT_CONFIG = Path("/etc/ssh/ssh_config.d/karotte-nodes.conf")
_HOSTS = Path("/etc/hosts")

_SSHD_CONFIG = """PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
PidFile none
"""


class NodesNotReadyError(RuntimeError):
    """A node did not answer or take its setup in time; a new start may succeed."""


def node_name(index: int) -> str:
    """What a node is called on every node of its run, and by its own ``hostname``."""
    return f"node-{index}"


class NodeSetup(BaseModel):
    """What node 0 sends every other node once all of them answer."""

    index: int
    hardware: str | None
    blocked_ports: list[int]
    addresses: list[str]
    hosts: str
    student_key: str
    student_public_key: str


class Node:
    """One node of the run, as a task's hooks and judges reach it."""

    def __init__(self, index: int, address: str) -> None:
        self.index: int = index
        self.address: str = address

    @property
    def name(self) -> str:
        return node_name(self.index)

    def run(
        self, command: str, *, as_root: bool = False, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run a shell command on the node, as the student in a session like the agent's, or as root."""
        return subprocess.run(
            _ssh_argv(self.address, command, as_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def put(
        self, path: str | Path, data: str | bytes, *, as_root: bool = False
    ) -> None:
        _ = subprocess.run(
            _ssh_argv(self.address, f"cat > {shlex.quote(str(path))}", as_root),
            input=data.encode() if isinstance(data, str) else data,
            capture_output=True,
            check=True,
        )

    def get(self, path: str | Path, *, as_root: bool = False) -> bytes:
        return subprocess.run(
            _ssh_argv(self.address, f"cat {shlex.quote(str(path))}", as_root),
            capture_output=True,
            check=True,
        ).stdout

    def kill_processes(self, uid: int) -> None:
        """:func:`karotte.kill_processes` on this node."""
        code = (
            f"from karotte.process_utils import kill_processes; kill_processes({uid})"
        )
        result = self.run(shlex.join([sys.executable, "-c", code]), as_root=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not reap UID {uid} on {self.name}: {result.stderr.strip()}"
            )


_nodes: list[Node] = []


def cluster_nodes() -> list[Node]:
    """The run's nodes, node 0 first, once node 0 set them up; empty on one node."""
    return list(_nodes)


def start_head(hardware: str | None, blocked_ports: list[int]) -> list[str]:
    """On node 0: wait for every node, set them all up, and return their
    addresses, node 0 first. Returns nothing on a run of one node."""
    peers = _peers()
    expected = node_count(hardware)
    if expected == 1 and len(peers) <= 1:
        return []
    if len(peers) != expected:
        raise RuntimeError(
            f"{hardware} runs on {expected} nodes, but the launcher started {len(peers)}"
        )
    if network_needs_namespace():
        raise RuntimeError(
            "gVisor can't run a task on several nodes: it does not enforce the student firewall"
        )
    _install_harness()
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    with ThreadPoolExecutor(min(len(peers), _MAX_CONNECTIONS)) as pool:
        found = list(pool.map(partial(_wait_for, deadline=deadline), peers))
    addresses = [address for address, _ in found]
    hosts = "".join(
        f"{address} {' '.join(dict.fromkeys([node_name(i), peer, hostname]))}\n"
        for i, (peer, (address, hostname)) in enumerate(zip(peers, found, strict=True))
    )
    key, public_key = key_pair()
    setup = NodeSetup(
        index=0,
        hardware=hardware,
        blocked_ports=[*blocked_ports, HARNESS_PORT],
        addresses=addresses,
        hosts=hosts,
        student_key=key,
        student_public_key=public_key,
    )
    _configure(setup)
    with ThreadPoolExecutor(min(len(peers) - 1, _MAX_CONNECTIONS)) as pool:
        setups = [setup.model_copy(update={"index": i}) for i in range(1, len(peers))]
        _ = list(pool.map(partial(_send, deadline=deadline), addresses[1:], setups))
    serve_students()
    _nodes[:] = [Node(i, address) for i, address in enumerate(addresses)]
    logger.info(f"Nodes ready: {', '.join(addresses)}")
    return addresses


def start_worker() -> NodeSetup:
    """On a node other than 0: serve the harness channel and wait for node 0's setup."""
    _install_harness()
    while not _SETUP.exists():
        time.sleep(0.1)
    setup = NodeSetup.model_validate_json(_SETUP.read_text())
    _configure(setup)
    return setup


def serve_students() -> None:
    _serve(STUDENT_PORT, _student_session)


def mark_ready() -> None:
    _READY.touch()


def wait_until_stopped() -> None:
    while True:
        signal.pause()


def _peers() -> list[str]:
    return [peer for peer in os.environ.get(NODE_PEERS_ENV, "").split(",") if peer]


def _install_harness() -> None:
    try:
        for binary in ("sshd", "ssh", "ssh-keygen"):
            _ = trusted_binary(binary)
    except FileNotFoundError as e:
        raise RuntimeError(
            "A run on several nodes needs OpenSSH in the image: install openssh-server and openssh-clients"
        ) from e
    if not os.environ.get(NODE_KEY_ENV):
        raise RuntimeError(f"The launcher set no {NODE_KEY_ENV}")
    _DIR.mkdir(mode=0o755, parents=True, exist_ok=True)
    for stale in (_SETUP, _READY):
        stale.unlink(missing_ok=True)
    key = os.environ[NODE_KEY_ENV].strip() + "\n"
    _write(_NODE_KEY, key, 0o600)
    public_key = _public_key(_NODE_KEY)
    _write(_NODE_PUBLIC_KEY, public_key, 0o644)
    _write(_KNOWN_HOSTS, f"* {public_key}", 0o644)
    _write(
        _HARNESS_CONFIG,
        f"HostKey {_NODE_KEY}\nAuthorizedKeysFile {_NODE_PUBLIC_KEY}\n{_SSHD_CONFIG}"
        + f"PermitRootLogin prohibit-password\nAllowUsers root\nSetEnv {_harness_env()}\n",
        0o600,
    )
    Path("/run/sshd").mkdir(mode=0o755, exist_ok=True)
    _serve(HARNESS_PORT, _harness_session)


def _harness_env() -> str:
    """This process's environment, for a root session to start with as a judge
    on node 0 does: sshd alone gives it none, and ``PYTHONSAFEPATH`` would be
    gone. Without the harness's secrets, and what sshd's quoting can't carry."""
    return " ".join(
        f'"{name}={value}"'
        for name, value in os.environ.items()
        if not is_harness_secret_env(name) and not set(name + value) & set('"\\\n')
    )


def _configure(setup: NodeSetup) -> None:
    name = node_name(setup.index)
    if socket.gethostname() != name:
        try:
            socket.sethostname(name)
        except OSError as e:
            logger.warning(f"Could not set this node's hostname to {name}: {e}")
    # Root's, and the student's only to read: OpenSSH takes a key file the
    # user doesn't own, and the student can't swap what its logins rest on.
    student = _student_uid()
    _write(_STUDENT_KEY, setup.student_key, 0o640, student)
    _write(
        _STUDENT_PUBLIC_KEY,
        setup.student_public_key + _NODE_PUBLIC_KEY.read_text(),
        0o644,
    )
    _write(_STUDENT_HOST_KEY, key_pair()[0], 0o640, student)
    path = os.environ.get("PATH", "")
    venv = os.environ.get("VIRTUAL_ENV")
    session_env = ""
    if venv and (Path(venv) / "pyvenv.cfg").is_file():
        path = f"{venv}/bin:{path}"
        session_env = f' "VIRTUAL_ENV={venv}"'
    _write(
        _STUDENT_CONFIG,
        f"HostKey {_STUDENT_HOST_KEY}\nAuthorizedKeysFile {_STUDENT_PUBLIC_KEY}\n{_SSHD_CONFIG}"
        + f'StrictModes no\nSubsystem sftp internal-sftp\nSetEnv "PATH={path}"{session_env}\n',
        0o644,
    )
    _SSH_CLIENT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    _write(
        _SSH_CLIENT_CONFIG,
        f"Host *\n    IdentityFile {_STUDENT_KEY}\n    StrictHostKeyChecking no\n"
        + "    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n",
        0o644,
    )
    with _HOSTS.open("a") as hosts:
        _ = hosts.write(setup.hosts)


def _wait_for(peer: str, deadline: float) -> tuple[str, str]:
    """The peer's address and hostname, once its harness channel answers."""
    while True:
        try:
            address = str(
                socket.getaddrinfo(peer, HARNESS_PORT, socket.AF_INET)[0][4][0]
            )
            result = subprocess.run(
                _ssh_argv(address, "cat /proc/sys/kernel/hostname", as_root=True),
                capture_output=True,
                text=True,
                timeout=max(1.0, deadline - time.monotonic()),
            )
            if result.returncode == 0:
                return address, result.stdout.strip()
            error = result.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            error = str(e)
        if time.monotonic() >= deadline:
            raise NodesNotReadyError(
                f"{peer} did not answer within {START_TIMEOUT_SECONDS}s: {error}"
            )
        time.sleep(1)


def _send(address: str, setup: NodeSetup, deadline: float) -> None:
    staged = _SETUP.with_suffix(".tmp")
    command = (
        f"cat > {staged} && mv {staged} {_SETUP}"
        + f" && until [ -e {_READY} ]; do sleep 0.1; done"
    )
    try:
        result = subprocess.run(
            _ssh_argv(address, command, as_root=True),
            input=setup.model_dump_json(),
            capture_output=True,
            text=True,
            timeout=max(1.0, deadline - time.monotonic()),
        )
    except subprocess.TimeoutExpired as e:
        raise NodesNotReadyError(f"{address} did not take its setup in time") from e
    if result.returncode != 0:
        raise NodesNotReadyError(
            f"{address} did not take its setup: {result.stderr.strip()}"
        )


def _ssh_argv(address: str, command: str, as_root: bool) -> list[str]:
    if as_root:
        login = [
            "-p", str(HARNESS_PORT),
            "-o", f"UserKnownHostsFile={_KNOWN_HOSTS}",
            "-l", "root",
        ]  # fmt: skip
    else:
        login = [
            "-p", str(STUDENT_PORT),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-l", pwd.getpwuid(_student_uid()).pw_name,
        ]  # fmt: skip
    return [
        trusted_binary("ssh"),
        "-F", "/dev/null",
        "-i", str(_NODE_KEY),
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "LogLevel=ERROR",
        *login,
        "--",
        address,
        command,
    ]  # fmt: skip


def _serve(
    port: int, session: Callable[[socket.socket], subprocess.Popen[bytes]]
) -> None:
    """Accept connections on ``port`` in the background, each to a session of its own."""
    server = socket.create_server(("", port), backlog=128)

    def accept() -> None:
        while True:
            connection, _ = server.accept()
            with connection:
                try:
                    process = session(connection)
                except OSError as e:
                    logger.warning(
                        f"Could not start an SSH session on port {port}: {e}"
                    )
                    continue
            Thread(target=process.wait, daemon=True).start()

    Thread(target=accept, daemon=True).start()


def _sshd(config: Path) -> list[str]:
    return [trusted_binary("sshd"), "-i", "-f", str(config)]


def _harness_session(connection: socket.socket) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        _sshd(_HARNESS_CONFIG),
        stdin=connection.fileno(),
        stdout=connection.fileno(),
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _student_session(connection: socket.socket) -> subprocess.Popen[bytes]:
    """A login as the student, in its cgroup. It gets no PID namespace of its
    own, unlike a tool session: what a login starts must outlive it, as on any
    machine."""
    return subprocess.Popen(
        _sshd(_STUDENT_CONFIG),
        stdin=connection.fileno(),
        stdout=connection.fileno(),
        stderr=subprocess.DEVNULL,
        preexec_fn=make_preexec(join=get_confinement().student_preexec()),
        env=student_env(),
    )


def _student_uid() -> int:
    uid = demoted_uid_gid()
    if uid is None:
        raise RuntimeError("A run on several nodes needs a student uid")
    return uid


def _public_key(private_key: Path) -> str:
    return subprocess.run(
        [trusted_binary("ssh-keygen"), "-y", "-f", str(private_key)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def key_pair() -> tuple[str, str]:
    """A new ed25519 key pair, as OpenSSH private and public key text."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "key"
        _ = subprocess.run(
            [
                trusted_binary("ssh-keygen"),
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "",
                "-f",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
        return path.read_text(), _public_key(path)


def _write(path: Path, text: str, mode: int, group: int = 0) -> None:
    """Write ``path`` afresh as root's, never readable beyond ``mode``."""
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w") as f:
        os.fchmod(fd, mode)
        os.fchown(fd, 0, group)
        _ = f.write(text)
