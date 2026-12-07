"""Host-side helpers shared by the runtimes that run each run in a VM."""

import getpass
import ipaddress
import os
import shutil
import socket
import stat
import tarfile
import tempfile
from collections.abc import Collection
from pathlib import Path
from urllib.parse import urlsplit

from karotte.confinement import (
    DISK_BUDGET_ENV_VAR,
    SANDBOX_ENV_VAR,
    SANDBOX_MEMORY_ENV_VAR,
    VM_LAUNCHER_ENV_VAR,
    Sandbox,
)
from karotte.forwarded_env import sandbox_env


def owner() -> str:
    """Tells this machine's runs apart from others on a shared cloud account."""
    return f"{getpass.getuser()}@{socket.gethostname()}"


def unsupported_flag_problems(
    runtime: str,
    unsupported: Collection[str],
    *,
    mount: bool = False,
    plugin_path: bool = False,
    dev: bool = False,
    keep_containers: bool = False,
    prepare_only: bool = False,
) -> list[str]:
    used = {
        "--mount": mount,
        "--plugin-path": plugin_path,
        "--dev": dev,
        "--keep-containers": keep_containers,
        "--prepare-only": prepare_only,
    }
    return [
        f"The {runtime} runtime doesn't support {flag} yet."
        for flag, on in used.items()
        if on and flag in unsupported
    ]


def resolve(host: str) -> list[str]:
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None)]


def proxy_problem(proxy_url: str, vm: str) -> str | None:
    """Why a VM out on the internet, ``vm`` like "a Modal sandbox", can't
    reach the proxy; ``None`` if it can."""
    host = urlsplit(proxy_url).hostname or ""
    try:
        addresses = resolve(host)
    except OSError as e:
        return f"Cannot resolve the proxy {host}: {e}"
    if all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        return None
    return f"The proxy {proxy_url} isn't on a public address, so {vm} can't reach it. Pass a public --proxy, or --no-proxy."


def guest_env(
    launcher: str,
    *,
    sandbox_memory_bytes: int,
    disk_bytes: int | None,
    proxy_url: str | None,
) -> dict[str, str]:
    env = {
        SANDBOX_ENV_VAR: Sandbox.VM.value,
        VM_LAUNCHER_ENV_VAR: launcher,
        SANDBOX_MEMORY_ENV_VAR: str(sandbox_memory_bytes),
    }
    if disk_bytes is not None:
        env[DISK_BUDGET_ENV_VAR] = str(disk_bytes)
    if proxy_url:
        env["ANTHROPIC_BASE_URL"] = proxy_url
        env["KAROTTE_PROXY_URL"] = proxy_url
    return {**env, **sandbox_env()}


def dockerignore_lines(context: Path) -> list[str]:
    for name in ("Containerfile.dockerignore", ".dockerignore"):
        path = context / name
        if path.is_file():
            return path.read_text().splitlines()
    return []


def plain_member(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """Regular files, hard links to them, and directories."""
    if not (member.isfile() or member.isdir() or member.islnk()):
        return None
    safe = tarfile.data_filter(member, dest)
    if safe.isdir():
        return safe
    # data_filter drops mode bits that copy-back writes onto the host's file;
    # copy-back still has to read ours.
    return safe.replace(mode=member.mode & 0o777 | 0o400, deep=False)


def _file_or_dir(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """Regular files and directories; drops members that would land outside ``dest``."""
    if member.islnk():
        return None
    try:
        return plain_member(member, dest)
    except tarfile.FilterError:
        return None


def extract_plain(archive: Path, dest: Path) -> None:
    """Extract a tar the guest made into ``dest``: regular files and directories only."""
    with tempfile.TemporaryDirectory(prefix="karotte-out-") as tmp:
        extracted = Path(tmp) / "out"
        with tarfile.open(archive) as tar:
            tar.extractall(extracted, filter=_file_or_dir)
        copy_plain(extracted, dest)


def copy_plain(src: Path, dest: Path) -> None:
    """Copy regular files and directories only: no symlinks, devices, owners
    or mode bits from the guest."""
    if not src.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        target_dir = dest / rel
        # A link already on the host at a path the guest names would carry
        # the copy outside ``dest``.
        if rel != Path(".") and target_dir.is_symlink():
            dirnames.clear()
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        dirnames[:] = [
            d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
        ]
        for name in filenames:
            path = os.path.join(dirpath, name)
            if stat.S_ISREG(os.lstat(path).st_mode):
                out = target_dir / name
                if out.is_symlink():
                    out.unlink()
                shutil.copyfile(path, out)
