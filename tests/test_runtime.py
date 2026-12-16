import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest

from karotte import hardware
from karotte.hardware import HardwareLimits, default_runtime
from karotte.runtime import RunStartError, Runtime, RuntimeBackend, runtime_backend
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.vm_host import unsupported_flag_problems
from tests.conftest import register_hardware_plugins


def _limits(name: str) -> HardwareLimits | None:
    return {
        "cpu": HardwareLimits(),
        "gpu": HardwareLimits(passthrough=True),
        "cluster": HardwareLimits(nodes=2),
    }.get(name)


@pytest.mark.parametrize(
    ("platform", "required", "expected"),
    [
        ("darwin", None, "apple-container"),
        ("darwin", "cpu", "apple-container"),
        ("linux", None, "firecracker"),
        ("linux", "cpu", "firecracker"),
        ("linux", "unknown", "firecracker"),
        ("linux", "gpu", "docker"),
        ("darwin", "gpu", "docker"),
        ("linux", "cluster", "docker"),
        ("win32", None, "docker"),
    ],
)
def test_the_default_runtime_is_the_os_vm(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    required: str | None,
    expected: str,
) -> None:
    """Hardware a plugin marks passthrough stays on docker: neither VM passes a
    GPU or TPU through."""
    register_hardware_plugins(monkeypatch, limits={"a": _limits})
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(hardware, "_mac_runs_apple_container", lambda: True)
    monkeypatch.setattr(hardware, "_linux_runs_firecracker", lambda: True)
    assert default_runtime(required) == expected


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_a_machine_that_cant_run_the_vm_gets_docker(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """An Intel Mac, a Mac before macOS 26, Linux without KVM (a cloud VM
    without nested virtualization)."""
    register_hardware_plugins(monkeypatch)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(hardware, "_mac_runs_apple_container", lambda: False)
    monkeypatch.setattr(hardware, "_linux_runs_firecracker", lambda: False)
    assert default_runtime(None) == "docker"


@pytest.mark.parametrize(
    ("machine", "mac_version", "expected"),
    [("arm64", "26.0", True), ("arm64", "15.6", False), ("x86_64", "26.0", False)],
)
def test_apple_container_needs_apple_silicon_and_macos_26(
    monkeypatch: pytest.MonkeyPatch, machine: str, mac_version: str, expected: bool
) -> None:
    monkeypatch.setattr("karotte.hardware.platform.machine", lambda: machine)
    monkeypatch.setattr(
        "karotte.hardware.platform.mac_ver", lambda: (mac_version, ("", "", ""), "")
    )
    assert hardware._mac_runs_apple_container() is expected  # pyright: ignore[reportPrivateUsage]


def test_firecracker_needs_kvm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("karotte.hardware.platform.machine", lambda: "x86_64")
    monkeypatch.setattr(hardware, "KVM_DEVICE", tmp_path / "kvm")
    assert not hardware._linux_runs_firecracker()  # pyright: ignore[reportPrivateUsage]
    (tmp_path / "kvm").touch()
    assert hardware._linux_runs_firecracker()  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("runtime", get_args(Runtime))
def test_every_runtime_has_a_backend(runtime: Runtime) -> None:
    backend = runtime_backend(runtime)

    assert isinstance(backend, RuntimeBackend)
    assert backend.runtime == runtime


def test_a_local_runtime_does_not_import_the_optional_clients() -> None:
    code = (
        "import sys; from karotte.runtime import runtime_backend;"
        + " runtime_backend('docker'); runtime_backend('firecracker');"
        + " print(sorted(m for m in ('modal', 'karotte.modal_runtime') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_vm_launch_errors_share_one_base() -> None:
    from karotte.firecracker import FirecrackerError
    from karotte.modal_runtime import ModalError

    assert issubclass(FirecrackerError, RunStartError)
    assert issubclass(ModalError, RunStartError)


def test_unsupported_flags_are_named_in_a_fixed_order() -> None:
    problems = unsupported_flag_problems(
        "x",
        {"--mount", "--prepare-only", "--dev"},
        mount=True,
        dev=True,
        keep_containers=True,
        prepare_only=True,
    )

    assert problems == [
        "The x runtime doesn't support --mount yet.",
        "The x runtime doesn't support --dev yet.",
        "The x runtime doesn't support --prepare-only yet.",
    ]


@pytest.mark.parametrize("runtime", ["firecracker", "modal"])
def test_a_vm_runtime_has_no_container_command(runtime: Runtime) -> None:
    from karotte.run_helpers import get_container_run_command

    config = EvaluationRunConfig(run_id="r", task_id="t", model="m", model_api_key="k")
    with pytest.raises(ValueError, match=runtime):
        get_container_run_command(config, runtime, dev=False, keep_container=False)
