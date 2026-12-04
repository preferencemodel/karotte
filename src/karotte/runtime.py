import os
from typing import Literal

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

IMAGE_ENV_VAR = "KAROTTE_IMAGE"
"""Names the image `run` builds and starts instead of `karotte`."""


def image_name() -> str:
    return os.environ.get(IMAGE_ENV_VAR) or "karotte"


def get_engine(runtime: Runtime) -> Engine:
    """Get the container engine command from a runtime string.

    For compound runtimes like ``"docker:gvisor"``, returns the engine
    portion (``"docker"``).
    """
    if runtime == "apple-container":
        # Apple's CLI is called `container`.
        return "container"
    if runtime == "firecracker":
        # A Firecracker VM boots from an image docker builds.
        return "docker"
    if runtime == "modal":
        raise ValueError(
            "The modal runtime builds and runs through Modal, not a local engine"
        )
    if runtime == "boxd":
        raise ValueError(
            "The boxd runtime builds and runs in a boxd machine, not a local engine"
        )
    engine = runtime.split(":")[0]
    assert engine in ("podman", "docker", "nerdctl", "container")
    return engine  # type: ignore[return-value]
