"""Run karotte in a Firecracker microVM booted from the environment's image."""

from karotte.runtime import RunStartError


class FirecrackerError(RunStartError, RuntimeError):
    """Why a Firecracker VM couldn't be set up or started."""
