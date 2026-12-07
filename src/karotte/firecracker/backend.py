from collections.abc import Sequence
from pathlib import Path

from karotte.runtime import Engine, Launch, RuntimeBackend
from karotte.schemas.evaluation_run_config import EvaluationRunConfig


class FirecrackerBackend(RuntimeBackend):
    @property
    def engine(self) -> Engine:
        return "docker"

    def build_command(
        self,
        build_context: str,
        tag: str,
        cache_from: Sequence[str],
        cache_to: Sequence[str],
        build_secrets: Sequence[str],
    ) -> list[str]:
        from karotte.build import engine_build_command

        return engine_build_command(
            "docker", build_context, tag, cache_from, cache_to, build_secrets
        )

    def preflight(self, launch: Launch) -> None:
        from karotte.firecracker.preflight import validate_firecracker_runtime

        validate_firecracker_runtime(
            launch.required_hardware, [*launch.mounts, *launch.plugin_mounts]
        )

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
        from karotte.firecracker.vm import run_firecracker

        run_firecracker(
            run_config,
            dev=dev,
            log_file=log_file,
            keep_vm=keep_container,
            build_context=build_context,
            mounts=mounts,
            proxy_url=proxy_url,
            prepare_only=prepare_only,
            parallel_runs=parallel_runs,
        )

    def stop(self, run_ids: list[str]) -> None:
        from karotte.firecracker.vm import stop_vms

        stop_vms(run_ids)

    def clean_up(self, prefix: str) -> None:
        from karotte.firecracker.vm import clean_up_vms

        clean_up_vms(prefix)
