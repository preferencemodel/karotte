"""Codex CLI agent: runs ``codex exec`` once per step, resuming one session."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import ClassVar, Literal, final

from karotte.agents.cli_agent import (
    AGENTS_BIN_DIR,
    CliAgent,
    install_release,
    register_cli_agent,
    toml_string,
)
from karotte.agents.codex.adapter import Session, StreamParser
from karotte.agents.models import resolve_model
from karotte.agents.student_files import (
    ScanBudget,
    student_files_in,
    student_subdirs,
)
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.transcript import Event

_CODEX_BIN = f"{AGENTS_BIN_DIR}/codex"
_RELEASE_URL = (
    "https://github.com/openai/codex/releases/download/rust-v{version}/"
    "{binary}-$arch-unknown-linux-musl.tar.gz"
)

_SHA256: dict[str, dict[str, str]] = {
    "codex": {
        "x86_64": "a2342a8f7f68f088be30620ccfe9cb84162c93a6b56177855961cda3ed6be392",
        "aarch64": "0b99526c185a4425fe96a2214fb7b6a6a7f7c1471883b7afbebe97e15e83e79e",
    },
    "codex-code-mode-host": {
        "x86_64": "20b0a4bcf332415a5997914c943d04af6c3627af0c379fdbf65400550e352bb4",
        "aarch64": "b6637ebaa353ea3a934d40e3751289a9a39ed81cf96fe3fa3afea11e3840dc68",
    },
}


@final
@register_cli_agent
class CodexAgent(CliAgent):
    name: ClassVar[str] = "codex"
    version: ClassVar[str] = "0.172.0"
    provider_url: ClassVar[str] = "https://api.openai.com"
    providers: ClassVar[tuple[str, ...]] = ("openai",)
    model_paths: ClassVar[tuple[str, ...] | None] = (
        "/v1/responses",
        "/v1/responses/compact",
    )
    binary: ClassVar[str] = _CODEX_BIN
    home_dir: ClassVar[str] = ".codex_home"
    home_env: ClassVar[str | None] = "CODEX_HOME"
    applies_reasoning_effort: ClassVar[bool] = True
    prompt_input: ClassVar[Literal["argv", "file", "stdin"]] = "stdin"
    native_tool_names: ClassVar[frozenset[str]] = frozenset(
        {"bash", "view_image_file", "replace_in_file"}
    )

    @classmethod
    def install(cls) -> list[str]:
        return [
            command
            for binary, digests in _SHA256.items()
            for command in install_release(
                cls.name,
                _RELEASE_URL.format(version=cls.version, binary=binary),
                digests,
                f"{AGENTS_BIN_DIR}/{binary}",
                unpack=(
                    'tar --no-same-owner -xzf "$tmp/download" -C "$tmp"; '
                    f'mv "$tmp/{binary}-$arch-unknown-linux-musl" "$tmp/bin"'
                ),
            )
        ]

    def __init__(self, config: EvaluationRunConfig) -> None:
        super().__init__(config)
        self._session: Session = Session()
        self._parser: StreamParser | None = None

    def _config_files(self) -> dict[str, str]:
        """Codex's config: the model behind the proxy or forwarder, the MCP
        server, and nothing that calls OpenAI's backend on its own (telemetry,
        hosted web search, feedback)."""
        lines = [
            f"model = {toml_string(resolve_model(self._config.model, None).model)}",
            'model_provider = "karotte"',
            'model_reasoning_summary = "detailed"',
            'web_search = "disabled"',
            "check_for_update_on_startup = false",
        ]
        if (effort := self._config.applied_reasoning_effort) is not None:
            lines.append(f"model_reasoning_effort = {toml_string(effort)}")
        lines += [
            "",
            "[model_providers.karotte]",
            'name = "karotte"',
            f"base_url = {toml_string(f'{self.model_url}/v1')}",
            f"env_key = {toml_string(self._key_env())}",
            "",
            "[mcp_servers.karotte]",
            f"url = {toml_string(self.mcp_url)}",
            "",
            "[features]",
            # Retries an unreachable model endpoint forever otherwise.
            "unbounded_connection_retries = false",
            "",
            "[analytics]",
            "enabled = false",
            "",
            "[otel]",
            'metrics_exporter = "none"',
            "",
            "[feedback]",
            "enabled = false",
            "",
            "[history]",
            'persistence = "none"',
            "",
            "[shell_environment_policy]",
            "ignore_default_excludes = false",
        ]
        return {"config.toml": "\n".join(lines) + "\n"}

    def _key_env(self) -> str:
        return "OPENAI_API_KEY"

    def _argv(self, instructions: str, prompt_file: Path | None) -> list[str]:
        # Codex's sandbox needs user namespaces, which containers don't grant.
        argv = [
            _CODEX_BIN,
            "exec",
            "--json",
            "--dangerously-bypass-approvals-and-sandbox",
        ]
        if self._session.thread_id is not None:
            argv += ["resume", self._session.thread_id]
        return [*argv, "-"]

    def _line_parser(self, instructions: str) -> Callable[[str, int], Iterable[Event]]:
        self._parser = StreamParser(
            self._session, self._step_index, self._rollout_files
        )
        return self._parser

    def _rollout_files(self, budget: ScanBudget) -> list[Path]:
        sessions = self._home / "sessions"
        days = [
            sessions / year / month / day
            for year in student_subdirs(sessions, budget)
            for month in student_subdirs(sessions / year, budget)
            for day in student_subdirs(sessions / year / month, budget)
        ]
        return [
            day / name
            for day in days
            for name in student_files_in(day, budget)
            if name.startswith("rollout-") and name.endswith(".jsonl")
        ]

    def _output_ended(self) -> Iterable[Event]:
        return () if self._parser is None else self._parser.finish()
