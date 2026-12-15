from typing import Any, Literal, Self

from pydantic import BaseModel, field_validator, model_validator

from karotte.model_spec import (
    SPECIAL_TRAINING_MODEL_NAME,
    SPECIAL_TRAINING_MODEL_PREFIX,
    ReasoningEffort,
    is_special_training_model,
    spec_for,
)

from .http_mcp_server_config import HttpMcpServerConfig
from .websocket_config import WebSocketConfig

__all__ = [
    "SPECIAL_TRAINING_MODEL_NAME",
    "SPECIAL_TRAINING_MODEL_PREFIX",
    "AgentConfig",
    "EvaluationRunConfig",
]


class AgentConfig(BaseModel):
    """Settings for the agent harness that drives the model."""

    env: dict[str, str] = {}
    """Environment variables for a CLI agent's process. The student can read
    them, so they're no place for secrets."""

    @field_validator("env")
    @classmethod
    def _valid_env(cls, env: dict[str, str]) -> dict[str, str]:
        for name, value in env.items():
            if not name or "=" in name or "\x00" in name or "\x00" in value:
                msg = f"agent_config.env can't hold the variable {name!r}"
                raise ValueError(msg)
        return env


class EvaluationRunConfig(BaseModel):
    run_id: str
    task_id: str
    agent: str | None = None
    """Which agent drives the run (e.g. ``builtin``, ``external``,
    ``mistral-vibe``). When unset, resolves to ``external`` for special-training
    models (``pt/`` prefix) and ``builtin`` otherwise; see ``resolved_agent``."""
    model: str
    model_api_key: str | None = None
    """API key for the model, or a ``$VAR`` reference to one. Read from the
    provider's key variable when unset."""
    rubric_judge_model: str | None = None
    """Model a ``RubricJudge`` uses when its task doesn't name one. Defaults to
    ``model``; see ``resolved_rubric_judge_model``."""
    rubric_judge_api_key: str | None = None
    """Like ``model_api_key``, for ``rubric_judge_model``."""
    rubric_judge_models: list[str] | None = None
    """Ordered list of rubric judge models for multi-judge grading; see
    ``resolved_rubric_judge_models``."""
    rubric_judge_api_keys: dict[str, str] | None = None
    """Per-model API keys (or ``$VAR`` references) for ``rubric_judge_models``."""
    use_hints: bool = True

    reasoning_effort: ReasoningEffort | None = None

    temperature: float | None = None
    """Sampling temperature, or None to leave the agent's or provider's default."""

    turn_limit: int | None = None
    """Maximum number of turns (model responses) allowed before terminating the run."""

    step_time_limit_seconds: float | list[float] | None = None
    """Wall-clock seconds allowed per step, measured from when the step's
    instructions are issued. A single value applies to every step; a list is
    indexed per step (steps past the end of the list are unlimited). None
    disables the limit and the remaining-time counter."""

    on_step_time_limit: Literal["error", "score"] = "error"
    """What to do when a step exceeds its time limit. "error" aborts the run;
    "score" ends the step and scores what the model produced so far."""

    inject_time_remaining_counter: bool = True
    """Whether to append a "Time remaining: N seconds" note after each turn while a step
    time limit is set. No effect without a limit, or for agents that run the
    step in one opaque subprocess (e.g. the Vibe CLI agent)."""

    step_context_window_limit: int | list[int] | None = None
    """Maximum context-window length (input tokens of the most recent turn)
    allowed per step. A single value applies to every step; a list is indexed
    per step (steps past the end of the list are unlimited). None disables the
    limit and the remaining-context counter."""

    on_step_context_window_limit: Literal["error", "score"] = "error"
    """What to do when a step exceeds its context-window limit. "error" aborts
    the run; "score" ends the step and scores what the model produced so far."""

    inject_context_remaining_counter: bool = True
    """Whether to append a "Context remaining: N" note after each turn while a
    step context-window limit is set. No effect without a limit, or for agents
    that run the step in one opaque subprocess (e.g. the Vibe CLI agent)."""

    agent_config: AgentConfig = AgentConfig()

    mcp_server_config: HttpMcpServerConfig = HttpMcpServerConfig()

    websocket_config: WebSocketConfig = WebSocketConfig()
    """Where to stream the run's progress."""

    transcript_file: str | None = None
    """Where to save the run's transcript."""

    use_fake_model: bool = False
    """Whether to use a fake model for evaluation."""

    continue_after_fake_model: bool = False
    """With ``use_fake_model``, let ``model`` play every turn after the fake
    messages run out."""

    extra_config: dict[Any, Any] | None = None
    """Custom configuration that allows hyperparameter search on tasks without
    having to rebuild the container image."""

    backend_uri: str | None = None
    """URI of the backend server. Used for artifact uploads and transcript streaming."""

    save_artifacts: bool = True
    """Whether to save artifacts. If False, save_artifact() will no-op."""

    @property
    def extra_artifact_paths(self) -> list[str]:
        """Absolute container paths to persist as artifacts before scoring.

        Read from `extra_config["extra_artifact_paths"]`, which accepts a single
        string or a list of strings. Lets a run capture extra output file(s)
        without rebuilding the env."""
        raw = (self.extra_config or {}).get("extra_artifact_paths")
        if raw is None:
            return []
        return [raw] if isinstance(raw, str) else raw

    @model_validator(mode="after")
    def validate_extra_artifact_paths(self) -> Self:
        self._validate_str_or_str_list("extra_artifact_paths")
        return self

    @property
    def calls_model(self) -> bool:
        """Whether any turn goes to ``model``."""
        return not self.use_fake_model or self.continue_after_fake_model

    @model_validator(mode="after")
    def validate_continue_after_fake_model(self) -> Self:
        if not self.continue_after_fake_model:
            return self
        if not self.use_fake_model:
            msg = "continue_after_fake_model needs use_fake_model"
            raise ValueError(msg)
        if self.resolved_agent != "builtin":
            msg = "continue_after_fake_model needs the builtin agent"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_agent_env(self) -> Self:
        if (
            self.agent_config.env
            and self.calls_model
            and self.resolved_agent in ("builtin", "external")
        ):
            msg = (
                f"agent_config.env can't be applied by the {self.resolved_agent} agent"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_task_instructions(self) -> Self:
        self._validate_str_or_str_list("extra_task_instructions")
        self._validate_str_or_str_list("task_instructions_override")
        return self

    def _validate_str_or_str_list(self, key: str) -> None:
        raw = (self.extra_config or {}).get(key)
        if raw is None:
            return
        if not (
            isinstance(raw, str)
            or (isinstance(raw, list) and all(isinstance(p, str) for p in raw))
        ):
            msg = (
                f"extra_config[{key!r}] must be a string or list "
                f"of strings, got {raw!r}"
            )
            raise ValueError(msg)

    def _extra_config_entry_for_step(self, key: str, index: int) -> str | None:
        """Resolve a str-or-list `extra_config` entry for a given step index.

        A string applies to every step; a list is indexed per step, with
        out-of-range indices yielding ``None``.
        """
        raw = (self.extra_config or {}).get(key)
        if raw is None:
            return None
        if isinstance(raw, str):
            return raw
        return raw[index] if index < len(raw) else None

    def resolve_step_time_limit(self, index: int) -> float | None:
        """Wall-clock second budget for the step at `index`, or None if unlimited.

        A single value applies to every step; a list is indexed per step, with
        out-of-range indices yielding ``None``.
        """
        limit = self.step_time_limit_seconds
        if isinstance(limit, list):
            return limit[index] if index < len(limit) else None
        return limit

    def resolve_step_context_window_limit(self, index: int) -> int | None:
        """Context-window token budget for the step at `index`, or None if
        unlimited.

        A single value applies to every step; a list is indexed per step, with
        out-of-range indices yielding ``None``.
        """
        limit = self.step_context_window_limit
        if isinstance(limit, list):
            return limit[index] if index < len(limit) else None
        return limit

    def resolve_step_instructions(self, original: str, index: int) -> str:
        """Apply `extra_config` instruction overlays for the step at `index`.

        `task_instructions_override` replaces the step's instructions entirely
        and takes precedence. Otherwise `extra_task_instructions` is appended.
        Both accept a single string (applied to every step) or a list (one
        entry per step); missing list entries leave the step unchanged."""
        override = self._extra_config_entry_for_step(
            "task_instructions_override", index
        )
        if override is not None:
            return override
        extra = self._extra_config_entry_for_step("extra_task_instructions", index)
        if extra:
            return original + "\n\n" + extra
        return original

    @property
    def is_special_training_model(self) -> bool:
        """Whether this run uses the special training rollout path rather than
        calling an LLM provider directly."""
        return is_special_training_model(self.model)

    @property
    def resolved_agent(self) -> str:
        """The agent to drive this run.

        An explicit ``agent`` always wins. Otherwise the ``pt/`` model prefix
        maps to ``external`` (training rollouts) and everything else to
        ``builtin``, so existing configs keep their behavior without setting
        ``agent``."""
        if self.agent is not None:
            return self.agent
        if self.is_special_training_model:
            return "external"
        return "builtin"

    @field_validator("rubric_judge_models")
    @classmethod
    def _valid_rubric_judge_models(cls, models: list[str] | None) -> list[str] | None:
        if models is None:
            return None
        if any(not model or not model.strip() for model in models):
            msg = "rubric_judge_models entries must be non-empty strings"
            raise ValueError(msg)
        return models

    @property
    def resolved_rubric_judge_model(self) -> str | None:
        """``rubric_judge_model``, else the first entry of ``rubric_judge_models``,
        else the run's own model unless that is fake or a training checkpoint,
        which can't judge."""
        if self.rubric_judge_model is not None:
            return self.rubric_judge_model
        if self.rubric_judge_models:
            return self.rubric_judge_models[0]
        if not self.calls_model or self.is_special_training_model:
            return None
        return self.model

    @property
    def resolved_rubric_judge_models(self) -> list[str]:
        """Ordered, deduplicated list of rubric judge models."""
        if self.rubric_judge_models:
            candidates = (
                [self.rubric_judge_model, *self.rubric_judge_models]
                if self.rubric_judge_model is not None
                else list(self.rubric_judge_models)
            )
            return list(dict.fromkeys(candidates))
        if self.resolved_rubric_judge_model is not None:
            return [self.resolved_rubric_judge_model]
        return []

    @property
    def applied_reasoning_effort(self) -> str | None:
        """The effort this run sends, under the provider's own name, to an agent
        that applies one (``Agent.applies_reasoning_effort``).

        None where nothing is sent: the external agent drives its own inference,
        a fake-model run reaches no provider, and plenty of models take no
        effort parameter at all."""
        if not self.calls_model or self.resolved_agent == "external":
            return None
        return spec_for(self.model).reasoning_effort_value(self.reasoning_effort)

    @model_validator(mode="after")
    def validate_temperature(self) -> Self:
        if self.temperature is None or not self.calls_model:
            return self
        if self.resolved_agent == "external":
            msg = "temperature can't be applied by the external agent"
            raise ValueError(msg)
        if not spec_for(self.model).supports_sampling_params:
            msg = f"{self.model} takes no temperature"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_reasoning_effort(self) -> Self:
        """``min`` and ``max`` resolve against any model; a provider's own level
        name has to be one this model accepts."""
        level = self.reasoning_effort
        if level in (None, "min", "max"):
            return self
        levels = spec_for(self.model).reasoning_effort_levels
        if not levels:
            msg = (
                f"{self.model} takes no reasoning_effort; only min and max are accepted"
            )
            raise ValueError(msg)
        if level not in levels:
            accepted = ", ".join(levels)
            msg = f"reasoning_effort={level!r} is not accepted by {self.model}; accepted: {accepted}"
            raise ValueError(msg)
        return self
