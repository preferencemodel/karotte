from typing import ClassVar, final

from karotte.agents.builtin_source import BuiltinSource
from karotte.agents.fake_source import FakeSource
from karotte.agents.message_loop import MessageLoopAgent
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig


@final
class BuiltinAgent(MessageLoopAgent):
    """karotte drives the model itself via the litellm API loop, after replaying
    `replay`, if given."""

    supports_temperature: ClassVar[bool] = True
    applies_reasoning_effort: ClassVar[bool] = True

    def __init__(
        self, config: EvaluationRunConfig, replay: list[Message] | None = None
    ) -> None:
        source = BuiltinSource(config)
        super().__init__(source if replay is None else FakeSource(replay, source))
