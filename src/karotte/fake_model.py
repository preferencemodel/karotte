from karotte.agents import Agent, BuiltinAgent, FakeSource, MessageLoopAgent
from karotte.schemas.evaluation_run_config import EvaluationRunConfig


def fake_model_agent(config: EvaluationRunConfig) -> Agent:
    """The agent that replays the environment's `get_messages`."""
    try:
        from environment.fake_model import (  # pyright: ignore[reportMissingImports]
            get_messages,
        )
    except (ImportError, ModuleNotFoundError) as e:
        msg = (
            "Cannot use fake model: environment does not provide "
            f"fake_model.py with a get_messages function. Error: {e}"
        )
        raise RuntimeError(msg) from e

    messages = get_messages(config)
    if config.continue_after_fake_model:
        return BuiltinAgent(config, replay=messages)
    return MessageLoopAgent(FakeSource(messages))
