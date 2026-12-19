"""Read a streamed tool call whose arguments contain an empty fragment.

Some Responses API providers send a `response.function_call_arguments.delta`
event with an empty `delta`, usually before the first real fragment. litellm's
Responses-to-chat bridge raises on it, which fails the call and every retry of
the same turn. An empty fragment adds nothing to the arguments, so we answer it
with an empty chunk and never show it to litellm.

litellm accepts the fragment itself since BerriAI/litellm#59752. Delete this
module once the lowest litellm we allow has that change.
"""

import functools
from collections.abc import Mapping
from importlib import import_module
from typing import Any

from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
from loguru import logger

# The litellm class whose `chunk_parser` turns Responses API events into chat chunks.
BRIDGE_ITERATOR = (
    "litellm.completion_extras.litellm_responses_transformation.transformation",
    "OpenAiResponsesToChatCompletionStreamIterator",
)

ARGUMENT_DELTA_EVENTS = (
    "response.function_call_arguments.delta",
    "response.custom_tool_call_input.delta",
)


def _is_empty_argument_delta(chunk: object) -> bool:
    return (
        isinstance(chunk, Mapping)
        and chunk.get("type") in ARGUMENT_DELTA_EVENTS
        and chunk.get("delta") == ""
    )


def accept_empty_argument_deltas() -> bool:
    """Wrap litellm's bridge parser; False when litellm has moved it."""
    module, cls = BRIDGE_ITERATOR
    try:
        iterator = getattr(import_module(module), cls)
        original = iterator.chunk_parser
    except (ImportError, AttributeError) as e:
        logger.warning(
            "Cannot accept empty tool argument fragments in {module}.{cls}: {e}",
            module=module,
            cls=cls,
            e=e,
        )
        return False
    if getattr(original, "_accepts_empty_argument_deltas", False):
        return True

    @functools.wraps(original)
    def chunk_parser(self: Any, chunk: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_empty_argument_delta(chunk):
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0, delta=Delta(content=""), finish_reason=None
                    )
                ]
            )
        return original(self, chunk, *args, **kwargs)

    chunk_parser._accepts_empty_argument_deltas = True  # pyright: ignore[reportAttributeAccessIssue]
    iterator.chunk_parser = chunk_parser
    return True
