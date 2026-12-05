from collections.abc import AsyncGenerator
from typing import final

from litellm import ChatCompletionToolParam

from karotte.agents.message_source import MessageSource
from karotte.schemas.chat import Message
from karotte.schemas.transcript import Event, MessageAddedEvent


@final
class FakeSource:
    """Replays a fixed list of environment-authored messages, one per turn, then
    hands every later turn to `then`, if given."""

    def __init__(
        self, messages: list[Message], then: MessageSource | None = None
    ) -> None:
        self._messages = messages
        self._then = then
        self._i_message = 0

    async def collect(
        self,
        messages: list[Message],
        tools: list[ChatCompletionToolParam],
    ) -> AsyncGenerator[Event]:
        if self._i_message < len(self._messages):
            yield MessageAddedEvent(message=self._messages[self._i_message])
            self._i_message += 1
            return

        if self._then is None:
            raise RuntimeError("Not enough messages defined for fake model.")
        async for event in self._then.collect(messages, tools):
            yield event
