"""Pytest configuration and shared fake OpenAI-compatible client fixtures."""

from __future__ import annotations

from typing import Any


class FakeCompletions:
    """Async completions double recording calls and returning queued responses."""

    def __init__(self, response_factory: Any | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response_factory = response_factory

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self._response_factory is not None:
            return self._response_factory(kwargs)
        return {
            "id": "chatcmpl-test-001",
            "object": "chat.completion",
            "created": 1735689600,
            "model": kwargs.get("model", "gpt-4o-mini"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Safe response from mock LLM.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
        }


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self.completions = completions


class FakeAsyncOpenAI:
    """Minimal drop-in fake for `openai.AsyncOpenAI`."""

    def __init__(self, response_factory: Any | None = None) -> None:
        self.completions = FakeCompletions(response_factory=response_factory)
        self.chat = FakeChat(self.completions)
