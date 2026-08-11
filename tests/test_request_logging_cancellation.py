# SPDX-License-Identifier: Apache-2.0
"""Tests that request-log writers still get an ERROR + partial footer entry
when a request is cancelled mid-generation (client disconnect), instead of
silently leaving a file with a header but no response/footer/error at all.

``asyncio.CancelledError`` is a ``BaseException`` in Python 3.8+, not an
``Exception`` — the streaming/non-streaming generators must catch it
explicitly or a disconnect during ``_with_sse_keepalive``/
``_with_json_keepalive``'s disconnect poll skips the request-log entry
entirely (the bug this test guards against).
"""

import asyncio
from unittest.mock import patch

import pytest

from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
from omlx.server import ServerState, stream_chat_completion, stream_completion


class _FakeOutput:
    def __init__(self, text, *, finished=False, finish_reason=None):
        self.new_text = text
        self.finished = finished
        self.finish_reason = finish_reason
        self.tool_calls = None
        self.prompt_tokens = 10
        self.completion_tokens = 1
        self.cached_tokens = 0
        self.arrival_time = None
        self.prefill_started_at = None
        self.generation_started_at = None
        self.concurrent_at_prefill_start = 0
        self.concurrent_at_decode_start = 0


class _HangingEngine:
    """Yields one chunk, then hangs — so the test can throw CancelledError
    into the generator at a realistic suspension point, the same place
    asyncio delivers it when _with_sse_keepalive cancels the driving task
    after detecting a client disconnect."""

    tokenizer = None
    is_diffusion_model = False

    async def stream_generate(self, **kwargs):
        yield _FakeOutput("Hello")
        await asyncio.Event().wait()

    async def stream_chat(self, **kwargs):
        yield _FakeOutput("Hello")
        await asyncio.Event().wait()


class _FakeLogWriter:
    def __init__(self):
        self.chunks = []
        self.errors = []
        self.footers = []
        self.closed = False

    def write_chunk(self, text):
        self.chunks.append(text)

    def write_error(self, exc, partial=None):
        self.errors.append((exc, partial))

    def write_footer(self, **kwargs):
        self.footers.append(kwargs)

    def write_full_response(self, text):
        pass

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _clean_server_state():
    state = ServerState()
    with patch("omlx.server._server_state", state):
        yield state


class TestStreamCompletionCancellation:
    async def test_cancelled_error_logs_partial_and_reraises(self):
        request = CompletionRequest(model="m", prompt="hi", stream=True)
        writer = _FakeLogWriter()
        gen = stream_completion(_HangingEngine(), "hi", request, log_writer=writer)

        first = await gen.__anext__()
        assert "Hello" in first
        assert writer.chunks == ["Hello"]

        with pytest.raises(asyncio.CancelledError):
            await gen.athrow(asyncio.CancelledError())

        assert writer.closed is True
        assert writer.footers == []  # never falsely claims completion
        assert len(writer.errors) == 1
        exc, partial = writer.errors[0]
        assert isinstance(exc, asyncio.CancelledError)
        # Partial data captured from the one chunk that streamed before
        # cancellation, not zeros.
        assert partial["completion_tokens"] == 1
        assert partial["prompt_tokens"] == 10


class TestStreamChatCompletionCancellation:
    async def test_cancelled_error_logs_partial_and_reraises(self):
        request = ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        writer = _FakeLogWriter()
        gen = stream_chat_completion(
            _HangingEngine(),
            [{"role": "user", "content": "hi"}],
            request,
            log_writer=writer,
        )

        # Drain the initial role chunk plus the first content delta.
        await gen.__anext__()
        await gen.__anext__()
        assert writer.chunks == ["Hello"]

        with pytest.raises(asyncio.CancelledError):
            await gen.athrow(asyncio.CancelledError())

        assert writer.closed is True
        assert writer.footers == []
        assert len(writer.errors) == 1
        exc, partial = writer.errors[0]
        assert isinstance(exc, asyncio.CancelledError)
        assert partial["completion_tokens"] == 1
