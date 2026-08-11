# SPDX-License-Identifier: Apache-2.0
"""Tests for the request_logging module (REQUEST_LOGGING.md)."""

from pathlib import Path
from types import SimpleNamespace

from omlx.request_logging import (
    NullRequestLogWriter,
    RequestLogWriter,
    build_request_log_path,
    format_chat_transcript,
    get_request_log_writer,
)


class TestBuildRequestLogPathCompletions:
    """Filename slug logic for /v1/completions (prompt-based)."""

    def test_prompt_slug_first_ten_words(self, tmp_path):
        path = build_request_log_path(
            tmp_path,
            prompt="Write me a haiku about the ocean and dolphins swimming freely",
        )
        assert path.parent == tmp_path
        assert path.suffix == ".log"
        assert "Write_me_a_haiku_about_the_ocean_and_dolphins_swimming" in path.name
        # Only first 10 words kept — "freely" (11th word) must be dropped.
        assert "freely" not in path.name

    def test_prompt_list_uses_first_prompt(self, tmp_path):
        path = build_request_log_path(tmp_path, prompt=["first prompt text", "second"])
        assert "first_prompt_text" in path.name

    def test_empty_prompt_falls_back_to_untitled(self, tmp_path):
        path = build_request_log_path(tmp_path, prompt="")
        assert "untitled" in path.name

    def test_unsafe_characters_sanitized(self, tmp_path):
        path = build_request_log_path(tmp_path, prompt="hello/world:*?<>|\"file")
        for ch in '/:*?<>|"':
            assert ch not in path.name


class TestBuildRequestLogPathChat:
    """Filename slug logic for /v1/chat/completions (messages-based)."""

    def test_uses_last_user_message_text(self, tmp_path):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "Can you help me debug this python script today"},
        ]
        path = build_request_log_path(tmp_path, messages=messages, model="qwen3")
        assert "Can_you_help_me_debug_this_python_script_today" in path.name

    def test_content_parts_text_extraction(self, tmp_path):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this document please"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                ],
            }
        ]
        path = build_request_log_path(tmp_path, messages=messages, model="vlm")
        assert "Summarize_this_document_please" in path.name

    def test_markitdown_filename_fallback(self, tmp_path):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"filename": "Q3 invoice.pdf"}},
                ],
            }
        ]
        path = build_request_log_path(tmp_path, messages=messages, model="markitdown")
        assert "Q3_invoice_pdf" in path.name

    def test_image_only_falls_back_to_ocr_tag(self, tmp_path):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                ],
            }
        ]
        path = build_request_log_path(tmp_path, messages=messages, model="ocr-model")
        assert "OCR_ocr-model" in path.name

    def test_empty_messages_falls_back_to_ocr_tag(self, tmp_path):
        """No messages means no extractable text, same fallback as image-only."""
        path = build_request_log_path(tmp_path, messages=[], model="m")
        assert "OCR_m" in path.name

    def test_neither_prompt_nor_messages_falls_back_to_request(self, tmp_path):
        path = build_request_log_path(tmp_path, model="m")
        assert "request" in path.name

    def test_pydantic_message_objects_supported(self, tmp_path):
        """messages may be Message/ContentPart pydantic objects, not just dicts."""
        from omlx.api.openai_models import ContentPart, ImageURL, Message

        messages = [
            Message(
                role="user",
                content=[
                    ContentPart(type="text", text="Describe this image in detail"),
                    ContentPart(
                        type="image_url",
                        image_url=ImageURL(url="data:image/png;base64,xx"),
                    ),
                ],
            )
        ]
        path = build_request_log_path(tmp_path, messages=messages, model="vlm")
        assert "Describe_this_image_in_detail" in path.name


class TestBuildRequestLogPathRequestId:
    """request_id, when given, sits right after the timestamp and before the slug."""

    def test_request_id_inserted_after_timestamp(self, tmp_path):
        path = build_request_log_path(
            tmp_path, prompt="hello world", request_id="req-abc123"
        )
        # Format: <timestamp>_<request_id>_<slug>.log
        stem = path.name[: -len(".log")]
        parts = stem.split("_")
        assert parts[1] == "req-abc123"
        assert path.name.endswith("_req-abc123_hello_world.log")

    def test_request_id_omitted_when_not_given(self, tmp_path):
        path = build_request_log_path(tmp_path, prompt="hello world")
        assert path.name.endswith("_hello_world.log")
        assert "req-" not in path.name

    def test_request_id_sanitized_and_length_capped(self, tmp_path):
        path = build_request_log_path(
            tmp_path,
            prompt="hi",
            request_id="weird/id:with*bad?chars" + "x" * 100,
        )
        for ch in '/:*?<>|"':
            assert ch not in path.name
        # request_id component itself must be capped at 40 chars.
        stem = path.name[: -len(".log")]
        request_id_component = stem.split("_")[1]
        assert len(request_id_component) <= 40

    def test_request_id_works_for_chat_requests_too(self, tmp_path):
        messages = [{"role": "user", "content": "hi there"}]
        path = build_request_log_path(
            tmp_path, messages=messages, model="m", request_id="chatcmpl-xyz"
        )
        assert "chatcmpl-xyz" in path.name


class TestFormatChatTranscript:
    """Readable, un-escaped chat transcript for the request log's PROMPT section."""

    def test_basic_roles_rendered_uppercase_with_text(self):
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there."},
        ]
        transcript = format_chat_transcript(messages)
        assert "SYSTEM:\nBe concise." in transcript
        assert "USER:\nHello!" in transcript
        assert "ASSISTANT:\nHi there." in transcript
        # Order preserved, blocks separated by a blank line.
        assert transcript.index("SYSTEM:") < transcript.index("USER:") < transcript.index(
            "ASSISTANT:"
        )

    def test_multiline_content_not_escaped(self):
        messages = [{"role": "system", "content": "Line one.\nLine two.\nLine three."}]
        transcript = format_chat_transcript(messages)
        assert "\\n" not in transcript
        assert "Line one.\nLine two.\nLine three." in transcript

    def test_content_parts_joined_with_attachment_placeholders(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check this out"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }
        ]
        transcript = format_chat_transcript(messages)
        assert "Check this out" in transcript
        assert "[image attached]" in transcript

    def test_file_attachment_shows_filename(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "file", "file": {"filename": "report.pdf"}}],
            }
        ]
        transcript = format_chat_transcript(messages)
        assert "[file attached: report.pdf]" in transcript

    def test_tool_calls_rendered(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                    }
                ],
            }
        ]
        transcript = format_chat_transcript(messages)
        assert '[tool_call: get_weather({"city": "SF"})]' in transcript

    def test_reasoning_content_shown_as_thinking_block(self):
        messages = [
            {
                "role": "assistant",
                "content": "The answer is 4.",
                "reasoning_content": "2 + 2 = 4",
            }
        ]
        transcript = format_chat_transcript(messages)
        assert "[thinking]\n2 + 2 = 4\n[/thinking]" in transcript
        assert "The answer is 4." in transcript

    def test_named_participant_shown_in_header(self):
        messages = [{"role": "user", "content": "hi", "name": "alice"}]
        transcript = format_chat_transcript(messages)
        assert "USER (alice):\nhi" in transcript

    def test_pydantic_messages_supported(self):
        from omlx.api.openai_models import Message

        messages = [
            Message(role="system", content="System text."),
            Message(role="user", content="User text."),
        ]
        transcript = format_chat_transcript(messages)
        assert "SYSTEM:\nSystem text." in transcript
        assert "USER:\nUser text." in transcript


class TestWriteHeaderPromptTranscript:
    """RequestLogWriter.write_header appends a readable === PROMPT === section."""

    def _base_header_kwargs(self):
        return dict(
            request_id="r1",
            client_host="127.0.0.1",
            method="POST",
            path="/v1/completions",
            headers={},
            model="m",
            resolved_model="m",
            sampling_params={},
            model_settings=None,
        )

    def test_completions_prompt_written_unescaped(self, tmp_path):
        path = tmp_path / "h.log"
        writer = RequestLogWriter(path)
        prompt_text = "Line one.\nLine two with \"quotes\"."
        writer.write_header(
            **self._base_header_kwargs(),
            request_body={"prompt": prompt_text},
            prompt=prompt_text,
        )
        writer.close()
        content = path.read_text()
        assert "=== PROMPT ===" in content
        # Un-escaped: real newline present, not a literal backslash-n.
        assert "Line one.\nLine two" in content
        # The JSON REQUEST block still has it escaped; PROMPT block must not.
        prompt_section = content.split("=== PROMPT ===")[1]
        assert "\\n" not in prompt_section

    def test_chat_prompt_written_as_transcript(self, tmp_path):
        path = tmp_path / "h2.log"
        writer = RequestLogWriter(path)
        messages = [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Ping"},
        ]
        writer.write_header(
            **self._base_header_kwargs(),
            request_body={"messages": messages},
            messages=messages,
        )
        writer.close()
        content = path.read_text()
        prompt_section = content.split("=== PROMPT ===")[1]
        assert "SYSTEM:\nYou are terse." in prompt_section
        assert "USER:\nPing" in prompt_section

    def test_no_prompt_section_when_neither_given(self, tmp_path):
        path = tmp_path / "h3.log"
        writer = RequestLogWriter(path)
        writer.write_header(
            **self._base_header_kwargs(),
            request_body={},
        )
        writer.close()
        content = path.read_text()
        assert "=== PROMPT ===" not in content


class TestBuildRequestLogPathCollisions:
    def test_collision_appends_numeric_suffix(self, tmp_path):
        path1 = build_request_log_path(tmp_path, prompt="same prompt text")
        path1.parent.mkdir(parents=True, exist_ok=True)
        path1.write_text("x")

        path2 = build_request_log_path(tmp_path, prompt="same prompt text")
        assert path2 != path1
        assert path2.name.endswith("-2.log")

        path2.write_text("x")
        path3 = build_request_log_path(tmp_path, prompt="same prompt text")
        assert path3.name.endswith("-3.log")


class TestRequestLogWriter:
    def test_write_header_contains_verbatim_headers_and_request_body(self, tmp_path):
        writer = RequestLogWriter(tmp_path / "test.log")
        writer.write_header(
            request_id="req-1",
            client_host="127.0.0.1",
            method="POST",
            path="/v1/chat/completions",
            headers={"authorization": "Bearer secret-token", "x-custom": "value"},
            model="qwen3-30b",
            resolved_model="qwen3-30b-instruct",
            sampling_params={"temperature": 0.7, "top_p": 0.9},
            model_settings={"max_context_window": 32768},
            request_body={"messages": [{"role": "user", "content": "hi"}]},
        )
        writer.close()

        content = (tmp_path / "test.log").read_text()
        assert "=== oMLX REQUEST LOG ===" in content
        assert "request_id: req-1" in content
        assert "client: 127.0.0.1" in content
        assert "method_path: POST /v1/chat/completions" in content
        assert "model: qwen3-30b" in content
        assert "resolved_model: qwen3-30b-instruct" in content
        # Headers logged verbatim, no redaction (explicit product decision).
        assert "authorization: Bearer secret-token" in content
        assert "x-custom: value" in content
        assert '"temperature": 0.7' in content
        assert '"max_context_window": 32768' in content
        assert '"role": "user"' in content

    def test_write_chunk_streams_incrementally_with_flush(self, tmp_path):
        path = tmp_path / "stream.log"
        writer = RequestLogWriter(path)
        writer.write_chunk("Hello ")
        # File must reflect the write immediately (flushed), not just at close().
        assert "Hello" in path.read_text()
        writer.write_chunk("world!")
        writer.close()
        content = path.read_text()
        assert "=== RESPONSE (streaming) ===" in content
        assert "Hello world!" in content
        # The streaming header should only be written once, not per chunk.
        assert content.count("=== RESPONSE (streaming) ===") == 1

    def test_write_chunk_ignores_empty_text(self, tmp_path):
        path = tmp_path / "empty.log"
        writer = RequestLogWriter(path)
        writer.write_chunk("")
        writer.write_chunk(None)
        writer.close()
        assert not path.exists()

    def test_write_full_response(self, tmp_path):
        path = tmp_path / "full.log"
        writer = RequestLogWriter(path)
        writer.write_full_response("The complete answer.")
        writer.close()
        content = path.read_text()
        assert "=== RESPONSE ===" in content
        assert "The complete answer." in content

    def test_write_footer_computes_throughput_and_cache_ratio(self, tmp_path):
        path = tmp_path / "footer.log"
        writer = RequestLogWriter(path)
        writer.write_footer(
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=400,
            prefill_duration=2.0,
            generation_duration=1.0,
            ttft=0.3,
            total_duration=3.3,
            model_load_duration=5.0,
        )
        writer.close()
        content = path.read_text()
        assert "=== PERFORMANCE ===" in content
        assert "cache_hit_ratio: 40.0%" in content
        # PP tok/s = (1000 - 400) / 2.0 = 300
        assert "pp_tokens_per_sec: 300.00" in content
        # TG tok/s = 100 / 1.0 = 100
        assert "tg_tokens_per_sec: 100.00" in content
        assert "ttft_sec: 0.300" in content
        assert "model_load_duration_sec: 5.000" in content

    def test_write_footer_queue_wait_and_parallelism(self, tmp_path):
        path = tmp_path / "footer2.log"
        writer = RequestLogWriter(path)
        writer.write_footer(
            prompt_tokens=10,
            completion_tokens=5,
            arrival_time=100.0,
            prefill_started_at=100.5,
            generation_started_at=101.0,
            concurrent_at_prefill_start=3,
            concurrent_at_decode_start=0,
        )
        writer.close()
        content = path.read_text()
        assert "queue_wait_sec: 0.500" in content
        assert "actual_prefill_duration_sec: 0.500" in content
        assert "concurrent_requests_at_prefill_start: 3" in content
        assert "concurrent_requests_at_decode_start: 0" in content
        assert "ran_prefill_in_parallel: True" in content
        assert "ran_decode_in_parallel: False" in content

    def test_write_footer_omits_uncomputable_fields(self, tmp_path):
        """Fields with no data (e.g. queue-wait when arrival_time is unknown,
        such as for engines that don't share the instrumented Scheduler)
        must be omitted, not faked as 0."""
        path = tmp_path / "footer3.log"
        writer = RequestLogWriter(path)
        writer.write_footer(prompt_tokens=10, completion_tokens=5)
        writer.close()
        content = path.read_text()
        assert "queue_wait_sec" not in content
        assert "actual_prefill_duration_sec" not in content
        assert "ttft_sec" not in content

    def test_write_error_includes_traceback_and_status(self, tmp_path):
        path = tmp_path / "error.log"
        writer = RequestLogWriter(path)
        try:
            raise ValueError("boom")
        except ValueError as exc:
            writer.write_error(exc)
        writer.close()
        content = path.read_text()
        assert "=== ERROR ===" in content
        assert "exception_type: ValueError" in content
        assert "message: boom" in content
        assert "traceback:" in content
        assert "ValueError: boom" in content

    def test_write_error_with_partial_writes_partial_footer(self, tmp_path):
        path = tmp_path / "error2.log"
        writer = RequestLogWriter(path)
        try:
            raise RuntimeError("mid-generation failure")
        except RuntimeError as exc:
            writer.write_error(
                exc,
                partial={
                    "prompt_tokens": 500,
                    "completion_tokens": 42,
                    "total_duration": 1.5,
                },
            )
        writer.close()
        content = path.read_text()
        assert "=== ERROR ===" in content
        assert "=== PERFORMANCE (partial) ===" in content
        assert "completion_tokens: 42" in content
        assert "total_duration_sec: 1.500" in content

    def test_write_error_with_http_exception_status_and_detail(self, tmp_path):
        path = tmp_path / "error3.log"
        writer = RequestLogWriter(path)

        class FakeHTTPException(Exception):
            def __init__(self, status_code, detail):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        writer.write_error(FakeHTTPException(400, "bad request"))
        writer.close()
        content = path.read_text()
        assert "http_status: 400" in content
        assert "detail: bad request" in content

    def test_close_is_idempotent(self, tmp_path):
        writer = RequestLogWriter(tmp_path / "idempotent.log")
        writer.write_chunk("data")
        writer.close()
        writer.close()  # must not raise

    def test_context_manager_closes_on_exit(self, tmp_path):
        path = tmp_path / "ctx.log"
        with RequestLogWriter(path) as writer:
            writer.write_chunk("hi")
        # No assertion on file handle internals; just verify no exception and
        # that content was flushed to disk.
        assert "hi" in path.read_text()

    def test_lazily_creates_parent_directory(self, tmp_path):
        nested = tmp_path / "requests" / "nested"
        writer = RequestLogWriter(nested / "file.log")
        writer.write_chunk("x")
        writer.close()
        assert (nested / "file.log").exists()


class TestNullRequestLogWriter:
    def test_all_methods_are_safe_no_ops(self, tmp_path):
        writer = NullRequestLogWriter()
        writer.write_header()
        writer.write_chunk("text")
        writer.write_full_response("text")
        writer.write_footer()
        try:
            raise ValueError("x")
        except ValueError as exc:
            writer.write_error(exc, partial={"a": 1})
        writer.close()
        with writer:
            pass
        # Nothing should be written anywhere.
        assert list(tmp_path.iterdir()) == []


class TestGetRequestLogWriter:
    def test_disabled_by_default_returns_null_writer(self, tmp_path):
        settings = SimpleNamespace(
            logging=SimpleNamespace(
                request_logging_enabled=False,
                get_requests_dir=lambda base_path: tmp_path / "requests",
            ),
            base_path=tmp_path,
        )
        writer = get_request_log_writer(settings, prompt="hi", model="m")
        assert isinstance(writer, NullRequestLogWriter)

    def test_missing_logging_settings_returns_null_writer(self):
        settings = SimpleNamespace(base_path=Path("/tmp"))
        writer = get_request_log_writer(settings, prompt="hi", model="m")
        assert isinstance(writer, NullRequestLogWriter)

    def test_enabled_returns_real_writer_with_path_under_requests_dir(self, tmp_path):
        requests_dir = tmp_path / "requests"
        settings = SimpleNamespace(
            logging=SimpleNamespace(
                request_logging_enabled=True,
                get_requests_dir=lambda base_path: requests_dir,
            ),
            base_path=tmp_path,
        )
        writer = get_request_log_writer(
            settings, prompt="hello world", model="m"
        )
        assert isinstance(writer, RequestLogWriter)
        assert writer.path.parent == requests_dir
        assert "hello_world" in writer.path.name
