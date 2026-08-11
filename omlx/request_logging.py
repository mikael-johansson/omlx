# SPDX-License-Identifier: Apache-2.0
"""
Full request/response disk logging (REQUEST_LOGGING.md).

Opt-in (``LoggingSettings.request_logging_enabled``), off by default. When
enabled, every ``/v1/completions`` and ``/v1/chat/completions`` request gets
its own file under ``{log_dir}/requests/`` containing the full request
(headers + body, logged verbatim), the response (streamed to disk as it's
generated), and a performance footer (PP/s, TG/s, TTFT, cache usage, queue
wait time, and whether prefill/decode ran concurrently with other requests).

Plain synchronous file I/O, matching the rest of this codebase's logging
(``logging_config.py``) — there is no ``aiofiles`` dependency here.
"""

from __future__ import annotations

import json
import logging
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_FILENAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_SLUG_LEN = 80
_MAX_MODEL_SLUG_LEN = 40


def _sanitize_slug_component(text: str, *, max_len: int = _MAX_SLUG_LEN) -> str:
    """Reduce arbitrary text to a filesystem-safe filename component."""
    text = (text or "").strip()
    text = _FILENAME_UNSAFE_RE.sub("_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "untitled"


def _first_n_words(text: str, n: int = 10) -> str:
    return " ".join((text or "").split()[:n])


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off a pydantic model or a plain dict alike."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_chat_slug_source(messages: Iterable[Any]) -> tuple[str, Optional[str]]:
    """Return (text, filename) for chat-completion filename slugs.

    ``filename`` is only populated when there's no usable text and a
    ``file`` content part carries an original filename (markitdown
    attachments always have one; ``image_url`` parts never do).
    """
    messages = list(messages or [])
    if not messages:
        return "", None

    user_messages = [m for m in messages if _get(m, "role") == "user"] or messages
    target = user_messages[-1]
    content = _get(target, "content")

    if isinstance(content, str):
        return content, None
    if not isinstance(content, list):
        return "", None

    text_parts: list[str] = []
    filename: Optional[str] = None
    for part in content:
        ptype = _get(part, "type")
        if ptype == "text":
            text = _get(part, "text")
            if text:
                text_parts.append(text)
        elif ptype == "file" and filename is None:
            file_obj = _get(part, "file")
            fname = _get(file_obj, "filename")
            if fname:
                filename = fname

    return " ".join(text_parts), filename


def _content_part_display(part: Any) -> str:
    """Full-text (not truncated) rendering of one content part, for the
    readable prompt transcript — as opposed to ``_extract_chat_slug_source``,
    which only needs a short slug."""
    ptype = _get(part, "type")
    if ptype == "text":
        return _get(part, "text") or ""
    if ptype == "image_url":
        return "[image attached]"
    if ptype == "input_audio":
        return "[audio attached]"
    if ptype == "file":
        file_obj = _get(part, "file")
        fname = _get(file_obj, "filename")
        return f"[file attached: {fname}]" if fname else "[file attached]"
    return ""


def _message_display_text(message: Any) -> str:
    """Full readable text for one chat message: content, thinking, tool calls."""
    content = _get(message, "content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            part_text
            for part_text in (_content_part_display(p) for p in content)
            if part_text
        )
    else:
        text = ""

    reasoning = _get(message, "reasoning_content")
    if reasoning:
        thinking_block = f"[thinking]\n{reasoning}\n[/thinking]"
        text = f"{thinking_block}\n{text}" if text else thinking_block

    tool_calls = _get(message, "tool_calls")
    if tool_calls:
        call_lines = []
        for tc in tool_calls:
            fn = _get(tc, "function") or {}
            name = _get(fn, "name", "")
            args = _get(fn, "arguments", "")
            call_lines.append(f"[tool_call: {name}({args})]")
        tool_text = "\n".join(call_lines)
        text = f"{text}\n{tool_text}" if text else tool_text

    return text


def format_chat_transcript(messages: Iterable[Any]) -> str:
    """Render chat messages as a readable, un-escaped transcript:

        SYSTEM:
        <system prompt text>

        USER:
        <user message text>

        ASSISTANT:
        <assistant reply text>

    Used for the request log's ``=== PROMPT ===`` section so long system
    prompts and multi-turn chats stay readable instead of JSON-escaped.
    """
    blocks = []
    for message in messages or []:
        role = (_get(message, "role") or "unknown").upper()
        name = _get(message, "name")
        header = f"{role} ({name})" if name else role
        text = _message_display_text(message)
        blocks.append(f"{header}:\n{text}".rstrip())
    return "\n\n".join(blocks)


def build_request_log_path(
    requests_dir: Path,
    *,
    prompt: str | list[str] | None = None,
    messages: Iterable[Any] | None = None,
    model: str = "",
    request_id: str = "",
) -> Path:
    """Build the `<ISO8601>_<request_id>_<first 10 words of prompt>.log` path.

    Exactly one of ``prompt`` (completions) or ``messages`` (chat) should be
    given. For chat requests with no usable text (image-only VLM/OCR input),
    falls back to the attachment filename if one is available, otherwise an
    `OCR_<model>` tag. Guards against same-second filename collisions by
    appending `-2`, `-3`, ... before the extension.
    """
    model_slug = _sanitize_slug_component(model, max_len=_MAX_MODEL_SLUG_LEN)

    if prompt is not None:
        text = prompt if isinstance(prompt, str) else (prompt[0] if prompt else "")
        slug = _sanitize_slug_component(_first_n_words(text))
    elif messages is not None:
        text, filename = _extract_chat_slug_source(messages)
        if text:
            slug = _sanitize_slug_component(_first_n_words(text))
        elif filename:
            slug = _sanitize_slug_component(filename)
        else:
            slug = f"OCR_{model_slug}"
    else:
        slug = "request"

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    name_parts = [timestamp]
    if request_id:
        # Max 40 chars: client-supplied X-Request-Id headers are arbitrary
        # length/content, and this only needs to be enough to grep by.
        name_parts.append(_sanitize_slug_component(request_id, max_len=40))
    name_parts.append(slug)
    base_name = "_".join(name_parts)

    path = requests_dir / f"{base_name}.log"
    suffix = 2
    while path.exists():
        path = requests_dir / f"{base_name}-{suffix}.log"
        suffix += 1
    return path


def _format_block(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


class RequestLogWriter:
    """Writes one full request/response transcript to its own file.

    Opened lazily on first write; every write is flushed immediately so the
    file can be tailed live while a streaming response is in flight.
    """

    def __init__(self, path: Path):
        self.path = path
        self._fh = None
        self._streaming_opened = False

    def _write(self, text: str) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._fh = open(self.path, "a", encoding="utf-8")
            except OSError:
                logger.warning("Failed to open request log %s", self.path, exc_info=True)
                return
        try:
            self._fh.write(text)
            self._fh.flush()
        except OSError:
            logger.warning("Failed to write request log %s", self.path, exc_info=True)

    def write_header(
        self,
        *,
        request_id: str,
        client_host: Optional[str],
        method: str,
        path: str,
        headers: dict,
        model: str,
        resolved_model: Optional[str],
        sampling_params: dict,
        model_settings: Optional[dict],
        request_body: dict,
        prompt: str | list[str] | None = None,
        messages: Iterable[Any] | None = None,
    ) -> None:
        lines = [
            "=== oMLX REQUEST LOG ===",
            f"timestamp: {datetime.now(timezone.utc).isoformat()}",
            f"request_id: {request_id}",
            f"client: {client_host or 'unknown'}",
            f"method_path: {method} {path}",
            f"model: {model}",
            f"resolved_model: {resolved_model or model}",
            "",
            "=== HEADERS ===",
        ]
        for key, value in headers.items():
            lines.append(f"{key}: {value}")
        lines += [
            "",
            "=== SAMPLING PARAMS ===",
            json.dumps(sampling_params, indent=2, default=str),
            "",
        ]
        if model_settings:
            lines += [
                "=== MODEL SETTINGS ===",
                json.dumps(model_settings, indent=2, default=str),
                "",
            ]
        lines += [
            "=== REQUEST ===",
            json.dumps(request_body, indent=2, default=str),
        ]
        self._write(_format_block(lines))

        # Readable, un-escaped rendering of the prompt/chat — JSON-escaped
        # newlines in the block above make long system prompts and
        # multi-turn chats hard to read; this repeats the same content in
        # plain text.
        prompt_text: Optional[str] = None
        if prompt is not None:
            prompt_text = (
                prompt if isinstance(prompt, str) else "\n\n---\n\n".join(prompt)
            )
        elif messages is not None:
            prompt_text = format_chat_transcript(messages)
        if prompt_text is not None:
            self._write(_format_block(["", "=== PROMPT ===", prompt_text]))

    def write_chunk(self, text: str) -> None:
        """Append a decoded response-text delta (streaming path)."""
        if not text:
            return
        if not self._streaming_opened:
            self._write("\n=== RESPONSE (streaming) ===\n")
            self._streaming_opened = True
        self._write(text)

    def write_full_response(self, text: str) -> None:
        """Write the complete response at once (non-streaming path)."""
        self._write(_format_block(["", "=== RESPONSE ===", text or ""]))

    def write_footer(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        model_load_duration: float = 0.0,
        ttft: Optional[float] = None,
        prefill_duration: float = 0.0,
        generation_duration: float = 0.0,
        total_duration: float = 0.0,
        arrival_time: Optional[float] = None,
        prefill_started_at: Optional[float] = None,
        generation_started_at: Optional[float] = None,
        concurrent_at_prefill_start: int = 0,
        concurrent_at_decode_start: int = 0,
        cache_hit_rate: Optional[float] = None,
        label: str = "PERFORMANCE",
    ) -> None:
        lines = ["", f"=== {label} ===", f"prompt_tokens: {prompt_tokens}"]
        lines.append(f"completion_tokens: {completion_tokens}")
        lines.append(f"cached_tokens: {cached_tokens}")
        if prompt_tokens:
            lines.append(f"cache_hit_ratio: {cached_tokens / prompt_tokens:.1%}")
        if cache_hit_rate is not None:
            lines.append(f"cache_aggregate_hit_rate: {cache_hit_rate:.1%}")

        actual_processed = max(0, prompt_tokens - cached_tokens)
        if prefill_duration and prefill_duration > 0:
            lines.append(
                f"pp_tokens_per_sec: {actual_processed / prefill_duration:.2f}"
            )
        if generation_duration and generation_duration > 0:
            lines.append(
                f"tg_tokens_per_sec: {completion_tokens / generation_duration:.2f}"
            )
        if ttft is not None:
            lines.append(f"ttft_sec: {ttft:.3f}")
        if model_load_duration:
            lines.append(f"model_load_duration_sec: {model_load_duration:.3f}")
        lines.append(f"prefill_duration_sec: {prefill_duration:.3f}")
        lines.append(f"generation_duration_sec: {generation_duration:.3f}")
        lines.append(f"total_duration_sec: {total_duration:.3f}")

        if arrival_time is not None and prefill_started_at is not None:
            lines.append(
                f"queue_wait_sec: {max(0.0, prefill_started_at - arrival_time):.3f}"
            )
        if prefill_started_at is not None and generation_started_at is not None:
            lines.append(
                "actual_prefill_duration_sec: "
                f"{max(0.0, generation_started_at - prefill_started_at):.3f}"
            )
        lines.append(f"concurrent_requests_at_prefill_start: {concurrent_at_prefill_start}")
        lines.append(f"concurrent_requests_at_decode_start: {concurrent_at_decode_start}")
        lines.append(f"ran_prefill_in_parallel: {concurrent_at_prefill_start > 0}")
        lines.append(f"ran_decode_in_parallel: {concurrent_at_decode_start > 0}")
        self._write(_format_block(lines))

    def write_error(self, exc: BaseException, *, partial: Optional[dict] = None) -> None:
        lines = [
            "",
            "=== ERROR ===",
            f"exception_type: {type(exc).__name__}",
            f"message: {exc}",
        ]
        status_code = getattr(exc, "status_code", None)
        if status_code is not None:
            lines.append(f"http_status: {status_code}")
        detail = getattr(exc, "detail", None)
        if detail is not None:
            lines.append(f"detail: {detail}")
        lines.append("traceback:")
        lines.append(traceback.format_exc())
        self._write(_format_block(lines))

        if partial:
            self.write_footer(label="PERFORMANCE (partial)", **partial)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def __enter__(self) -> "RequestLogWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


class NullRequestLogWriter:
    """No-op stand-in used when request_logging_enabled is False."""

    path: Optional[Path] = None

    def write_header(self, *args: Any, **kwargs: Any) -> None:
        pass

    def write_chunk(self, *args: Any, **kwargs: Any) -> None:
        pass

    def write_full_response(self, *args: Any, **kwargs: Any) -> None:
        pass

    def write_footer(self, *args: Any, **kwargs: Any) -> None:
        pass

    def write_error(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self) -> "NullRequestLogWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def get_request_log_writer(
    global_settings: Any,
    *,
    prompt: str | list[str] | None = None,
    messages: Iterable[Any] | None = None,
    model: str = "",
    request_id: str = "",
) -> "RequestLogWriter | NullRequestLogWriter":
    """Factory: returns a real writer when enabled, a no-op writer otherwise.

    Callers never need to branch on the setting themselves.
    """
    logging_settings = getattr(global_settings, "logging", None)
    enabled = bool(getattr(logging_settings, "request_logging_enabled", False))
    if not enabled or logging_settings is None:
        return NullRequestLogWriter()

    base_path = getattr(global_settings, "base_path", None)
    requests_dir = logging_settings.get_requests_dir(base_path)
    path = build_request_log_path(
        requests_dir,
        prompt=prompt,
        messages=messages,
        model=model,
        request_id=request_id,
    )
    return RequestLogWriter(path)
