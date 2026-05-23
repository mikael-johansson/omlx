# SPDX-License-Identifier: Apache-2.0
"""Pre-allocating KV cache patch.

Replaces ``mlx_lm.models.cache.KVCache.update_and_fetch`` and
``BatchKVCache.update_and_fetch`` so that the cache buffer is sized to
the configured target on the first call, instead of growing in
``step=256`` increments via ``mx.concatenate``.

Why
---
mlx-lm's original ``update_and_fetch`` uses
``self.keys = mx.concatenate([self.keys, new_k], axis=2)`` to grow the
buffer. During the concatenate kernel three buffers are alive
simultaneously: ``self.keys`` (old, N tokens), ``new_k`` (new chunk's
zero buffer), and the result (N + chunk tokens). That creates a
transient ~2× peak above the steady-state cache size on every grow
event — empirically ~8 GB at 65K context on Qwen3.6-27B (see
``PLAN.md §1``).

The fix is structural: pre-allocate the full target buffer once, then
all subsequent updates are pure in-place writes
(``self.keys[..., prev:end, :] = keys``) with no spike.

Activation
----------
Off by default (no behavior change). Set
``model_settings.kv_prealloc_tokens`` to a positive int (e.g. the
target ``max_context_window``) and ``engine/batched.py`` calls
``apply_kvcache_prealloc_patch(N)`` at engine startup.

Reversibility
-------------
``remove_kvcache_prealloc_patch()`` restores the originals. Useful for
A/B testing against the same model load.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import mlx.core as mx

logger = logging.getLogger(__name__)


_PATCH_APPLIED = False
_PREALLOC_TOKENS: int = 0
_ORIG_KVCACHE_UPDATE: Optional[Callable[..., Any]] = None
_ORIG_BATCHKVCACHE_UPDATE: Optional[Callable[..., Any]] = None


def _kvcache_update_prealloc(self, keys, values):
    """Pre-allocating ``KVCache.update_and_fetch``.

    First call (or any call where the existing buffer is too small):
    allocate a buffer sized to ``max(_PREALLOC_TOKENS, new_end)`` and
    copy any existing data into it. Subsequent calls: pure in-place
    writes.

    Overflow path also covers state-restore (``state.setter`` may
    assign a smaller buffer than the target) so we never silently fall
    back to ``mx.concatenate``.
    """
    prev = self.offset
    incoming = keys.shape[2]
    new_end = prev + incoming

    needs_alloc = self.keys is None or new_end > self.keys.shape[2]
    if needs_alloc:
        # Always allocate to the larger of the configured target and the
        # actual required end. Round up to ``self.step`` (256) so trim+update
        # cycles with non-step-aligned prev still land on clean strides.
        target = max(_PREALLOC_TOKENS, new_end)
        step = self.step
        target = ((target + step - 1) // step) * step

        B, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        new_k = mx.zeros((B, n_kv_heads, target, k_head_dim), keys.dtype)
        new_v = mx.zeros((B, n_kv_heads, target, v_head_dim), values.dtype)

        if self.keys is not None and prev > 0:
            new_k[..., :prev, :] = self.keys[..., :prev, :]
            new_v[..., :prev, :] = self.values[..., :prev, :]

        self.keys = new_k
        self.values = new_v

    self.offset = new_end
    self.keys[..., prev:new_end, :] = keys
    self.values[..., prev:new_end, :] = values
    return self.keys[..., :new_end, :], self.values[..., :new_end, :]


def _batchkvcache_update_prealloc(self, keys, values):
    """Pre-allocating ``BatchKVCache.update_and_fetch``.

    Same shape as KVCache version but tracks the buffer index via
    ``self._idx`` (int) rather than ``self.offset`` (which is a per-batch
    ``mx.array`` for BatchKVCache).
    """
    prev = self._idx
    incoming = keys.shape[2]
    new_end = prev + incoming

    needs_alloc = self.keys is None or new_end > self.keys.shape[2]
    if needs_alloc:
        target = max(_PREALLOC_TOKENS, new_end)
        step = self.step
        target = ((target + step - 1) // step) * step

        B, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        new_k = mx.zeros((B, n_kv_heads, target, k_head_dim), keys.dtype)
        new_v = mx.zeros((B, n_kv_heads, target, v_head_dim), values.dtype)

        if self.keys is not None and prev > 0:
            new_k[..., :prev, :] = self.keys[..., :prev, :]
            new_v[..., :prev, :] = self.values[..., :prev, :]

        self.keys = new_k
        self.values = new_v

    self.offset += incoming
    self._idx = new_end
    self.keys[..., prev:new_end, :] = keys
    self.values[..., prev:new_end, :] = values
    return self.keys[..., :new_end, :], self.values[..., :new_end, :]


def apply_kvcache_prealloc_patch(target_tokens: int) -> bool:
    """Install the pre-allocating ``update_and_fetch`` on KVCache and
    BatchKVCache.

    Idempotent — calling again only updates the target. Returns True on
    first install, False if already installed.
    """
    global _PATCH_APPLIED, _PREALLOC_TOKENS
    global _ORIG_KVCACHE_UPDATE, _ORIG_BATCHKVCACHE_UPDATE

    if target_tokens <= 0:
        raise ValueError(
            f"kv_prealloc_tokens must be > 0, got {target_tokens}"
        )

    _PREALLOC_TOKENS = int(target_tokens)

    if _PATCH_APPLIED:
        logger.info(
            "KVCache prealloc target updated to %d tokens (patch already applied)",
            _PREALLOC_TOKENS,
        )
        return False

    try:
        from mlx_lm.models.cache import KVCache, BatchKVCache
    except ImportError:
        logger.warning("mlx_lm not available; KVCache prealloc patch skipped")
        return False

    _ORIG_KVCACHE_UPDATE = KVCache.update_and_fetch
    _ORIG_BATCHKVCACHE_UPDATE = BatchKVCache.update_and_fetch
    KVCache.update_and_fetch = _kvcache_update_prealloc
    BatchKVCache.update_and_fetch = _batchkvcache_update_prealloc
    _PATCH_APPLIED = True

    logger.info(
        "KVCache prealloc patch applied: target=%d tokens "
        "(eliminates ~2x concat-grow spike)",
        _PREALLOC_TOKENS,
    )
    return True


def remove_kvcache_prealloc_patch() -> bool:
    """Restore the original ``update_and_fetch`` methods.

    Returns True if the patch was removed, False if nothing was patched.
    """
    global _PATCH_APPLIED, _PREALLOC_TOKENS
    global _ORIG_KVCACHE_UPDATE, _ORIG_BATCHKVCACHE_UPDATE

    if not _PATCH_APPLIED:
        return False

    try:
        from mlx_lm.models.cache import KVCache, BatchKVCache
    except ImportError:
        return False

    if _ORIG_KVCACHE_UPDATE is not None:
        KVCache.update_and_fetch = _ORIG_KVCACHE_UPDATE
    if _ORIG_BATCHKVCACHE_UPDATE is not None:
        BatchKVCache.update_and_fetch = _ORIG_BATCHKVCACHE_UPDATE

    _PATCH_APPLIED = False
    _PREALLOC_TOKENS = 0
    _ORIG_KVCACHE_UPDATE = None
    _ORIG_BATCHKVCACHE_UPDATE = None
    logger.info("KVCache prealloc patch removed")
    return True


def is_patch_applied() -> bool:
    return _PATCH_APPLIED


def get_prealloc_target() -> int:
    return _PREALLOC_TOKENS
