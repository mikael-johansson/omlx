# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.patches.kvcache_prealloc.

The pre-allocating patch replaces mlx-lm's KVCache/BatchKVCache
``update_and_fetch`` with versions that size the buffer to a configured
target on the first call, eliminating the ~2x transient peak caused by
``mx.concatenate`` during step-256 growth.

Tests confirm:
  - Patch is idempotent and reversible
  - First call pre-allocates to the configured target (rounded up to step)
  - Subsequent in-bounds writes reuse the same buffer (no realloc)
  - Overflow triggers reallocation with existing data preserved
  - Round-trip data integrity is bit-exact
  - BatchKVCache is patched alongside KVCache
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mlx_lm.models.cache import BatchKVCache, KVCache

from omlx.patches.kvcache_prealloc import (
    apply_kvcache_prealloc_patch,
    get_prealloc_target,
    is_patch_applied,
    remove_kvcache_prealloc_patch,
)


@pytest.fixture(autouse=True)
def _clean_patch_state():
    """Ensure each test starts and ends with the patch removed."""
    remove_kvcache_prealloc_patch()
    yield
    remove_kvcache_prealloc_patch()


class TestPatchLifecycle:
    def test_apply_returns_true_first_call(self):
        assert apply_kvcache_prealloc_patch(1024) is True
        assert is_patch_applied()
        assert get_prealloc_target() == 1024

    def test_apply_idempotent_updates_target(self):
        apply_kvcache_prealloc_patch(1024)
        # Second call returns False (already applied) but updates target.
        assert apply_kvcache_prealloc_patch(4096) is False
        assert get_prealloc_target() == 4096

    def test_remove_restores_originals(self):
        original_kv = KVCache.update_and_fetch
        original_batch = BatchKVCache.update_and_fetch
        apply_kvcache_prealloc_patch(1024)
        assert KVCache.update_and_fetch is not original_kv
        assert BatchKVCache.update_and_fetch is not original_batch
        remove_kvcache_prealloc_patch()
        assert KVCache.update_and_fetch is original_kv
        assert BatchKVCache.update_and_fetch is original_batch

    def test_zero_or_negative_target_rejected(self):
        with pytest.raises(ValueError):
            apply_kvcache_prealloc_patch(0)
        with pytest.raises(ValueError):
            apply_kvcache_prealloc_patch(-1)

    def test_remove_without_apply_is_safe(self):
        assert remove_kvcache_prealloc_patch() is False


class TestKVCacheBehavior:
    def _make_kv(self, B=1, kvh=4, n=200, hd=256):
        keys = mx.random.normal((B, kvh, n, hd)).astype(mx.bfloat16)
        vals = mx.random.normal((B, kvh, n, hd)).astype(mx.bfloat16)
        return keys, vals

    def test_first_call_preallocates_to_target(self):
        apply_kvcache_prealloc_patch(1024)
        c = KVCache()
        keys, vals = self._make_kv(n=200)
        c.update_and_fetch(keys, vals)
        # Target 1024 rounds up to multiple of step=256 → 1024.
        assert c.keys.shape[2] == 1024
        assert c.offset == 200

    def test_subsequent_in_bounds_no_realloc(self):
        apply_kvcache_prealloc_patch(1024)
        c = KVCache()
        c.update_and_fetch(*self._make_kv(n=200))
        buf_id = id(c.keys)
        c.update_and_fetch(*self._make_kv(n=500))
        assert id(c.keys) == buf_id, "buffer should not have been reallocated"
        assert c.offset == 700

    def test_overflow_reallocates(self):
        apply_kvcache_prealloc_patch(1024)
        c = KVCache()
        c.update_and_fetch(*self._make_kv(n=200))
        c.update_and_fetch(*self._make_kv(n=500))
        # 700 + 400 = 1100 > 1024 → realloc
        c.update_and_fetch(*self._make_kv(n=400))
        assert c.keys.shape[2] >= 1100
        assert c.offset == 1100

    def test_overflow_preserves_data(self):
        """Critical: when the buffer must grow, existing data must survive."""
        apply_kvcache_prealloc_patch(512)
        c = KVCache()
        keys1, vals1 = self._make_kv(n=200)
        c.update_and_fetch(keys1, vals1)
        # 200 + 400 = 600 > 512 → realloc
        keys2, vals2 = self._make_kv(n=400)
        c.update_and_fetch(keys2, vals2)
        # Verify first chunk still bit-exact in the new buffer
        assert mx.array_equal(c.keys[..., 0:200, :], keys1).item()
        assert mx.array_equal(c.values[..., 0:200, :], vals1).item()
        assert mx.array_equal(c.keys[..., 200:600, :], keys2).item()
        assert mx.array_equal(c.values[..., 200:600, :], vals2).item()

    def test_target_smaller_than_first_chunk(self):
        """If the first chunk exceeds the target, allocate at least the chunk."""
        apply_kvcache_prealloc_patch(100)
        c = KVCache()
        c.update_and_fetch(*self._make_kv(n=300))
        # Buffer must hold at least the 300 tokens; rounded up to step=256 → 512.
        assert c.keys.shape[2] >= 300

    def test_trim_then_continue_is_correct(self):
        """After trim() leaves a non-step-aligned offset, in-place writes
        should still land at the right position without overflow."""
        apply_kvcache_prealloc_patch(1024)
        c = KVCache()
        c.update_and_fetch(*self._make_kv(n=500))
        c.trim(50)  # offset 500 → 450 (not a multiple of step=256)
        assert c.offset == 450
        keys2, vals2 = self._make_kv(n=100)
        c.update_and_fetch(keys2, vals2)
        assert c.offset == 550
        assert mx.array_equal(c.keys[..., 450:550, :], keys2).item()


class TestBatchKVCacheBehavior:
    def _make_kv(self, B=1, kvh=4, n=200, hd=256):
        keys = mx.random.normal((B, kvh, n, hd)).astype(mx.bfloat16)
        vals = mx.random.normal((B, kvh, n, hd)).astype(mx.bfloat16)
        return keys, vals

    def test_first_call_preallocates_to_target(self):
        apply_kvcache_prealloc_patch(2048)
        c = BatchKVCache(left_padding=[0])
        c.update_and_fetch(*self._make_kv(n=150))
        assert c.keys.shape[2] == 2048
        assert c._idx == 150

    def test_no_realloc_within_bounds(self):
        apply_kvcache_prealloc_patch(2048)
        c = BatchKVCache(left_padding=[0])
        c.update_and_fetch(*self._make_kv(n=100))
        buf_id = id(c.keys)
        c.update_and_fetch(*self._make_kv(n=200))
        c.update_and_fetch(*self._make_kv(n=300))
        assert id(c.keys) == buf_id
        assert c._idx == 600

    def test_offset_is_per_batch_array(self):
        """BatchKVCache.offset is an mx.array tracking per-request offsets;
        confirm the patched update_and_fetch maintains it."""
        apply_kvcache_prealloc_patch(1024)
        c = BatchKVCache(left_padding=[0])
        c.update_and_fetch(*self._make_kv(B=1, n=100))
        # offset started at mx.array([0]); after adding 100 tokens it = 100
        assert int(c.offset[0]) == 100
        assert c._idx == 100


class TestOriginalBehaviorPreserved:
    """Confirm un-patched behavior is the same as upstream mlx-lm."""

    def test_unpatched_kvcache_uses_step_256_growth(self):
        # No patch applied (fixture removes any prior patch).
        c = KVCache()
        keys = mx.random.normal((1, 4, 200, 256)).astype(mx.bfloat16)
        vals = mx.random.normal((1, 4, 200, 256)).astype(mx.bfloat16)
        c.update_and_fetch(keys, vals)
        # Upstream: rounded up to next step=256 from chunk size 200 → 256
        assert c.keys.shape[2] == 256

    def test_unpatched_batchkvcache_uses_step_256_growth(self):
        c = BatchKVCache(left_padding=[0])
        keys = mx.random.normal((1, 4, 100, 256)).astype(mx.bfloat16)
        vals = mx.random.normal((1, 4, 100, 256)).astype(mx.bfloat16)
        c.update_and_fetch(keys, vals)
        assert c.keys.shape[2] == 256
