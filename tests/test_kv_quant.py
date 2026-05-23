# SPDX-License-Identifier: Apache-2.0
"""Tests for mlx-lm QuantizedKVCache integration in oMLX.

Confirms:
  - model_settings round-trip carries kv_bits/group_size/start
  - profile classification covers the new fields
  - scheduler._maybe_quantize_kv_cache is a no-op when kv_bits is unset
  - when kv_bits is set, KVCache layers convert to QuantizedKVCache once
    their offset crosses quantized_kv_start
  - non-KVCache layers (ArraysCache, RotatingKVCache, BatchKVCache) are
    left alone — exactly what we want for hybrid models
  - converted caches dispatch to quantized_scaled_dot_product_attention
    on the next attention call (cache.bits attribute is present)
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)


# ---------------------------------------------------------------------------
# model_settings field + profile classification
# ---------------------------------------------------------------------------

class TestModelSettings:
    def test_default_kv_bits_is_none(self):
        from omlx.model_settings import ModelSettings
        s = ModelSettings()
        assert s.kv_bits is None
        assert s.kv_group_size == 64
        assert s.quantized_kv_start == 0

    def test_round_trip_through_dict(self):
        from omlx.model_settings import ModelSettings
        s = ModelSettings(kv_bits=8, kv_group_size=128, quantized_kv_start=2048)
        d = s.to_dict()
        assert d["kv_bits"] == 8
        assert d["kv_group_size"] == 128
        assert d["quantized_kv_start"] == 2048
        s2 = ModelSettings.from_dict(d)
        assert s2.kv_bits == 8
        assert s2.kv_group_size == 128
        assert s2.quantized_kv_start == 2048

    def test_none_kv_bits_not_in_to_dict(self):
        from omlx.model_settings import ModelSettings
        # to_dict drops Nones — but non-None defaults (group_size=64,
        # start=0) DO appear. That's fine; only kv_bits gates the feature.
        s = ModelSettings()
        d = s.to_dict()
        assert "kv_bits" not in d

    def test_profile_classification(self):
        from omlx.model_profiles import MODEL_SPECIFIC_PROFILE_FIELDS
        for f in ("kv_bits", "kv_group_size", "quantized_kv_start"):
            assert f in MODEL_SPECIFIC_PROFILE_FIELDS


# ---------------------------------------------------------------------------
# Scheduler hook behavior — invoked with a minimal scheduler-like object
# so we don't need to spin up a real model.
# ---------------------------------------------------------------------------

def _make_scheduler_like():
    """Build a minimal stand-in that satisfies the attribute lookups in
    Scheduler._maybe_quantize_kv_cache (it uses getattr with defaults)."""
    from omlx.scheduler import Scheduler
    # Bind the unbound method to a SimpleNamespace for direct invocation —
    # the method only touches `self._kv_bits` / `_kv_group_size` /
    # `_quantized_kv_start` and the mlx-lm import.
    obj = SimpleNamespace()
    obj._maybe_quantize_kv_cache = Scheduler._maybe_quantize_kv_cache.__get__(obj)
    return obj


def _fresh_kvcache_with_data(n_tokens: int, B: int = 1, kvh: int = 4,
                              hd: int = 256) -> KVCache:
    c = KVCache()
    keys = mx.random.normal((B, kvh, n_tokens, hd)).astype(mx.bfloat16)
    vals = mx.random.normal((B, kvh, n_tokens, hd)).astype(mx.bfloat16)
    c.update_and_fetch(keys, vals)
    assert c.offset == n_tokens
    return c


class TestMaybeQuantizeKVCache:
    def test_noop_when_kv_bits_unset(self):
        sched = _make_scheduler_like()
        # _kv_bits never assigned → getattr defaults to None → no-op
        c = _fresh_kvcache_with_data(100)
        cache_list = [c]
        sched._maybe_quantize_kv_cache(cache_list)
        # Cache list is unchanged
        assert cache_list[0] is c
        assert isinstance(cache_list[0], KVCache)

    def test_converts_kvcache_when_offset_crosses_start(self):
        sched = _make_scheduler_like()
        sched._kv_bits = 8
        sched._kv_group_size = 64
        sched._quantized_kv_start = 0  # convert from start
        c = _fresh_kvcache_with_data(100)
        cache_list = [c]
        sched._maybe_quantize_kv_cache(cache_list)
        # KVCache should now be replaced with QuantizedKVCache
        assert isinstance(cache_list[0], QuantizedKVCache)
        # And it should carry .bits so attention dispatcher routes correctly
        assert cache_list[0].bits == 8
        assert cache_list[0].group_size == 64
        # Data preservation: dequantize and compare offset
        assert cache_list[0].offset == 100

    def test_skips_kvcache_below_start_threshold(self):
        """quantized_kv_start gates conversion; below it, KVCache stays."""
        sched = _make_scheduler_like()
        sched._kv_bits = 8
        sched._kv_group_size = 64
        sched._quantized_kv_start = 1000  # threshold above current offset
        c = _fresh_kvcache_with_data(100)
        cache_list = [c]
        sched._maybe_quantize_kv_cache(cache_list)
        # Below threshold → no conversion
        assert isinstance(cache_list[0], KVCache)
        assert cache_list[0] is c

    def test_leaves_non_kvcache_types_alone(self):
        """ArraysCache, RotatingKVCache, BatchKVCache don't have
        to_quantized — must NOT be touched."""
        sched = _make_scheduler_like()
        sched._kv_bits = 8
        sched._kv_group_size = 64
        sched._quantized_kv_start = 0
        # Mix of cache types matching what Qwen3.6 hybrid model produces.
        arr = ArraysCache(size=2)
        rot = RotatingKVCache(max_size=256)
        batch = BatchKVCache(left_padding=[0])
        kv = _fresh_kvcache_with_data(100)
        cache_list = [arr, rot, batch, kv]
        sched._maybe_quantize_kv_cache(cache_list)
        assert cache_list[0] is arr
        assert cache_list[1] is rot
        assert cache_list[2] is batch
        # Only the KVCache should have been replaced
        assert isinstance(cache_list[3], QuantizedKVCache)

    def test_idempotent_on_already_quantized(self):
        """After conversion, the cache lacks to_quantized → no re-conversion."""
        sched = _make_scheduler_like()
        sched._kv_bits = 8
        sched._kv_group_size = 64
        sched._quantized_kv_start = 0
        c = _fresh_kvcache_with_data(100)
        cache_list = [c]
        sched._maybe_quantize_kv_cache(cache_list)
        first = cache_list[0]
        # Run again
        sched._maybe_quantize_kv_cache(cache_list)
        # Same object — not converted again
        assert cache_list[0] is first
        assert isinstance(cache_list[0], QuantizedKVCache)


class TestAttentionDispatchRouting:
    """Confirm that mlx-lm's attention dispatcher routes through the
    quantized path once a cache has been quantized."""

    def test_quantized_cache_has_bits_attribute(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        # mlx-lm's scaled_dot_product_attention dispatcher checks
        # hasattr(cache, "bits") to route to quantized_scaled_dot_product_attention.
        assert hasattr(qc, "bits")
        assert qc.bits == 8

    def test_regular_kvcache_has_no_bits_attribute(self):
        c = _fresh_kvcache_with_data(50)
        assert not hasattr(c, "bits")


class TestQuantizedKVCacheBatchPassthroughs:
    """Importing omlx.scheduler must install batch-method passthroughs on
    QuantizedKVCache so BatchGenerator._merge_caches doesn't crash with
    'does not yet support batching with history'. Same pattern as the
    existing ChunkedKVCache patch."""

    def setup_method(self):
        import omlx.scheduler  # noqa: F401  triggers monkey-patch

    def test_merge_passthrough_b1(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        merged = QuantizedKVCache.merge([qc])
        assert merged is qc

    def test_merge_raises_for_b_gt_1(self):
        c1 = _fresh_kvcache_with_data(50)
        c2 = _fresh_kvcache_with_data(50)
        qc1, qc2 = c1.to_quantized(group_size=64, bits=8), c2.to_quantized(group_size=64, bits=8)
        with pytest.raises(NotImplementedError, match="batch_size > 1"):
            QuantizedKVCache.merge([qc1, qc2])

    def test_filter_b1_is_noop(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        keys_before = qc.keys
        qc.filter([0])
        # filter(keep=[0]) for B=1 is a no-op
        assert qc.keys is keys_before
        assert qc.offset == 50

    def test_filter_empty_clears_state(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        qc.filter([])
        assert qc.keys is None
        assert qc.offset == 0

    def test_filter_b_gt_1_raises(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        with pytest.raises(NotImplementedError, match="batch_size=2"):
            qc.filter([0, 1])

    def test_extract_returns_self(self):
        c = _fresh_kvcache_with_data(50)
        qc = c.to_quantized(group_size=64, bits=8)
        assert qc.extract(0) is qc

    def test_size_returns_offset(self):
        c = _fresh_kvcache_with_data(123)
        qc = c.to_quantized(group_size=64, bits=8)
        assert qc.size() == 123

    def test_extend_empty_to_empty(self):
        qc1 = QuantizedKVCache(group_size=64, bits=8)
        qc2 = QuantizedKVCache(group_size=64, bits=8)
        qc1.extend(qc2)
        assert qc1.empty()
