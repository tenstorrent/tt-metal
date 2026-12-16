# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PAD_ID, PrefillReplayChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_window import WindowCache


def _chunk(start, end, *, slot=0, prefix=0, size=5120):
    return PrefillReplayChunk(
        PrefillChunk(slot, start, end),
        chunk_size=size,
        num_users=2,
        max_seq_len=10240,
        cached_prefix=prefix,
        prev_token_ids=(1, 2, 3) if start else (PAD_ID,) * 3,
    )


def _rows(start, end):
    return torch.arange(start, end, dtype=torch.float32)[:, None].expand(-1, 512).clone()


def _check(window, first, start, end):
    # Independent streaming oracle: append one absolute position, evict oldest.
    assert window.indices.shape == window.valid.shape == (end - start, 128)
    actual = window.kv[:, 0][window.indices]
    visible = list(range(first, start))
    for i, pos in enumerate(range(start, end)):
        visible.append(pos)
        visible = visible[-128:]
        assert actual[i, window.valid[i]].tolist() == visible


def test_wrap_causal_snapshot_and_padding():
    cache = WindowCache()
    x = _rows(0, 5120)
    x[160:] = torch.nan
    _check(cache.update(_chunk(0, 160), x), 0, 0, 160)
    expected = torch.cat((_rows(128, 160), _rows(32, 128)))
    snapshot = cache.snapshot(0)
    assert_equal(expected, snapshot, name="wrapped snapshot")
    x.zero_()
    cache.snapshot(0).zero_()
    _check(cache.update(_chunk(160, 163), _rows(160, 163)), 33, 160, 163)
    assert_equal(expected, snapshot, name="published snapshot")
    assert_equal(torch.cat((_rows(128, 163), _rows(35, 128))), cache.snapshot(0), name="partial overwrite")


def test_slot_reuse_and_replay():
    cache = WindowCache()
    cache.update(_chunk(0, 256), -_rows(0, 256))
    cache.update(_chunk(0, 32, slot=1), _rows(0, 32))
    hit = _chunk(128, 256, prefix=256)
    assert not hit.history_writes(1)
    _check(cache.update(hit, _rows(128, 256)), 128, 128, 256)
    assert_equal(_rows(128, 256), cache.snapshot(0), name="replay only")
    _check(cache.update(_chunk(256, 291, prefix=256), _rows(256, 291)), 129, 256, 291)
    cache.update(_chunk(0, 1), torch.ones(1, 512))
    assert_equal(torch.cat((torch.ones(1, 512), torch.zeros(127, 512))), cache.snapshot(0), name="fresh slot")
    _check(cache.update(_chunk(32, 37, slot=1), _rows(32, 37)), 0, 32, 37)


def test_pullback_and_invalidation(expect_error):
    cache = WindowCache()
    first = _chunk(2368, 7488, prefix=2496)
    last = _chunk(5120, 10240, prefix=2496)
    _check(cache.update(first, _rows(2368, 7488)), 2368, 2368, 7488)
    _check(cache.update(last, _rows(5120, 10240)), 4993, 5120, 10240)
    assert_equal(_rows(10112, 10240), cache.snapshot(0), name="capacity")
    cache.invalidate(0)
    with expect_error(KeyError, "0"):
        cache.snapshot(0)
    with expect_error(ValueError, "carry"):
        cache.update(last, _rows(5120, 10240))


def test_split_replay_preserves_snapshot():
    cache = WindowCache()
    cache.update(_chunk(128, 192, prefix=256, size=64), _rows(128, 192))
    _check(cache.update(_chunk(192, 256, prefix=256, size=64), _rows(192, 256)), 192, 192, 256)
    assert_equal(_rows(128, 256), cache.snapshot(0), name="split replay")


def test_bad_input_keeps_carry(expect_error):
    cache = WindowCache()
    cache.update(_chunk(0, 32), _rows(0, 32))
    chunk = _chunk(32, 37)
    with expect_error(ValueError, "floating CPU KV"):
        cache.update(chunk, _rows(32, 36))
    with expect_error(ValueError, "dtype"):
        cache.update(chunk, _rows(32, 37).bfloat16())
    _check(cache.update(chunk, _rows(32, 37)), 0, 32, 37)


def test_frozen_window_kv():
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK for window KV")
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_00.safetensors", framework="pt") as taps:
        kv = taps.get_tensor("kv")
    cache = WindowCache()
    cache.update(_chunk(0, 4960), kv[:4960])
    window = cache.update(_chunk(4960, 5120), kv[4960:])
    assert_equal(kv[4833:], window.kv, name="carry and chunk", bitwise=True)
    assert_equal(kv[-128:], cache.snapshot(0), name="window KV", bitwise=True)
