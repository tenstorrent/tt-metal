# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_compress import pool_compression
from models.demos.deepseek_v3_d_p.tt.v4.weights import load_checkpoint_tensors


def _to_device(x, device):
    return ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)


def _check(device, values, gates):
    start = 51200
    whole = pool_compression(_to_device(values, device), _to_device(gates, device), ratio=2, start=start)
    actual = ttnn.to_torch(whole.pooled)
    assert whole.partial is None
    assert whole.positions == range(start, start + len(values), 2)
    expected = torch.stack([(v * g.softmax(dim=0)).sum(dim=0) for v, g in zip(values.split(2), gates.split(2))])
    # Blackhole bcd02079279, logs/compress/{pair.0CwoLz,checkpoint.tuBiiJ}, 33 rows x 512 each.
    # Worst per-row PCC 0.999999999999999, NRMSE 4.367e-8, relative Linf 6.185e-7.
    assert_accurate(
        expected, actual, name="pair", slice_dim=0, pcc_threshold=0.99999999, nrmse_threshold=2e-7, linf_threshold=3e-6
    )

    partial = None
    rows = []
    positions = []
    for lo, hi in ((0, 1), (1, 5), (5, len(values))):
        chunk = pool_compression(
            _to_device(values[lo:hi], device),
            _to_device(gates[lo:hi], device),
            start=start + lo,
            ratio=2,
            partial=partial,
        )
        partial = chunk.partial
        if hi % 2:
            assert partial.position == start + hi - 1
            assert_equal(values[hi - 1 : hi], ttnn.to_torch(partial.value), name="partial value")
            assert_equal(gates[hi - 1 : hi], ttnn.to_torch(partial.gate), name="partial gate")
        if lo == 0:
            assert chunk.pooled is None and not chunk.positions
        else:
            rows.append(ttnn.to_torch(chunk.pooled))
            positions.extend(chunk.positions)
    assert partial is None
    assert positions == list(whole.positions)
    assert_equal(actual, torch.cat(rows), name="split")


def test_pair(device):
    generator = torch.Generator().manual_seed(41)
    values, gates = torch.randn(2, 66, 512, generator=generator)
    gates[:2, :3] = torch.tensor([[1000, -1000, 700], [-1000, 1000, 700]])
    _check(device, values, gates)


def test_continuation_errors(expect_error):
    x = _to_device(torch.ones(1, 512), None)
    partial = pool_compression(x, x, ratio=2, start=0).partial
    with expect_error(ValueError, "previous token"):
        pool_compression(x, x, ratio=2, start=3, partial=partial)
    with expect_error(ValueError, "odd starts"):
        pool_compression(x, x, ratio=2, start=1)
    with expect_error(ValueError, "odd starts"):
        pool_compression(x, x, ratio=2, start=2, partial=partial)
    with expect_error(ValueError, "matching gate"):
        pool_compression(x, ratio=2, start=0)
    with expect_error(ValueError, "no gates"):
        pool_compression(x, x, ratio=1, start=0)


def test_checkpoint(device):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for compressor projections")
    for layer in (2, 20):
        with safe_open(
            Path(os.environ["DSV41_GOLDEN_CHUNK"]) / f"layer_{layer:02}.safetensors", framework="pt"
        ) as taps:
            x = taps.get_slice("attn_norm")[:66]
        names = [
            f"layers.{layer}.attn.compressor.{key}.weight" for key in (("wkv", "wgate") if layer == 2 else ("wkv",))
        ]
        weights = load_checkpoint_tensors(Path(os.environ["DSV41_HF"]), names)
        if layer == 2:
            _check(device, *(x @ weights[name].float().T for name in names))
        else:
            values = x.bfloat16() @ weights[names[0]].bfloat16().T
            result = pool_compression(_to_device(values, device), ratio=1, start=17)
            assert result.partial is None and result.positions == range(17, 83)
            assert_equal(values, ttnn.to_torch(result.pooled), name="ratio 1")
