# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Four-stream post mix, next collapse and weighted RMSNorm, and next mHC projection."""

from contextlib import ExitStack

import pytest
import torch
import torch.nn.functional as F

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="Flash mHC fusion targets Blackhole")
EPS = 1e-20


def _inputs(tokens, width, seed, *, engram=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(rows, channels):
        return torch.randn(1, 1, rows, channels, generator=rng)

    x = rand(tokens, 4 * width)
    h = rand(tokens, width).bfloat16()
    post = rand(tokens, 4)
    comb = rand(tokens, 16)
    pre = rand(tokens, 4)
    fn_t = rand(4 * width, 24) / (4 * width) ** 0.5
    weight = rand(1, width).bfloat16()

    # Cyclic input-to-output map, no residual update, select just the third updated stream.
    comb[..., 0, :] = torch.eye(4).roll(1, 1).flatten()
    post[..., 0, :] = 0
    pre[..., 0, :] = torch.tensor([0, 0, 1, 0])
    # Exercise zero RMS, then a row where Flash epsilon differs from the Pro default.
    x[..., 1, :] = h[..., 1, :] = 0
    x[..., 2, :] *= 1e-4
    h[..., 2, :] *= 1e-4
    if engram:
        # Only the last group is the value. Distinct keys and gates catch wrong
        # offsets in either token tile or stream. The first row keeps x intact.
        h = torch.cat([rand(tokens, 4 * width).bfloat16(), h], -1)
        comb = None
    return x, h, post, comb, pre, fn_t, weight


def _reference(x, h, post, comb, pre, fn_t, weight, *, eps):
    if comb is None:
        h = h.chunk(5, -1)[-1]
        updated = x.unflatten(-1, (4, -1)).clone()
    else:
        updated = torch.einsum("...ij,...ic->...jc", comb.unflatten(-1, (4, 4)), x.unflatten(-1, (4, -1)))
    updated += post.unsqueeze(-1) * h.float().unsqueeze(-2)
    collapsed = torch.einsum("...j,...jc->...c", pre, updated).bfloat16()
    normalized = F.rms_norm(collapsed.float(), (h.shape[-1],), weight.flatten().float(), eps)
    packed = updated.flatten(-2)
    mixes = F.rms_norm(packed, (packed.shape[-1],), eps=eps) @ fn_t
    return packed, normalized.bfloat16(), mixes


def _upload(values, device=None):
    return [None if x is None else ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT) for x in values]


def _check(outputs, values, eps=EPS):
    actual = []
    for out, ref in zip(outputs, _reference(*values, eps=eps), strict=True):
        assert out.layout == ttnn.TILE_LAYOUT and out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        got = ttnn.to_torch(out)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if not actual:
            # FP32 post mixing must retain the low bits of all four streams.
            torch.testing.assert_close(got, ref, rtol=2e-6, atol=2e-6)
        else:
            # Bound BF16 rounding and projection reduction error separately on every token.
            error = (got.float() - ref.float()).norm(dim=-1)
            assert torch.all(error <= 0.02 * ref.float().norm(dim=-1)), error.max()
        actual.append(got)
    return actual


@pytest.mark.parametrize("device_params", [dict(trace_region_size=4 << 20)], indirect=True)
@pytest.mark.parametrize("engram", [False, True], ids=["mix", "engram"])
def test_mhc_post_norm(device, engram):
    op = ttnn.experimental.deepseek_prefill.mhc_post_norm
    a, b = (_inputs(160, 5120, seed, engram=engram) for seed in (1, 2))
    first, second = _upload(a, device), _upload(b, device)
    out_a = op(*first, norm_eps=EPS)
    count = device.num_program_cache_entries()
    out_b = op(*second, norm_eps=EPS)
    assert count > 0 and device.num_program_cache_entries() == count
    for left, right in zip((*first, *out_a), (*second, *out_b), strict=True):
        if left is None:
            assert right is None
            continue
        assert left.buffer_address() != right.buffer_address()
    # Check A after B to catch cached writers still targeting the first outputs.
    eager = [_check(out_a, a), _check(out_b, b)]
    with ExitStack() as cleanup:
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        cleanup.callback(ttnn.release_trace, device, trace)
        try:
            replay = op(*first, norm_eps=EPS)
        finally:
            ttnn.end_trace_capture(device, trace, cq_id=0)
        for i in (1, 0, 1):
            for src, dst in zip(_upload((a, b)[i]), first, strict=True):
                if src is not None:
                    ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            for output, expected in zip(replay, eager[i], strict=True):
                assert torch.equal(ttnn.to_torch(output), expected)


def test_mhc_post_norm_uneven_tail(device):
    # Fifteen column tiles give the root eight tiles and the second worker seven.
    values = _inputs(32, 480, 5)
    outputs = ttnn.experimental.deepseek_prefill.mhc_post_norm(*_upload(values, device), norm_eps=EPS)
    _check(outputs, values)


def test_mhc_post_norm_epsilon(device):
    values = _inputs(32, 128, 3)
    tensors = _upload(values, device)
    for eps in (EPS, 0.5):
        _check(ttnn.experimental.deepseek_prefill.mhc_post_norm(*tensors, norm_eps=eps), values, eps)


def test_mhc_post_norm_validation(device, expect_error):
    op = ttnn.experimental.deepseek_prefill.mhc_post_norm
    values = _inputs(32, 128, 4)
    tensors = _upload(values, device)

    def reject(index, bad):
        args = tensors.copy()
        args[index] = bad
        with expect_error(RuntimeError, "mhc_post_norm"):
            op(*args, norm_eps=EPS)

    op(*tensors, norm_eps=EPS)  # Warm the layout signature before testing tile orientation.
    reject(
        6,
        ttnn.from_torch(
            values[6], device=device, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([32, 32], transpose_tile=True)
        ),
    )
    for i, value in enumerate(values):
        wrong_dtype = torch.float32 if value.dtype == torch.bfloat16 else torch.bfloat16
        reject(i, _upload([value.to(wrong_dtype)], device)[0])
        reject(i, _upload([value[..., :-1].contiguous()], device)[0])
    reject(1, ttnn.from_torch(values[1], device=device, layout=ttnn.ROW_MAJOR_LAYOUT))
    reject(2, _upload([values[2][..., :31, :]], device)[0])
    reject(3, None)  # Engram requires a packed projection, not a plain sublayer result.
    packed = _upload(_inputs(32, 128, 5, engram=True), device)
    reject(1, packed[1])  # A full comb requires a plain sublayer result.
    for eps in (0.0, -1.0, float("nan"), float("inf")):
        with expect_error(RuntimeError, "mhc_post_norm"):
            op(*tensors, norm_eps=eps)


@pytest.mark.parametrize("engram", [False, True], ids=["mix", "engram"])
def test_bf16_streams(device, engram):
    x, h, post, comb, pre, fn, gamma = _inputs(160, 5120, 41, engram=engram)
    streams = x.bfloat16()
    gamma = gamma.float() + 0.0003
    x4 = streams.float().unflatten(-1, (4, 5120))
    base = x4 if engram else torch.einsum("...ij,...ic->...jc", comb.unflatten(-1, (4, 4)), x4)
    raw = (base + post.unsqueeze(-1) * h[..., -5120:].float().unsqueeze(-2)).flatten(-2)
    # Blackhole packs nearest, ties away. The fused projection/collapse see the
    # rounded storage values; the sum of squares is accumulated from raw FP32.
    stored = ((raw.contiguous().view(torch.int32) + 0x8000) & -65536).view(torch.float32)
    collapsed = torch.einsum("...j,...jc->...c", pre, stored.unflatten(-1, (4, 5120))).bfloat16()
    norm = F.rms_norm(collapsed.float(), (5120,), gamma.flatten(), EPS).bfloat16()
    mix = (stored @ fn) * torch.rsqrt(raw.square().mean(-1, keepdim=True) + EPS)
    args = _upload((streams, h, post, comb, pre, fn, gamma), device)
    result = ttnn.experimental.deepseek_prefill.mhc_post_norm(*args, norm_eps=EPS)
    for actual, expected, dtype, limit in zip(
        result, (stored, norm, mix), (ttnn.bfloat16, ttnn.bfloat16, ttnn.float32), (0.004, 0.012, 0.025), strict=True
    ):
        assert actual.dtype == dtype
        error = (ttnn.to_torch(actual).float() - expected.float()).norm() / expected.float().norm()
        assert error <= limit, error
