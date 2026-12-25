# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Direct contracts for the native four-stream Blackhole mixers."""

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, recorded_call
from models.demos.glm53_flash.custom_ops.mhc_post_mix.op import MhcPostMix

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]
ops = ttnn.experimental.deepseek_prefill


def upload(value, device, **options):
    return ttnn.from_torch(value, device=device, layout=ttnn.TILE_LAYOUT, **options)


@pytest.mark.parametrize("tokens,width", [(33, 128), (160, 5120)], ids=["partial_tile", "flash_prefill"])
def test_mhc_mix_rebinding(device, tokens, width):
    """Rebind one input at a time on cache hits, including operands that leave the carry unchanged."""
    rng = torch.Generator().manual_seed(41)
    streams = 4

    def rand(cols):
        return torch.randn(1, 1, tokens, cols, generator=rng)

    previous = MhcPostMix(n=4, version=2)
    x, h, post, comb = (rand(cols) for cols in (streams * width, width, streams, streams**2))
    for mode, operands in (("pre", [x, post]), ("post", [x, h, post, comb])):
        tensors = [upload(value, device) for value in operands]
        outputs = []
        for i in range(-1, len(operands)):
            if i >= 0:
                operands[i] = rand(operands[i].shape[-1])
                tensors[i] = upload(operands[i], device)
            state = operands[0].reshape(tokens, streams, width)
            if mode == "pre":
                expected = torch.einsum("tih,ti->th", state, operands[1].reshape(tokens, streams))
                actual = ops.mhc_pre_mix(*tensors)
            else:
                expected = torch.einsum("tih,tij->tjh", state, operands[3].reshape(tokens, streams, streams))
                expected += operands[2].reshape(tokens, streams, 1) * operands[1].reshape(tokens, 1, width)
                actual = ops.mhc_post_mix(*tensors)
            if mode == "pre":
                old = previous.allocate_h(tensors[0])
                previous.h_mix(*tensors, old)
            else:
                old = previous.allocate_output(tensors[0])
                previous(*tensors, old)
            assert_equal(ttnn.to_torch(old), ttnn.to_torch(actual), name=mode, bitwise=True)
            outputs.append((actual, expected.reshape(1, 1, tokens, width if mode == "pre" else streams * width)))
        for actual, expected in outputs:
            host = ttnn.to_torch(actual)
            assert_accurate(expected, host, name=mode, pcc_threshold=0.999999, nrmse_threshold=2e-6)
            torch.testing.assert_close(host, expected, atol=3e-6, rtol=2e-6)


def test_bf16_residual_storage(device, expect_error):
    """The native collapse/update must match the old FP32 graph bit-for-bit, including ties."""
    rng = torch.Generator().manual_seed(71)
    tokens, width = 160, 5120

    def inputs():
        x, h, pre, comb = [torch.randn(1, 1, tokens, cols, generator=rng) for cols in (4 * width, width, 4, 16)]
        x, h = x.bfloat16(), h.bfloat16()
        # Ties on either parity of the BF16 significand, with both signs.
        x[:, :, :4] = 0
        x[:, :, :4, :width] = 1
        h[:, :, :4] = 0
        weights = torch.tensor([1 + 1 / 256, 1 + 3 / 256, -1 - 1 / 256, -1 - 3 / 256])
        pre[:, :, :4] = 0
        pre[0, 0, :4, 0] = weights
        comb[:, :, :4] = 0
        comb[0, 0, :4, :4] = weights[:, None]
        x[0, 0, 4, :6] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 2**-133])
        return x, h, pre, comb

    def native(tensors):
        x, h, pre, comb = tensors
        return ops.mhc_pre_mix(x, pre), ops.mhc_post_mix(x, h, pre, comb)

    def reference(tensors):
        x, h, pre, comb = tensors
        results = native((ttnn.typecast(x, ttnn.float32), ttnn.typecast(h, ttnn.float32), pre, comb))
        return [ttnn.to_torch(ttnn.typecast(y, ttnn.bfloat16)).view(torch.int16) for y in results]

    def compare(outputs, expected):
        for out, old in zip(outputs, expected, strict=True):
            assert out.dtype == ttnn.bfloat16
            assert torch.equal(ttnn.to_torch(out).view(torch.int16), old)

    first, second = inputs(), inputs()
    tensors = [upload(t, device) for t in first]
    replacement = [ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT) for t in second]
    expected = reference(tensors)
    expected_replay = reference([ttnn.to_device(t, device) for t in replacement])
    compare(native(tensors), expected)
    with recorded_call(device, native, tensors) as (trace, outputs):
        for src, dst in zip(replacement, tensors, strict=True):
            ttnn.copy_host_to_device_tensor(src, dst)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        compare(outputs, expected_replay)


    x, h, pre, comb = tensors
    with expect_error(RuntimeError, "BF16 32x32 tiles"):
        ops.mhc_post_mix(x, ttnn.typecast(h, ttnn.float32), pre, comb)
    with expect_error(RuntimeError, "FP32 32x32 tiles"):
        ops.mhc_post_mix(ttnn.typecast(x, ttnn.float32), h, pre, comb)
    transposed = upload(first[0], device, tile=ttnn.Tile([32, 32], transpose_tile=True))
    with expect_error(RuntimeError, "BF16 32x32 tiles"):
        ops.mhc_pre_mix(transposed, pre)


_INVALID_INPUTS = [
    "host_stream",
    "freed_stream",
    "rank",
    "batch",
    "stream_width",
    "zero_rows",
    "zero_width",
    "host_coefficient",
    "freed_coefficient",
    "coefficient_width",
    "padding",
    "dtype",
    "layout",
    "tile",
    "placement",
]


def check_invalid(device, expect_error, mode, case):
    x = torch.ones(1, 1, 32, 128)
    coeff = torch.ones(1, 1, 32, 4)
    args = [upload(x, device), upload(coeff, device)]
    if mode == "post":
        args = [args[0], upload(x[..., :32], device), args[1], upload(x[..., :16], device)]
    op = ops.mhc_pre_mix if mode == "pre" else ops.mhc_post_mix
    ci = 1 if mode == "pre" else 2

    def freed(value):
        op(*args)  # Prime the same program signature first.
        t = upload(value, device)
        ttnn.deallocate(t)
        return t

    def extra_padding():
        raw = upload(torch.ones(1, 1, 32, 64), device)
        tensor = ttnn.reshape(raw, ttnn.Shape([1, 1, 32, 4]), padded_shape=ttnn.Shape([1, 1, 32, 64]))
        assert tuple(tensor.padded_shape) == (1, 1, 32, 64)
        return tensor

    cases = {
        "host_stream": (0, lambda: ttnn.from_torch(x), "allocated on device"),
        "freed_stream": (0, lambda: freed(x), "allocated on device"),
        "rank": (0, lambda: upload(x.flatten(), device), "streams must be"),
        "batch": (0, lambda: upload(x.repeat(2, 1, 1, 1), device), "streams must be"),
        "stream_width": (0, lambda: upload(x[..., :64], device), "four tile-aligned streams"),
        "zero_rows": (0, lambda: upload(x[:, :, :0], device), "nonempty rows"),
        "zero_width": (0, lambda: upload(x[..., :0], device), "four tile-aligned streams"),
        "host_coefficient": (ci, lambda: ttnn.from_torch(coeff), "device tensors as inputs"),
        "freed_coefficient": (ci, lambda: freed(coeff), "Input Tensor is not allocated"),
        "coefficient_width": (ci, lambda: upload(coeff[..., :3], device), "standard padding"),
        "padding": (ci, extra_padding, "standard padding"),
        "dtype": (ci, lambda: upload(coeff.bfloat16(), device), "FP32 32x32 tiles"),
        "layout": (ci, lambda: ttnn.from_torch(coeff, device=device), "FP32 32x32 tiles"),
        "tile": (ci, lambda: upload(coeff, device, tile=ttnn.Tile([16, 32])), "FP32 32x32 tiles"),
        "sublayer_width": (1, lambda: args[ci], "standard padding"),
        "comb_width": (3, lambda: args[ci], "standard padding"),
        "placement": (ci, lambda: upload(coeff, device, memory_config=ttnn.L1_MEMORY_CONFIG), "interleaved DRAM"),
    }
    index, make_invalid, message = cases[case]
    args[index] = make_invalid()
    with expect_error(RuntimeError, message):
        op(*args)


@pytest.mark.parametrize("case", _INVALID_INPUTS)
def test_mhc_pre_mix_rejects_invalid_input(device, expect_error, case):
    check_invalid(device, expect_error, "pre", case)


@pytest.mark.parametrize("case", [*_INVALID_INPUTS, "sublayer_width", "comb_width"])
def test_mhc_post_mix_rejects_invalid_input(device, expect_error, case):
    check_invalid(device, expect_error, "post", case)


def check_mix_determinism(device, mode):
    rng = torch.Generator().manual_seed(1)
    widths = (20480, 4) if mode == "pre" else (20480, 5120, 4, 16)
    tensors = [upload(torch.randn(1, 1, 160, width, generator=rng), device) for width in widths]
    op = ops.mhc_pre_mix if mode == "pre" else ops.mhc_post_mix

    def step():
        return op(*tensors)

    # The shared checker copies each traced output into a preallocated buffer after replay.
    # Compile that copy before capture so its persistent program cache cannot occupy trace scratch.
    warm = step()
    ttnn.copy(warm, ttnn.empty_like(warm))
    assert check_determinism(device, step, lambda: TracedStep(device, step)) is None


def test_mhc_pre_mix_is_deterministic(device):
    check_mix_determinism(device, "pre")


def test_mhc_post_mix_is_deterministic(device):
    check_mix_determinism(device, "post")
