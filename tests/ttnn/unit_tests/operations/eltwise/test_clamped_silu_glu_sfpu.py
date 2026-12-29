# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Standalone device test for the fused clamped_silu_glu binary SFPU op (api/compute/clamped_silu_glu.h).

Drives the op through ttnn.generic_op with a minimal binary test kernel, reaching both
dst-accumulator modes, and compares against the torch reference:

    gate_c = min(gate, limit)
    up_c   = clamp(up, -limit, limit)
    result = gate_c * sigmoid(gate_c) * up_c

This is DeepSeek-V4's routed-expert activation.
"""

import pytest
import torch
import ttnn
from loguru import logger

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_with_ulp
from tt_py_test_utils_common.utility_functions import is_blackhole

LIMIT = 10.0  # DeepSeek-V4 swiglu_limit, baked as ClampedSiluGluConfigDsV4
TILE_ELEMS = 32 * 32

# (ttnn dtype, tile page bytes). bfp8_b: 1 mantissa byte/datum + 1 shared exp byte / 16.
IN_DTYPES = {
    "bf16": (ttnn.bfloat16, TILE_ELEMS * 2),
    "bfp8_b": (ttnn.bfloat8_b, TILE_ELEMS + TILE_ELEMS // 16),
}
OUT_PAGE_BYTES = TILE_ELEMS * 2  # the output CB is bf16

# The op always packs bf16, so the bf16 arm is gated in ULP (measured worst case: 0.52). The bar also
# catches an init that leaves vConstFloatPrgm0 or vConstFloatPrgm1 unrepaired. Prgm0 unrepaired: 480 ULP in
# bf16 dst. Prgm1 unrepaired: over 1e13 ULP in bf16 and fp32 dst.
BF16_ULP = 2
OFF_BY_ONE_RATE = 0.02  # share of lanes that may differ from the correctly rounded bf16 value (bf16 Dest arm)
SMALLEST_NORMAL = 2.0**-126
# The kernel's relative error is below 2^-13, so a product this close to the smallest normal float may go either way.
FLUSH_EDGE_BAND = 2.0**-12
BF16_PCC = 0.999
BFP8_PCC = 0.99


def clamped_silu_glu_reference(gate, up):
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    gate_c = torch.clamp(g, max=LIMIT)
    up_c = torch.clamp(u, min=-LIMIT, max=LIMIT)
    return gate_c * torch.sigmoid(gate_c) * up_c


def _coverage_inputs(num_tiles, seed=0):
    """Sweeps that force the gate's upper clamp and BOTH of the up clamp's tails, plus the
    SiLU tail on the unclamped side, shuffled so every tile spans the range. gate and up are
    permuted independently over different endpoints so they do not correlate.
    """
    n = num_tiles * TILE_ELEMS
    torch.manual_seed(seed)
    gate = torch.cat([torch.linspace(-3 * LIMIT, 3 * LIMIT, n // 2), torch.randn(n - n // 2) * LIMIT])
    up = torch.cat([torch.linspace(-2 * LIMIT, 4 * LIMIT, n // 2), torch.randn(n - n // 2) * LIMIT])
    return gate[torch.randperm(n)].to(torch.bfloat16), up[torch.randperm(n)].to(torch.bfloat16)


def _run(device, gate_t, up_t, in_dtype, page_bytes, fp32_dest, dst_gate=0, dst_up=1, dst_out=0):
    num_tiles = gate_t.numel() // TILE_ELEMS
    shape = [1, num_tiles, 32, 32]

    gate = ttnn.from_torch(
        gate_t.reshape(shape),
        dtype=in_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    up = ttnn.from_torch(
        up_t.reshape(shape),
        dtype=in_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )

    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    cb_gate, cb_up, cb_out = 0, 1, 16

    def cb(idx, fmt, page):
        return ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    cbs = [
        cb(cb_gate, in_dtype, page_bytes),
        cb(cb_up, in_dtype, page_bytes),
        cb(cb_out, ttnn.bfloat16, OUT_PAGE_BYTES),
    ]

    reader_rt = ttnn.RuntimeArgs()
    reader_rt[0][0] = [gate.buffer_address(), up.buffer_address(), num_tiles, 0]
    writer_rt = ttnn.RuntimeArgs()
    writer_rt[0][0] = [output.buffer_address(), num_tiles, 0]

    reader_cta = (
        ttnn.TensorAccessorArgs(gate).get_compile_time_args() + ttnn.TensorAccessorArgs(up).get_compile_time_args()
    )
    writer_cta = [cb_out] + ttnn.TensorAccessorArgs(output).get_compile_time_args()

    kernels = [
        # Generic two-tensor reader (gate -> c_0, up -> c_1); only its name says situ_glu.
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp",
            core_ranges=core,
            compile_time_args=reader_cta,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
            core_ranges=core,
            compile_time_args=writer_cta,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/compute/clamped_silu_glu.cpp",
            core_ranges=core,
            compile_time_args=[num_tiles, dst_gate, dst_up, dst_out],
            runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest),
        ),
    ]

    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    out = ttnn.generic_op([gate, up, output], program)
    return ttnn.to_torch(out).reshape(gate_t.shape)


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for Blackhole only")
@pytest.mark.parametrize("up_value", [1.0, LIMIT], ids=["up_1", "up_limit"])
@pytest.mark.parametrize("fp32_dest", [False, True], ids=["bf16_dst", "fp32_dst"])
def test_clamped_silu_glu_below_sigmoid_underflow(device, fp32_dest, up_value):
    """gate in [-91.5, -87.5]: sigmoid(gate) is below the smallest normal float, but silu(gate) is still a normal
    float. The reference is silu(gate) * up in float64, rounded to bf16. The result must not flush to 0 there."""
    page_bytes = IN_DTYPES["bf16"][1]
    gate_values = torch.arange(-91.5, -87.4, 0.5).to(torch.bfloat16)  # the 9 bf16 values in the window
    gate_t = gate_values.repeat(TILE_ELEMS // gate_values.numel() + 1)[:TILE_ELEMS]
    up_t = torch.full((TILE_ELEMS,), up_value, dtype=torch.bfloat16)

    actual = _run(device, gate_t, up_t, ttnn.bfloat16, page_bytes, fp32_dest)

    g64 = gate_t.to(torch.float64)
    reference = (g64 / (1.0 + torch.exp(-g64)) * up_value).to(torch.bfloat16)
    assert (actual != 0).all(), "clamped_silu_glu flushed a normal result to 0 for gate in [-91.5, -87.5]"
    assert_with_ulp(expected_result=reference, actual_result=actual, ulp_threshold=BF16_ULP)


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for Blackhole only")
@pytest.mark.parametrize("fp32_dest", [False, True], ids=["bf16_dst", "fp32_dst"])
def test_clamped_silu_glu_below_silu_underflow(device, fp32_dest):
    """gate in [-94.0, -92.0] with up = LIMIT: silu(gate) is below the smallest normal float, but silu(gate) * up
    is still normal (down to gate = -94.18). The reference is silu(gate) * up in float64, rounded to bf16. The
    result must not flush to 0 there."""
    page_bytes = IN_DTYPES["bf16"][1]
    gate_values = torch.arange(-94.0, -91.9, 0.5).to(torch.bfloat16)  # the 5 bf16 values in the window
    gate_t = gate_values.repeat(TILE_ELEMS // gate_values.numel() + 1)[:TILE_ELEMS]
    up_t = torch.full((TILE_ELEMS,), LIMIT, dtype=torch.bfloat16)

    actual = _run(device, gate_t, up_t, ttnn.bfloat16, page_bytes, fp32_dest)

    g64 = gate_t.to(torch.float64)
    reference = (g64 / (1.0 + torch.exp(-g64)) * LIMIT).to(torch.bfloat16)
    assert (actual != 0).all(), "clamped_silu_glu flushed a normal result to 0 for gate in [-94.0, -92.0]"
    assert_with_ulp(expected_result=reference, actual_result=actual, ulp_threshold=BF16_ULP)


def _check_flush_edge(actual, gate_t, up_t):
    """The result is 0 exactly where silu(gate) * up is subnormal. A product within FLUSH_EDGE_BAND of the
    smallest normal float may go either way."""
    g64 = gate_t.to(torch.float64)
    exact = g64 / (1.0 + torch.exp(-g64)) * up_t.to(torch.float64)
    magnitude = exact.abs()
    normal = magnitude >= SMALLEST_NORMAL * (1 + FLUSH_EDGE_BAND)
    flushed = magnitude < SMALLEST_NORMAL * (1 - FLUSH_EDGE_BAND)
    assert normal.any() and flushed.any(), "the lanes must lie on both sides of the edge"

    logger.debug(f"{int(normal.sum())} normal lanes, {int(flushed.sum())} flushed lanes")
    assert (actual[normal] != 0).all(), "clamped_silu_glu flushed a normal product to 0"
    assert (actual[flushed] == 0).all(), "clamped_silu_glu returned non-zero for a product below the smallest normal"
    assert_with_ulp(
        expected_result=exact[normal].to(torch.bfloat16), actual_result=actual[normal], ulp_threshold=BF16_ULP
    )


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for Blackhole only")
@pytest.mark.parametrize("fp32_dest", [False, True], ids=["bf16_dst", "fp32_dst"])
def test_clamped_silu_glu_flush_edge_negative_gate(device, fp32_dest):
    """Every bf16 gate in [-96, -90] with up in {1, 2, 4, 8, 10, -10}. The edge between a normal and a flushed
    product is at gate = -91.86 for up = 1 and at gate = -94.18 for up = 10."""
    gates = _bf16_values(90.0, 96.5)
    gates = gates[gates < 0]
    ups = torch.tensor([1.0, 2.0, 4.0, 8.0, LIMIT, -LIMIT], dtype=torch.bfloat16)
    pairs = torch.cartesian_prod(gates.to(torch.float32), ups.to(torch.float32)).to(torch.bfloat16)
    lanes = pairs.repeat(TILE_ELEMS // pairs.shape[0] + 1, 1)[:TILE_ELEMS]
    gate_t, up_t = lanes[:, 0].contiguous(), lanes[:, 1].contiguous()

    actual = _run(device, gate_t, up_t, ttnn.bfloat16, IN_DTYPES["bf16"][1], fp32_dest)
    _check_flush_edge(actual, gate_t, up_t)


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for Blackhole only")
def test_clamped_silu_glu_flush_edge_tiny_gate(device):
    """Gate near the smallest normal float, where silu(gate) = gate / 2 is subnormal for 2^-126 <= |gate| < 2^-125
    but silu(gate) * up is normal for up >= 2. bf16 Dest only: fp32 Dest adds 2^-127 to a bf16 input this small
    before the kernel runs."""
    exponents = range(-126, -121)
    magnitudes = torch.tensor([m * 2.0**e for e in exponents for m in (1.0, 1.5)], dtype=torch.float32)
    gates = torch.cat([magnitudes, -magnitudes]).to(torch.bfloat16)
    ups = torch.tensor([1.0, 2.0, 4.0, LIMIT, -LIMIT], dtype=torch.bfloat16)
    pairs = torch.cartesian_prod(gates.to(torch.float32), ups.to(torch.float32)).to(torch.bfloat16)
    lanes = pairs.repeat(TILE_ELEMS // pairs.shape[0] + 1, 1)[:TILE_ELEMS]
    gate_t, up_t = lanes[:, 0].contiguous(), lanes[:, 1].contiguous()

    actual = _run(device, gate_t, up_t, ttnn.bfloat16, IN_DTYPES["bf16"][1], fp32_dest=False)
    _check_flush_edge(actual, gate_t, up_t)


def _bf16_values(low, high):
    """Every bf16 value with low <= |x| < high."""
    patterns = torch.arange(2**16, dtype=torch.int32)
    patterns = torch.where(patterns >= 2**15, patterns - 2**16, patterns).to(torch.int16)
    values = patterns.view(torch.bfloat16)
    magnitude = values.to(torch.float32).abs()
    return values[(magnitude >= low) & (magnitude < high)]


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for BH only")
@pytest.mark.parametrize("up_value", [1.0, LIMIT], ids=["up_1", "up_limit"])
@pytest.mark.parametrize("fp32_dest", [False, True], ids=["bf16_dst", "fp32_dst"])
def test_clamped_silu_glu_dst_rounding(device, fp32_dest, up_value):
    """For every bf16 gate with 2^-12 <= |gate| < 16, the result must be the correctly rounded value or its
    neighbour, and at most OFF_BY_ONE_RATE of the lanes may be the neighbour. In fp32 Dest with up = 1, gate = 5.9375
    and gate = 2^-7 come out one ULP off."""
    gate_t = _bf16_values(2.0**-12, 16.0)
    assert gate_t.numel() == 4 * TILE_ELEMS
    up_t = torch.full_like(gate_t, up_value)

    actual = _run(device, gate_t, up_t, ttnn.bfloat16, IN_DTYPES["bf16"][1], fp32_dest)

    gate_c = gate_t.to(torch.float64).clamp(max=LIMIT)
    reference = (gate_c / (1.0 + torch.exp(-gate_c)) * up_value).to(torch.bfloat16)
    assert_with_ulp(expected_result=reference, actual_result=actual, ulp_threshold=1)
    off_by_one = int((actual != reference).sum())
    logger.debug(f"fp32_dest={fp32_dest} up={up_value}: {off_by_one} of {gate_t.numel()} lanes are one ULP off")
    assert off_by_one <= OFF_BY_ONE_RATE * gate_t.numel(), (
        f"{off_by_one} of {gate_t.numel()} lanes are one ULP off the correctly rounded bf16 value, "
        f"the bound is {OFF_BY_ONE_RATE:.0%}"
    )


@pytest.mark.skipif(not is_blackhole(), reason="clamped_silu_glu SFPU op is implemented for Blackhole only")
@pytest.mark.parametrize("in_name", list(IN_DTYPES), ids=list(IN_DTYPES))
@pytest.mark.parametrize("fp32_dest", [False, True], ids=["bf16_dst", "fp32_dst"])
# (gate, up, out) dst placements; "production" mirrors the fused call BINARY_ACT_TILE(j, c + j, j).
# Every index stays under 4: fp32 dest accumulate holds only 4 dst tiles, and both modes run here.
@pytest.mark.parametrize(
    "dst_gate, dst_up, dst_out",
    [
        pytest.param(0, 1, 0, id="out_aliases_gate"),
        pytest.param(0, 1, 2, id="out_separate"),
        pytest.param(1, 3, 1, id="production"),
    ],
)
def test_clamped_silu_glu_sfpu(device, in_name, fp32_dest, dst_gate, dst_up, dst_out):
    in_dtype, page_bytes = IN_DTYPES[in_name]
    num_tiles = 8
    gate_t, up_t = _coverage_inputs(num_tiles)

    golden = clamped_silu_glu_reference(gate_t, up_t)
    actual = _run(device, gate_t, up_t, in_dtype, page_bytes, fp32_dest, dst_gate, dst_up, dst_out)

    is_bfp8 = in_name == "bfp8_b"
    # |gate_c * sigmoid(gate_c)| <= limit and |up_c| <= limit -> |result| <= their product.
    bound = LIMIT * LIMIT * (1.0 + (5e-2 if is_bfp8 else 2**-8))
    assert actual.to(torch.float32).abs().max().item() <= bound

    g = golden.to(torch.float32)
    a = actual.to(torch.float32)
    logger.debug(f"{in_name} fp32_dst={fp32_dest}: max abs err {(a - g).abs().max().item():.4e}")

    if is_bfp8:
        # bfp8_b inputs quantize before the op runs, so the output carries hundreds of bf16 ULP
        # no matter how accurate the SFPU is; ULP only says something about the bf16 arm.
        assert_with_pcc(g, a, pcc=BFP8_PCC)
    else:
        assert_with_ulp(expected_result=golden, actual_result=actual, ulp_threshold=BF16_ULP)
        assert_with_pcc(g, a, pcc=BF16_PCC)
