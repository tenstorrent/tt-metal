# SPDX-FileCopyrightText: © 2023-24 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import struct

import pytest
import torch
import ttnn

from tests.ttnn.python_api_testing.sweep_tests.ttnn_pytorch_ops import eltwise_typecast
from tests.ttnn.python_api_testing.typecast_test_helpers import (
    assert_integer_typecast_equal,
    make_typecast_test_input,
    narrow_to_8bit,
    typecast_test_input_bounds,
    uses_exact_integer_typecast_check,
)
from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal

mem_configs = [
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.L1_MEMORY_CONFIG,
]

TILE_HEIGHT = 32
TILE_WIDTH = 32

cpu_layout = ttnn.Layout.ROW_MAJOR
npu_layout = ttnn.Layout.TILE


def _make_fp32_to_int32_input(shape):
    in_low, in_high = typecast_test_input_bounds(ttnn.float32, ttnn.int32)
    return make_typecast_test_input(shape, torch.float32, in_low, in_high)


@pytest.mark.parametrize("num_tiles", [1, 128])
@pytest.mark.parametrize("memory_config", mem_configs)
def test_typecast_uint32_to_fp32_rounding(device, num_tiles, memory_config):
    generator = torch.Generator().manual_seed(52787)
    values = torch.randint(0, 2**32, (num_tiles * 1024,), dtype=torch.int64, generator=generator)
    # Include every uint32 binade requiring rounding, both midpoint parities,
    # and the 23-bit split boundaries used by the conversion kernel.
    boundaries = [0, 1, 2**32 - 1, 2164260993]
    for exponent in range(24, 32):
        ulp = 1 << (exponent - 23)
        for offset in (0, ulp, 1 << 23):
            midpoint = (1 << exponent) + offset + ulp // 2
            boundaries.extend((midpoint - 1, midpoint, midpoint + 1))
    for high in (1, 2, 127, 128, 255, 256, 510, 511):
        boundaries.extend(((high << 23) - 1, high << 23, (high << 23) + 1))
    values[: len(boundaries)] = torch.tensor(boundaries, dtype=torch.int64)
    expected = values.to(torch.float32).reshape(1, 1, num_tiles * 32, 32)
    # Preserve all 32 input bits, including values above INT32_MAX.
    input_tensor = ttnn.from_torch(
        values.to(torch.uint32).reshape(expected.shape),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    output = ttnn.to_torch(ttnn.typecast(input_tensor, ttnn.float32, memory_config=memory_config))
    # Compare bits: PCC and tolerances would hide one-ULP conversion errors.
    assert torch.equal(output.view(torch.int32), expected.view(torch.int32))


def _bf16_ties(first_exponent, end_exponent):
    # A tie is exactly halfway between two bfloat16 values. In the binade [2**k, 2**(k+1)) the bfloat16 values are
    # 2**(k-7) apart. So the ties are the 128 odd multiples of 2**(k-8) above 2**k.
    return [(1 << k) + (2 * j + 1) * (1 << (k - 8)) for k in range(first_exponent, end_exponent) for j in range(128)]


@pytest.mark.parametrize("memory_config", mem_configs)
@pytest.mark.parametrize(
    "tt_input_dtype, torch_input_dtype, is_signed, end_exponent",
    (
        (ttnn.uint16, torch.int32, False, 16),
        (ttnn.int32, torch.int32, True, 31),
        (ttnn.uint32, torch.int64, False, 32),
    ),
    ids=("uint16", "int32", "uint32"),
)
def test_typecast_int_to_bf16_round_half_to_even(
    device, tt_input_dtype, torch_input_dtype, is_signed, end_exponent, memory_config
):
    # Every exact tie in the dtype range. Torch rounds a tie to the even bfloat16 value. The device used to round
    # it away from zero, which is wrong for half of the ties.
    ties = _bf16_ties(8, end_exponent)
    # Values next to a tie are not ties. They check that only the ties changed. They stay below 2**24, where the
    # conversion to float32 is exact. That way only the last rounding step is tested.
    exact_ties = [v for v in ties if v < 1 << 24]
    neighbours = [v + step for v in exact_ties for step in (-1, 1)]
    generator = torch.Generator().manual_seed(58001)
    random_high = min(1 << 24, 1 << end_exponent)
    random_values = torch.randint(0, random_high, (1024,), dtype=torch.int64, generator=generator).tolist()
    values = ties + neighbours + random_values + list(range(256))
    if is_signed:
        values += [-v for v in values]
    num_tiles = (len(values) + 1023) // 1024
    values += [0] * (num_tiles * 1024 - len(values))

    values = torch.tensor(values, dtype=torch.int64)
    expected = values.to(torch.float32).to(torch.bfloat16).reshape(1, 1, num_tiles * 32, 32)
    input_tensor = ttnn.from_torch(
        values.to(torch_input_dtype).reshape(expected.shape),
        dtype=tt_input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    output = ttnn.to_torch(ttnn.typecast(input_tensor, ttnn.bfloat16, memory_config=memory_config))
    # Compare bits: a tolerance would hide a one-ULP rounding difference.
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "tt_input_dtype, tt_output_dtype, expected",
    [
        (ttnn.int32, ttnn.uint16, (-1000, 80000)),
        (ttnn.uint32, ttnn.uint16, (0, 80000)),
        (ttnn.int32, ttnn.uint32, (-1000, 80000)),
        (ttnn.int32, ttnn.uint8, (-512, 512)),
        (ttnn.uint16, ttnn.uint8, (0, 512)),
        (ttnn.uint32, ttnn.uint8, (0, 512)),
        (ttnn.int32, ttnn.int8, (-256, 256)),
        (ttnn.uint16, ttnn.int8, (0, 256)),
        (ttnn.bfloat16, ttnn.int8, (-256, 256)),
        (ttnn.uint16, ttnn.uint32, (0, 65535)),
        (ttnn.uint16, ttnn.int32, (0, 65535)),
        (ttnn.bfloat16, ttnn.uint8, (-512, 512)),
        (ttnn.bfloat16, ttnn.uint16, (-1000, 80000)),
        (ttnn.bfloat16, ttnn.bfloat16, (0, 100)),
    ],
)
def test_typecast_test_input_bounds(tt_input_dtype, tt_output_dtype, expected):
    assert typecast_test_input_bounds(tt_input_dtype, tt_output_dtype) == expected


def test_typecast_test_input_bounds_unsigned_high_never_exceeds_input_max():
    for tt_output_dtype in (ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8, ttnn.int8):
        low, high = typecast_test_input_bounds(ttnn.uint16, tt_output_dtype)
        assert low == 0
        assert high <= 65535


@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    (
        (torch.bfloat16, ttnn.bfloat16, ttnn.float32),
        (torch.float32, ttnn.float32, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.int32),
        (torch.int, ttnn.int32, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.uint16),
        (torch.int, ttnn.uint16, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.uint32),
        (torch.int, ttnn.uint32, ttnn.bfloat16),
        (torch.float32, ttnn.float32, ttnn.int32),
        (torch.int, ttnn.int32, ttnn.float32),
        (torch.float32, ttnn.float32, ttnn.uint16),
        (torch.int, ttnn.uint16, ttnn.float32),
        (torch.float32, ttnn.float32, ttnn.uint32),
        (torch.int, ttnn.uint32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.int32),
        (torch.int, ttnn.int32, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.uint16),
        (torch.int, ttnn.uint16, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.uint32),
        (torch.int, ttnn.uint32, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.float32),
        (torch.float32, ttnn.float32, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.int32),
        (torch.int, ttnn.int32, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.uint16),
        (torch.int, ttnn.uint16, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.uint32),
        (torch.int, ttnn.uint32, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.float32),
        (torch.float32, ttnn.float32, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b),
        (torch.int, ttnn.uint16, ttnn.uint32),
        (torch.int, ttnn.uint16, ttnn.int32),
        (torch.int, ttnn.int32, ttnn.uint16),
        (torch.int, ttnn.uint32, ttnn.uint16),
        (torch.bfloat16, ttnn.bfloat16, ttnn.uint8),
        (torch.float32, ttnn.float32, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.float32),
        (torch.int, ttnn.int32, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.int32),
        (torch.int, ttnn.uint16, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.uint16),
        (torch.int, ttnn.uint32, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.uint32),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.uint8),
        (torch.uint8, ttnn.uint8, ttnn.bfloat4_b),
        (torch.bfloat16, ttnn.bfloat16, ttnn.int8),
        (torch.float32, ttnn.float32, ttnn.int8),
        (torch.int, ttnn.int32, ttnn.int8),
        (torch.int, ttnn.uint16, ttnn.int8),
        (torch.int, ttnn.uint32, ttnn.int8),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.int8),
        (torch.int8, ttnn.int8, ttnn.bfloat8_b),
        (torch.bfloat16, ttnn.bfloat4_b, ttnn.int8),
        (torch.int8, ttnn.int8, ttnn.bfloat4_b),
        (torch.uint8, ttnn.uint8, ttnn.int8),
        # uint8 -> bfloat16 and int8 -> {bfloat16, float32, int32, uint32, uint16, uint8} are covered
        # bit-exactly over every input value by test_typecast_8bit_exhaustive.
    ),
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        [[1, 1, 32, 32]],  # Single core
        [[1, 1, 320, 320]],  # multi core
    ],
)
# Each memory config is exercised on both the reader and the writer side.
@pytest.mark.parametrize(
    "input_mem_config, dst_mem_config",
    [
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    ],
)
class TestTypecast:
    def test_run_eltwise_typecast_op(
        self,
        tt_output_dtype,
        pt_input_dtype,
        tt_input_dtype,
        input_shapes,
        input_mem_config,
        dst_mem_config,
        device,
        function_level_defaults,
    ):
        in_low, in_high = typecast_test_input_bounds(tt_input_dtype, tt_output_dtype)
        shape = input_shapes[0]
        torch_input = make_typecast_test_input(shape, pt_input_dtype, in_low, in_high)

        tt_input = ttnn.from_torch(
            torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=input_mem_config
        )
        tt_output = ttnn.typecast(tt_input, tt_input_dtype, tt_output_dtype, memory_config=dst_mem_config)
        torch_output = ttnn.to_torch(tt_output)

        torch_golden = eltwise_typecast(torch_input, tt_input_dtype=tt_input_dtype, tt_output_dtype=tt_output_dtype)

        if tt_output_dtype in (ttnn.float32, ttnn.bfloat16):
            assert_equal(torch_golden, torch_output)
        elif uses_exact_integer_typecast_check(tt_input_dtype, tt_output_dtype):
            assert_integer_typecast_equal(torch_golden, torch_output)
        else:
            pcc = 0.98 if tt_input_dtype == ttnn.bfloat4_b or tt_output_dtype == ttnn.bfloat4_b else 0.99
            assert_with_pcc(torch_golden, torch_output, pcc=pcc)


@pytest.mark.parametrize("tt_output_dtype", [ttnn.uint8, ttnn.int8, ttnn.uint16, ttnn.uint32, ttnn.int32])
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
    ],
)
def test_typecast_zero_fp_to_int(device, pt_input_dtype, tt_input_dtype, tt_output_dtype):
    """Regression: fp32/bf16 zero must typecast to integer 0 for all int output types.

    SFPEXEXP has a hardware quirk for zero/subnormal inputs: biased_exp=0
    returns an incorrect unbiased value, causing naive kernels to produce
    incorrect results (e.g. 2 for fp32->uint8) for 0.0 inputs.  The random
    inputs in test_run_eltwise_typecast_op are vanishingly unlikely to include
    exact zero, so this dedicated test ensures the corner case is always covered
    across all supported integer output types.
    """
    shape = [1, 1, 32, 32]
    torch_input = torch.zeros(shape, dtype=pt_input_dtype)

    tt_input = ttnn.from_torch(torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.typecast(tt_input, tt_input_dtype, tt_output_dtype)
    result = ttnn.to_torch(tt_output)

    assert torch.all(result == 0), f"0.0 -> {tt_output_dtype} produced non-zero values: {result.unique().tolist()}"


@pytest.mark.parametrize(
    "tt_output_dtype, torch_output_dtype", [(ttnn.int32, torch.int32), (ttnn.uint32, torch.uint32)]
)
@pytest.mark.parametrize("tt_input_dtype", [ttnn.float32, ttnn.bfloat16])
def test_typecast_fp_to_int_saturates_out_of_range(device, tt_input_dtype, tt_output_dtype, torch_output_dtype):
    """Regression for #55933: out-of-range floats saturate to the output limit of their own sign.

    calculate_typecast_fp32_to_int32 loads INT32_MIN as the saturation constant for every
    overflowing lane and only negates negative inputs, so positive overflow used to come
    out as INT32_MIN. The random inputs in test_run_eltwise_typecast_op stay below 80000, so
    this test covers both overflow directions and the values either side of each boundary,
    including the upper half of the uint32 range (#61736). NaN is left out: it saturates by
    its sign bit like +-inf, but torch's NaN conversion is platform-dependent.
    """
    values = [
        # int32 positive overflow starting at the first float32 at 2^31; in range for uint32
        2.0**31,
        1.25 * 2.0**31,
        3e9,
        4294901760.0,
        # largest float32 below 2^32, then uint32 positive overflow
        4294967040.0,
        2.0**32,
        1e38,
        float("inf"),
        # negative overflow, starting at the first float32 below -2^31
        -2147483904.0,
        -3e9,
        -1e38,
        float("-inf"),
        # in range, including the largest float32 below 2^31 and -2^31 itself
        2147483520.0,
        -(2.0**31),
        2.0**30,
        -(2.0**30),
        65536.0,
        -65536.0,
        1.0,
        -1.0,
        0.0,
    ]
    torch_input = torch.tensor([values], dtype=torch.float32)
    tt_input = ttnn.from_torch(torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    # Expected values come from what the device holds, because bfloat16 packing rounds some inputs.
    held = ttnn.to_torch(tt_input).to(torch.float64)
    output_info = torch.iinfo(torch_output_dtype)
    expected = held.trunc().clamp(output_info.min, output_info.max).to(torch.int64)

    tt_output = ttnn.typecast(tt_input, tt_input_dtype, tt_output_dtype)
    assert tt_output.dtype == tt_output_dtype
    # Compared in int64 so a mis-saturated lane reports its real distance instead of a 32-bit wrap.
    assert_equal(expected, ttnn.to_torch(tt_output).to(torch.int64))


@pytest.mark.skip("Issue #17237: Does not work with new mantissa rounding")
def test_typecast_bf16_to_bfp8_b(device):
    torch.manual_seed(0)
    shape = [32, 32]

    # bf16 --> bfp8_b by cpu.
    torch_bf16 = torch.randn(shape, dtype=torch.bfloat16)
    bfp8_b_by_cpu = ttnn.Tensor(torch_bf16, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b_by_cpu.to(cpu_layout).to_torch()

    # bf16 --> bfp8_b by npu
    tt_bf16 = ttnn.Tensor(torch_bf16, ttnn.bfloat16).to(npu_layout).to(device)
    bfp8_b_by_npu = ttnn.typecast(tt_bf16, ttnn.bfloat8_b)
    npu_version = bfp8_b_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    # print(cpu_version[0, 0:16])
    # print(npu_version[0, 0:16])
    assert passed


def print_mismatches(cpu, npu, num_max_print):
    different_indices = (cpu != npu).nonzero(as_tuple=True)
    count = 0
    for idx in zip(*different_indices):
        count = count + 1
        print(f"idx={idx} cpu={cpu[idx]} npu={npu[idx]}")
        if count > num_max_print:
            break


@pytest.mark.skip("Issue #17237: Does not work with new mantissa rounding")
@pytest.mark.parametrize("seed", [0, 2, 4, 6, 8])
@pytest.mark.parametrize("scale", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("bias", [0, 1, 2, 4, 8, 16, 32, 64, 128])
def test_typecast_bf16_to_bfp8_b_various_input(seed, scale, bias, device):
    torch.manual_seed(seed)
    shape = [1024, 1024]

    bias = bias
    low = bias - scale
    high = bias + scale
    torch_bf16 = random_tensor = torch.empty(shape).uniform_(low, high).to(torch.bfloat16)

    random_signs = torch.randint(0, 2, shape) * 2 - 1
    torch_bf16 = torch_bf16 * random_signs

    # bf16 --> bfp8_b by cpu.
    bfp8_b_by_cpu = ttnn.Tensor(torch_bf16, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b_by_cpu.to(cpu_layout).to_torch()

    # bf16 --> bfp8_b by npu
    tt_bf16 = ttnn.Tensor(torch_bf16, ttnn.bfloat16).to(npu_layout).to(device)
    bfp8_b_by_npu = ttnn.typecast(tt_bf16, ttnn.bfloat8_b)
    npu_version = bfp8_b_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    if not passed:
        print_mismatches(cpu_version, npu_version, 16)
    assert passed


@pytest.mark.skip("Issue #17237: Does not work with new mantissa rounding")
@pytest.mark.parametrize("seed", [0])
@pytest.mark.parametrize("scale", [4])
@pytest.mark.parametrize("bias", [2])
# NaN becomes -Inf when converted to bfloat8_b format, skip testing
@pytest.mark.parametrize("insert_inf, insert_nan", [[True, False]])  # , [False, True], [True, True]])
def test_typecast_bf16_to_bfp8_b_with_inf_nan(seed, scale, bias, insert_inf, insert_nan, device):
    torch.manual_seed(seed)
    shape = [1024, 1024]

    bias = bias
    low = bias - scale
    high = bias + scale

    torch_bf16 = random_tensor = torch.empty(shape).uniform_(low, high).to(torch.bfloat16)
    if insert_inf:
        num_inf = torch_bf16.numel() // 8  # 16 elements are pcked into
        inf_indices = torch.randint(0, torch_bf16.numel(), (num_inf,))
        torch_bf16.view(-1)[inf_indices] = float("inf")
    if insert_nan:
        num_nan = torch_bf16.numel() // 8
        nan_indices = torch.randint(0, torch_bf16.numel(), (num_nan,))
        torch_bf16.view(-1)[nan_indices] = float("nan")
    random_signs = torch.randint(0, 2, shape) * 2 - 1
    torch_bf16 = torch_bf16 * random_signs

    # bf16 --> bfp8_b by cpu.
    bfp8_b_by_cpu = ttnn.Tensor(torch_bf16, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b_by_cpu.to(cpu_layout).to_torch()

    # bf16 --> bfp8_b by npu
    tt_bf16 = ttnn.Tensor(torch_bf16, ttnn.bfloat16).to(npu_layout).to(device)
    bfp8_b_by_npu = ttnn.typecast(tt_bf16, ttnn.bfloat8_b)
    npu_version = bfp8_b_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    if not passed:
        print_mismatches(cpu_version, npu_version, 16)
    assert passed


def test_typecast_bfp8_b_to_bf16(device):
    torch.manual_seed(0)
    shape = [1024, 1024]

    # bfp8_b --> bf16 by cpu.
    torch_bf16 = torch.randn(shape, dtype=torch.bfloat16)
    bfp8_b = ttnn.Tensor(torch_bf16, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b.to(cpu_layout).to_torch()

    # bfp8_b --> bf16 by npu.
    bf16_by_npu = ttnn.typecast(bfp8_b.to(device), ttnn.bfloat16)
    npu_version = bf16_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    # print(cpu_version[0, 0:16])
    # print(npu_version[0, 0:16])
    assert passed


def test_typecast_fp32_to_bfp8_b(device):
    torch.manual_seed(0)
    shape = [32, 32]

    # fp32 --> bfp8_b by cpu.
    torch_fp32 = torch.randn(shape, dtype=torch.float32)
    bfp8_b_by_cpu = ttnn.Tensor(torch_fp32, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b_by_cpu.to(cpu_layout).to_torch()

    # fp32 --> bfp8_b by npu
    tt_fp32 = ttnn.Tensor(torch_fp32, ttnn.float32).to(npu_layout).to(device)
    bfp8_b_by_npu = ttnn.typecast(tt_fp32, ttnn.bfloat8_b)
    npu_version = bfp8_b_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    # print(cpu_version[0, 0:16])
    # print(npu_version[0, 0:16])
    assert passed


def test_typecast_bfp8_b_to_fp32(device):
    torch.manual_seed(0)
    shape = [1024, 1024]

    # bfp8_b --> fp32 by cpu.
    torch_fp32 = torch.randn(shape, dtype=torch.float32)
    bfp8_b = ttnn.Tensor(torch_fp32, ttnn.bfloat8_b).to(npu_layout)
    cpu_version = bfp8_b.to(cpu_layout).to_torch()

    # bfp8_b --> fp32 by npu.
    fp32_by_npu = ttnn.typecast(bfp8_b.to(device), ttnn.float32)
    npu_version = fp32_by_npu.cpu().to(cpu_layout).to_torch()

    passed = torch.equal(cpu_version, npu_version)
    # print(cpu_version[0, 0:16])
    # print(npu_version[0, 0:16])
    assert passed


@pytest.mark.parametrize(
    "shard_layout, core_grid, shard_shape",
    [
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [32, 128],
        ),
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [128, 32],
        ),
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            [64, 64],
        ),
    ],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        (torch.float32, ttnn.float32, ttnn.int32),
        (torch.int8, ttnn.int8, ttnn.uint8),
        (torch.int8, ttnn.int8, ttnn.int32),
        (torch.int8, ttnn.int8, ttnn.bfloat16),
        (torch.float32, ttnn.float32, ttnn.int8),
    ],
)
def test_typecast_legacy_sharded(
    device, shard_layout, core_grid, shard_shape, pt_input_dtype, tt_input_dtype, tt_output_dtype
):
    torch.manual_seed(0)
    shape = [1, 1, 128, 128]

    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(shard_layout, ttnn.BufferType.L1, shard_spec)

    in_low, in_high = typecast_test_input_bounds(tt_input_dtype, tt_output_dtype)
    torch_input = make_typecast_test_input(shape, pt_input_dtype, in_low, in_high)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=tt_output_dtype)
    assert output_tensor.dtype == tt_output_dtype

    result = ttnn.to_torch(output_tensor)
    expected = eltwise_typecast(torch_input, tt_input_dtype=tt_input_dtype, tt_output_dtype=tt_output_dtype)
    if uses_exact_integer_typecast_check(tt_input_dtype, tt_output_dtype):
        assert_integer_typecast_equal(expected, result)
    else:
        assert_equal(expected, result)


@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        (
            [1, 1, 128, 128],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
        ([4, 128, 128], [2, 64, 64], ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})),
        (
            [2, 2, 128, 128],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
        (
            [3, 128, 128],
            [2, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),  # uneven: 3 % 2 != 0
        (
            [5, 4, 160, 160],
            [2, 3, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 2))}),
        ),  # uneven sharding in all dims
    ],
)
@pytest.mark.parametrize(
    "shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "layout",
    [
        ttnn.TILE_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT,
    ],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        (torch.float32, ttnn.float32, ttnn.int32),
        (torch.int8, ttnn.int8, ttnn.int32),
        (torch.float32, ttnn.float32, ttnn.int8),
    ],
)
def test_typecast_nd_sharded_int(
    device,
    tensor_shape,
    nd_shard_shape,
    shard_grid,
    shard_orientation,
    layout,
    pt_input_dtype,
    tt_input_dtype,
    tt_output_dtype,
):
    torch.manual_seed(0)

    nd_shard_spec = ttnn.NdShardSpec(shard_shape=nd_shard_shape, grid=shard_grid, orientation=shard_orientation)
    mem_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    in_low, in_high = typecast_test_input_bounds(tt_input_dtype, tt_output_dtype)
    torch_input = make_typecast_test_input(tensor_shape, pt_input_dtype, in_low, in_high)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=tt_input_dtype, layout=layout, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=tt_output_dtype)
    assert output_tensor.dtype == tt_output_dtype

    result = ttnn.to_torch(output_tensor)
    expected = eltwise_typecast(torch_input, tt_input_dtype=tt_input_dtype, tt_output_dtype=tt_output_dtype)
    assert_integer_typecast_equal(expected, result)


@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.float32),
    ],
)
@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        (
            [1, 1, 128, 128],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
        (
            [4, 128, 128],
            [2, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),
        (
            [3, 128, 128],
            [2, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),  # uneven in dim 0
        (
            [5, 3, 96, 160],
            [3, 2, 64, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ),  # uneven in all dims: 5%3, 3%2, 96%64, 160%96
    ],
)
def test_typecast_nd_sharded_float(
    device, pt_input_dtype, tt_input_dtype, tt_output_dtype, tensor_shape, nd_shard_shape, shard_grid
):
    torch.manual_seed(0)

    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=nd_shard_shape, grid=shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    mem_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=nd_shard_spec)

    torch_input = torch.randn(tensor_shape, dtype=pt_input_dtype)

    input_tensor = ttnn.from_torch(
        torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )

    # Build CPU-side reference: run the same input -> tt_input_dtype -> tt_output_dtype
    cpu_tensor = ttnn.from_torch(torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT)
    cpu_reference = ttnn.to_torch(cpu_tensor)

    output_tensor = ttnn.typecast(input_tensor, dtype=tt_output_dtype)
    assert output_tensor.dtype == tt_output_dtype

    npu_result = ttnn.to_torch(output_tensor)

    # Compare in a common dtype so shapes/dtypes align
    common_dtype = torch.float32
    assert torch.equal(cpu_reference.to(common_dtype), npu_result.to(common_dtype))


# Tests that legacy-sharded inputs violating TypecastShardedProgramFactory preconditions
# fall back to TypecastProgramFactory correctly.
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        # Violates legacy sharded program factory condition: tile_size(input) != tile_size(output)
        # bfloat16 tile = 2048 bytes, float32 tile = 4096 bytes
        (torch.bfloat16, ttnn.bfloat16, ttnn.float32),
        # bfloat16 tile = 2048 bytes, bfp8_b tile = 1088 bytes
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.bfloat16),
        (torch.bfloat16, ttnn.bfloat8_b, ttnn.float32),
    ],
)
@pytest.mark.parametrize(
    "shard_layout, core_grid, shard_shape",
    [
        (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [32, 128],
        ),
        (
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [128, 32],
        ),
        (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            [64, 64],
        ),
    ],
)
def test_typecast_legacy_sharded_tile_size_mismatch(
    device, pt_input_dtype, tt_input_dtype, tt_output_dtype, shard_layout, core_grid, shard_shape
):
    """Violates is_valid_for_sharded_optimized_typecast condition 2: tile_size(input) != tile_size(output)."""
    torch.manual_seed(0)
    shape = [1, 1, 128, 128]

    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(shard_layout, ttnn.BufferType.L1, shard_spec)

    torch_input = torch.randn(shape, dtype=pt_input_dtype)

    cpu_input = ttnn.from_torch(torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT)
    cpu_output = ttnn.typecast(cpu_input, dtype=tt_output_dtype)
    cpu_reference = ttnn.to_torch(cpu_output)

    input_tensor = ttnn.from_torch(
        torch_input, dtype=tt_input_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=tt_output_dtype)
    assert output_tensor.dtype == tt_output_dtype

    npu_result = ttnn.to_torch(output_tensor)
    common_dtype = torch.float32
    assert torch.equal(cpu_reference.to(common_dtype), npu_result.to(common_dtype))


@pytest.mark.parametrize(
    "shard_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ],
)
def test_typecast_legacy_sharded_dram_buffer(device, shard_layout):
    """Violates is_valid_for_sharded_optimized_typecast condition 3: input buffer is in DRAM, not L1."""
    torch.manual_seed(0)
    shape = [1, 1, 128, 128]

    if shard_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
        shard_shape = [32, 128]
    else:
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
        shard_shape = [128, 32]

    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(shard_layout, ttnn.BufferType.DRAM, shard_spec)

    torch_input = _make_fp32_to_int32_input(shape)

    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=ttnn.int32)
    assert output_tensor.dtype == ttnn.int32

    npu_result = ttnn.to_torch(output_tensor)
    expected = eltwise_typecast(torch_input, tt_input_dtype=ttnn.float32, tt_output_dtype=ttnn.int32)
    assert_integer_typecast_equal(expected, npu_result)


def test_typecast_legacy_sharded_shard_size_not_tile_aligned(device):
    """Violates is_valid_for_sharded_optimized_typecast condition 5: shard_size_in_bytes % tile_size != 0.

    Uses ROW_MAJOR WIDTH_SHARDED with shard = [64, 8] and float32 (4 bytes).
    8 * 4 = 32 bytes, which IS a multiple of L1 alignment (16 bytes) — condition 4 satisfied.
    64 * 8 * 4 = 2048 bytes, tile_size(Float32) = 4096 — 2048 % 4096 != 0 — condition 5 violated.
    Uses float32 -> int32 (same tile size) so only condition 5 is violated.
    """
    torch.manual_seed(0)
    shape = [1, 1, 64, 32]

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    shard_shape = [64, 8]  # 4 cores, width 32 / 4 = 8

    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)
    torch_input = _make_fp32_to_int32_input(shape)

    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=ttnn.int32)
    assert output_tensor.dtype == ttnn.int32

    npu_result = ttnn.to_torch(output_tensor)
    expected = eltwise_typecast(torch_input, tt_input_dtype=ttnn.float32, tt_output_dtype=ttnn.int32)
    assert_integer_typecast_equal(expected, npu_result)


@pytest.mark.parametrize(
    "shape, shard_layout, shard_shape",
    [
        # Rows longer than one tile (1056 elements)
        ([1, 1, 8, 2112], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [8, 1056]),
        ([1, 1, 16, 1056], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [8, 1056]),
        # Rows shorter than one tile (64 elements)
        ([1, 1, 8, 128], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [8, 64]),
    ],
    ids=["width_wide", "height_wide", "width_narrow"],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16, ttnn.uint16),
        (torch.float32, ttnn.float32, ttnn.int32),
        (torch.bfloat16, ttnn.bfloat16, ttnn.float32),
    ],
)
def test_typecast_legacy_sharded_row_major_page_not_tile_sized(
    device, shape, shard_layout, shard_shape, pt_input_dtype, tt_input_dtype, tt_output_dtype
):
    """Sharded ROW_MAJOR input whose rows are shorter or longer than one tile."""
    torch.manual_seed(0)

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(shard_layout, ttnn.BufferType.L1, shard_spec)

    in_low, in_high = typecast_test_input_bounds(tt_input_dtype, tt_output_dtype)
    torch_input = make_typecast_test_input(shape, pt_input_dtype, in_low, in_high)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=tt_input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
    )
    output_tensor = ttnn.typecast(input_tensor, dtype=tt_output_dtype)
    assert output_tensor.dtype == tt_output_dtype

    result = ttnn.to_torch(output_tensor)
    expected = eltwise_typecast(torch_input, tt_input_dtype=tt_input_dtype, tt_output_dtype=tt_output_dtype)
    if uses_exact_integer_typecast_check(tt_input_dtype, tt_output_dtype):
        assert_integer_typecast_equal(expected, result)
    else:
        assert_equal(expected, result)


@pytest.mark.parametrize(
    "shape",
    [
        [120, 104],  # width=104, not divisible by 32 (WAN 480p per-device shard)
        [81, 120, 104],
        [3, 81, 120, 104],
        [1, 3, 81, 120, 104],
        [10, 40],  # width=40, not divisible by 32
        [5, 8],  # width=8, less than one tile row
    ],
)
def test_typecast_rm_non_aligned_width(shape, device):
    """ROW_MAJOR bfloat16→uint8 typecast with width not divisible by 32."""
    torch.manual_seed(42)
    in_low, in_high = typecast_test_input_bounds(ttnn.bfloat16, ttnn.uint8)
    torch_input = make_typecast_test_input(shape, torch.bfloat16, in_low, in_high)
    expected = eltwise_typecast(torch_input, tt_input_dtype=ttnn.bfloat16, tt_output_dtype=ttnn.uint8)

    input_tensor = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    result = ttnn.to_torch(ttnn.typecast(input_tensor, ttnn.uint8))
    assert_integer_typecast_equal(expected, result)


def test_typecast_rm_chunked_program_cache(device):
    """Regression: program cache hit on ROW_MAJOR typecast must not hang when num_rows % num_cores != 0."""
    torch.manual_seed(0)

    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    shape = [num_cores + 1, 64]

    in_low, in_high = typecast_test_input_bounds(ttnn.bfloat16, ttnn.uint8)
    torch_input = make_typecast_test_input(shape, torch.bfloat16, in_low, in_high)
    expected = eltwise_typecast(torch_input, tt_input_dtype=ttnn.bfloat16, tt_output_dtype=ttnn.uint8)

    for i in range(2):
        input_tensor = ttnn.from_torch(
            torch_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        output_tensor = ttnn.typecast(input_tensor, ttnn.uint8)
        result = ttnn.to_torch(output_tensor)
        assert_integer_typecast_equal(expected, result)


@pytest.mark.parametrize(
    "shape",
    [
        [16, 16],
        [256],
    ],
)
@pytest.mark.parametrize(
    "layout",
    [
        ttnn.TILE_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT,
    ],
)
@pytest.mark.parametrize(
    "memory_config",
    [
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.L1_MEMORY_CONFIG,
    ],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype, tt_output_dtype",
    [
        (torch.uint8, ttnn.uint8, ttnn.bfloat16),
        (torch.int8, ttnn.int8, ttnn.bfloat16),
        (torch.int8, ttnn.int8, ttnn.float32),
        (torch.int8, ttnn.int8, ttnn.int32),
        (torch.int8, ttnn.int8, ttnn.uint32),
        # int8 is sign-extended before the int32 -> uint16 conversion, which clamps negatives to 0.
        (torch.int8, ttnn.int8, ttnn.uint16),
        # Both dtypes are the same raw byte, so the conversion is a pure reinterpretation.
        (torch.int8, ttnn.int8, ttnn.uint8),
    ],
)
def test_typecast_8bit_exhaustive(
    shape, layout, memory_config, pt_input_dtype, tt_input_dtype, tt_output_dtype, device
):
    """8-bit typecast covering every representable input value.

    All 256 values of either dtype are exactly representable in bfloat16, float32 and the wider
    integer dtypes, so each conversion must be bit-exact.
    """
    low = 0 if pt_input_dtype == torch.uint8 else -128
    torch_input = torch.arange(low, low + 256, dtype=pt_input_dtype).reshape(shape)
    expected = eltwise_typecast(torch_input, tt_input_dtype=tt_input_dtype, tt_output_dtype=tt_output_dtype)

    input_tensor = ttnn.from_torch(
        torch_input,
        dtype=tt_input_dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    result = ttnn.to_torch(ttnn.typecast(input_tensor, tt_output_dtype))

    if uses_exact_integer_typecast_check(tt_input_dtype, tt_output_dtype):
        assert_integer_typecast_equal(expected, result)
    else:
        assert_equal(expected, result)


@pytest.mark.parametrize(
    "layout",
    [
        ttnn.TILE_LAYOUT,
        ttnn.ROW_MAJOR_LAYOUT,
    ],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
        (torch.int32, ttnn.int32),
        (torch.int32, ttnn.uint16),
        (torch.int32, ttnn.uint32),
    ],
)
def test_typecast_to_int8_wraps(layout, pt_input_dtype, tt_input_dtype, device):
    """Narrowing to int8 truncates towards zero and wraps modulo 256, like the uint8 narrowing."""
    if tt_input_dtype in (ttnn.uint16, ttnn.uint32):
        values = torch.arange(0, 512, dtype=torch.float32)
    else:
        values = torch.arange(-608, 608, dtype=torch.float32)
        if pt_input_dtype != torch.int32:
            values = values + 0.7
    torch_input = values.reshape(1, 1, -1, 32).to(pt_input_dtype)

    input_tensor = ttnn.from_torch(torch_input, dtype=tt_input_dtype, layout=layout, device=device)
    result = ttnn.to_torch(ttnn.typecast(input_tensor, ttnn.int8))

    assert_integer_typecast_equal(narrow_to_8bit(torch_input, signed=True), result)


@pytest.mark.parametrize("tt_output_dtype", [ttnn.int32, ttnn.uint16, ttnn.float32, ttnn.bfloat16])
def test_unary_chain_typecast_int8(tt_output_dtype, device):
    torch_input = torch.arange(-128, 128, dtype=torch.int8).reshape(1, 1, -1, 32)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)

    chained = ttnn.unary_chain(
        input_tensor,
        [ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT8.value, tt_output_dtype.value)],
    )

    expected = ttnn.to_torch(ttnn.typecast(input_tensor, tt_output_dtype))
    assert_equal(expected, ttnn.to_torch(chained))


def _bfloat8_b_host_roundtrip(torch_tensor):
    """Quantize on the host, where padding is zero, and come back to torch."""
    host = ttnn.from_torch(torch_tensor, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(host).float()


def _assert_ignores_tile_padding(result, expected, atol):
    """A lane crushed by a poisoned padding block is zero, which no bfloat8_b quantum explains."""
    assert torch.isfinite(result).all(), "a bfloat8_b cast produced non-finite logical lanes"
    torch.testing.assert_close(result, expected, rtol=0.05, atol=atol)


# W=64 is the control: it is tile aligned, has no width padding, and must keep the direct path.
@pytest.mark.parametrize("width", [1, 33, 40, 100, 2 * TILE_WIDTH], ids=lambda width: f"W={width}")
def test_typecast_bfloat8_b_ignores_inf_tile_padding(device, width):
    """A bfloat8_b pack must ignore the input's 16-lane tile padding.

    The last tile column shares each 16-lane block exponent with the width padding, so a stale
    inf there used to crush the real lanes of that block to zero.
    """
    torch.manual_seed(0)
    torch_input = torch.randn(1, 1, TILE_HEIGHT, width, dtype=torch.bfloat16)
    expected = _bfloat8_b_host_roundtrip(torch_input)

    source = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    poisoned = ttnn.fill_implicit_tile_padding(source, float("inf"))
    result = ttnn.to_torch(ttnn.typecast(poisoned, ttnn.bfloat8_b)).float()

    assert torch.equal(torch_input, ttnn.to_torch(poisoned))
    # One bfloat8_b quantum of a bfloat16-magnitude block is well below 0.05.
    _assert_ignores_tile_padding(result, expected, atol=0.05)


@pytest.mark.parametrize("width", [1, 33, 40, 100, 2 * TILE_WIDTH], ids=lambda width: f"W={width}")
def test_typecast_bfloat8_b_ignores_reciprocal_tile_padding(device, width):
    """reciprocal of zeroed padding leaves inf in the padding; the bfloat8_b cast must ignore it.

    Real lanes are powers of two, so both torch and the tile pack represent them exactly. W=64 is
    the aligned control: filling its padding is a no-op, so the reciprocal never sees a zero lane.
    """
    exponents = (torch.arange(width) % 7).to(torch.float32)
    values = torch.pow(2.0, exponents).reshape(1, 1, 1, width).expand(1, 1, TILE_HEIGHT, width).contiguous()
    torch_input = values.to(torch.bfloat16)
    expected = _bfloat8_b_host_roundtrip(torch.reciprocal(torch_input))

    source = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    zeroed = ttnn.fill_implicit_tile_padding(source, 0.0)
    reciprocal = ttnn.reciprocal(zeroed)
    result = ttnn.to_torch(ttnn.typecast(reciprocal, ttnn.bfloat8_b)).float()

    # Every real lane is a power of two, so its reciprocal and both encodings are exact.
    _assert_ignores_tile_padding(result, expected, atol=1e-6)


# float -> uint16 edge cases as (FP32 bits, expected): truncation toward zero, saturating at
# 65535. A bfloat16 source takes the rows whose low 16 bits are zero (exact in bfloat16).
_UINT16_EDGE_CASES = [
    (0x00000000, 0),  # +0.0
    (0x80000000, 0),  # -0.0
    (0x00010000, 0),  # smallest bfloat16 denormal
    (0x007F0000, 0),  # largest bfloat16 denormal
    (0x00800000, 0),  # smallest normal
    (0x80010000, 0),  # negative bfloat16 denormal
    (0x80800000, 0),  # negative smallest normal
    (0x00000001, 0),  # smallest FP32 denormal
    (0x007FFFFF, 0),  # largest FP32 denormal
    (0x33000000, 0),  # 2**-25
    (0x30800000, 0),  # 2**-30
    (0xB3000000, 0),  # -2**-25
    (0xB0800000, 0),  # -2**-30
    (0x3F000000, 0),  # 0.5
    (0x3F400000, 0),  # 0.75
    (0x3F800000, 1),  # 1.0
    (0x3FC00000, 1),  # 1.5
    (0x40200000, 2),  # 2.5
    (0xBF000000, 0),  # -0.5
    (0xBFC00000, 0),  # -1.5
    (0x3F7FFFFE, 0),  # 1 - 2**-23
    (0x3F7FFFFF, 0),  # 1 - 2**-24
    (0x3FFFFFFF, 1),  # 2 - 2**-23
    (0x3F800001, 1),  # 1 + 2**-23
    (0x477F0000, 65280),  # 65280.0, largest bfloat16 below 2**16
    (0x477FFE80, 65534),  # 65534.5
    (0x477FFF00, 65535),  # 65535.0
    (0x477FFF80, 65535),  # 65535.5
    (0x47800000, 65535),  # 65536.0 saturates
    (0x49800000, 65535),  # 2**20 saturates
    (0x4F000000, 65535),  # 2**31 saturates
]


def _uint16_edge_cases(pt_input_dtype):
    """Bit-exact edge-case inputs for pt_input_dtype and their expected uint16 results."""
    cases = _UINT16_EDGE_CASES
    if pt_input_dtype == torch.bfloat16:
        cases = [(bits >> 16, expected) for bits, expected in cases if bits & 0xFFFF == 0]
        fmt, int_dtype = "H", torch.int16
    else:
        fmt, int_dtype = "I", torch.int32
    bits = [b for b, _ in cases]
    signed_bits = struct.unpack(f"<{len(bits)}{fmt.lower()}", struct.pack(f"<{len(bits)}{fmt}", *bits))
    values = torch.tensor(signed_bits, dtype=int_dtype).view(pt_input_dtype)
    return values, torch.tensor([e for _, e in cases], dtype=torch.int64)


def _fractional_typecast_stimulus(signed, pt_input_dtype, tt_output_dtype):
    """Quarter steps below 64, exact in bfloat16, after the uint16 edge cases for a uint16
    destination. Half-integers tell truncation from rounding. Returns (input, expected)."""
    offsets = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    base = torch.arange(0, 63, dtype=torch.float32)
    steps = (base[:, None] + offsets[None, :]).flatten()
    if signed:
        steps = torch.cat([steps, -steps])
    steps = steps.to(pt_input_dtype)
    if tt_output_dtype == ttnn.uint16:
        values, expected = _uint16_edge_cases(pt_input_dtype)
    else:
        values, expected = steps[:0], torch.zeros(0, dtype=torch.int64)
    fill = TILE_HEIGHT * TILE_WIDTH - values.numel()
    steps = steps.repeat((fill + steps.numel() - 1) // steps.numel())[:fill]
    values = torch.cat([values, steps])
    expected = torch.cat([expected, torch.trunc(steps.float()).to(torch.int64)])
    shape = (1, 1, TILE_HEIGHT, TILE_WIDTH)
    return values.reshape(shape), expected.reshape(shape)


@pytest.mark.parametrize(
    "tt_output_dtype, signed",
    [
        (ttnn.uint8, False),
        (ttnn.int8, True),
        (ttnn.uint16, False),
        (ttnn.uint32, False),
        (ttnn.int32, True),
    ],
)
@pytest.mark.parametrize(
    "pt_input_dtype, tt_input_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
@pytest.mark.parametrize("memory_config", mem_configs)
def test_typecast_rounding_fractional(tt_output_dtype, signed, pt_input_dtype, tt_input_dtype, memory_config, device):
    """float -> integer typecast truncates toward zero. The float32 source takes the 32-bit
    Dest path of the uint16 kernel and the bfloat16 source the 16-bit one."""
    torch_input, expected = _fractional_typecast_stimulus(signed, pt_input_dtype, tt_output_dtype)

    input_tensor = ttnn.from_torch(
        torch_input,
        dtype=tt_input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    result = ttnn.to_torch(ttnn.typecast(input_tensor, tt_output_dtype))

    assert_integer_typecast_equal(expected, result)
