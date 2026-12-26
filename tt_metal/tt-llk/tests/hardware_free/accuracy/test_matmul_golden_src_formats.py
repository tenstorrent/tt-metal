# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks that MatmulGolden keeps each operand in its source-register format.

Float16 and Float16_b unpack to the source registers unchanged, so the golden must convert
and fidelity-mask each operand in its input format and only round the result to the output
format. Each expectation is derived by hand from one value that only one of the two formats
holds, so a golden that rounds the operands to the output format first fails here.
"""

import pytest
import torch
from helpers.golden_generators import MatmulGolden
from helpers.llk_params import DataFormat, MathFidelity

TILE = 32
DIMS = [TILE, TILE]


def _golden(a, b, input_format, output_format, math_fidelity):
    return MatmulGolden()(
        a.flatten(),
        b.flatten(),
        output_format,
        math_fidelity,
        input_A_dimensions=DIMS,
        input_B_dimensions=DIMS,
        input_A_format=input_format,
        input_B_format=input_format,
    ).view(TILE, TILE)


def _cancelling_pair(dtype):
    # Columns alternate 1 + 2^-10 (Float16 has it, bf16 rounds it to 1.0) and -1, so each row
    # of A @ ones keeps only 16 * 2^-10 = 2^-6, carried by the Float16 source register. No
    # zeros: the fidelity masking model reads a Float16 zero as 2^-15.
    m = torch.full((TILE, TILE), -1.0, dtype=dtype)
    m[:, 0::2] = 1 + 2**-10
    return m


def test_float16_lhs_keeps_its_mantissa_with_a_float16_b_output():
    a = _cancelling_pair(torch.float16)
    b = torch.ones(TILE, TILE, dtype=torch.float16)
    res = _golden(a, b, DataFormat.Float16, DataFormat.Float16_b, MathFidelity.HiFi4)
    assert res.dtype == torch.bfloat16
    assert torch.all(res == 2**-6)


def test_float16_rhs_keeps_its_mantissa_with_a_float16_b_output():
    a = torch.ones(TILE, TILE, dtype=torch.float16)
    b = _cancelling_pair(torch.float16).T.contiguous()
    res = _golden(a, b, DataFormat.Float16, DataFormat.Float16_b, MathFidelity.HiFi4)
    assert torch.all(res == 2**-6)


@pytest.mark.parametrize(
    "math_fidelity, expected",
    [
        # The lhs lands in SrcB. Its LoFi and HiFi2 phases keep the top 7 of the 11 mantissa
        # bits and drop the 2^-10 bit; the HiFi3 phase 2 reads the low 4 bits and adds it back.
        (MathFidelity.LoFi, 0.0),
        (MathFidelity.HiFi2, 0.0),
        (MathFidelity.HiFi3, 2**-6),
    ],
)
def test_float16_lhs_is_fidelity_masked_as_float16(math_fidelity, expected):
    a = _cancelling_pair(torch.float16)
    b = torch.ones(TILE, TILE, dtype=torch.float16)
    res = _golden(a, b, DataFormat.Float16, DataFormat.Float16_b, math_fidelity)
    assert torch.all(res == expected)


def test_float16_b_operand_keeps_its_exponent_with_a_float16_output():
    # 2^-30 is below Float16's smallest subnormal (2^-24) but a normal bf16, and
    # 2^-30 * 2^20 = 2^-10 is a normal Float16 result.
    a = torch.zeros(TILE, TILE, dtype=torch.bfloat16)
    a[:, 0] = 2**-30
    b = torch.full((TILE, TILE), 2**20, dtype=torch.bfloat16)
    res = _golden(a, b, DataFormat.Float16_b, DataFormat.Float16, MathFidelity.HiFi4)
    assert res.dtype == torch.float16
    assert torch.all(res == 2**-10)
