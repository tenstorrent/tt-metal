# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The order of the normalize stage's two multiplies (NORM_RINV_FIRST).

An MX result packed from the 16-bit DEST is normalized as (x * rinv) * gamma, tt-metal's order; every other call keeps
(x * gamma) * rinv and its stall shadow on the combine regimes.

  * structure (host): the gate, `rinv_first`, is on for an MX input on the 16-bit DEST only;
  * values: a vector of 50 mxfp8_e5m2 elements beside a row-major [2, 32] weight on the 16-bit DEST, one fixed draw of
    both, interleaved, width- and block-sharded. Its element 46 is where the order shows: x = -1.75, gamma = 2.453125, rinv = 1.0546875 in bfloat16; (x * gamma) * rinv = -4.5, a tie of the
    mxfp8_e5m2 grid the packer rounds to -4, (x * rinv) * gamma = -4.53125 -> -5, the reference rounded to the format.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    memory_config_for,
    mx_pcc,
    reference,
)

# The draws of the input and of the weight on which element 46 lands on the tie.
INPUT_SEED = 3720836553
WEIGHT_SEED = 1_000_067
EPS = 1e-6


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


class _Like:
    def __init__(self, dtype):
        self.dtype = dtype


@pytest.mark.parametrize(
    "dtype,fp32,expected",
    [
        (ttnn.mxfp8_e5m2, False, True),
        (ttnn.mxint2, False, True),
        (ttnn.mxfp8_e5m2, True, False),  # 32-bit DEST: float32 products
        (ttnn.bfloat16, False, False),  # a bfloat16 result: the stall shadow is kept
        (ttnn.float32, False, False),  # float32 always runs on the 32-bit DEST
    ],
)
def test_gate(dtype, fp32, expected):
    config = artifacts.resolve_compute_config(_config(fp32))
    assert artifacts.rinv_first(_Like(dtype), config, artifacts.FUSED_NONE, False) == expected
    # The fused stages and the combiner's early x * gamma keep the gamma-first order.
    assert not artifacts.rinv_first(_Like(dtype), config, artifacts.FUSED_BETA, False)
    assert not artifacts.rinv_first(_Like(dtype), config, artifacts.FUSED_NONE, True)


@pytest.mark.parametrize("placement", ["L1", "width", "block"])
def test_tie_values(device, placement):
    dtype = ttnn.mxfp8_e5m2
    torch.manual_seed(INPUT_SEED)
    x = as_stored(torch.randn(50), dtype)
    gamma = torch.randn(64, generator=torch.Generator().manual_seed(WEIGHT_SEED)).to(torch.bfloat16).reshape(2, 32)
    config = memory_config_for(device, (50,), placement)
    tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    weight = ttnn.from_torch(gamma, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    expected = as_stored(reference(x, EPS, weight=gamma).float(), dtype).double()
    got = ttnn.to_torch(rms_norm(tx, epsilon=EPS, weight=weight, compute_kernel_config=_config(False))).double()
    assert got[46].item() == expected[46].item() == -5.0
    pcc = torch.corrcoef(torch.stack([got, expected]))[0, 1].item()
    assert pcc >= mx_pcc(dtype), f"{placement}: PCC {pcc}"
