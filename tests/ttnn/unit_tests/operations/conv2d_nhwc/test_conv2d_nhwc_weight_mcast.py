# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: the R4 weight multicast + packer L1 accumulation path.

Shapes whose per-unit weight re-read dominates DRAM traffic (wide C_in x C_out, many output pixels)
take the multicast plan: one injector reads each weight K-block and multicasts it to the whole grid,
cores with fewer units run receive-only padding steps. Each case asserts that the multicast plan was
actually selected (the descriptor carries the channel's semaphores), then checks the output through
the golden runner. Covered: bias K-block in the multicast stream, fp32 / bf16 DEST, fp32 activation,
TILE output, BLOCK-sharded input, and a ragged unit split (padding steps).
"""

import pytest
import ttnn

from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc
from ttnn.operations.conv2d_nhwc import conv2d_nhwc_program_descriptor as pd

_F32, _BF16 = ttnn.float32, ttnn.bfloat16
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

_G_WIDE = ((1, 66, 128, 256), 256, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1)  # conv-001 form, smaller M
_G_RAGGED = ((1, 37, 100, 192), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)  # units % cores != 0

# (id, geometry, dtype, output_dtype, output_layout, memory_layout, fp32_dest_acc_en, bias_mode, fidelity)
CASES = [
    ("wide_bf16_fp32acc", _G_WIDE, _BF16, _BF16, _RM, _ML.INTERLEAVED, True, "no_bias", _MF.HiFi4),
    ("wide_bias_f32out", _G_WIDE, _BF16, _F32, _RM, _ML.INTERLEAVED, True, "with_bias", _MF.HiFi4),
    ("wide_bf16acc", _G_WIDE, _BF16, _BF16, _RM, _ML.INTERLEAVED, False, "with_bias", _MF.HiFi2),
    ("wide_tile_out", _G_WIDE, _BF16, _BF16, _TILE, _ML.INTERLEAVED, True, "with_bias", _MF.HiFi4),
    ("ragged_f32", _G_RAGGED, _F32, _F32, _RM, _ML.INTERLEAVED, True, "with_bias", _MF.HiFi4),
    ("ragged_block", _G_RAGGED, _BF16, _BF16, _RM, _ML.BLOCK_SHARDED, True, "no_bias", _MF.HiFi4),
]


@pytest.mark.parametrize(
    "geometry,dtype,output_dtype,output_layout,memory_layout,fp32,bias_mode,fidelity",
    [pytest.param(*c[1:], id=c[0]) for c in CASES],
)
def test_conv2d_nhwc_weight_mcast(
    device, monkeypatch, geometry, dtype, output_dtype, output_layout, memory_layout, fp32, bias_mode, fidelity
):
    import torch

    seen = []
    real = pd.create_program_descriptor

    def spy(*args, **kwargs):
        desc = real(*args, **kwargs)
        seen.append(len(desc.semaphores))
        return desc

    monkeypatch.setattr(pd, "create_program_descriptor", spy)
    torch.manual_seed(5)
    run_conv2d_nhwc(
        geometry,
        dtype=dtype,
        weight_dtype=_BF16 if dtype == _BF16 else _F32,
        output_dtype=output_dtype,
        layout=_RM,
        output_layout=output_layout,
        memory_layout=memory_layout,
        fp32_dest_acc_en=fp32,
        bias_mode=bias_mode,
        padding_mode="zeros",
        activation="none",
        device=device,
        extras={"math_fidelity": fidelity},
    )
    assert seen and seen[-1] > 0, "expected the R4 weight-multicast plan (multicast semaphores) for this shape"
