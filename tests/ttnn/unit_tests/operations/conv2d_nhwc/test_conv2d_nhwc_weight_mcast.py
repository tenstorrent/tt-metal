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


# Refinement 5: the multicast knobs. weight_depth is solved over WEIGHT_MCAST_DEPTHS (pinned here to
# one depth); WEIGHT_MCAST_PREFETCH (parked at 0) prefetches the injector's next DRAM read, including
# into the receive-only padding steps; WEIGHT_MCAST_GROUPS (parked at 1) splits the grid into row bands,
# each with its own first-core injector. Each knob must stay correct at its non-default setting.
KNOBS = [
    ("depth2", (2,), 0, 1),
    ("depth3", (3,), 0, 1),
    ("depth3_prefetch", (3,), 1, 1),
    ("depth2_prefetch", (2,), 1, 1),
    ("depth3_groups2", (3,), 0, 2),
]


@pytest.mark.parametrize("knob_id,depths,prefetch,groups", KNOBS, ids=[k[0] for k in KNOBS])
@pytest.mark.parametrize("geometry", [_G_WIDE, _G_RAGGED], ids=["wide", "ragged"])
def test_conv2d_nhwc_weight_mcast_knobs(device, monkeypatch, knob_id, depths, prefetch, groups, geometry):
    import torch

    monkeypatch.setattr(pd, "WEIGHT_MCAST_DEPTHS", depths)
    monkeypatch.setattr(pd, "WEIGHT_MCAST_PREFETCH", prefetch)
    monkeypatch.setattr(pd, "WEIGHT_MCAST_GROUPS", groups)
    plans = []
    real_select = pd.select_plan

    def spy(*args, **kwargs):
        plan = real_select(*args, **kwargs)
        plans.append(plan)
        return plan

    monkeypatch.setattr(pd, "select_plan", spy)
    torch.manual_seed(7)
    run_conv2d_nhwc(
        geometry,
        dtype=_BF16,
        weight_dtype=_BF16,
        output_dtype=_BF16,
        layout=_RM,
        output_layout=_RM,
        memory_layout=_ML.INTERLEAVED,
        fp32_dest_acc_en=True,
        bias_mode="with_bias",
        padding_mode="zeros",
        activation="none",
        device=device,
        extras={"math_fidelity": _MF.HiFi4},
    )
    assert plans and plans[-1].weight_mcast, "expected the R4 weight-multicast plan for this shape"
    assert plans[-1].weight_depth == depths[0]
