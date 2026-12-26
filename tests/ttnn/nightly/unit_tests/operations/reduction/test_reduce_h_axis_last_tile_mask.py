# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Probe: ttnn.sum / ttnn.mean on H-axis (dim=-2 or dim=1) last-tile mask handling.

Different kernel path from the W-reduce probe — exercises
`ReduceMultiCoreHProgramFactory`. H-reduce is the hot path for:
  - Whisper decoder: mean(hidden_states, dim=-2) over seq_len
  - SBERT / BGE pooling: sum(multiply(embeds, mask), dim=1) over seq_len
  - qwen3_tts attention: sum(exp(scores), dim=1)

Injection: TILE_LAYOUT bf16 tensor of logical shape (S, H). Inject BIAS into
pad lanes via ttnn.add. Reduce along dim=0 (S, the non-aligned H direction
in tile terms). S=non-aligned sweep; H=128 tile-aligned to isolate H-pad effect.
"""

import pytest
import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc


_BIAS = 10.0

_SWEEP_S = [17, 33, 63, 65, 127, 129, 1023, 1500, 1535, 2047]


_CASES = [
    (s, 128, "sum", 0) for s in _SWEEP_S
] + [
    (s, 128, "mean", 0) for s in _SWEEP_S
] + [
    # Whisper-shape probe: (S=1500, H=1280) — real whisper hidden size
    (1500, 1280, "mean", 0),
    (1500, 1280, "sum", 0),
]


@pytest.mark.parametrize(
    "S, H, op_name, reduce_dim",
    _CASES,
    ids=[f"S{s}-H{h}-{op}-d{d}" for s, h, op, d in _CASES],
)
def test_reduce_h_axis_last_tile_mask(device, S, H, op_name, reduce_dim):
    torch.manual_seed(0)
    x = torch.randn(S, H, dtype=torch.bfloat16)

    tt_x = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    tt_xp = ttnn.add(tt_x, _BIAS)

    if op_name == "sum":
        tt_out = ttnn.sum(tt_xp, dim=reduce_dim, keepdim=True)
        torch_out = torch.sum(
            (x.to(torch.float32) + _BIAS), dim=reduce_dim, keepdim=True
        ).to(torch.bfloat16)
    else:
        tt_out = ttnn.mean(tt_xp, dim=reduce_dim, keepdim=True)
        torch_out = torch.mean(
            (x.to(torch.float32) + _BIAS), dim=reduce_dim, keepdim=True
        ).to(torch.bfloat16)

    assert_with_pcc(torch_out, ttnn.to_torch(tt_out), pcc=0.9999)
