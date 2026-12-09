# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for aten_softmax: the golden suite's shapes, inputs, reference and tolerances, small enough to
run every round.

Every value of every SUPPORTED axis appears in at least one case (values combined across cases, not their product):
mode softmax / safe_softmax / log_softmax, dtype float32 / bfloat16, layout TILE, half_to_float False, dim_kind
last / second_last / outer, alignment tile_aligned / non_aligned, row_length short / long. The cut holds the smallest
and the largest of the golden INPUTS, the LOOSE cases that do the most work per call (the static-cache prefill, the
151936-token vocabulary, the 32k decode, the 32000-token cross entropy), the other dims, and one item of each
numerics family (large magnitudes, all -inf rows beside NaN padding, a static-cache mask, ties). half_to_float=True is
INVALID in the golden spec and is not a case here (test_acceptance.py checks its refusal).

Each case: the golden make_input (seeded) with NaN in x's tile padding, the op through the acceptance suite's route
fixture, and the golden check_softmax against pytorch_aten_softmax (float64 torch, rounded once).
"""

import pytest
import ttnn

from aten_softmax_pm_helpers import BF16, F32, acceptance_module, build_input, check_output, to_device

aten_softmax_op = acceptance_module().aten_softmax_op  # the driver's route fixture (source or native)


def _cut(shape, dim, mode, dtype, values="randn", kv_len=None):
    return {"shape": shape, "dim": dim, "mode": mode, "dtype": dtype, "values": values, "kv_len": kv_len}


GOLDEN_CUT = [
    # golden INPUTS: the smallest (decode over 46 cached tokens) and the largest (a 128-token prefill)
    pytest.param(_cut((1, 16, 1, 46), -1, "softmax", BF16), id="inputs_smallest-1x16x1x46-softmax-bf16"),
    pytest.param(_cut((1, 16, 128, 128), -1, "log_softmax", F32), id="inputs_largest-1x16x128x128-log_softmax-f32"),
    pytest.param(_cut((1, 16, 128, 128), -1, "safe_softmax", BF16), id="inputs_largest-1x16x128x128-safe-bf16"),
    # LOOSE: the most work per call
    pytest.param(_cut((1, 16, 128, 1024), -1, "safe_softmax", F32), id="loose-1x16x128x1024-safe-f32"),
    pytest.param(_cut((1, 16, 128, 1024), -1, "softmax", BF16), id="loose-1x16x128x1024-softmax-bf16"),
    pytest.param(_cut((1, 151936), -1, "softmax", F32), id="loose-1x151936-softmax-f32"),
    pytest.param(_cut((1, 16, 1, 32768), -1, "safe_softmax", F32), id="loose-1x16x1x32768-safe-f32"),
    pytest.param(_cut((32, 32000), -1, "log_softmax", F32), id="loose-32x32000-log_softmax-f32"),
    pytest.param(_cut((2, 32, 4096), 2, "softmax", F32), id="loose-2x32x4096_dim2-softmax-f32"),
    # LOOSE: non_aligned last dim, the other dims
    pytest.param(_cut((1, 16, 15, 15), -1, "safe_softmax", F32), id="loose-1x16x15x15-safe-f32"),
    pytest.param(_cut((100,), 0, "softmax", F32), id="loose-100_dim0-softmax-f32"),
    pytest.param(_cut((32, 1000), -1, "log_softmax", BF16), id="loose-32x1000-log_softmax-bf16"),
    pytest.param(_cut((2, 128, 64), 1, "softmax", F32), id="loose-2x128x64_dim1-softmax-f32"),
    pytest.param(_cut((4, 50, 33), -2, "log_softmax", BF16), id="loose-4x50x33_dim-2-log_softmax-bf16"),
    pytest.param(_cut((2, 8, 32, 64), 1, "safe_softmax", F32), id="loose-2x8x32x64_dim1-safe-f32"),
    pytest.param(_cut((3, 5, 20), 0, "softmax", BF16), id="loose-3x5x20_dim0-softmax-bf16"),
    # numerics (test_regression.py): one item per family
    pytest.param(_cut((1, 4, 64, 128), -1, "softmax", BF16, "large"), id="numerics-large-1x4x64x128-softmax-bf16"),
    pytest.param(
        _cut((1, 2, 15, 46), -1, "safe_softmax", F32, "neg_inf_rows"), id="numerics-neg_inf_rows-1x2x15x46-safe-f32"
    ),
    pytest.param(
        _cut((1, 16, 1, 128), -1, "safe_softmax", F32, "causal", kv_len=46),
        id="numerics-static_cache-1x16x1x128-safe-f32",
    ),
    pytest.param(_cut((1, 2, 64, 64), -1, "log_softmax", F32, "causal"), id="numerics-causal-1x2x64x64-log-f32"),
    pytest.param(_cut((1, 1, 32, 46), -1, "softmax", BF16, "ties"), id="numerics-ties-1x1x32x46-softmax-bf16"),
]


@pytest.mark.parametrize("c", GOLDEN_CUT)
def test_golden_cut(device, aten_softmax_op, c):
    x = build_input(c["shape"], c["dtype"], c["dim"], c["mode"], c["values"], seed=0, kv_len=c["kv_len"])
    tx = to_device(x, device, c["dtype"])
    out = aten_softmax_op(tx, c["dim"], mode=c["mode"], half_to_float=False)
    if aten_softmax_op.mode == "source":
        assert aten_softmax_op.last_dispatches == 1
    assert out.layout == ttnn.TILE_LAYOUT
    check_output(out, x, c["dim"], c["mode"], c["dtype"], tx=tx)
