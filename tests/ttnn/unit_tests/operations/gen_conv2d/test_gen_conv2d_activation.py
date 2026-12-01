# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 10: fused SFPU activations (silu / gelu / sigmoid / tanh / sqrt) on every regime.

The activation runs on DEST after the bias K-block, before the final pack, on each output path: the matmul
helper (TILE out, RM out through the partials), rowstream and block2d. The golden runner's reference knows
only relu, so its reference is wrapped with the torch activation here; the regime each case selects is
asserted (rowstream / block2d / tiles / window / direct).
"""

import pytest
import torch
import ttnn

import eval.golden_tests.gen_conv2d.helpers as gh
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd

_BF16, _BF8 = ttnn.bfloat16, ttnn.bfloat8_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

_TORCH_ACT = {
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "sqrt": lambda y: torch.sqrt(y.abs()),  # inputs below are made non-negative (abs weights / inputs)
}

# (id, geometry, dtype, layout, output_layout, memory_layout, bias, activation, fp32, fidelity, regime)
CASES = [
    (
        "window_tile_silu",
        ((1, 16, 16, 32), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        _BF16,
        _RM,
        _TILE,
        _ML.INTERLEAVED,
        True,
        "silu",
        True,
        _MF.HiFi4,
        None,
    ),
    (
        "window_rm_gelu_bias",
        ((2, 12, 20, 48), 40, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1),
        _BF16,
        _RM,
        _RM,
        _ML.INTERLEAVED,
        True,
        "gelu",
        True,
        _MF.HiFi4,
        None,
    ),
    (
        "rm_dest16_tanh",
        ((1, 16, 16, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        _BF16,
        _RM,
        _RM,
        _ML.INTERLEAVED,
        True,
        "tanh",
        False,
        _MF.HiFi2,
        None,
    ),
    (
        "rowstream_sigmoid",
        ((1, 128, 256, 256), 256, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        _BF8,
        _TILE,
        _TILE,
        _ML.HEIGHT_SHARDED,
        False,
        "sigmoid",
        True,
        _MF.LoFi,
        "rowstream",
    ),
    (
        "rowstream_rm_silu_bias",
        ((1, 64, 128, 128), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        _BF16,
        _RM,
        _RM,
        _ML.INTERLEAVED,
        True,
        "silu",
        True,
        _MF.HiFi4,
        "rowstream",
    ),
    (
        "block2d_silu",
        ((1, 16, 64, 256), 100, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _TILE,
        _TILE,
        _ML.BLOCK_SHARDED,
        False,
        "silu",
        False,
        _MF.HiFi2,
        "block2d",
    ),
    (
        "tiles_sqrt",
        ((2, 9, 64, 96), 40, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _TILE,
        _TILE,
        _ML.INTERLEAVED,
        False,
        "sqrt",
        True,
        _MF.HiFi4,
        "tiles",
    ),
]


@pytest.mark.parametrize(
    "geometry,dtype,layout,out_layout,memory_layout,bias,activation,fp32,fidelity,regime",
    [pytest.param(*c[1:], id=c[0]) for c in CASES],
)
def test_gen_conv2d_activation(
    device, geometry, dtype, layout, out_layout, memory_layout, bias, activation, fp32, fidelity, regime, monkeypatch
):
    regimes = []
    real_rs, real_b2d, real_sel = pd._rowstream_plan, pd._block2d_plan, pd.select_plan

    def spy_rs(*a, **k):
        r = real_rs(*a, **k)
        if r is not None:
            regimes.append("rowstream")
        return r

    def spy_b2d(*a, **k):
        r = real_b2d(*a, **k)
        if r is not None:
            regimes.append("block2d")
        return r

    def spy_sel(*a, **k):
        p = real_sel(*a, **k)
        regimes.append(p.regime)
        return p

    real_ref = gh.pytorch_gen_conv2d

    def ref(x, w, *, activation="none", out_dtype=None, **kw):
        if activation == "sqrt":
            x, w = x.abs(), w.abs()
        y = real_ref(x, w, activation="none", out_dtype=torch.float32, **kw)
        return _TORCH_ACT[activation](y).to(out_dtype if out_dtype is not None else x.dtype)

    monkeypatch.setattr(pd, "_rowstream_plan", spy_rs)
    monkeypatch.setattr(pd, "_block2d_plan", spy_b2d)
    monkeypatch.setattr(pd, "select_plan", spy_sel)
    monkeypatch.setattr(gh, "pytorch_gen_conv2d", ref)
    if activation == "sqrt":  # non-negative conv outputs: |input| and |weight| (make_weight / torch.randn)
        real_randn = torch.randn
        monkeypatch.setattr(torch, "randn", lambda *a, **k: real_randn(*a, **k).abs())
    torch.manual_seed(10)
    gh.run_gen_conv2d(
        geometry,
        dtype=dtype,
        weight_dtype=dtype,
        output_dtype=dtype,
        layout=layout,
        output_layout=out_layout,
        memory_layout=memory_layout,
        fp32_dest_acc_en=fp32,
        bias_mode="with_bias" if bias else "no_bias",
        padding_mode="zeros",
        activation=activation,
        device=device,
        extras={"math_fidelity": fidelity},
    )
    if regime is not None:
        assert regime in regimes, f"regime {regime} not selected: {regimes}"
