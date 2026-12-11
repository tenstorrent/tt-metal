# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The OpenVDN linear branch's device operations and kernels on one chip vs the CPU reference (`reference_openvdn.py`,
`reference_hybrid_openvdn.py`).

fp32 operations (frame statistics, the solve's transition, the scans, the gather, the readout) must reach the fp32
bars, the bf16 feature kernels the bf16 bars. The injection `B (I + A)^-1` and the chained state use INV_* and the
worst conditioning STRONG_* (reasons at their definitions). Keys are SiLU'd and L2-normalised as in the model;
"correlated" keys share a per-frame direction, which gives `I + A` the large condition numbers real activations do
(up to ~1 + tokens per frame). Shapes are the per-device ones of the 768p request on the 4x8 (35 inner frames of
24 x 42 tokens, 2 heads) and smaller edge cases.

Run: pytest models/tt_dit/tests/models/openvdn/test_ops_openvdn.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels
from models.tt_dit.models.transformers.openvdn import linear_ops_openvdn as ops
from models.tt_dit.tests.models.openvdn import reference_openvdn as ref
from models.tt_dit.tests.models.openvdn.common import (
    BF16_PCC,
    BF16_RMSE,
    CHUNK,
    FP32_PCC,
    FP32_RMSE,
    RADIUS,
    check,
)
from models.tt_dit.tests.models.openvdn.reference_hybrid_openvdn import LinearAttentionSepConv
from models.tt_dit.utils import tensor

# A device bf16 x bf16 -> fp32 matmul keeps ~3e-4 relative to |a||b| whatever the operand split, and the inverse's
# forward error is that times the condition number of `I + A`, so the products that read its smallest
# eigen-directions (the injection, the chained state) get a lower bar.
INV_PCC, INV_RMSE = 0.9998, 0.02
# Keys of nearly one direction per frame (condition number ~1000): the matmul floor times that condition number.
STRONG_PCC, STRONG_RMSE = 0.999, 0.05

HEAD_DIM = 128
TOKENS_PER_FRAME = 1008  # 24 x 42 latent grid

ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


def _keys(shape: tuple[int, ...], kind: str, gen: torch.Generator) -> torch.Tensor:
    """`[F, H, S, d]` SiLU + L2-normalised features, bf16."""
    f, h, s, d = shape
    noise = torch.randn(shape, generator=gen)
    if kind == "random":
        raw = noise
    elif kind == "correlated":
        raw = torch.randn(f, h, 1, d, generator=gen) + 0.5 * noise
    elif kind == "strong":
        raw = 2.0 * torch.randn(f, h, 1, d, generator=gen) + 0.1 * noise
    else:
        raise ValueError(kind)
    x = torch.nn.functional.silu(raw)
    return (x / x.norm(dim=-1, keepdim=True)).bfloat16()


def _stats(f: int, h: int, s: int, kind: str, gen: torch.Generator):
    key = _keys((f, h, s, HEAD_DIM), kind, gen)
    value = torch.randn(f, h, s, HEAD_DIM, generator=gen).bfloat16()
    beta = (torch.full((f, h, s), 0.99) if kind == "strong" else torch.sigmoid(torch.randn(f, h, s, generator=gen)))
    return key, value, beta.bfloat16()


def _alpha(shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    """fp32 per-frame decay in (0.8, 1), like `exp(-exp(A_log) * softplus(.))` after training."""
    return 0.8 + 0.2 * torch.rand(shape, generator=gen)


def _to_device(x: torch.Tensor, device, dtype=ttnn.float32) -> ttnn.Tensor:
    return tensor.from_torch(x, device=device, dtype=dtype)


def _alpha_rows(alpha: torch.Tensor, device) -> ttnn.Tensor:
    f, h, d = alpha.shape
    return _to_device(alpha.reshape(1, 1, f, h * d), device)


def _statistics_on_device(key, value, beta, device, config):
    return ops.frame_statistics(
        _to_device(key, device, ttnn.bfloat16),
        _to_device(value, device, ttnn.bfloat16),
        _to_device(beta.unsqueeze(-1), device, ttnn.bfloat16),
        config=config,
    )


@ONE_CHIP
@pytest.mark.parametrize("tokens", [TOKENS_PER_FRAME, 64])
def test_frame_statistics(mesh_device, tokens):
    gen = torch.Generator().manual_seed(0)
    key, value, beta = _stats(4, 4, tokens, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    a, b = _statistics_on_device(key, value, beta, mesh_device, ops.compute_config(mesh_device))
    check(f"frame_statistics_A[S{tokens}]", ttnn.to_torch(a), a_ref, pcc=FP32_PCC, rmse=FP32_RMSE)
    check(f"frame_statistics_B[S{tokens}]", ttnn.to_torch(b), b_ref, pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
@pytest.mark.parametrize(
    ("kind", "frames", "tokens", "with_alpha"),
    [
        ("correlated", 35, TOKENS_PER_FRAME, True),
        ("random", 35, TOKENS_PER_FRAME, True),
        ("strong", 35, TOKENS_PER_FRAME, True),
        ("correlated", 1, 64, False),
    ],
    ids=["correlated-F35", "random-F35", "strong-F35", "text-T64"],
)
def test_delta_solve(mesh_device, kind, frames, tokens, with_alpha):
    """`Diag(alpha) (I + A)^-1` and `B (I + A)^-1` vs the reference's Cholesky; without alpha (the text chunk) only
    the injection."""
    gen = torch.Generator().manual_seed(9)
    h = 2
    key, value, beta = _stats(frames, h, tokens, kind, gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    alpha = _alpha((frames, h, HEAD_DIM), gen) if with_alpha else torch.ones(frames, h, HEAD_DIM)
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)

    a_tt, b_tt = _to_device(a_ref, mesh_device), _to_device(b_ref, mesh_device)
    alpha_tt = ops.rows_to_heads(_alpha_rows(alpha, mesh_device), frames, h, HEAD_DIM) if with_alpha else None
    t, j = kernels.delta_solve(a_tt, b_tt, alpha_tt, max_eig=1.0 + tokens)

    tag = f"{kind}-F{frames}-S{tokens}"
    strong = kind == "strong"
    check(
        f"delta_solve_injection[{tag}]",
        ttnn.to_torch(j),
        j_ref,
        pcc=STRONG_PCC if strong else INV_PCC,
        rmse=STRONG_RMSE if strong else INV_RMSE,
    )
    if with_alpha:
        check(
            f"delta_solve_transition[{tag}]",
            ttnn.to_torch(t),
            t_ref,
            pcc=STRONG_PCC if strong else FP32_PCC,
            rmse=STRONG_RMSE if strong else FP32_RMSE,
        )
    else:
        assert t is None


@ONE_CHIP
@pytest.mark.parametrize("proj", ["k", "v", "q"])
def test_conv_features(mesh_device, proj):
    """`conv_spatial` + `conv_temporal_features` vs the reference's `LinearAttentionSepConv` + SiLU (+ L2 norm for q
    and k). k and v have the short conv, q does not (a 1x1 unit tap). The kernels' output is bf16."""
    gen = torch.Generator().manual_seed(11)
    f, (gh, gw), h = 35, (24, 42), 2
    channels, s = h * HEAD_DIM, gh * gw
    tokens = torch.randn(f * s, h, HEAD_DIM, generator=gen).bfloat16()
    conv = LinearAttentionSepConv(channels)
    with torch.no_grad():
        for name in ("k", "v"):
            getattr(conv, f"{name}_sp").weight.copy_(torch.randn(channels, 1, 5, 5, generator=gen) / 5)
            getattr(conv, f"{name}_tm").weight.copy_(torch.randn(channels, 1, 5, generator=gen) / 5**0.5)
    x = tokens.float()
    if proj != "q":
        x = conv.apply_conv(proj, x, f, (gh, gw))
    x = torch.nn.functional.silu(x)
    if proj != "v":
        x = torch.nn.functional.normalize(x, dim=-1, eps=1e-6)
    expected = x.reshape(f, s, h, HEAD_DIM).permute(0, 2, 1, 3)

    def tap_rows(taps: torch.Tensor) -> ttnn.Tensor:  # [taps, C] -> [taps, 1, 32, C]
        return _to_device(taps.reshape(-1, 1, 1, channels).expand(-1, 1, 32, channels).contiguous(), mesh_device)

    if proj == "q":
        kernel, sp, tm = 1, tap_rows(torch.ones(1, channels)), None
    else:
        kernel = 5
        sp = tap_rows(getattr(conv, f"{proj}_sp").weight.reshape(channels, 25).T)
        tm = tap_rows(getattr(conv, f"{proj}_tm").weight.reshape(channels, 5).T)
    x_tt = _to_device(tokens.reshape(1, 1, f * s, channels), mesh_device, ttnn.bfloat16)
    y = kernels.conv_spatial(x_tt, sp, frames=f, frame_size=(gh, gw), kernel=kernel)
    out = kernels.conv_temporal_features(y, tm, l2=proj != "v")
    check(f"conv_features[{proj}]", ttnn.to_torch(out).float(), expected, pcc=BF16_PCC, rmse=BF16_RMSE)


@ONE_CHIP
def test_readout(mesh_device):
    """`RMSNorm(q @ state^T) * w` vs float64 on the frame-aligned layout: 35 frames of 1024-row slots, 2 heads, written
    token-major from row 1536 of a 38400-row buffer whose other rows stay zero. q is bf16, the state fp32."""
    gen = torch.Generator().manual_seed(12)
    f, h, slot, row0, total = 35, 2, 1024, 1536, 38400
    query = torch.nn.functional.normalize(torch.randn(f, h, slot, HEAD_DIM, generator=gen), dim=-1).bfloat16()
    state = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5
    weight = 1.0 + 0.1 * torch.randn(HEAD_DIM, generator=gen)
    x = query.double() @ state.double().transpose(-2, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.double()
    expected = torch.zeros(total, h * HEAD_DIM, dtype=torch.float64)
    expected[row0 : row0 + f * slot] = x.permute(0, 2, 1, 3).reshape(f * slot, h * HEAD_DIM)

    q_tt = _to_device(query, mesh_device, ttnn.bfloat16)
    state_t = ops.split_bf16(ttnn.transpose(_to_device(state, mesh_device), -2, -1), 2)
    w_tt = _to_device(weight.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(), mesh_device)
    out_tt = ttnn.zeros([1, 1, total, h * HEAD_DIM], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    out = kernels.readout(q_tt, state_t, w_tt, out_tt, row0=row0, frame_stride=slot)
    out = ttnn.to_torch(out).double().reshape(total, -1)
    assert bool((out[:row0] == 0).all()) and bool((out[row0 + f * slot :] == 0).all()), "rows outside the frames"
    check("readout", out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("frames", [35, 102])
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_frame_scan(mesh_device, frames, text_state):
    """Forward and reverse scans vs the reference's `run_scans`, at 35 frames and 102 (error compounds through the
    serial recurrence)."""
    gen = torch.Generator().manual_seed(3)
    h = 2
    key, value, beta = _stats(frames, h, TOKENS_PER_FRAME, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    t_ref, j_ref = ref.vdn_factor_apply(_alpha((frames, h, HEAD_DIM), gen), a_ref, b_ref)
    start = 0.5 * j_ref[0] if text_state else None
    prefix_ref, suffix_ref = ref.run_scans(t_ref, j_ref, start)

    start_tt = None if start is None else _to_device(start.unsqueeze(0), mesh_device)
    prefix, suffix = kernels.frame_scan(
        _to_device(t_ref, mesh_device), _to_device(j_ref, mesh_device), text_state=start_tt
    )
    tag = f"{'text_start' if text_state else 'zero_start'}-F{frames}"
    check(f"frame_scan_prefix[{tag}]", ttnn.to_torch(prefix), prefix_ref, pcc=FP32_PCC, rmse=FP32_RMSE)
    check(f"frame_scan_suffix[{tag}]", ttnn.to_torch(suffix), suffix_ref, pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_gather_linear_state(mesh_device, text_state):
    """The boundary gather with the anchor frames dropped: 19 frames -> 17 inner frames with rebased c1 bounds."""
    gen = torch.Generator().manual_seed(4)
    total_frames, h = 19, 2
    bounds = [(lo - 1, hi - 1) for lo, hi in ref.window_bounds(total_frames, RADIUS, CHUNK)[1:-1]]
    f = total_frames - 2
    prefix = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen)
    suffix = torch.randn(f, h, HEAD_DIM, HEAD_DIM, generator=gen)
    alpha = _alpha((f, h, HEAD_DIM), gen)
    start = torch.randn(h, HEAD_DIM, HEAD_DIM, generator=gen) if text_state else None
    expected = ref.gather_linear_state(prefix, suffix, alpha, bounds, start)

    out = ops.gather_linear_state(
        _to_device(prefix, mesh_device),
        _to_device(suffix, mesh_device),
        _alpha_rows(alpha, mesh_device),
        bounds,
        text_state=None if start is None else _to_device(start.unsqueeze(0), mesh_device),
        config=ops.compute_config(mesh_device),
    )
    tag = "text_start" if text_state else "zero_start"
    check(f"gather_linear_state[{tag}]", ttnn.to_torch(out), expected, pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
def test_linear_state_chain(mesh_device):
    """Statistics -> text state -> solve -> scans -> gather, as the branch chains them, with the anchor frames dropped
    and the text state on, as the released checkpoints run."""
    gen = torch.Generator().manual_seed(5)
    total_frames, h, text_rows = 14, 2, 128
    f = total_frames - 2
    bounds = [(lo - 1, hi - 1) for lo, hi in ref.window_bounds(total_frames, RADIUS, CHUNK)[1:-1]]
    key, value, beta = _stats(f, h, TOKENS_PER_FRAME, "correlated", gen)
    t_key, t_value, t_beta = _stats(1, h, text_rows, "correlated", gen)
    alpha = _alpha((f, h, HEAD_DIM), gen)

    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    ta_ref, tb_ref = ref.frame_statistics(t_key, t_value, t_beta)
    text_ref = 0.5 * ref.vdn_factor_apply(torch.ones(1, h, HEAD_DIM), ta_ref, tb_ref)[1][0]
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)
    prefix_ref, suffix_ref = ref.run_scans(t_ref, j_ref, text_ref)
    expected = ref.gather_linear_state(prefix_ref, suffix_ref, alpha, bounds, text_ref)

    config = ops.compute_config(mesh_device)
    a, b = _statistics_on_device(key, value, beta, mesh_device, config)
    ta, tb = _statistics_on_device(t_key, t_value, t_beta, mesh_device, config)
    _, text_injection = kernels.delta_solve(ta, tb, None, max_eig=1.0 + text_rows)
    text = ttnn.multiply(text_injection, 0.5)
    alpha_rows = _alpha_rows(alpha, mesh_device)
    t, j = kernels.delta_solve(a, b, ops.rows_to_heads(alpha_rows, f, h, HEAD_DIM), max_eig=1.0 + TOKENS_PER_FRAME)
    prefix, suffix = kernels.frame_scan(t, j, text_state=text)
    out = ops.gather_linear_state(prefix, suffix, alpha_rows, bounds, text_state=text, config=config)
    check("linear_state_chain", ttnn.to_torch(out), expected, pcc=INV_PCC, rmse=INV_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("rows", [64, 256])
def test_copy_rows(mesh_device, rows):
    """A tile-row copy into a larger tensor at a tile offset read on device; the other rows stay as they were."""
    gen = torch.Generator().manual_seed(13)
    h, width, total, row0 = 4, 128, 512, 192
    src = torch.randn(1, h, rows, width, generator=gen).bfloat16()
    dst = torch.randn(1, h, total, width, generator=gen).bfloat16()
    expected = dst.clone()
    expected[:, :, row0 : row0 + rows] = src
    offset = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
    offset[0, 0, 0, 0] = row0 // ttnn.TILE_SIZE
    offset_tt = tensor.from_torch(offset, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    dst_tt = _to_device(dst, mesh_device, ttnn.bfloat16)
    out = kernels.copy_rows(_to_device(src, mesh_device, ttnn.bfloat16), dst_tt, row_tiles=offset_tt)
    assert torch.equal(ttnn.to_torch(out), expected)
