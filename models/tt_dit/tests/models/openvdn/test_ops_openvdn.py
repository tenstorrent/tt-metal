# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The OpenVDN linear branch's kernels on one chip vs float64 / the CPU reference (`reference_openvdn.py`,
`reference_hybrid_openvdn.py`).

fp32 kernels (statistics, alpha, the solve's transition, the scans, the gather) must reach the fp32 bars, the bf16
outputs (features, the gated readout) the bf16 bars. The injection `B (I + A)^-1` and the chained state use INV_* and
the worst conditioning STRONG_* (reasons at their definitions). Keys are SiLU'd and L2-normalised as in the model;
"correlated" keys share a per-frame direction, which gives `I + A` the large condition numbers real activations do
(up to ~1 + tokens per frame). Shapes are the per-device ones of the 768p request on the 4x8 (35 inner frames of
24 x 42 tokens in 1024-row slots, 2 heads) and the mesh tests' small frames (6 x 14 tokens in 96-row slots).

Run: pytest models/tt_dit/tests/models/openvdn/test_ops_openvdn.py
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.openvdn import kernels_openvdn as kernels
from models.tt_dit.tests.models.openvdn import reference_openvdn as ref
from models.tt_dit.tests.models.openvdn.common import BF16_PCC, BF16_RMSE, CHUNK, FP32_PCC, FP32_RMSE, RADIUS, check
from models.tt_dit.tests.models.openvdn.reference_hybrid_openvdn import LinearAttentionSepConv
from models.tt_dit.utils import tensor

# A device bf16 x bf16 -> fp32 matmul keeps ~3e-4 relative to |a||b| whatever the operand split, and the inverse's
# forward error is that times the condition number of `I + A`, so the products that read its smallest
# eigen-directions (the injection, the chained state) get a lower bar.
INV_PCC, INV_RMSE = 0.9998, 0.02
# Keys of nearly one direction per frame (condition number ~1000): the matmul floor times that condition number.
STRONG_PCC, STRONG_RMSE = 0.999, 0.05

HEAD_DIM = 128
HEADS = 2  # per device, the head split's share on the 4x8 mesh
TOKENS_PER_FRAME = 1008  # 24 x 42 latent grid

# (frames, frame size, slot rows)
PRODUCTION = (35, (24, 42), 1024)
SMALL = (37, (6, 14), 96)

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
    x = F.silu(raw)
    return (x / x.norm(dim=-1, keepdim=True)).bfloat16()


def _stats(f: int, h: int, s: int, kind: str, gen: torch.Generator):
    key = _keys((f, h, s, HEAD_DIM), kind, gen)
    value = torch.randn(f, h, s, HEAD_DIM, generator=gen).bfloat16()
    beta = torch.full((f, h, s), 0.99) if kind == "strong" else torch.sigmoid(torch.randn(f, h, s, generator=gen))
    return key, value, beta.bfloat16()


def _alpha(shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    """fp32 per-frame decay in (0.8, 1), like `exp(-exp(A_log) * softplus(.))` after training."""
    return 0.8 + 0.2 * torch.rand(shape, generator=gen)


def _to_device(x: torch.Tensor, device, dtype=ttnn.float32) -> ttnn.Tensor:
    return tensor.from_torch(x, device=device, dtype=dtype)


def _alpha_device(alpha: torch.Tensor, device) -> ttnn.Tensor:
    """`[F, H, d]` -> `[F, H, 1, d]` fp32, as `frame_alpha` writes it."""
    f, h, d = alpha.shape
    return _to_device(alpha.reshape(f, h, 1, d), device)


def _beta_rows(beta: torch.Tensor, row0: int, slot: int, rows: int) -> torch.Tensor:
    """`[F, H, S]` -> the branch's token rows `[1, 1, rows, H]`, frame f at row `row0 + f slot`, the rest random."""
    f, h, s = beta.shape
    out = torch.rand(rows, h).bfloat16()
    for i in range(f):
        out[row0 + i * slot : row0 + i * slot + s] = beta[i].T
    return out.reshape(1, 1, rows, h)


def _split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 -> bf16 hi, bf16 lo = bf16(x - hi)."""
    hi = x.bfloat16()
    return hi, (x - hi.float()).bfloat16()


def _features(x: torch.Tensor, sp: torch.Tensor, tm: torch.Tensor, gh: int, gw: int, l2: bool) -> torch.Tensor:
    """The k / v features in float64: x `[F, S, C]`, sp `[C, 1, 5, 5]`, tm `[C, 1, 5]` -> `[F, C / 128, S, 128]`."""
    f, s, c = x.shape
    vol = x.reshape(f, gh, gw, c).permute(0, 3, 1, 2)
    y = F.conv2d(vol, sp, padding=2, groups=c).permute(0, 2, 3, 1).reshape(f, s, c)
    yp = F.pad(y, (0, 0, 0, 0, 2, 2))
    t = F.silu(sum(yp[dt : dt + f] * tm[:, 0, dt].view(1, 1, -1) for dt in range(5)))
    t = t.reshape(f, s, c // 128, 128)
    if l2:
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return t.permute(0, 2, 1, 3)


def _conv_inputs(shape, gen: torch.Generator, scale: float = 1.0):
    """Raw k and v rows on the frame-aligned layout (a prompt slot and the skipped frame 0 first, garbage in the pad
    rows and outside the frames: the kernel must not read it) and bf16 depthwise conv weights."""
    frames, (gh, gw), slot = shape
    channels, row0 = HEADS * HEAD_DIM, 2 * slot
    rows = row0 + (frames + 1) * slot
    raw, weights = {}, {}
    for name in ("k", "v"):
        raw[name] = (scale * torch.randn(1, 1, rows, channels, generator=gen)).bfloat16()
        sp = (torch.randn(channels, 1, 5, 5, generator=gen) / 5).bfloat16().double()
        tm = (torch.randn(channels, 1, 5, generator=gen) / 5**0.5).bfloat16().double()
        weights[name] = (sp, tm)
    return raw, weights, row0


def _conv_device(raw, weights, device):
    args = [_to_device(raw[name], device, ttnn.bfloat16) for name in ("k", "v")]
    for name in ("k", "v"):
        sp, tm = weights[name]
        args.append(_to_device(kernels.conv_kv_pages(sp.float(), tm.float()), device, ttnn.bfloat16))
    return args


@ONE_CHIP
@pytest.mark.parametrize("shape", ["production", "small", "small_wide"])
def test_conv_kv_features(mesh_device, shape):
    """k and v features in one launch vs float64. small: three tile rows a frame, the last one partly padding, tile
    rows spanning three image rows. small_wide: inputs x 40, so the SiLU sees |x| up to ~200 (its exp range)."""
    gen = torch.Generator().manual_seed(23)
    dims = PRODUCTION if shape == "production" else SMALL
    frames, (gh, gw), slot = dims
    raw, weights, row0 = _conv_inputs(dims, gen, scale=40.0 if shape == "small_wide" else 1.0)
    k_out, v_out = kernels.conv_kv_features(
        *_conv_device(raw, weights, mesh_device), frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot
    )
    s = gh * gw
    for name, out in (("k", k_out), ("v", v_out)):
        x = raw[name][0, 0, row0:].reshape(frames + 1, slot, -1)[:frames, :s].double()
        expected = _features(x, *weights[name], gh, gw, l2=name == "k")
        check(f"conv_kv_features[{shape}-{name}]", ttnn.to_torch(out).double(), expected, pcc=BF16_PCC, rmse=BF16_RMSE)


def _expected_statistics(key, value, beta):
    k = key.double()
    a = (k * beta.double().unsqueeze(-1)).transpose(-1, -2) @ k
    a = 0.5 * (a + a.transpose(-1, -2))
    vb = (value * beta.unsqueeze(-1)).double()  # bf16 product, as the reference
    return a, vb.transpose(-1, -2) @ k


@ONE_CHIP
@pytest.mark.parametrize(
    ("frames", "tokens", "slot", "row0", "beta_heads"),
    [(35, TOKENS_PER_FRAME, 1024, 512, 2), (1, 39, 64, 0, 2), (4, 64, 64, 0, 1)],
    ids=["frames", "text-T39", "pad_head"],
)
def test_frame_statistics(mesh_device, frames, tokens, slot, row0, beta_heads):
    """Statistics with beta read in place from the branch's token rows: the video frames (frame f at row
    512 + 1024 f), the prompt as one unaligned chunk, and a head past beta's last column (zero statistics)."""
    gen = torch.Generator().manual_seed(7)
    key, value, beta = _stats(frames, HEADS, tokens, "correlated", gen)
    beta[:, beta_heads:] = 0
    a_ref, b_ref = _expected_statistics(key, value, beta)
    rows = row0 + frames * slot
    beta_rows = _beta_rows(beta[:, :beta_heads], row0, slot, rows)
    a, b = kernels.frame_statistics(
        _to_device(key, mesh_device, ttnn.bfloat16),
        _to_device(value, mesh_device, ttnn.bfloat16),
        _to_device(beta_rows, mesh_device, ttnn.bfloat16),
        row0=row0,
        frame_stride=slot,
    )
    a_out, b_out = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    assert bool((a_out == a_out.transpose(-1, -2)).all()), "A not symmetric"
    if beta_heads < HEADS:
        assert bool((a_out[:, beta_heads:] == 0).all()) and bool((b_out[:, beta_heads:] == 0).all()), "padded head"
        a_out, b_out, a_ref, b_ref = (t[:, :beta_heads] for t in (a_out, b_out, a_ref, b_ref))
    tag = f"F{frames}-S{tokens}"
    check(f"frame_statistics_A[{tag}]", a_out, a_ref, pcc=FP32_PCC, rmse=FP32_RMSE)
    check(f"frame_statistics_B[{tag}]", b_out, b_ref, pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("shape", ["production", "small"])
def test_conv_kv_statistics_l1(mesh_device, shape):
    """The branch's L1 hand-offs: the features left in the conv cores' L1 feed the statistics (spread over all
    cores), whose A and B, left in L1, feed the delta solve. Against float64 statistics of the same features (from
    DRAM), and the solve against the one on DRAM statistics."""
    gen = torch.Generator().manual_seed(31)
    dims = PRODUCTION if shape == "production" else SMALL
    frames, (gh, gw), slot = dims
    raw, weights, row0 = _conv_inputs(dims, gen)
    s = gh * gw
    # beta as the branch's token rows [1, 1, R, H]: frame f at rows f slot .., pad rows random.
    beta_t = torch.rand(1, 1, frames * slot, HEADS, generator=gen).bfloat16()
    beta = _to_device(beta_t, mesh_device, ttnn.bfloat16)
    alpha = _alpha_device(_alpha((frames, HEADS, HEAD_DIM), gen), mesh_device)
    args = _conv_device(raw, weights, mesh_device)
    place = dict(frames=frames, frame_size=(gh, gw), row0=row0, frame_stride=slot)
    rows = dict(row0=0, frame_stride=slot)

    key, value = kernels.conv_kv_features(*args, **place)
    a_dram, b_dram = kernels.frame_statistics(key, value, beta, **rows)
    t_dram, j_dram = kernels.delta_solve(a_dram, b_dram, alpha, max_eig=1.0 + s)

    features = kernels.conv_kv_features(*args, **place, l1=True)
    a_l1, b_l1 = kernels.frame_statistics(features, None, beta, **rows)
    ttnn.deallocate(features.buffer)
    features = kernels.conv_kv_features(*args, **place, l1=True)
    stats = kernels.frame_statistics(features, None, beta, **rows, l1_out=True)
    ttnn.deallocate(features.buffer)
    t_l1, j_l1 = kernels.delta_solve(stats, None, alpha, max_eig=1.0 + s)
    ttnn.deallocate(stats.buffer)

    k_t, v_t = ttnn.to_torch(key).double(), ttnn.to_torch(value).double()
    bt = beta_t[0, 0].reshape(frames, slot, HEADS)[:, :s].permute(0, 2, 1).double().unsqueeze(-1)
    a_ref = k_t.transpose(-1, -2) @ (bt * k_t)
    b_ref = (bt * v_t).transpose(-1, -2) @ k_t
    for name, got, expected in (("A", a_l1, a_ref), ("B", b_l1, b_ref)):
        check(
            f"statistics_from_l1[{shape}-{name}]", ttnn.to_torch(got).double(), expected, pcc=BF16_PCC, rmse=BF16_RMSE
        )
    t_l1, t_dram = (sum(ttnn.to_torch(p).double() for p in t) for t in (t_l1, t_dram))
    check(f"solve_from_l1_transition[{shape}]", t_l1, t_dram, pcc=FP32_PCC, rmse=FP32_RMSE)
    j_l1, j_dram = ttnn.to_torch(j_l1).double(), ttnn.to_torch(j_dram).double()
    check(f"solve_from_l1_injection[{shape}]", j_l1, j_dram, pcc=INV_PCC, rmse=INV_RMSE)


@ONE_CHIP
def test_frame_alpha(mesh_device):
    """`FrameKDAAlpha` from the frame means vs float64 at the production shape: 37 frame means, frames 1..35 read
    out, this device's 2 heads of a TP device's 1792 channels; la's three parts summed."""
    gen = torch.Generator().manual_seed(21)
    first, frames, frames_all, hidden, channels = 1, 35, 37, 5376, 1792
    mean = 0.5 * torch.randn(1, 1, frames_all, hidden, generator=gen)
    down = (torch.randn(hidden, HEAD_DIM, generator=gen) / hidden**0.5).bfloat16()
    up = (torch.randn(HEAD_DIM, channels, generator=gen) / HEAD_DIM**0.5).bfloat16()
    bias = -2.0 + 0.5 * torch.randn(1, 1, 1, channels, generator=gen)
    scale = torch.exp(0.3 * torch.randn(channels // HEAD_DIM, generator=gen)).repeat_interleave(HEAD_DIM)
    scale = scale.reshape(1, 1, 1, -1)
    delta = mean.double() @ down.double() @ up.double() + bias.double()
    la_ref = (-F.softplus(delta) * scale.double()).clamp_min(math.log(1e-12))[0, 0, :, : HEADS * HEAD_DIM]
    alpha_ref = la_ref.exp()[first : first + frames].reshape(frames, HEADS, 1, HEAD_DIM)

    alpha, la = kernels.frame_alpha(
        _to_device(mean, mesh_device),
        _to_device(down, mesh_device, ttnn.bfloat16),
        _to_device(up, mesh_device, ttnn.bfloat16),
        _to_device(bias, mesh_device),
        _to_device(scale, mesh_device),
        first=first,
        frames=frames,
        heads=HEADS,
    )
    la_out = ttnn.to_torch(la).double()[0].sum(0)[first : first + frames]
    check("frame_alpha", ttnn.to_torch(alpha).double(), alpha_ref, pcc=FP32_PCC, rmse=FP32_RMSE)
    check("frame_alpha_log", la_out, la_ref[first : first + frames], pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("kind", ["correlated", "random", "strong"])
def test_delta_solve(mesh_device, kind):
    """`Diag(alpha) (I + A)^-1` (as its bf16 hi + lo parts) and `B (I + A)^-1` vs the reference's Cholesky, 35 frames
    of 1008 tokens."""
    gen = torch.Generator().manual_seed(9)
    frames = 35
    key, value, beta = _stats(frames, HEADS, TOKENS_PER_FRAME, kind, gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    alpha = _alpha((frames, HEADS, HEAD_DIM), gen)
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)

    (t_hi, t_lo), j = kernels.delta_solve(
        _to_device(a_ref, mesh_device),
        _to_device(b_ref, mesh_device),
        _alpha_device(alpha, mesh_device),
        max_eig=1.0 + TOKENS_PER_FRAME,
    )
    t = ttnn.to_torch(t_hi).double() + ttnn.to_torch(t_lo).double()
    strong = kind == "strong"
    check(
        f"delta_solve_injection[{kind}]",
        ttnn.to_torch(j),
        j_ref,
        pcc=STRONG_PCC if strong else INV_PCC,
        rmse=STRONG_RMSE if strong else INV_RMSE,
    )
    check(
        f"delta_solve_transition[{kind}]",
        t,
        t_ref,
        pcc=STRONG_PCC if strong else FP32_PCC,
        rmse=STRONG_RMSE if strong else FP32_RMSE,
    )


@ONE_CHIP
def test_delta_solve_text(mesh_device):
    """The text state's solve (64 tokens, no alpha) on the cores the frames' solve leaves free, in its launch: the
    frames' outputs equal those of a launch without it, bit for bit; the text injection meets the INV bars."""
    gen = torch.Generator().manual_seed(10)
    frames, text_rows = 35, 64
    a_ref, b_ref = ref.frame_statistics(*_stats(frames, HEADS, TOKENS_PER_FRAME, "correlated", gen))
    ta_ref, tb_ref = ref.frame_statistics(*_stats(1, HEADS, text_rows, "correlated", gen))
    alpha = _alpha((frames, HEADS, HEAD_DIM), gen)
    _, tj_ref = ref.vdn_factor_apply(torch.ones(1, HEADS, HEAD_DIM), ta_ref, tb_ref)

    a, b, ta, tb = (_to_device(x, mesh_device) for x in (a_ref, b_ref, ta_ref, tb_ref))
    alpha_tt = _alpha_device(alpha, mesh_device)
    (t1_hi, t1_lo), j1 = kernels.delta_solve(a, b, alpha_tt, max_eig=1.0 + TOKENS_PER_FRAME)
    (t2_hi, t2_lo), j2, tj = kernels.delta_solve(
        a, b, alpha_tt, max_eig=1.0 + TOKENS_PER_FRAME, extra=(ta, tb, 1.0 + text_rows)
    )
    for name, one, two in (("transition hi", t1_hi, t2_hi), ("transition lo", t1_lo, t2_lo), ("injection", j1, j2)):
        assert torch.equal(ttnn.to_torch(one), ttnn.to_torch(two)), f"frames' {name} differs with the text set"
    check("delta_solve_text_injection", ttnn.to_torch(tj), tj_ref[0:1], pcc=INV_PCC, rmse=INV_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("frames", [35, 102])
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_frame_scan(mesh_device, frames, text_state):
    """Forward and reverse scans vs the reference's `run_scans`, at 35 frames and 102 (error compounds through the
    serial recurrence); the transition as the delta solve writes it, bf16 hi and lo parts."""
    gen = torch.Generator().manual_seed(3)
    key, value, beta = _stats(frames, HEADS, TOKENS_PER_FRAME, "correlated", gen)
    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    t_ref, j_ref = ref.vdn_factor_apply(_alpha((frames, HEADS, HEAD_DIM), gen), a_ref, b_ref)
    start = 0.5 * j_ref[0] if text_state else None
    prefix_ref, suffix_ref = ref.run_scans(t_ref, j_ref, start)

    t_parts = tuple(_to_device(p, mesh_device, ttnn.bfloat16) for p in _split(t_ref.float()))
    start_tt = None if start is None else _to_device(start.unsqueeze(0), mesh_device)
    prefix, suffix = kernels.frame_scan(t_parts, _to_device(j_ref, mesh_device), text_state=start_tt)
    tag = f"{'text_start' if text_state else 'zero_start'}-F{frames}"
    check(f"frame_scan_prefix[{tag}]", ttnn.to_torch(prefix), prefix_ref, pcc=FP32_PCC, rmse=FP32_RMSE)
    check(f"frame_scan_suffix[{tag}]", ttnn.to_torch(suffix), suffix_ref, pcc=FP32_PCC, rmse=FP32_RMSE)


def _la_parts(alpha: torch.Tensor, first: int) -> torch.Tensor:
    """`[F, H, d]` alpha -> log alpha as `frame_alpha` writes it: three bf16 parts `[1, 3, 64, H d]`, frame u at row
    u + first."""
    f, h, d = alpha.shape
    la = torch.zeros(64, h * d)
    la[first : first + f] = torch.log(alpha).reshape(f, h * d)
    parts, rest = [], la
    for _ in range(3):
        parts.append(rest.bfloat16())
        rest = rest - parts[-1].float()
    return torch.stack(parts).unsqueeze(0)


@ONE_CHIP
@pytest.mark.parametrize("text_state", [False, True], ids=["zero_start", "text_start"])
def test_state_gather(mesh_device, text_state):
    """The boundary gather with the anchor frames dropped: 37 frames -> 35 inner frames with rebased c1 bounds."""
    gen = torch.Generator().manual_seed(4)
    total_frames = 37
    f = total_frames - 2
    bounds = [(lo - 1, hi - 1) for lo, hi in ref.window_bounds(total_frames, RADIUS, CHUNK)[1:-1]]
    prefix = torch.randn(f, HEADS, HEAD_DIM, HEAD_DIM, generator=gen)
    suffix = torch.randn(f, HEADS, HEAD_DIM, HEAD_DIM, generator=gen)
    alpha = _alpha((f, HEADS, HEAD_DIM), gen)
    start = torch.randn(HEADS, HEAD_DIM, HEAD_DIM, generator=gen) if text_state else None
    expected = ref.gather_linear_state(prefix.double(), suffix.double(), alpha.double(), bounds, start)

    hi, lo = kernels.state_gather(
        _to_device(prefix, mesh_device),
        _to_device(suffix, mesh_device),
        _to_device(_la_parts(alpha, 1), mesh_device, ttnn.bfloat16),
        bounds,
        first=1,
        text_state=None if start is None else _to_device(start.unsqueeze(0), mesh_device),
    )
    out = ttnn.to_torch(hi).double() + ttnn.to_torch(lo).double()
    tag = "text_start" if text_state else "zero_start"
    check(f"state_gather[{tag}]", out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """The bf16 spacing at |x| (x bf16-valued)."""
    exponent = torch.floor(torch.log2(x.abs().clamp(min=2.0**-126)))
    return 2.0 ** (exponent - 7)


@ONE_CHIP
@pytest.mark.parametrize("shape", ["production", "small"])
def test_readout(mesh_device, shape):
    """The readout prep (q features and gate, launched alone) and the readout vs float64, gated, on the frame-aligned
    layout. The reference rounds where the model's reference does (q features, gate_up's output, the gate, the
    product) and is exact in between; the kernel's SiLU and sigmoid (vdn_sfpu.h) err below 1/100 bf16 ulp before
    those roundings, so nearly every output equals the reference's to the bf16 ulp. Rows outside the frames stay
    zero."""
    gen = torch.Generator().manual_seed(13)
    f, _, slot = PRODUCTION if shape == "production" else SMALL
    row0 = 2 * slot
    total = row0 + (f + 1) * slot
    q_rows = torch.randn(1, 1, total, HEADS * HEAD_DIM, generator=gen).bfloat16()
    state = torch.randn(f, HEADS, HEAD_DIM, HEAD_DIM, generator=gen) / HEAD_DIM**0.5
    weight = 1.0 + 0.1 * torch.randn(HEAD_DIM, generator=gen)
    down = (0.5 * torch.randn(1, 1, total, HEAD_DIM, generator=gen)).bfloat16()
    wg = (torch.randn(HEAD_DIM, HEADS * HEAD_DIM, generator=gen) / HEAD_DIM**0.5).bfloat16()
    bg = (0.5 + 0.5 * torch.randn(1, HEADS * HEAD_DIM, generator=gen)).bfloat16()

    q = q_rows[0, 0, row0 : row0 + f * slot].double().reshape(f, slot, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    query = F.normalize(F.silu(q), dim=-1, eps=1e-6).bfloat16().double()
    hi, lo = _split(state)
    x = query @ (hi.double() + lo.double()).transpose(-2, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.double()
    gate = torch.sigmoid((down[0, 0].double() @ wg.double() + bg.double()).bfloat16().double()).bfloat16().double()
    expected = torch.zeros(total, HEADS * HEAD_DIM, dtype=torch.float64)
    expected[row0 : row0 + f * slot] = x.permute(0, 2, 1, 3).reshape(f * slot, -1) * gate[row0 : row0 + f * slot]
    expected = expected.bfloat16().double()

    gate_rows = tuple(_to_device(t, mesh_device, ttnn.bfloat16) for t in (down, wg, bg))
    prep = kernels.ReadoutPrep(
        _to_device(q_rows, mesh_device, ttnn.bfloat16), gate_rows, frames=f, row0=row0, frame_stride=slot
    )
    prep.launch()
    w_rows = _to_device(weight.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(), mesh_device)
    out_tt = ttnn.zeros(
        [1, 1, total, HEADS * HEAD_DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device
    )
    state_tt = tuple(_to_device(p, mesh_device, ttnn.bfloat16) for p in (hi, lo))
    kernels.readout(prep, state_tt, w_rows, out_tt)
    prep.release()
    out = ttnn.to_torch(out_tt).double().reshape(total, -1)

    assert bool((out[:row0] == 0).all()) and bool((out[row0 + f * slot :] == 0).all()), "rows outside the frames"
    check(f"readout[{shape}]", out, expected, pcc=BF16_PCC, rmse=BF16_RMSE)
    frame_rows = slice(row0, row0 + f * slot)
    ulps = ((out[frame_rows] - expected[frame_rows]).abs() / _bf16_ulp(expected[frame_rows])).flatten()
    # A gate or q feature whose rounding flips at a tie moves the output by up to about two ulps.
    one, two = ((ulps > n).float().mean().item() for n in (1, 2))
    logger.info(f"readout[{shape}]: outputs more than 1 / 2 bf16 ulps from the reference: {one:.2e} / {two:.2e}")
    assert two < 1e-3, f"readout[{shape}]: {two:.2e} of the outputs more than two bf16 ulps off"


@ONE_CHIP
def test_linear_state_chain(mesh_device):
    """Statistics -> solve (with the text state's on the free cores) -> scans -> gather, as the branch chains them,
    with the anchor frames dropped and the text state on, as the released checkpoints run."""
    gen = torch.Generator().manual_seed(5)
    total_frames, text_rows, slot = 14, 128, 1024
    f = total_frames - 2
    bounds = [(lo - 1, hi - 1) for lo, hi in ref.window_bounds(total_frames, RADIUS, CHUNK)[1:-1]]
    key, value, beta = _stats(f, HEADS, TOKENS_PER_FRAME, "correlated", gen)
    t_key, t_value, t_beta = _stats(1, HEADS, text_rows, "correlated", gen)
    alpha = _alpha((f, HEADS, HEAD_DIM), gen)

    a_ref, b_ref = ref.frame_statistics(key, value, beta)
    ta_ref, tb_ref = ref.frame_statistics(t_key, t_value, t_beta)
    text_ref = 0.5 * ref.vdn_factor_apply(torch.ones(1, HEADS, HEAD_DIM), ta_ref, tb_ref)[1][0]
    t_ref, j_ref = ref.vdn_factor_apply(alpha, a_ref, b_ref)
    prefix_ref, suffix_ref = ref.run_scans(t_ref, j_ref, text_ref)
    expected = ref.gather_linear_state(prefix_ref, suffix_ref, alpha, bounds, text_ref)

    def statistics(k, v, b, stride):
        beta_rows = _to_device(_beta_rows(b, 0, stride, k.shape[0] * stride), mesh_device, ttnn.bfloat16)
        k_tt, v_tt = (_to_device(t, mesh_device, ttnn.bfloat16) for t in (k, v))
        return kernels.frame_statistics(k_tt, v_tt, beta_rows, row0=0, frame_stride=stride)

    a, b = statistics(key, value, beta, slot)
    ta, tb = statistics(t_key, t_value, t_beta, text_rows)
    transition, injection, text_injection = kernels.delta_solve(
        a, b, _alpha_device(alpha, mesh_device), max_eig=1.0 + TOKENS_PER_FRAME, extra=(ta, tb, 1.0 + text_rows)
    )
    text = ttnn.multiply(text_injection, 0.5)
    prefix, suffix = kernels.frame_scan(transition, injection, text_state=text)
    la = _to_device(_la_parts(alpha, 1), mesh_device, ttnn.bfloat16)
    hi, lo = kernels.state_gather(prefix, suffix, la, bounds, first=1, text_state=text)
    out = ttnn.to_torch(hi).double() + ttnn.to_torch(lo).double()
    check("linear_state_chain", out, expected, pcc=INV_PCC, rmse=INV_RMSE)


@ONE_CHIP
@pytest.mark.parametrize("proj", ["k", "v", "q"])
def test_conv_features(mesh_device, proj):
    """`conv_spatial` + `conv_temporal_features` vs the reference's `LinearAttentionSepConv` + SiLU (+ L2 norm for q
    and k). k and v have the short conv, q does not (a 1x1 unit tap, the text rows' path). The output is bf16."""
    gen = torch.Generator().manual_seed(11)
    f, (gh, gw), h = 35, (24, 42), HEADS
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
    x = F.silu(x)
    if proj != "v":
        x = F.normalize(x, dim=-1, eps=1e-6)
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
