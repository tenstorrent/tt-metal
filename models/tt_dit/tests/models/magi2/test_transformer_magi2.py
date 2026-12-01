# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview and refiner DiT modules on a 4x8 Blackhole Galaxy vs the model's own torch modules on CPU
(`reference_shim_magi2.py` imports SandAI-org/MAGI-2-preview @ f68a0f9; set MAGI2_CODE to that clone).

Mesh: sequence-parallel 8 (axis 1), tensor-parallel 4 (axis 0). Weights are seeded random at trained-model scale
(`reference_shim_magi2.randomize_`), loaded strictly from the reference modules' state dicts.

Shapes. Preview: video latent (8, 16, 28) = 3,584 tokens + 250 audio + 98 text = 3,932 tokens (padded to 4,096, 512
rows per device): the production layout (video, audio, text, padding at the end) at 1/15 of the 57,344 video tokens,
so the fp32 CPU reference fits; the attention op itself was tested at 58,106 tokens in stage 1b. Refiner: latent
(16, 16, 24) = 6,144 video tokens in 96 windows of 8x4x4 (radius 2) + 100 text tokens (stage 1b's quick shape).

Bars. bf16 modules: PCC >= 0.9999, RMSE/std <= 1 %; fp32 adapters: 0.99999 / 0.5 %. Modules containing attention
(attention, full layers): the stage 1b lowered bar PCC >= 0.9998, RMSE/std <= 2 %, measured there as ttnn SDPA's
bf16 floor (1.5-1.8 % on structured inputs). Attention inputs are "structured" (as in stage 1b): hidden states share
low-rank token features and the k projection is the q projection plus 15 % noise, so attention is peaked as in a
trained model; the floor grows as attention flattens (k = q + 30 % noise: 1.8-2.2 %, run 246570; i.i.d. q / k:
2.4-4.6 %, stage 1b).

Run: MAGI2_CODE=<clone> pytest models/tt_dit/tests/models/magi2/test_transformer_magi2.py -s --tb=short
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref_ops
from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as tr
from models.tt_dit.models.transformers.magi2.layers_magi2 import (
    MeshLayout,
    PartialRope,
    fourier_rope_table,
    modality_masks,
    padded_len,
)
from models.tt_dit.models.transformers.magi2.ops_magi2 import RefinerWindowLayout
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import vsa_k_chunk_size
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.checks_magi2 import (
    BF16_PCC,
    BF16_RMSE,
    FLOOR_PCC,
    FLOOR_RMSE,
    FP32_PCC,
    FP32_RMSE,
    check,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
ATTN_PCC, ATTN_RMSE = FLOOR_PCC, FLOOR_RMSE  # lowered (stage 1b, measured bf16 SDPA floor); flagged in results
PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT = (8, 16, 28), 250, 98
# The stage 1b "quick" refiner geometry (25 blocks, 1,600 rows per device): smaller shapes put fewer rows per device
# than sparse_ring_sdpa's K chunk, which stage 1b never ran.
REFINER_LATENT, REFINER_TAIL = (16, 16, 24), 100


def _layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _line_coords(n: int) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32)
    z = torch.zeros(n)
    return torch.stack([t, z, z, torch.full((n,), float(n)), z + 1, z + 1, torch.full((n,), float(n)), z + 1, z + 1], 1)


def _structured_hidden(n: int, width: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3) -> torch.Tensor:
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    return z @ torch.randn(rank, width, generator=gen) + noise * torch.randn(n, width, generator=gen)


def _device_topk(moe: tm.CoreMultiHeadMoE, n: int) -> torch.Tensor:
    """The device router's last top-k choice as [heads, n, k]."""
    idx = tensor.to_torch(moe.last_indices, mesh_axes=[None, TP_AXIS, SP_AXIS, None])
    return idx[0, :, :n].long()


def _run_with_routing(core: torch.nn.Module, run, indices: torch.Tensor | None = None):
    """Runs `run()` with the reference CoreMultiHeadMoE `core` routing as the model does (indices None) or with the
    given expert choice and the reference's own probabilities for it. Returns (output, the indices used)."""
    orig, used = type(core)._route, {}

    def route(x_heads):
        if indices is None:
            probs, idx = orig(core, x_heads)
        else:
            h = x_heads.size(1)
            gate = core.gate.view(h, core.num_experts, core.d_head).float()
            scores = torch.sigmoid(torch.einsum("shd,hed->hse", x_heads.float(), gate))
            idx = indices
            probs = F.normalize(scores.gather(-1, idx), p=1, dim=-1, eps=1e-12) * core.config.route_scale
        used["idx"] = idx
        return probs, idx

    core._route = route
    try:
        with torch.no_grad():
            out = run()
    finally:
        del core._route
    return out, used["idx"]


def _agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.sort(-1).values == b.sort(-1).values).all(-1).float().mean().item()


def _tie_k_to_q(linear_qkv: torch.nn.Module, num_modality: int, hq: int, hkv: int, d: int, gen, noise=0.15) -> None:
    """k projection := q projection (kv head j <- q head j * hq / hkv) plus noise: peaked attention. With GQA the
    group's other q heads become the same q head plus their own noise, so every head attends peakedly."""
    with torch.no_grad():
        w = linear_qkv.weight.view(num_modality, (hq + 2 * hkv) * d, -1)
        group = hq // hkv
        noisy = lambda src: (src + noise * src.std() * torch.randn(src.shape, generator=gen)).to(w.dtype)  # noqa
        for j in range(hkv):
            src = w[:, j * group * d : (j * group + 1) * d].float()
            w[:, hq * d + j * d : hq * d + (j + 1) * d] = noisy(src)
            for i in range(1, group):
                w[:, (j * group + i) * d : (j * group + i + 1) * d] = noisy(src)


# ---------------------------------------------------------------- preview geometry


class PreviewTokens:
    """One preview sequence in the reference's order (video, audio, text), padded at its end for the device."""

    def __init__(self, layout: MeshLayout, video=PREVIEW_VIDEO, n_audio=PREVIEW_AUDIO, n_text=PREVIEW_TEXT):
        P, _ = shim.load()
        self.n_video = math.prod(video)
        self.n = self.n_video + n_audio + n_text
        self.padded = padded_len(self.n, layout.sp)
        self.coords = torch.cat([P.get_coords(video, video), _line_coords(n_audio), _line_coords(n_text)])
        self.modality = torch.tensor([0] * self.n_video + [1] * n_audio + [2] * n_text)
        self.video_idx = torch.arange(self.n_video)
        self.audio_idx = torch.arange(self.n_video, self.n_video + n_audio)
        self.text_idx = torch.arange(self.n_video + n_audio, self.n)
        row_modality = torch.cat([self.modality, torch.full((self.padded - self.n,), -1)])
        self.masks = modality_masks(row_modality, layout)
        self.rope_ref = P.ElementWiseFourierEmbed(tm.HEAD_DIM, in_pixels=False, learnable=False)(self.coords)
        table = self.pad(fourier_rope_table(self.coords, tm.HEAD_DIM))
        self.rope = PartialRope(table, tm.HEAD_DIM, layout)
        self.layout = layout
        self.dispatcher = P.ModalityDispatcher(self.modality, 3)
        self.perm, self.inv = self.dispatcher.permute_mapping, self.dispatcher.inv_permute_mapping
        self.varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                      max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip

    def call_ref(self, fn, x: torch.Tensor) -> torch.Tensor:
        """Runs `fn` (a reference layer / sublayer taking hidden states) as `Transformer.forward` does: on the
        dispatcher's permuted order (MAGI's torch.argsort is not stable, so it shuffles tokens within a modality even
        when the modality ids are sorted); returns token order."""
        with torch.no_grad():
            return fn(x[self.perm])[self.inv].float()

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, self.padded - self.n))

    def to_device(self, x: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        return self.layout.rows(self.pad(x.float()).view(1, 1, self.padded, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        return self.layout.rows_to_torch(x).float().view(self.padded, -1)[: self.n]


# ---------------------------------------------------------------- preview tests


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
def test_preview_attention(mesh_device, layer_idx):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(10 + layer_idx)
    cfg = shim.preview_config()
    nm = 3 if layer_idx in tm.MM_LAYERS else 1
    torch_attn = P.TransformerLayer(cfg, layer_idx).attention.eval()
    shim.randomize_(torch_attn, gen)
    _tie_k_to_q(torch_attn.linear_qkv, nm, tm.HEADS, tm.HEADS, tm.HEAD_DIM, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    x = _structured_hidden(tok.n, tm.HIDDEN, gen).bfloat16()
    expected = tok.call_ref(lambda h: torch_attn(h, tok.rope_ref, tok.varlen, tok.dispatcher, torch.tensor([tok.n])), x)

    attn = tm.PreviewAttention(layout, num_modality=nm)
    attn.load_torch_state_dict(torch_attn.state_dict())
    out = tok.to_host(attn(tok.to_device(x), tok.rope, tok.masks, tok.n))
    check(f"preview_attention[{'mm' if nm > 1 else 'single'}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE,
          tokens=tok.n, lowered=True)  # fmt: skip


@GALAXY
@pytest.mark.timeout(1200)
def test_preview_mlp(mesh_device):
    """Dense swiglu7 MLP of a multi-modality layer (0): per-modality norm and weights."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(20)
    torch_mlp = P.TransformerLayer(shim.preview_config(), 0).mlp.eval()
    shim.randomize_(torch_mlp, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    x = torch.randn(tok.n, tm.HIDDEN, generator=gen).bfloat16()
    expected = tok.call_ref(lambda h: torch_mlp(h, tok.dispatcher), x)
    mlp = tm.PreviewMLP(layout, num_modality=3)
    mlp.load_torch_state_dict(torch_mlp.state_dict())
    out = tok.to_host(mlp(tok.to_device(x), tok.masks))
    check("preview_mlp[mm]", out, expected, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tok.n)


@GALAXY
@pytest.mark.timeout(1800)
def test_preview_moe_layer(mesh_device):
    """Multi-head MoE layer (layer 2): 12 heads x 256 experts, top-6, plus shared and per-modality shared experts.

    The router input is the split linear's bf16 output, whose rounding differs between device and CPU, so near-tied
    6th/7th experts flip for a fraction of (head, token) (stage 1b: 0.26 % of flips moved the MoE output by 2.9 %).
    Asserted: top-6 agreement >= 99 %, and the output against the reference fed the device's expert choice (its own
    probabilities). The fully independent comparison is recorded."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(30)
    torch_moe = P.TransformerLayer(shim.preview_config(), 2).mlp.eval()
    shim.randomize_(torch_moe, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    x = torch.randn(tok.n, tm.HIDDEN, generator=gen).bfloat16()
    moe = tm.MultiHeadMoELayer(layout)
    moe.load_torch_state_dict(torch_moe.state_dict())
    out = tok.to_host(moe(tok.to_device(x), tok.masks))
    dev_idx = _device_topk(moe.moe_mlp, tok.n)
    run = lambda: tok.call_ref(lambda h: torch_moe(h, tok.dispatcher), x)  # noqa: E731
    independent, ref_idx = _run_with_routing(torch_moe.moe_mlp, run)  # the reference routes in permuted order
    given, _ = _run_with_routing(torch_moe.moe_mlp, run, dev_idx[:, tok.perm])
    agreement = _agreement(dev_idx, ref_idx[:, tok.inv])
    logger.info(f"top-6 sets equal to the reference's for {agreement:.5f} of (head, token)")
    check("preview_moe_layer_independent_routing", out, independent, pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False,
          agreement=agreement)  # fmt: skip
    check("preview_moe_layer", out, given, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tok.n, agreement=agreement)
    assert agreement >= 0.99, agreement
    # Random routing has no hot experts: force 4 per head (replicated, on each device's own rows) and check again.
    core = moe.moe_mlp
    core.hot_min = 4
    core._drop_ranked()
    out_hot = tok.to_host(moe(tok.to_device(x), tok.masks))
    assert torch.equal(_device_topk(core, tok.n), dev_idx)
    logger.info(f"hot experts per local head {core.ranked['k']}: max |hot - tiered| {float((out_hot - out).abs().max())}")
    assert sum(core.ranked["k"]) > 0
    check("preview_moe_layer_hot", out_hot, given, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tok.n, agreement=agreement)


@GALAXY
@pytest.mark.timeout(900)
def test_moe_router_logits(mesh_device):
    """Router logits x . g (x bf16, gate fp32) vs fp64 on the host for accumulator lane counts in DRAM and L1, at the
    pass test's rows per device (960). Asserted: every configuration at fp32 accumulation level (<= 1e-6 of
    sum |x_j g_j|) with the same top-6 (with the expert bias) as fp64; the top-k mask by scatter gives the same
    routing weights as by comparisons. Logs each configuration's time."""
    import time

    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(31)
    moe = tm.CoreMultiHeadMoE(layout)
    h, d, e, rows = moe.num_heads, moe.d, moe.num_experts, 960 * layout.sp
    gate = torch.randn(h, d, e, generator=gen) / 16
    bias = torch.randn(h, 1, e, generator=gen) * 0.01
    moe.gate.load_torch_tensor(gate)
    moe.expert_bias.load_torch_tensor(bias)
    x = _structured_hidden(rows, h * d, gen).view(rows, h, d).permute(1, 0, 2).bfloat16()  # [h, rows, d]
    axes = [None, TP_AXIS, SP_AXIS, None]
    x_dev = tensor.from_torch(x.view(1, h, rows, d), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=axes)

    ref = torch.einsum("hsd,hde->hse", x.double(), gate.double())
    scale = torch.einsum("hsd,hde->hse", x.double().abs(), gate.double().abs())
    ref_idx = torch.topk(torch.sigmoid(ref) + bias.double(), k=6, dim=-1).indices

    results = {}
    first = {}
    for lanes, l1 in ((16, False), (16, True), (8, True)):
        mode = f"lanes{lanes}{'_l1' if l1 else ''}"
        moe.router_lanes, moe.router_l1 = lanes, l1
        logits = tensor.to_torch(moe.router_logits(x_dev), mesh_axes=axes)[0].double()
        if l1 and not moe.router_l1:
            logger.info(f"router {mode}: L1 fell back to DRAM")
            continue
        if lanes in first:
            logger.info(f"router {mode}: logits identical to {first[lanes][0]}: {torch.equal(logits, first[lanes][1])}")
        else:
            first[lanes] = (mode, logits)
        err = (logits - ref).abs()
        moe.route(x_dev)
        idx = _device_topk(moe, rows)
        agree = _agreement(idx, ref_idx)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(10):
            moe.router_logits(x_dev)
        ttnn.synchronize_device(mesh_device)
        ms = (time.time() - t0) * 100
        t0 = time.time()
        for _ in range(10):
            moe.route(x_dev)
        ttnn.synchronize_device(mesh_device)
        route_ms = (time.time() - t0) * 100
        results[mode] = dict(max_abs=err.max().item(), max_rel=(err / scale).max().item(),
                             mean_rel=(err / scale).mean().item(), top6_vs_fp64=agree, logits_ms=ms,
                             route_ms=route_ms)  # fmt: skip
        logger.info(f"router {mode}: {results[mode]}")
    logger.info(f"router modes: {results}")
    # Top-k mask by scatter vs comparisons: routing weights must be identical.
    weights = {}
    moe.router_lanes, moe.router_l1, mode = 16, True, "lanes16_l1"
    for scatter in (False, True):
        moe.scatter_mask = scatter
        weights[scatter] = tensor.to_torch(moe.route(x_dev), mesh_axes=axes)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(10):
            moe.route(x_dev)
        ttnn.synchronize_device(mesh_device)
        logger.info(f"router {mode}, scatter_mask={scatter} (engaged {moe.scatter_mask}): route ms "
                    f"{(time.time() - t0) * 100:.2f}")  # fmt: skip
    same = torch.equal(weights[False], weights[True])
    logger.info(f"router scatter mask: weights identical {same}, "
                f"max |diff| {(weights[False] - weights[True]).abs().max().item():.3g}")  # fmt: skip
    moe.scatter_mask = True
    moe.router_lanes = tm.CoreMultiHeadMoE.ROUTER_LANES
    assert same
    for mode, r in results.items():
        assert r["max_rel"] <= 1e-6 and r["top6_vs_fp64"] >= 0.9999, (mode, r)


def _round_mantissa(t: torch.Tensor, bits: int) -> torch.Tensor:
    """t rounded to `bits` significant bits (implicit bit included)."""
    m, e = torch.frexp(t.double())
    return torch.ldexp(torch.round(m * 2.0**bits) / 2.0**bits, e).float()


@GALAXY
@pytest.mark.timeout(900)
def test_moe_router_matmul_precision(mesh_device):
    """Where ttnn.matmul (HiFi4, fp32 dest accumulation, fp32 output) loses precision on the router's shape
    (S x 256 @ 256 x 256): max / mean error vs fp64 relative to sum |a_j b_j|, for inputs with few mantissa bits
    (products exact in fewer bits), bf16 inputs, and compute-config variants. Logged only."""
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(32)
    s, k, e = 1024, 256, 256
    a0 = torch.randn(s, k, generator=gen)
    b0 = torch.randn(k, e, generator=gen) / 16
    arch = mesh_device.arch()
    cfg = lambda **kw: ttnn.init_device_compute_kernel_config(arch, **{**dict(  # noqa: E731
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=True), **kw})  # fmt: skip

    def run(name, a, b, dtype=ttnn.bfloat16, compute=None):
        try:
            ad = layout.replicated(a.view(1, 1, *a.shape), dtype=dtype)
            bd = layout.replicated(b.view(1, 1, *b.shape), dtype=dtype)
            out = ttnn.matmul(ad, bd, dtype=ttnn.float32, compute_kernel_config=compute or cfg())
            got = tensor.to_torch(out).double().view(s, -1)
        except Exception as err:  # noqa: BLE001 - log and go on
            logger.info(f"router matmul precision {name}: failed {err}")
            return
        a64, b64 = (a.bfloat16() if dtype == ttnn.bfloat16 else a).double(), (b.bfloat16() if dtype == ttnn.bfloat16
                                                                              else b).double()  # fmt: skip
        ref, scale = a64 @ b64, a64.abs() @ b64.abs()
        rel = (got - ref).abs() / scale
        logger.info(f"router matmul precision {name}: max_rel {rel.max().item():.3g}, mean_rel {rel.mean().item():.3g}")

    run("bf16 full (8b x 8b)", a0, b0)
    run("bf16 full, packer_l1_acc off", a0, b0, compute=cfg(packer_l1_acc=False))
    try:
        run("bf16 full, dst_full_sync", a0, b0, compute=cfg(dst_full_sync_en=True))
    except Exception as err:  # noqa: BLE001
        logger.info(f"router matmul precision dst_full_sync: no such option ({err})")
    for ba, bb in ((1, 8), (3, 3), (4, 4), (5, 6), (6, 6), (8, 4), (8, 1)):
        run(f"{ba}b x {bb}b", _round_mantissa(a0, ba), _round_mantissa(b0, bb))
    run("fp32 inputs", a0, b0, dtype=ttnn.float32)
    # Positive-only terms (no cancellation): accumulation error only grows with the sum.
    run("bf16 full, positive", a0.abs(), b0.abs())
    run("1b x 1b, positive (exact small sums)", _round_mantissa(a0.abs(), 1), _round_mantissa(b0.abs(), 1))


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("mode", [0, 1], ids=["sfpu", "fpu_mac"])
@pytest.mark.parametrize("post", [pytest.param(False, id="pre"), pytest.param(True, id="post")])
def test_mhc_mix(mesh_device, post, mode):
    """The fused mHC stream mix (mhc_mix.py) vs the float64 mix of the same bf16 operands rounded to bf16 once: equal
    up to a different fp32 summation order (rare 1-ulp differences). Asserted for the model's mode (MAGI2_MHC_MODE),
    recorded for the others."""
    from models.tt_dit.models.transformers.magi2.mhc_mix import MODE, mhc_mix

    gen = torch.Generator().manual_seed(77)
    t, c, n = 928, tm.HIDDEN, tm.MHC_STREAMS
    x = torch.randn(t, n * c, generator=gen).bfloat16()
    y = (torch.randn(t, c, generator=gen) * 2).bfloat16()
    comb = torch.rand(t, n * n if post else n, generator=gen).bfloat16()
    hp = (2 * torch.rand(t, n, generator=gen)).bfloat16()

    def dev(a):
        return ttnn.from_torch(a.view(1, 1, *a.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    if post:
        out = mhc_mix(dev(x), dev(comb), n, y=dev(y), post=dev(hp), mode=mode)
    else:
        out = mhc_mix(dev(x), dev(comb), n, mode=mode)
    got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0].float()
    xs = x.double().view(t, n, c)
    if post:
        exp = torch.einsum("toi,tic->toc", comb.double().view(t, n, n), xs) + hp.double()[:, :, None] * y.double()[:, None]
        exp = exp.reshape(t, n * c)
    else:
        exp = torch.einsum("ti,tic->tc", comb.double(), xs)
    exp = exp.float().bfloat16().float()
    diff = (got - exp).abs()
    ulp = exp.abs().clamp(min=1e-30) * 2.0**-7
    mismatch = (diff > 0).float().mean().item()
    name = f"mhc_mix[{'post' if post else 'pre'}-mode{mode}]"
    max_ulp = (diff / ulp).max().item()
    logger.info(f"{name}: mismatch {mismatch:.2e}, max diff/ulp {max_ulp:.3f}")
    asserted = mode == MODE
    check(name, got, exp, pcc=0.99999, rmse=0.001, asserted=asserted, mismatch=mismatch, max_ulp=max_ulp)
    if asserted:
        assert mismatch < 1e-3 and (diff <= ulp * 1.01 + 1e-30).all()


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows", [960, 1888])
def test_mhc_determinism(mesh_device, rows):
    """The fused mixes and the fused Sinkhorn give bitwise the same output on every call and on every device (same
    replicated input), interleaved with other ops that churn the allocator; at the pass's and the batched-CFG rows."""
    from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix
    from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn

    gen = torch.Generator().manual_seed(79)
    t, c, n, repeats = rows, tm.HIDDEN, tm.MHC_STREAMS, 12

    def dev(a, dtype=ttnn.bfloat16):
        return ttnn.from_torch(a.view(1, 1, *a.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def host(a):
        return ttnn.to_torch(a, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))

    x, y = dev(torch.randn(t, n * c, generator=gen)), dev(torch.randn(t, c, generator=gen))
    res, post = dev(torch.rand(t, n * n, generator=gen)), dev(torch.rand(t, n, generator=gen))
    pre = dev(torch.rand(t, n, generator=gen))
    logits = dev(torch.randn(t, n * n, generator=gen), ttnn.float32)
    sk = MHCSinkhorn(mesh_device, 0.5, torch.randn(n * n, generator=gen), 1.0)
    cases = {
        "mix_post": lambda: mhc_mix(x, res, n, y=y, post=post),
        "mix_pre": lambda: mhc_mix(x, pre, n),
        "sinkhorn_fused": lambda: sk(logits, fused=True),
        "sinkhorn_ttnn": lambda: sk(logits),
    }
    first, bad = {}, {}
    for it in range(repeats):
        junk = [ttnn.multiply(x, 1.5 + it), ttnn.exp(logits)]  # other programs and allocations in between
        for name, fn in cases.items():
            out = host(fn())
            per_dev = (out != out[:1]).any().item()  # devices disagree
            if name not in first:
                first[name] = out
            diff = (out != first[name]).float().mean().item()
            if per_dev or diff:
                bad.setdefault(name, []).append((it, per_dev, diff))
        del junk
    logger.info(f"MHC DETERMINISM rows {rows}: {bad or 'all bitwise equal'}")
    assert not bad, bad


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_time(mesh_device):
    """Timing only (logged): per call, the host's time to issue and the wall time with the device (calls back to back,
    one synchronize at the end) of the fused mixes, the eltwise post-mix, and the Sinkhorn, at the pass's rows."""
    import time

    from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix
    from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn

    gen = torch.Generator().manual_seed(78)
    t, c, n, calls = 960, tm.HIDDEN, tm.MHC_STREAMS, 40

    def dev(a, dtype=ttnn.bfloat16):
        return ttnn.from_torch(a.view(1, 1, *a.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    x, y = dev(torch.randn(t, n * c, generator=gen)), dev(torch.randn(t, c, generator=gen))
    res, post = dev(torch.rand(t, n * n, generator=gen)), dev(torch.rand(t, n, generator=gen))
    pre = dev(torch.rand(t, n, generator=gen))
    logits = dev(torch.randn(t, n * n, generator=gen), ttnn.float32)
    sk = MHCSinkhorn(mesh_device, 0.5, torch.randn(n * n, generator=gen), 1.0)

    def eltwise_post():
        res32, post32 = ttnn.typecast(res, ttnn.float32), ttnn.typecast(post, ttnn.float32)
        rc = [ttnn.slice(res32, [0, 0, 0, k], [1, 1, t, k + 1]) for k in range(n * n)]
        pc = [ttnn.slice(post32, [0, 0, 0, k], [1, 1, t, k + 1]) for k in range(n)]
        st = [ttnn.typecast(ttnn.slice(x, [0, 0, 0, j * c], [1, 1, t, (j + 1) * c]), ttnn.float32) for j in range(n)]
        y32 = ttnn.typecast(y, ttnn.float32)
        new = []
        for i in range(n):
            acc = ttnn.multiply(y32, pc[i])
            for j in range(n):
                acc = ttnn.add(acc, ttnn.multiply(st[j], rc[i * n + j]))
            new.append(ttnn.typecast(acc, ttnn.bfloat16))
        return ttnn.concat(new, dim=-1)

    cases = {
        "mix_post": lambda: mhc_mix(x, res, n, y=y, post=post, mode=0),
        "mix_pre": lambda: mhc_mix(x, pre, n, mode=0),
        "eltwise_post": eltwise_post,
        "sinkhorn": lambda: sk(logits),
        "sinkhorn_fused": lambda: sk(logits, fused=True),
        "one_small_op": lambda: ttnn.multiply(logits, 2.0),
        "mix_post_fpu_mac": lambda: mhc_mix(x, res, n, y=y, post=post, mode=1),
    }
    out = {}
    for name, fn in cases.items():
        fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        out[name] = (round(1000 * (t1 - t0) / calls, 3), round(1000 * (t2 - t0) / calls, 3))
        logger.info(f"MHC TIME {name}: host issue {out[name][0]} ms, wall {out[name][1]} ms per call")
    logger.info(f"MHC TIME {out}")


@GALAXY
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-dense"), pytest.param(2, id="moe")])
def test_preview_layer(mesh_device, layer_idx):
    """One full preview layer with the mHC residual (4 streams x 3072), on a bf16 residual of unit scale.

    Asserted at the attention bar (lowered, stage 1b): with these weights the attention update is as large as the
    residual, so the layer output carries the SDPA floor. MoE layer: compared with the reference fed the device's
    expert choice (see test_preview_moe_layer); the independent comparison and the agreement are recorded."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(40 + layer_idx)
    nm = 3 if layer_idx in tm.MM_LAYERS else 1
    torch_layer = P.TransformerLayer(shim.preview_config(), layer_idx).eval()
    shim.randomize_(torch_layer, gen)
    _tie_k_to_q(torch_layer.attention.linear_qkv, nm, tm.HEADS, tm.HEADS, tm.HEAD_DIM, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    s = _structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    layer = tm.PreviewLayer(layout, layer_idx)
    layer.load_torch_state_dict(torch_layer.state_dict())
    out = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
    run = lambda: tok.call_ref(  # noqa: E731
        lambda h: torch_layer(h, tok.rope_ref, tok.varlen, tok.dispatcher, torch.tensor([tok.n])), s
    )
    details = {"tokens": tok.n, "lowered": True}
    if layer_idx in tm.MOE_LAYERS:
        core = torch_layer.mlp.moe_mlp
        dev_idx = _device_topk(layer.mlp.moe_mlp, tok.n)
        independent, ref_idx = _run_with_routing(core, run)  # the reference routes in permuted order
        expected, _ = _run_with_routing(core, run, dev_idx[:, tok.perm])
        details["agreement"] = _agreement(dev_idx, ref_idx[:, tok.inv])
        check(f"preview_layer_independent_routing[{layer_idx}]", out, independent, pcc=ATTN_PCC, rmse=ATTN_RMSE,
              asserted=False, **details)  # fmt: skip
    else:
        with torch.no_grad():
            expected = run()
    delta, delta_ref = out - s.float(), expected - s.float()
    check(f"preview_layer_update[{layer_idx}]", delta, delta_ref, pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False,
          **details)  # fmt: skip
    # Determinism: the same input again, both paths, bitwise.
    for fast in (True, False):
        layer.fused_mix = layer.fold_norm = fast
        a = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
        b = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
        msg = f"{(a != b).float().mean().item():.3e} of outputs differ, max {(a - b).abs().max().item():.3e}"
        if fast:
            msg += f"; vs the first fast call: {(a != out).float().mean().item():.3e}"
        logger.info(f"LAYER DETERMINISM [{layer_idx}] {'fast' if fast else 'eltwise'} mHC: {msg}")
    # The eltwise mHC path (unfused stream mixes, unfolded norm), recorded: the fast path must not move the numbers.
    # (MoE: the eltwise run routes on its own, compared with the reference fed the fast run's expert choice.)
    layer.fused_mix = layer.fold_norm = False
    out_slow = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
    check(f"preview_layer_eltwise_mhc[{layer_idx}]", out_slow, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False,
          **details)  # fmt: skip
    check(f"preview_layer_fast_vs_eltwise_mhc[{layer_idx}]", out, out_slow, pcc=BF16_PCC, rmse=BF16_RMSE,
          asserted=False, tokens=tok.n)  # fmt: skip
    check(f"preview_layer[{layer_idx}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, **details)


@GALAXY
@pytest.mark.timeout(900)
def test_preview_adapters(mesh_device):
    """PreAdapter (per-modality fp32 linears 48 / 64 / 5120 -> 12288) and PostAdapter (fp32 norm + linear)."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(50)
    acfg = P.AdapterConfig(hidden_size=tm.HIDDEN, num_attention_heads=tm.HEADS, text_in_channels=5120,
                           video_in_channels=48, audio_in_channels=64, virtual_width_factor=tm.MHC_STREAMS)  # fmt: skip
    torch_pre, torch_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    shim.randomize_(torch_pre, gen)
    shim.randomize_(torch_post, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    x = torch.zeros(tok.n, 5120)
    x[tok.video_idx, :48] = torch.randn(len(tok.video_idx), 48, generator=gen)
    x[tok.audio_idx, :64] = torch.randn(len(tok.audio_idx), 64, generator=gen)
    x[tok.text_idx] = torch.randn(len(tok.text_idx), 5120, generator=gen)
    s = torch.randn(tok.n, tm.HIDDEN * tm.MHC_STREAMS, generator=gen).bfloat16()
    with torch.no_grad():
        expected_pre, rope = torch_pre(x, tok.coords, tok.video_idx, tok.audio_idx, tok.text_idx,
                                       torch.zeros(0, dtype=torch.long))  # fmt: skip
        expected_post = torch_post(s, tok.video_idx, tok.audio_idx)
    rope_table = fourier_rope_table(tok.coords, tm.HEAD_DIM)
    check("preview_rope_table", rope_table, rope, pcc=FP32_PCC, rmse=FP32_RMSE)

    pre, post = tm.PreAdapter(layout), tm.PostAdapter(layout)
    pre.load_torch_state_dict(torch_pre.state_dict())
    post.load_torch_state_dict(torch_post.state_dict())
    out_pre = tok.to_host(pre(tok.to_device(x, dtype=ttnn.float32), tok.masks))
    check("preview_pre_adapter", out_pre, expected_pre, pcc=FP32_PCC, rmse=FP32_RMSE, tokens=tok.n)
    out_post = tok.to_host(post(tok.to_device(s), tok.masks))
    check("preview_post_adapter", out_post, expected_post, pcc=FP32_PCC, rmse=FP32_RMSE, tokens=tok.n)


# ---------------------------------------------------------------- refiner


class RefinerTokens:
    """One refiner sequence: video tokens in 8x4x4 window-block order, then the text tail; device rows from
    `RefinerWindowLayout`."""

    def __init__(self, layout: MeshLayout, latent=REFINER_LATENT, n_tail=REFINER_TAIL):
        P, R = shim.load()
        self.geometry = ref_ops.RefinerWindowGeometry(latent, (8, 4, 4), (2, 2, 2), n_tail)
        shim.WindowMask.geometry = self.geometry
        g = self.geometry
        self.n = g.n_tokens
        # sparse_ring_sdpa needs every worker core to hold the same number of (head, Q block) pairs (stage 1b): pad the
        # shards so 8 heads x blocks per shard split evenly over an 8x8 worker grid.
        natural = RefinerWindowLayout(g, layout.sp).bps
        self.worker = (8, 8)
        self.rows = RefinerWindowLayout(g, layout.sp, blocks_per_shard=8 * math.ceil(natural / 8))
        video_coords = P.get_coords(latent, latent)[g.video_order()]
        self.coords = torch.cat([video_coords, _line_coords(n_tail)])
        self.modality = torch.tensor([0] * g.n_video + [2] * n_tail)
        tor = self.rows.token_of_row
        self.real = tor >= 0
        row_modality = torch.full((self.rows.padded_len,), -1)
        row_modality[self.real] = self.modality[tor[self.real]]
        self.masks = modality_masks(row_modality, layout, extras=False)  # as RefinerSequence
        self.rope_ref = R.ElementWiseFourierEmbed(tr.HEAD_DIM, in_pixels=False, learnable=False)(self.coords)
        self.rope = PartialRope(self.to_rows(fourier_rope_table(self.coords, tr.HEAD_DIM)), tr.HEAD_DIM, layout)
        self.routing = self.rows.upload(layout.mesh_device, 4, layout.sp_axis)  # RefinerAttention heads_per_call
        self.k_chunk = vsa_k_chunk_size(self.rows.rows_per_shard)
        self.dispatcher = R.ModalityDispatcher(self.modality, 3)
        self.layout = layout

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.rows.padded_len, x.shape[-1], dtype=torch.float32)
        out[self.real] = x[self.rows.token_of_row[self.real]].float()
        return out

    def to_device(self, x: torch.Tensor, dtype) -> ttnn.Tensor:
        return self.layout.rows(self.to_rows(x).view(1, 1, self.rows.padded_len, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        flat = self.layout.rows_to_torch(x).float().view(self.rows.padded_len, -1)
        out = torch.zeros(self.n, flat.shape[-1])
        out[self.rows.token_of_row[self.real]] = flat[self.real]
        return out

    def call_ref(self, module, x: torch.Tensor) -> torch.Tensor:
        """Runs a reference layer / sublayer as `Transformer.forward` does: on hidden states in the dispatcher's
        permuted order (MAGI's torch.argsort is not stable, so it shuffles tokens within a modality even when the
        modality ids are sorted), returning token order."""
        d = self.dispatcher
        with torch.no_grad():
            if module.__class__.__name__ == "MLP":
                y = module(x[d.permute_mapping], d)
            else:
                y = module(x[d.permute_mapping], *self.ref_args())
        return y[d.inv_permute_mapping].float()

    def ref_args(self):
        d = self.dispatcher
        varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                 max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip
        handler = SimpleNamespace(q_ranges=None, k_ranges=None, attn_type_map=None, max_seqlen_q=self.n)
        return (self.rope_ref, d.permute_mapping, d.inv_permute_mapping, varlen, handler, d, [self.n])


@GALAXY
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
def test_refiner_attention(mesh_device, layer_idx):
    _, R = shim.load()
    gen = torch.Generator().manual_seed(60 + layer_idx)
    nm = 3 if layer_idx in tr.MM_LAYERS else 1
    torch_attn = R.TransformerLayer(shim.refiner_config(), layer_idx).attention.eval()
    shim.randomize_(torch_attn, gen)
    _tie_k_to_q(torch_attn.linear_qkv, nm, tr.Q_HEADS, tr.KV_HEADS, tr.HEAD_DIM, gen)
    layout = _layout(mesh_device)
    tok = RefinerTokens(layout)
    x = _structured_hidden(tok.n, tr.HIDDEN, gen)  # fp32 residual (layers >= 1)
    expected = tok.call_ref(torch_attn, x)
    attn = tr.RefinerAttention(layout, num_modality=nm, k_chunk=tok.k_chunk, worker=tok.worker)
    attn.load_torch_state_dict(torch_attn.state_dict())
    out = tok.to_host(attn(tok.to_device(x, ttnn.float32), tok.rope, tok.masks, tok.routing, tok.rows.padded_len))
    nv = tok.geometry.n_video
    for label, rows in (("video rows", slice(0, nv)), ("tail rows", slice(nv, tok.n))):
        check(f"refiner_attention_diag[{layer_idx}] {label}", out[rows], expected[rows], pcc=ATTN_PCC,
              rmse=ATTN_RMSE, asserted=False)  # fmt: skip
    check(f"refiner_attention[{'mm' if nm > 1 else 'single'}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE,
          tokens=tok.n, lowered=True)  # fmt: skip


@GALAXY
@pytest.mark.timeout(1200)
def test_refiner_mlp(mesh_device):
    """Refiner swiglu7 MLP of a multi-modality layer (1), intermediate 10920 (padded per device)."""
    _, R = shim.load()
    gen = torch.Generator().manual_seed(70)
    torch_mlp = R.TransformerLayer(shim.refiner_config(), 1).mlp.eval()
    shim.randomize_(torch_mlp, gen)
    layout = _layout(mesh_device)
    tok = RefinerTokens(layout)
    x = torch.randn(tok.n, tr.HIDDEN, generator=gen)
    expected = tok.call_ref(torch_mlp, x)
    mlp = tr.RefinerMLP(layout, num_modality=3)
    mlp.load_torch_state_dict(torch_mlp.state_dict())
    out = tok.to_host(mlp(tok.to_device(x, ttnn.float32), tok.masks))
    check("refiner_mlp[mm]", out, expected, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tok.n)


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-bf16-in"), pytest.param(2, id="single-fp32-in")])
def test_refiner_layer(mesh_device, layer_idx):
    _, R = shim.load()
    gen = torch.Generator().manual_seed(80 + layer_idx)
    nm = 3 if layer_idx in tr.MM_LAYERS else 1
    torch_layer = R.TransformerLayer(shim.refiner_config(), layer_idx).eval()
    shim.randomize_(torch_layer, gen)
    _tie_k_to_q(torch_layer.attention.linear_qkv, nm, tr.Q_HEADS, tr.KV_HEADS, tr.HEAD_DIM, gen)
    layout = _layout(mesh_device)
    tok = RefinerTokens(layout)
    x = _structured_hidden(tok.n, tr.HIDDEN, gen)
    in_dtype = ttnn.bfloat16 if layer_idx == 0 else ttnn.float32
    if layer_idx == 0:
        x = x.bfloat16()
    expected = tok.call_ref(torch_layer, x)
    layer = tr.RefinerLayer(layout, layer_idx, k_chunk=tok.k_chunk, worker=tok.worker)
    layer.load_torch_state_dict(torch_layer.state_dict())
    out = tok.to_host(layer(tok.to_device(x, in_dtype), tok.rope, tok.masks, tok.routing, tok.rows.padded_len))
    check(f"refiner_layer_update[{layer_idx}]", out - x.float(), expected - x.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE,
          asserted=False, tokens=tok.n)  # fmt: skip
    check(f"refiner_layer[{layer_idx}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, tokens=tok.n, lowered=True)
    logger.info(f"refiner layer {layer_idx}: {tok.rows.rows_per_shard} rows per device, k chunk {tok.k_chunk}")
