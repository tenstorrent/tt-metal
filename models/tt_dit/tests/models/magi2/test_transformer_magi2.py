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
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import expert_kernel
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
# Session 24: with the routed experts at HiFi2 (a74, the lossless default) and the router's input linear at HiFi4
# (MAGI2_SPLIT_HIFI4, default) the MoE layer's RMSE/std is 1.08 % (PCC 0.99997; 257477) against 0.79 % with HiFi4 experts
# (257478) and 0.59 % all HiFi4 (256190): the bar for the MoE layer checks is lowered to 1.5 % with HiFi2 experts (flagged
# in stage 4's results; MAGI2_EXPERT_HIFI4=1 / MAGI2_HIFI4=1 keep the 1 % bar).
MOE_RMSE = BF16_RMSE if os.environ.get("MAGI2_EXPERT_HIFI4", "0") == "1" or os.environ.get("MAGI2_HIFI4", "0") == "1" \
    else 0.015  # fmt: skip
PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT = (8, 16, 28), 250, 98
# The stage 1b "quick" refiner geometry (25 blocks, 1,600 rows per device): smaller shapes put fewer rows per device
# than sparse_ring_sdpa's K chunk, which stage 1b never ran.
REFINER_LATENT, REFINER_TAIL = (16, 16, 24), int(os.environ.get("MAGI2_REFINER_TAIL", 100))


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


# a35 NaN diagnostics (opt-in: MAGI2_DIAG_TESTS=1), so the unit step stays under its 15 min
DIAG_TESTS = pytest.mark.skipif(os.environ.get("MAGI2_DIAG_TESTS") != "1", reason="NaN diagnostic, MAGI2_DIAG_TESTS=1")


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
    moe.moe_mlp.fused_experts = False  # the tiered path first; the fused one below
    out = tok.to_host(moe(tok.to_device(x), tok.masks))
    dev_idx = _device_topk(moe.moe_mlp, tok.n)
    run = lambda: tok.call_ref(lambda h: torch_moe(h, tok.dispatcher), x)  # noqa: E731
    independent, ref_idx = _run_with_routing(torch_moe.moe_mlp, run)  # the reference routes in permuted order
    given, _ = _run_with_routing(torch_moe.moe_mlp, run, dev_idx[:, tok.perm])
    agreement = _agreement(dev_idx, ref_idx[:, tok.inv])
    logger.info(f"top-6 sets equal to the reference's for {agreement:.5f} of (head, token)")
    check("preview_moe_layer_independent_routing", out, independent, pcc=BF16_PCC, rmse=MOE_RMSE, asserted=False,
          agreement=agreement)  # fmt: skip
    check("preview_moe_layer", out, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n, agreement=agreement)
    assert agreement >= 0.99, agreement
    # Routed experts as one fused op (unified_routed_expert_moe, precise mode): same routing, same bars.
    core = moe.moe_mlp
    core.fused_experts = True
    expk, combk = tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"]
    # the ops (unified_routed_expert_moe, post_combine_reduce) first, then the expert-parallel and combine kernels
    tm.EXPERT_KERNEL["on"] = tm.COMBINE_KERNEL["on"] = False
    out_fused = tok.to_host(moe(tok.to_device(x), tok.masks))
    assert torch.equal(_device_topk(core, tok.n), dev_idx)
    logger.info(f"fused experts: max |fused - tiered| {float((out_fused - out).abs().max())}")
    check("preview_moe_layer_fused", out_fused, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n, agreement=agreement)
    # The routing-weight all-to-all (bit-identical) and the K-concatenated output linears: on (above) vs off
    assert tm.MOE_A2A["on"] and tm.MOE_KCAT["on"] and tm.MOE_HEADS["on"], (tm.MOE_A2A, tm.MOE_KCAT, tm.MOE_HEADS)
    for name, flag in (("a2a", tm.MOE_A2A), ("heads", tm.MOE_HEADS), ("kcat", tm.MOE_KCAT)):
        flag["on"] = False
        out_off = tok.to_host(moe(tok.to_device(x), tok.masks))
        flag["on"] = True
        diff = float((out_fused - out_off).abs().max())
        logger.info(f"MoE {name} on vs off: max |diff| {diff}, PCC {torch.corrcoef(torch.stack([out_fused.flatten().float(), out_off.flatten().float()]))[0, 1].item():.7f}")
        if name in ("a2a", "heads"):
            assert diff == 0.0, (name, diff)
    tm.EXPERT_KERNEL["on"] = tm.COMBINE_KERNEL["on"] = True
    expidx = tm.EXPIDX["on"]
    tm.EXPIDX["on"] = False
    out_expk = tok.to_host(moe(tok.to_device(x), tok.masks))
    assert torch.equal(_device_topk(core, tok.n), dev_idx)
    logger.info(f"expert kernel: max |expk - fused op| {float((out_expk - out_fused).abs().max())}, "
                f"max |expk - tiered| {float((out_expk - out).abs().max())}")  # fmt: skip
    check("preview_moe_layer_expk", out_expk, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n, agreement=agreement)
    if layout.sp == 8 and os.environ.get("MAGI2_R2_TEST", "0") == "1":
        # a58 ring2 (compact routing, own + previous group, per-call split): without the split (balance off), the
        # same pairs on the same devices (fp32 combine order of a token's pairs only); with it, pairs move to the next
        # device (bf16 reduce-scatter order). Both at the bars.
        r2_on, r2_bal = tm.R2["on"], tm.R2["balance"]
        tm.EXPIDX["on"] = True
        out_idx = tok.to_host(moe(tok.to_device(x), tok.masks))
        for bal in (False, True):
            tm.R2["on"], tm.R2["balance"] = True, bal
            calls = tm.R2["calls"]
            out_r2 = tok.to_host(moe(tok.to_device(x), tok.masks))
            assert tm.R2["calls"] > calls, "ring2 path not engaged"
            assert torch.equal(_device_topk(core, tok.n), dev_idx)
            pcc_r2 = torch.corrcoef(torch.stack([out_r2.flatten().float(), out_idx.flatten().float()]))[0, 1].item()
            logger.info(f"ring2 balance={bal}: max |r2 - expidx| {float((out_r2 - out_idx).abs().max())}, "
                        f"PCC {pcc_r2:.7f}")  # fmt: skip
            check(f"preview_moe_layer_r2{'_bal' if bal else ''}", out_r2, given, pcc=BF16_PCC, rmse=MOE_RMSE,
                  tokens=tok.n, agreement=agreement)  # fmt: skip
        tm.R2["on"], tm.R2["balance"] = r2_on, r2_bal
        core._drop_fused()
    if os.environ.get("MAGI2_EXPIDX_TEST") == "1":  # routing index as kernels (a24): bit-identical to the index ops
        tm.EXPIDX["on"] = True
        calls = tm.EXPIDX.get("calls", 0)
        out_expidx = tok.to_host(moe(tok.to_device(x), tok.masks))
        tm.EXPIDX["on"] = expidx
        assert tm.EXPIDX.get("calls", 0) > calls, "routing index kernels not engaged"
        logger.info(f"routing index kernels: max |expidx - expk| {float((out_expidx - out_expk).abs().max())}")
        check("preview_moe_layer_expidx", out_expidx, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n,
              agreement=agreement)  # fmt: skip
        assert torch.equal(out_expidx, out_expk)
    tm.EXPIDX["on"] = expidx
    tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"] = expk, combk
    core.fused_experts = False
    # Random routing has no hot experts: force 4 per head (replicated, on each device's own rows) and check again.
    core.hot = True  # off by default (MAGI2_HOT=0 since 174c4a0e)
    core.hot_min = 4
    core._drop_ranked()
    out_hot = tok.to_host(moe(tok.to_device(x), tok.masks))
    assert torch.equal(_device_topk(core, tok.n), dev_idx)
    logger.info(f"hot experts per local head {core.ranked['k']}: max |hot - tiered| {float((out_hot - out).abs().max())}")
    assert sum(core.ranked["k"]) > 0
    check("preview_moe_layer_hot", out_hot, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n, agreement=agreement)


@GALAXY
@pytest.mark.timeout(1800)
def test_moe_r2(mesh_device):
    """a58 ring2 MoE block (transformer_magi2.R2): the MoE layer (layer 2, random weights) on the default path (expert
    kernel + routing index kernels) vs ring2 without the balance (compact routing; same pairs per device) and with it
    (whole experts moved to the next SP device). Each vs the reference fed the device's expert choice, at the bars.
    MAGI2_R2_TEST_ROWS: rows per device (default the test size's)."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(30)
    torch_moe = P.TransformerLayer(shim.preview_config(), 2).mlp.eval()
    shim.randomize_(torch_moe, gen)
    layout = _layout(mesh_device)
    if layout.sp != 8:
        pytest.skip("ring2 needs 8 SP devices")
    tok = PreviewTokens(layout)
    x = torch.randn(tok.n, tm.HIDDEN, generator=gen).bfloat16()
    moe = tm.MultiHeadMoELayer(layout)
    moe.load_torch_state_dict(torch_moe.state_dict())
    core = moe.moe_mlp
    assert core.fused_experts and tm.EXPERT_KERNEL["on"] and tm.EXPIDX["on"]
    tm.R2["on"] = False
    out = tok.to_host(moe(tok.to_device(x), tok.masks))
    dev_idx = _device_topk(core, tok.n)
    run = lambda: tok.call_ref(lambda h: torch_moe(h, tok.dispatcher), x)  # noqa: E731
    given, _ = _run_with_routing(torch_moe.moe_mlp, run, dev_idx[:, tok.perm])
    check("moe_r2_base", out, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n)
    from models.tt_dit.models.transformers.magi2 import ring2

    try:
        for bal in (False, True):
            tm.R2["on"], tm.R2["balance"] = True, bal
            calls = tm.R2["calls"]
            ring2.PACK["check"] = not bal
            out_r2 = tok.to_host(moe(tok.to_device(x), tok.masks))
            ring2.PACK["check"] = False
            if not bal:
                logger.info(f"ring2 pack kernel vs ttnn ops (round mode, bitwise equal, mismatches): {ring2.PACK['check_log']}")
                assert any(eq for rm, eq, _ in ring2.PACK["check_log"] if rm == ring2.PACK["round"]), ring2.PACK["check_log"]
            assert tm.R2["calls"] > calls, "ring2 path not engaged"
            assert torch.equal(_device_topk(core, tok.n), dev_idx)
            pcc = torch.corrcoef(torch.stack([out_r2.flatten().float(), out.flatten().float()]))[0, 1].item()
            logger.info(f"ring2 balance={bal}: max |r2 - base| {float((out_r2 - out).abs().max())}, PCC {pcc:.7f}")
            check(f"moe_r2{'_bal' if bal else ''}", out_r2, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n)
            if not bal:  # the same pairs on the same devices: only a token's fp32 pair order in the combine changes
                assert pcc > 0.99999, pcc
        # a70 s23: the MoE data path as one token-and-accumulator ring program (moe_ring.py): another bf16 order of
        # the SP sum; PCC >= 0.9999 and RMSE <= 1 % vs ring2, at the bars vs the reference; 3 calls (persistent
        # buffers; the last with the per-hop deals without a search), all bit-identical to each other
        from models.tt_dit.models.transformers.magi2 import moe_ring

        ts_mr = tok.padded // layout.sp // 32
        parts_mr0, fast_mr0 = moe_ring.MR["parts"], moe_ring.MR["fast"]
        moe_ring.MR["parts"] = max(1, min(parts_mr0, ts_mr // 2))
        outs_mr = []
        split_mr0 = moe_ring.MR["split"]
        hopg_mr0 = moe_ring.MR["hopg"]
        merged_mr0 = moe_ring.MR["merged"]
        reps = [int(v) for v in os.environ.get("MAGI2_MRING_TEST_REPS", "0+1+2+3+4+5+6+7+8+9").replace(",", "+").split("+")]
        for rep in reps:  # (3, 4: split senders; 5-7: deal groups 0xAA, 0x54, 0x24; 8, 9: merged work cores)
            moe_ring.MR["on"], moe_ring.MR["fast"] = True, (3 if rep == 2 else 0)
            moe_ring.MR["split"] = int(rep in (3, 4))
            moe_ring.MR["hopg"] = {5: 0xAA, 6: 0x54, 7: 0x24, 9: 0xAA, 10: 0xAA}.get(rep, 0xFE)
            moe_ring.MR["merged"] = int(rep >= 8)
            moe_ring.MR["lag"] = 2 if rep in (10, 11) else 1  # (10, 11: merged, combine two deals behind; a70 s24)
            moe_ring.MR["prow0"] = 2 if rep >= 12 else 0  # (12, 13: merged, grid rows 0 / 1 combine only)
            moe_ring.MR["pslow"] = 60 if rep >= 14 else 0  # (14, 15: those rows at 60 % of the expert budget)
            moe_ring.MR["cbuf"] = 2 if rep == 16 else 1  # (16: and a double-buffered combine)
            if rep == 17:  # separate expert / combine cores, g170, rows 0 / 1 at 60 % of the expert budget
                moe_ring.MR["merged"], moe_ring.MR["hopg"] = 0, 0xAA
            moe_ring.MR["crows"] = 2 if rep in (18, 20) else 0
            moe_ring.MR["psplit"] = int(rep in (19, 20, 21))  # (19: g170, 20: g170 + combine rows, 21: per hop; split)
            moe_ring.MR["rsplit"] = int(rep in (22, 23))  # (22: g170, 23: g170 + combine rows; y reads on both RISCs)
            moe_ring.MR["mlast"] = int(rep in (24, 25, 27))  # (24: g170, 25: per hop; accumulators end at the owner)
            moe_ring.MR["cfid"] = 2 if rep in (26, 27) else 4  # (26: g170, 27: g170 + k1; combine at HiFi2)
            moe_ring.MR["dyn"] = int(rep in (28, 29))  # (28: g170, 29: per hop; items in arrival order, bitwise)
            moe_ring.MR["stag"] = {30: 1, 31: 2, 32: 3, 33: 3}.get(rep, 0)  # (ringx 30-33: stag v1 / v2 / core classes)
            moe_ring.MR["wcost"] = 12 if rep == 33 else 0  # (33: whole-expert units)
            moe_ring.MR["ws"] = {34: 0, 35: 2, 36: 3}.get(rep, -1)  # (ringx 34-36: weight-resident experts, 0 / 2 / 3)
            if rep in (30, 31, 32, 33, 34, 35, 36):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["crows"] = 0, 0, 0, 0
                moe_ring.MR["hopg"] = 0xFE
            if rep in (28, 29):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["crows"] = 0, 0, 0, 0
                moe_ring.MR["hopg"] = 0xAA if rep == 28 else 0xFE
            if rep in (26, 27):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["crows"] = 0, 0, 0, 0
                moe_ring.MR["hopg"] = 0xAA
            if rep in (24, 25):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["crows"] = 0, 0, 0, 0
                moe_ring.MR["hopg"] = 0xAA if rep == 24 else 0xFE
            if rep in (22, 23):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["hopg"] = 0, 0, 0, 0xAA
                moe_ring.MR["crows"] = 2 if rep == 23 else 0
            if rep in (19, 20, 21):
                moe_ring.MR["merged"], moe_ring.MR["prow0"], moe_ring.MR["pslow"] = 0, 0, 0
                moe_ring.MR["hopg"] = 0xFE if rep == 21 else 0xAA
            if rep == 18:  # separate cores, g170, the combine on grid rows 0 / 1, the experts on the rest
                moe_ring.MR["merged"], moe_ring.MR["hopg"], moe_ring.MR["prow0"], moe_ring.MR["pslow"] = 0, 0xAA, 0, 0
            if rep in (12, 14):
                moe_ring.MR["hopg"] = 0xAA
            calls = moe_ring.MR["calls"]
            out_mr = tok.to_host(moe(tok.to_device(x), tok.masks))
            moe_ring.MR["on"] = False
            assert moe_ring.MR["calls"] > calls, "moe_ring path not engaged"
            a, b = out_mr.flatten().float(), out_r2.flatten().float()
            pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
            rel = float(((a - b).pow(2).mean().sqrt() / b.std()).item())
            logger.info(f"a70 moe_ring call {rep} (parts {moe_ring.MR['parts']}, fast {moe_ring.MR['fast']}, split {moe_ring.MR['split']}, hopg {moe_ring.MR['hopg']:#x}, merged {moe_ring.MR['merged']}): max "
                        f"|mring - r2| {float((a - b).abs().max())}, PCC {pcc:.7f}, RMSE/std {rel:.5f}")  # fmt: skip
            check("moe_r2_mring", out_mr, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n)  # (ringx: r2's bar)
            assert pcc >= 0.9999 and rel <= 0.01, (pcc, rel)
            if not (moe_ring.MR["psplit"] or moe_ring.MR["mlast"] or moe_ring.MR["cfid"] != 4):  # (not bitwise)
                outs_mr.append(out_mr)
        logger.info(f"a70 moe_ring calls bitwise equal: {[torch.equal(o, outs_mr[0]) for o in outs_mr[1:]]}")
        assert all(torch.equal(o, outs_mr[0]) for o in outs_mr[1:]), "moe_ring calls differ"
        moe_ring.MR["parts"], moe_ring.MR["fast"], moe_ring.MR["split"] = parts_mr0, fast_mr0, split_mr0
        moe_ring.MR["hopg"], moe_ring.MR["merged"], moe_ring.MR["lag"] = hopg_mr0, merged_mr0, 1
        moe_ring.MR["prow0"], moe_ring.MR["pslow"], moe_ring.MR["cbuf"], moe_ring.MR["crows"] = 0, 0, 1, 0
        moe_ring.MR["psplit"], moe_ring.MR["rsplit"], moe_ring.MR["mlast"], moe_ring.MR["cfid"] = 0, 0, 0, 4
        moe_ring.MR["dyn"], moe_ring.MR["stag"], moe_ring.MR["wcost"], moe_ring.MR["ws"] = 0, 0, 0, -1
        if os.environ.get("MAGI2_R2_TEST_MRING_ONLY", "0") == "1":
            return
        # a67: x untilized before the all-gather (row-major gather, 1 or 4 rows per page) and the fast scan / combine
        # loops (ring2.FAST): each bit-identical to ring2
        fast0 = ring2.FAST["on"]
        for xrm, fast in ((0, not fast0), (1, fast0), (4, fast0), (8, fast0), (8, not fast0)):
            tm.R2X["xrm"], ring2.FAST["on"] = xrm, fast
            out_x = tok.to_host(moe(tok.to_device(x), tok.masks))
            logger.info(f"ring2 xrm={xrm} fast={fast} (local rows {tok.n // layout.sp}): max |a67 - r2| "
                        f"{float((out_x - out_r2).abs().max())}")
            assert torch.equal(out_x, out_r2), f"xrm {xrm} fast {fast} not bit-identical"
        # a70: the x all-gather inside the expert program (ring_x): bit-identical to ring2, twice (persistent buffers)
        from models.tt_dit.models.transformers.magi2 import ring_x

        tm.R2X["xrm"], ring2.FAST["on"] = 0, fast0
        ring_x.RING["on"] = True
        fast0 = ring_x.RING["fast"]
        late0 = ring_x.RING["late"]
        hopg0 = ring_x.RING["hopg"]
        for rep in range(11):
            ring_x.RING["fast"] = 0 if rep < 2 else 3  # a70: then the per-hop deals without a search
            ring_x.RING["late"] = 4 if rep >= 4 else 0  # then small experts whole in the last hop
            if rep >= 5:
                ring_x.RING["fast"] = 0
            # a70 s22: hop groups {0}, {1, 2}, {3 .. 7} (with / without late), {0}, {1 .. 7}, per hop
            ring_x.RING["hopg"] = {6: 10, 7: 10, 8: 2, 9: 42}.get(rep, 0xFE)
            ring_x.SEND["split"] = int(rep >= 9)  # a70 s22: reads on the sender core's other RISC
            if rep == 7:
                ring_x.RING["late"] = 0
            calls = ring_x.RING["calls"]
            out_ring = tok.to_host(moe(tok.to_device(x), tok.masks))
            assert ring_x.RING["calls"] > calls, "ring_x path not engaged"
            logger.info(f"a70 ring_x call {rep} (hopg {ring_x.RING['hopg']}, late {ring_x.RING['late']}, split {ring_x.SEND['split']}): max |ring - r2| {float((out_ring - out_r2).abs().max())}, "
                        f"bitwise equal {torch.equal(out_ring, out_r2)}")  # fmt: skip
            fails = getattr(ring_x, "TEST_FAILS", [])
            if not torch.equal(out_ring, out_r2):
                fails.append(f"ring_x call {rep} not bit-identical to ring2")
            ring_x.TEST_FAILS = fails
        ring_x.RING["fast"], ring_x.RING["late"], ring_x.RING["hopg"] = fast0, late0, hopg0
        ring_x.SEND["workers"], ring_x.SEND["split"] = 1, 0
        # a70: combine + reduce-scatter as one ring program (ring_rs), without / with ring_x: another bf16 rounding
        # order of the SP sum (fp32 W @ Y + sum, one rounding per step), at the bars and PCC >= 0.9999 vs ring2
        from models.tt_dit.models.transformers.magi2 import ring_rs

        ts = tok.padded // layout.sp // 32
        parts0 = ring_rs.RS["parts"]
        ring_rs.RS["parts"] = max(1, min(parts0, ts // 2))
        ring_rs.RS["on"] = True
        tile0 = ring_rs.RS["tile"]
        outs_rs = []
        workers0 = ring_rs.RS["workers"]
        # (a70 s22: RS_WORKERS=2, a second sender core on a link and direction, hung: 256903; not tested here)
        for ring_on, tile in ((False, 0), (True, 0), (True, 1), (True, 1), (True, 3)):
            ring_x.RING["on"], ring_rs.RS["tile"] = ring_on, min(tile, 1)
            ring_rs.RS["workers"] = 1
            ring_rs.RS["split"] = int(tile == 3)  # (last: a70 s22 split sender, reads on the other RISC)
            calls = ring_rs.RS["calls"]
            out_rs = tok.to_host(moe(tok.to_device(x), tok.masks))
            assert ring_rs.RS["calls"] > calls, "ring_rs path not engaged"
            pcc = torch.corrcoef(torch.stack([out_rs.flatten().float(), out_r2.flatten().float()]))[0, 1].item()
            logger.info(f"a70 ring_rs (ring_x {ring_on}, tile {tile}, parts {ring_rs.RS['parts']}): max |rs - r2| "
                        f"{float((out_rs - out_r2).abs().max())}, PCC {pcc:.7f}")  # fmt: skip
            check("moe_r2_ringrs", out_rs, given, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tok.n)
            assert pcc >= 0.9999, pcc
            outs_rs.append(out_rs)
        logger.info(f"a70 ring_rs tile output bitwise equal to row-major: {torch.equal(outs_rs[2], outs_rs[1])}")
        assert all(torch.equal(o, outs_rs[0]) for o in outs_rs[1:]), "ring_rs variants differ"
        ring_rs.RS["parts"], ring_rs.RS["tile"], ring_rs.RS["workers"] = parts0, tile0, workers0
        ring_rs.RS["split"] = 0
        assert not getattr(ring_x, "TEST_FAILS", []), ring_x.TEST_FAILS
    finally:
        from models.tt_dit.models.transformers.magi2 import moe_ring, ring_rs, ring_x

        moe_ring.MR["on"] = os.environ.get("MAGI2_R2_MRING", "0") == "1"
        ring_x.RING["on"] = os.environ.get("MAGI2_R2_RING", "0") == "1"
        ring_rs.RS["on"] = os.environ.get("MAGI2_R2_RS", "0") == "1"
        tm.R2["on"] = False
        tm.R2X["xrm"] = int(os.environ.get("MAGI2_R2_XRM", "0"))
        ring2.FAST["on"] = os.environ.get("MAGI2_R2_FAST", "0") == "1"


def _zipf_routing(hl: int, n: int, e: int, ec: int, k: int, s: float, gen: torch.Generator) -> torch.Tensor:
    """[1, hl, n, ec] fp32 routing weights of one device's ec experts: per head, top-k of e by Gumbel-perturbed
    log-popularity (popularity of the expert of rank r ~ (r + 1)^-s, ranks shuffled), weights uniform in [0.1, 1)."""
    out = torch.zeros(1, hl, n, ec)
    for hh in range(hl):
        logp = -s * torch.log(torch.randperm(e, generator=gen).float() + 1.0)
        u = torch.rand(n, e, generator=gen).clamp_min(1e-9)
        idx = (logp - torch.log(-torch.log(u))).topk(k, dim=-1).indices  # [n, k]
        w = torch.zeros(n, e).scatter_(1, idx, 0.1 + 0.9 * torch.rand(n, k, generator=gen))
        out[0, hh] = w[:, :ec]
    return out


def _expk_stamp_stats(s: torch.Tensor, exp_tiles=None) -> dict:
    """Per-core stamps of the expert kernel (expert_kernel.CFG["stamp"]; one device) -> load-balance summary in wall
    clock ticks from the earliest reader start: plan time, first output, end; least-squares end ~ a * tiles + b *
    units + c over the cores that did work."""
    s = (s.to(torch.int64) & 0xFFFFFFFF).reshape(-1, expert_kernel.STAMP_WORDS)
    units, tiles = s[:, 1].double(), s[:, 2].double()
    t0 = s[:, 3].min()
    rel = lambda col: ((s[:, col] - t0) & 0xFFFFFFFF).double()  # noqa: E731
    end, plan, first_out = rel(7), ((s[:, 4] - s[:, 3]) & 0xFFFFFFFF).double(), rel(6)
    busy = tiles > 0
    out = {
        "cores": int(s.shape[0]), "busy_cores": int(busy.sum()), "units": int(units.sum()), "tiles": int(tiles.sum()),
        "tiles_max": int(tiles.max()), "units_max": int(units.max()), "plan_ticks_max": int(plan.max()),
        "end_ticks_max": int(end.max()), "end_ticks_mean_busy": int(end[busy].mean()) if busy.any() else 0,
        "end_ticks_min_busy": int(end[busy].min()) if busy.any() else 0,
        "first_out_ticks_mean": int(first_out[busy].mean()) if busy.any() else 0,
    }  # fmt: skip
    if busy.sum() >= 4:
        a = torch.stack([tiles[busy], units[busy], torch.ones(int(busy.sum()), dtype=torch.float64)], 1)
        coef = torch.linalg.lstsq(a, end[busy].unsqueeze(1)).solution.flatten()
        out["fit_ticks_per_tile"], out["fit_ticks_per_unit"], out["fit_ticks_const"] = [round(v, 1) for v in coef.tolist()]
    samples, throttled = s[:, 8].sum().item(), s[:, 9].sum().item()
    out["throttled_frac"] = round(throttled / max(samples, 1), 4)  # firmware matmul throttle flag while waiting
    out["throttle_flag_end"] = sorted(set(s[:, 10].tolist()))[:4]
    worst = int(end.argmax())
    out["worst_core"] = {"tiles": int(tiles[worst]), "units": int(units[worst])}
    if exp_tiles is not None:  # end time vs the row tiles of the core's first expert (shared hot experts?)
        g0 = s[:, 11]
        et = torch.tensor([int(exp_tiles[int(g)]) if 0 <= int(g) < len(exp_tiles) else 0 for g in g0.tolist()])
        out["worst_core"]["first_expert_tiles"] = int(et[worst])
        hot = busy & (et > 24)
        out["end_mean_hot_shared"] = int(end[hot].mean()) if hot.any() else 0
        out["end_mean_other"] = int(end[busy & ~hot].mean()) if (busy & ~hot).any() else 0
        out["hot_shared_cores"] = int(hot.sum())
        out["raw"] = [[int(tiles[i]), int(units[i]), int(end[i]) // 1000, int(et[i]), int(g0[i]) & 0xFFFF]
                      for i in range(s.shape[0])]  # fmt: skip
    return out


def _traced_ms(mesh_device, fn, reps: int = 4) -> float:
    """Device time per call (ms): reps calls captured in a trace, replayed 3 times (no host dispatch in the time).
    The calls' outputs stay alive until the trace is released (nothing is allocated meanwhile)."""
    import time

    fn()
    ttnn.synchronize_device(mesh_device)
    outs = []
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(reps):
        outs.append(fn())
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(3):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    ms = (time.time() - t0) * 1000 / (3 * reps)
    ttnn.release_trace(mesh_device, tid)
    del outs
    return round(ms, 3)


GALAXY_TRACE = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 64_000_000}, id="4x8")],
    indirect=True,
)


@GALAXY_TRACE
@pytest.mark.timeout(3600)
def test_expert_kernel_time(mesh_device):
    """Routed experts of the fused MoE path at the pass test's rows (n = 14,848 per head group and device): the
    expert-parallel kernel (expert_kernel.py) vs unified_routed_expert_moe on the same inputs. Per-call time of the
    routed rows alone and of the whole routed part with the combine (synchronized, mean of 10 calls), and the combined
    outputs on vs off. Routing: top-6 of 256 per head with Zipf expert popularity (s in MAGI2_EXPK_ZIPF, default
    "1.2,0"), random weights at trained scale. A timing run, not a unit test: opt-in (MAGI2_EXPK_TIME=1)."""
    import json
    import time

    if os.environ.get("MAGI2_EXPK_TIME") != "1":
        pytest.skip("timing run: MAGI2_EXPK_TIME=1")
    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, e, d, inter, hl, ec = core.num_heads, core.num_experts, core.d, core.inter, core.local_heads, core.local_experts
    gen = torch.Generator().manual_seed(11)
    state = {
        "gate": torch.randn(h * e, d, generator=gen) * 0.05,
        "router.expert_bias": torch.zeros(h * e),
        "W_gate": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_up": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_down": (torch.randn(h * e, inter, d, generator=gen) * inter**-0.5).bfloat16(),
    }
    core.load_torch_state_dict(state)
    del state
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    x_all = layout.replicated(torch.randn(1, hl, n, d, generator=gen), dtype=ttnn.bfloat16)
    first = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    results = {}
    for s in [float(v) for v in os.environ.get("MAGI2_EXPK_ZIPF", "1.2,0").replace(";", ",").split(",")]:
        wl_host = _zipf_routing(hl, n, e, ec, core.top_k, s, gen)
        loads = (wl_host > 0).sum(2)[0]  # [hl, ec]
        wl = layout.replicated(wl_host)
        mask = ttnn.gtz(wl)
        rank, x_rm, x_row_index, counts = core._fused_inputs(x_all, mask)
        res = {"max_load": int(loads.max()), "rows": int(loads.sum()), "row_tiles": int(((loads + 31) // 32).sum())}

        def timed(fn):  # ms per call, mean of 10 synchronized calls
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(10):
                fn()
            ttnn.synchronize_device(mesh_device)
            return round((time.time() - t0) * 100, 3)

        # the parts on their own: index ops (_fused_inputs), the combine kernel, post_combine_reduce
        res["index_ops_ms"] = timed(lambda: core._fused_inputs(x_all, mask))
        tm.EXPERT_KERNEL["on"] = True
        y = core._routed_rows(x_rm, x_row_index, counts, n)
        region = core._fused_consts(n)[4]
        row_index = ttnn.typecast(ttnn.where(mask, ttnn.add(rank, region), float(core.SKIP_ROW)), ttnn.uint32)
        rm = ttnn.ROW_MAJOR_LAYOUT
        ri = ttnn.to_layout(ttnn.reshape(row_index, [1, 1, hl * n, ec]), rm)
        wf = ttnn.to_layout(ttnn.reshape(wl, [1, 1, hl * n, ec]), rm)
        wt = ttnn.to_layout(ttnn.reshape(ttnn.typecast(wl, ttnn.bfloat16), [1, 1, hl * n, ec]), rm)
        res["combine_kernel_ms"] = timed(lambda: expert_kernel.combine(y, ri, wf, core.SKIP_ROW, min(core.top_k, ec)))
        res["post_combine_reduce_ms"] = timed(lambda: ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y, wt, expert_dim=3, output_memory_config=ttnn.DRAM_MEMORY_CONFIG, combine_row_index=ri,
            skip_row=core.SKIP_ROW))  # fmt: skip
        # the model's parts with the routing index kernels (MAGI2_EXPIDX): index, x to row-major, combine_idx
        if expert_kernel.index_supported(wl):
            res["routing_index_ms"] = timed(lambda: expert_kernel.routing_index(wl))
            res["x_to_rm_ms"] = timed(lambda: ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), rm))
            _, _, tables = expert_kernel.routing_index(wl)
            ref_c = None
            for cp, cd in ((0, 0), (1, 0), (0, 1)):
                expert_kernel.CFG.update(cpipe=cp, cdense=cd)
                res[f"combine_idx_ms[cpipe={cp},cdense={cd}]"] = timed(
                    lambda: expert_kernel.combine_idx(y, wl, tables, min(core.top_k, ec)))
                c_out = first(expert_kernel.combine_idx(y, wl, tables, min(core.top_k, ec))).flatten()
                if ref_c is None:
                    ref_c = c_out
                else:
                    res[f"combine_idx_maxdiff[cpipe={cp},cdense={cd}]"] = (c_out - ref_c).abs().max().item()
                    res[f"combine_idx_pcc[cpipe={cp},cdense={cd}]"] = round(
                        torch.corrcoef(torch.stack([c_out, ref_c]))[0, 1].item(), 8)
            expert_kernel.CFG.update(cpipe=0, cdense=0)
        ttnn.deallocate(y)
        logger.info(f"EXPERT KERNEL zipf {s} parts: {res}")
        outs = {}
        for on in (False, True):
            tm.EXPERT_KERNEL["on"] = on
            tm.COMBINE_KERNEL["on"] = on
            core._drop_fused()

            def rows():
                y = core._routed_rows(x_rm, x_row_index, counts, n)
                ttnn.deallocate(y)

            def full():
                return core._fused_experts(x_all, wl, mask)

            for fn, name in ((rows, "routed_rows_ms"), (full, "routed_and_combine_ms")):
                out = fn()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(10):
                    out = fn()
                ttnn.synchronize_device(mesh_device)
                res[f"{name}_{'on' if on else 'off'}"] = round((time.time() - t0) * 100, 3)
                logger.info(f"EXPERT KERNEL zipf {s} so far: {res}")
            outs[on] = first(out)
        # expert kernel with the old combine (post_combine_reduce): the combine kernel's share
        tm.COMBINE_KERNEL["on"] = False
        out = core._fused_experts(x_all, wl, mask)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(10):
            out = core._fused_experts(x_all, wl, mask)
        ttnn.synchronize_device(mesh_device)
        res["routed_and_combine_ms_expk_oldcombine"] = round((time.time() - t0) * 100, 3)
        oc = first(out).flatten()
        tm.COMBINE_KERNEL["on"] = True
        diff = (outs[True] - outs[False]).abs().max().item()
        a, b = outs[True].flatten(), outs[False].flatten()
        res["pcc_on_vs_off"] = round(torch.corrcoef(torch.stack([a, b]))[0, 1].item(), 8)
        res["max_diff_on_vs_off"] = diff
        res["rel_rmse_on_vs_off"] = round(((a - b).pow(2).mean().sqrt() / b.std()).item(), 6)
        res["pcc_expk_oldcombine_vs_off"] = round(torch.corrcoef(torch.stack([oc, b]))[0, 1].item(), 8)
        res["max_diff_expk_oldcombine_vs_off"] = (oc - b).abs().max().item()
        # kernel configurations (MAGI2_EXPK_SWEEP: "nb=4+mt=12+xrows=12/..."): routed rows time, output vs the op
        default = dict(expert_kernel.CFG)
        sweep = os.environ.get("MAGI2_EXPK_SWEEP", "")
        sweep_file = os.path.join(os.path.dirname(__file__), "expk_sweep.txt")  # overrides the variable if present
        if os.path.exists(sweep_file):
            with open(sweep_file) as f:
                sweep = f.read().strip()
        # the default kernel's routed rows (device 0) and which rows are valid: a configuration's rows vs these
        y_ref = first(core._routed_rows(x_rm, x_row_index, counts, n)).reshape(-1, d)
        cnt0 = first(counts).flatten().long()
        valid = torch.zeros(y_ref.shape[0], dtype=torch.bool)
        for g in range(cnt0.numel()):
            valid[g * n : g * n + int(cnt0[g])] = True
        for spec in [c for c in sweep.split("/") if c]:
            expert_kernel.CFG.update({k: int(v) for k, v in (kv.split("=") for kv in spec.split("+"))})
            try:
                y = core._routed_rows(x_rm, x_row_index, counts, n)
                y_s = first(y).reshape(-1, d)
                res[f"rows_bitwise[{spec}]"] = bool(torch.equal(y_s[valid], y_ref[valid]))
                res[f"rows_maxdiff[{spec}]"] = (y_s[valid].float() - y_ref[valid].float()).abs().max().item()
                ttnn.deallocate(y)
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(10):
                    ttnn.deallocate(core._routed_rows(x_rm, x_row_index, counts, n))
                ttnn.synchronize_device(mesh_device)
                res[f"routed_rows_ms[{spec}]"] = round((time.time() - t0) * 100, 3)
                if expert_kernel.CFG["stamp"]:
                    res[f"stamps[{spec}]"] = _expk_stamp_stats(
                        ttnn.to_torch(ttnn.get_device_tensors(expert_kernel.LAST_STAMP[0])[0]),
                        ((loads + 31) // 32).flatten().tolist())
                    logger.info(f"EXPERT KERNEL stamps [{spec}]: "
                                f"{ {k: v for k, v in res[f'stamps[{spec}]'].items() if k != 'raw'} }")  # fmt: skip
                o = first(core._fused_experts(x_all, wl, mask)).flatten()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(10):  # the whole routed part (routing index, rows, combine), as in the model
                    core._fused_experts(x_all, wl, mask)
                ttnn.synchronize_device(mesh_device)
                res[f"full_ms[{spec}]"] = round((time.time() - t0) * 100, 3)
                res[f"pcc_vs_off[{spec}]"] = round(torch.corrcoef(torch.stack([o, b]))[0, 1].item(), 8)
                res[f"maxdiff_vs_kernel[{spec}]"] = (o - outs[True].flatten()).abs().max().item()  # vs default CFG
            except Exception as ex:  # noqa: BLE001 - e.g. L1 too small for a configuration
                res[f"error[{spec}]"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            expert_kernel.CFG.clear()
            expert_kernel.CFG.update(default)
        # device times (traced, no host dispatch): MAGI2_EXPK_TRACE="<spec>/<spec>..." configurations ("base" = CFG)
        for spec in [c for c in os.environ.get("MAGI2_EXPK_TRACE", "").split("/") if c]:
            if spec != "base":
                expert_kernel.CFG.update({k: int(v) for k, v in (kv.split("=") for kv in spec.split("+"))})
            try:
                core._drop_fused()
                res[f"dev_rows_ms[{spec}]"] = _traced_ms(mesh_device, lambda: core._routed_rows(x_rm, x_row_index,
                                                                                                counts, n))  # fmt: skip
                res[f"dev_full_ms[{spec}]"] = _traced_ms(mesh_device, lambda: core._fused_experts(x_all, wl, mask))
                if expert_kernel.index_supported(wl):
                    y_t = core._routed_rows(x_rm, x_row_index, counts, n)
                    _, _, tables_t = expert_kernel.routing_index(wl)
                    res[f"dev_index_ms[{spec}]"] = _traced_ms(mesh_device, lambda: expert_kernel.routing_index(wl))
                    res[f"dev_combine_ms[{spec}]"] = _traced_ms(
                        mesh_device, lambda: expert_kernel.combine_idx(y_t, wl, tables_t, min(core.top_k, ec)))
                    ttnn.deallocate(y_t)
            except Exception as ex:  # noqa: BLE001
                res[f"error_trace[{spec}]"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            expert_kernel.CFG.clear()
            expert_kernel.CFG.update(default)
        core._drop_fused()
        logger.info(f"EXPERT KERNEL zipf {s}: {res}")
        results[f"zipf_{s}"] = res
    tm.EXPERT_KERNEL["on"] = True
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "expk_time.json"), "w") as f:
            json.dump(results, f, indent=1)
    for z, res in results.items():  # the kernels accumulate in fp32 (op: tf32 copies) and weigh by fp32 (op: bf16)
        if z in ("zipf_1.2", "zipf_0.0"):  # the default cases (Zipf 0.6, on vs the op: 0.99990 at tip f609012a)
            assert res["pcc_on_vs_off"] >= 0.9999, res


@GALAXY
@DIAG_TESTS
@pytest.mark.timeout(1200)
def test_expert_kernel_l1_cache(mesh_device):
    """The expert kernel's reader must not read stale Blackhole RISC L1-cache lines (4 x 16 B, write-through; NoC
    writes do not update it) for the counts / ids it reads by NoC: a diagnostic call (MAGI2_EXPK_DIAG bit 8) leaves
    zeros cached for the counts page's first 64 bytes, as an earlier kernel's reads at those addresses would, and
    the next normal call must give the same combined output as before. With the invalidates (CFG inval=1, default)
    it must be bit-identical and finite; inval=0 (the old kernel) is reported, not asserted."""
    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, e, d, inter, hl, ec = core.num_heads, core.num_experts, core.d, core.inter, core.local_heads, core.local_experts
    gen = torch.Generator().manual_seed(11)
    core.load_torch_state_dict({
        "gate": torch.randn(h * e, d, generator=gen) * 0.05,
        "router.expert_bias": torch.zeros(h * e),
        "W_gate": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_up": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_down": (torch.randn(h * e, inter, d, generator=gen) * inter**-0.5).bfloat16(),
    })  # fmt: skip
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    x_all = layout.replicated(torch.randn(1, hl, n, d, generator=gen), dtype=ttnn.bfloat16)
    devs = lambda t: [ttnn.to_torch(s).float() for s in ttnn.get_device_tensors(t)]  # noqa: E731
    wl = layout.replicated(_zipf_routing(hl, n, e, ec, core.top_k, 1.2, gen))
    assert expert_kernel.index_supported(wl)
    x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), ttnn.ROW_MAJOR_LAYOUT)
    xri, counts, tables = expert_kernel.routing_index(wl)
    slots = min(core.top_k, ec)
    saved = dict(expert_kernel.CFG)
    res = {}
    try:
        # the row tiles each device's plan ran (stamps): stale counts change them; y's unwritten rows could still
        # hold the previous call's values, so the plan is checked as well as the output
        tiles = lambda: [int((s.to(torch.int64) & 0xFFFFFFFF).reshape(-1, expert_kernel.STAMP_WORDS)[:, 2].sum())
                         for s in (ttnn.to_torch(t) for t in ttnn.get_device_tensors(expert_kernel.LAST_STAMP[0]))]  # noqa: E731
        for inval in (1, 0):
            expert_kernel.CFG.update(inval=inval, diag=0, stamp=1)
            ref = devs(expert_kernel.combine_idx(core._routed_rows(x_rm, xri, counts, n), wl, tables, slots))
            ref_tiles = tiles()
            bad, bad_plan, nonfinite = 0, 0, 0
            for _ in range(5):
                expert_kernel.CFG["diag"] = 8
                core._routed_rows(x_rm, xri, counts, n)
                expert_kernel.CFG["diag"] = 0
                out = devs(expert_kernel.combine_idx(core._routed_rows(x_rm, xri, counts, n), wl, tables, slots))
                bad_plan += sum(int(a != b) for a, b in zip(tiles(), ref_tiles))
                bad += sum(int(not torch.equal(a, b)) for a, b in zip(out, ref))
                nonfinite += sum(int((~torch.isfinite(a)).sum()) for a in out)
            res[f"inval={inval}"] = {"devices_differing": bad, "plans_differing": bad_plan, "nonfinite": nonfinite,
                                     "calls": 5, "ref_tiles_dev0": ref_tiles[0],
                                     "ref_finite": all(bool(torch.isfinite(a).all()) for a in ref)}  # fmt: skip
            logger.info(f"EXPERT KERNEL L1 CACHE {res}")
    finally:
        expert_kernel.CFG.clear()
        expert_kernel.CFG.update(saved)
    r1 = res["inval=1"]
    assert r1["devices_differing"] == 0 and r1["plans_differing"] == 0 and r1["nonfinite"] == 0, res


@GALAXY
@DIAG_TESTS
@pytest.mark.timeout(300)
def test_nanwatch_diag(mesh_device):
    """MAGI2_NANWATCH's report with the second check and the reduce-scatter rows: a NaN planted in one row is found
    by both checks."""
    x = torch.randn(1, 3, 64, 256)
    x[0, 1, 5, 7] = float("nan")
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    mask = ttnn.from_torch(torch.ones(1, 3, 64, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    saved = dict(tm.NAN_WATCH)
    tm.NAN_WATCH.update(on=True, items=[])
    logs = []
    handle = logger.add(lambda m: logs.append(str(m)), level="INFO")
    try:
        tm.NAN_WATCH["items"].append([tm._nonfinite_rows(t), tm._nonfinite_rows(t), tm._slots_per_row(mask), 64,
                                      tm._nan_rows_mul0(t)])  # fmt: skip
        tm.NAN_WATCH["items"][-1].append(tm._nonfinite_rows(t))
        tm.nanwatch_report("test")
    finally:
        logger.remove(handle)
        tm.NAN_WATCH.clear()
        tm.NAN_WATCH.update(saved)
    logger.info(f"NANWATCH DIAG TEST: {logs}")
    n_dev = mesh_device.get_num_devices()
    assert any(f"(0, {n_dev}, {n_dev}, {n_dev}, {n_dev})" in m for m in logs), logs


@GALAXY
@DIAG_TESTS
@pytest.mark.timeout(300)
def test_canary_diag(mesh_device):
    """MAGI2_CANARY's helpers run: canaries allocated, one written on purpose is reported, the others are not."""
    saved = dict(tm.CANARY)
    tm.CANARY.update(on=True, items=[], calls=0)
    try:
        tm._canary("a", mesh_device)
        tm.CANARY["calls"] += 1
        tm._canary("b", mesh_device)
        call, site, rows, t = tm.CANARY["items"][-1]
        ones = ttnn.ones(t.shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        ttnn.copy(ones, t)  # simulates a late writer
        logs = []
        handle = logger.add(lambda m: logs.append(str(m)), level="INFO")
        try:
            tm.canary_report("test")
        finally:
            logger.remove(handle)
    finally:
        tm.CANARY.clear()
        tm.CANARY.update(saved)
    hits = [m for m in logs if "CANARY test hit" in m]
    logger.info(f"CANARY DIAG TEST: {logs}")
    assert len(hits) == 1 and "'site': 'b'" in hits[0] and "'mb': 6.0" in hits[0], logs


@GALAXY
@DIAG_TESTS
@pytest.mark.timeout(900)
def test_moe_a2a_poison(mesh_device):
    """a35, step-1 NaN hypothesis: the MoE routing weights' all-to-all (CoreMultiHeadMoE._local_weights:
    all_to_all_async_generic + typecast) signals completion with fused write + semaphore increments that do not flush
    (all_to_all_sender_writer.cpp, flush=false), so the next op could read the output before the remote data landed.
    Each iteration: a NaN-filled tensor of the output's size allocated and freed (the output then lands on NaN
    memory), then _local_weights, no host sync; all outputs checked afterwards against the host's expected values.
    Reports mismatching / non-finite entries per iteration (any = the all-to-all output was read incomplete)."""
    from models.tt_dit.utils import tensor

    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, e, hl, ec = core.num_heads, core.num_experts, core.local_heads, core.local_experts
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    gen = torch.Generator().manual_seed(3)
    w = torch.rand(1, h, n, e, generator=gen)
    w = torch.where(torch.rand(1, h, n, e, generator=gen) < 0.03, w, torch.zeros_like(w)).bfloat16()
    mesh_axes = [None, None, None, None]
    mesh_axes[1], mesh_axes[2] = layout.tp_axis, layout.sp_axis
    w_dev = tensor.from_torch(w, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=mesh_axes)
    shape = list(mesh_device.shape)
    # expected per device (row-major over the mesh): heads of its TP index, experts of its SP index, all rows
    exp = []
    for r in range(shape[0]):
        for c in range(shape[1]):
            ti = r if layout.tp_axis == 0 else c
            si = c if layout.sp_axis == 1 else r
            exp.append(w[:, ti * hl : (ti + 1) * hl, :, si * ec : (si + 1) * ec].float())
    iters = int(os.environ.get("MAGI2_A2A_ITERS", "60"))
    outs = []
    big = int(os.environ.get("MAGI2_A2A_BIG", "1"))
    ttnn.synchronize_device(mesh_device)
    wl0 = core._local_weights(w_dev)  # reference: run alone, then synchronized
    ttnn.synchronize_device(mesh_device)
    ref = [ttnn.to_torch(s_).float() for s_ in ttnn.get_device_tensors(wl0)]
    ref_vs_host = sum(int((~torch.eq(g.reshape(x.shape), x)).sum()) for g, x in zip(ref, exp))
    logger.info(f"MOE A2A POISON: synchronized call vs host expectation: {ref_vs_host} mismatching entries")
    ttnn.synchronize_device(mesh_device)
    for it in range(iters):
        p = ttnn.full([1, hl, n, ec], float("nan"), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        ttnn.deallocate(p)
        if big and it % 2:  # DRAM traffic around the all-to-all (another op's reads / writes in flight)
            q = ttnn.multiply(w_dev, 2.0)
            ttnn.deallocate(q)
        wl = core._local_weights(w_dev)
        assert wl is not None, "all-to-all rejected"
        # mismatches vs the synchronized call, counted on device (one number per device and iteration)
        outs.append(ttnn.sum(ttnn.ne(wl, wl0)))
        ttnn.deallocate(wl)
    bad = []
    for it, o in enumerate(outs):
        per_dev = [float(ttnn.to_torch(s_).float().sum()) for s_ in ttnn.get_device_tensors(o)]
        mism = sum(per_dev)
        if mism:
            bad.append((it, int(mism), [d for d, v in enumerate(per_dev) if v]))
    logger.info(f"MOE A2A POISON: {iters} calls, bad (iteration, mismatching entries, devices): {bad[:20]}")
    assert not bad, bad[:20]


@GALAXY_TRACE
@DIAG_TESTS
@pytest.mark.timeout(900)
def test_moe_x_rm_gather(mesh_device):
    """a35: the MoE's row-major x for the expert kernel, [hl * n, d]: today all-gather of the tile x_heads over SP then
    to_layout of all n rows (the gathered tensor); candidate: to_layout of this device's R = n / sp rows first, then
    the all-gather in row-major. Same values (bitwise); device time of each (traced). Result (job a35-xrm22, n = 14,848):
    bitwise equal, but the row-major all-gather takes 1.85 ms vs 0.36 ms for tile gather + to_layout: rejected."""
    from models.tt_dit.models.transformers.magi2.layers_magi2 import CCL_HYPER
    from models.tt_dit.utils import tensor

    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, d, hl = core.num_heads, core.d, core.local_heads
    gen = torch.Generator().manual_seed(5)
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    x = torch.randn(1, 1, n, h * d, generator=gen)
    mesh_axes = [None, None, None, None]
    mesh_axes[2], mesh_axes[3] = layout.sp_axis, layout.tp_axis
    xd = tensor.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=mesh_axes)
    x_heads = tm._heads(xd, hl, d, True)  # [1, hl, R, d] tile
    ccl, sp = layout.ccl_manager, layout.sp_axis

    def old():
        x_all = ccl.all_gather(x_heads, dim=2, mesh_axis=sp, use_hyperparams=CCL_HYPER["on"])
        return ttnn.to_layout(ttnn.reshape(x_all, [hl * x_all.shape[2], d]), ttnn.ROW_MAJOR_LAYOUT)

    def new(hyper):
        xh = ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT)
        x_all = ccl.all_gather(xh, dim=2, mesh_axis=sp, use_hyperparams=hyper)
        return ttnn.reshape(x_all, [hl * x_all.shape[2], d])

    devs = lambda t: [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]  # noqa: E731
    ref = devs(old())
    res = {"n": n, "rows_per_device": x_heads.shape[2], "old_ms": _traced_ms(mesh_device, old)}
    for hyper in (False, True):
        try:
            out = devs(new(hyper))
            res[f"new_bitwise[hyper={hyper}]"] = all(torch.equal(a, b) for a, b in zip(out, ref))
            res[f"new_ms[hyper={hyper}]"] = _traced_ms(mesh_device, lambda: new(hyper))
        except Exception as ex:  # noqa: BLE001
            res[f"new_error[hyper={hyper}]"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    res["to_rm_local_ms"] = _traced_ms(mesh_device, lambda: ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT))
    res["ag_tile_ms"] = _traced_ms(mesh_device, lambda: ccl.all_gather(x_heads, dim=2, mesh_axis=sp,
                                                                         use_hyperparams=CCL_HYPER["on"]))  # fmt: skip
    logger.info(f"MOE X RM GATHER {res}")
    assert any(res.get(f"new_bitwise[hyper={hy}]") for hy in (False, True)), res


@GALAXY
@DIAG_TESTS
@pytest.mark.timeout(900)
def test_expert_dest_poison(mesh_device):
    """a35, step-1 NaN: dest is not cleared between kernels, and the expert kernel's matmuls / the combine's
    multiply-accumulate add into it from their first acquire. expert_kernel.poison_dest leaves NaN in every core's
    dest (as a kernel that does not clear it would); the routed part run right after it must give the same output as
    without (bit-identical, finite). Cases: poison before the routed part (index kernels, combine_idx), before the
    combine_idx only, before the routed part with the row-index combine (EXPIDX off), and the low-precision path
    (bf8 experts: unified_routed_expert_moe + combine). Poison kinds: dest, L1 from the CB base (unwritten L1 the
    kernels might read), both. Asserted for the default kernels ("fixed"); "legacy" (dzero, fence, czero, inval all 0)
    reported."""
    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, e, d, inter, hl, ec = core.num_heads, core.num_experts, core.d, core.inter, core.local_heads, core.local_experts
    gen = torch.Generator().manual_seed(11)
    core.load_torch_state_dict({
        "gate": torch.randn(h * e, d, generator=gen) * 0.05,
        "router.expert_bias": torch.zeros(h * e),
        "W_gate": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_up": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_down": (torch.randn(h * e, inter, d, generator=gen) * inter**-0.5).bfloat16(),
    })  # fmt: skip
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    x_all = layout.replicated(torch.randn(1, hl, n, d, generator=gen), dtype=ttnn.bfloat16)
    devs = lambda t: [ttnn.to_torch(s).float() for s in ttnn.get_device_tensors(t)]  # noqa: E731
    wl = layout.replicated(_zipf_routing(hl, n, e, ec, core.top_k, 1.2, gen))
    mask = ttnn.gtz(wl)
    slots = min(core.top_k, ec)
    saved = (dict(expert_kernel.CFG), tm.EXPIDX["on"], core.bf8_experts)

    kind = {"dest": True, "l1": False}

    def poison():
        expert_kernel.poison_dest(mesh_device, dest=kind["dest"], l1=kind["l1"])

    def combine_only(p):
        xri, counts, tables = expert_kernel.routing_index(wl)
        x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), ttnn.ROW_MAJOR_LAYOUT)
        y = core._routed_rows(x_rm, xri, counts, n)
        if p:
            poison()
        return expert_kernel.combine_idx(y, wl, tables, slots)

    cases = {
        "idx_all": (True, False, lambda p: core._fused_experts(x_all, wl, mask)),
        "idx_combine": (True, False, combine_only),
        "rowidx_all": (False, False, lambda p: core._fused_experts(x_all, wl, mask)),
        "lowprec_all": (False, True, lambda p: core._fused_experts(x_all, wl, mask)),
    }
    res = {}
    try:
        legacy = {"dzero": 0, "fence": 0, "czero": 0, "inval": 0}
        for cname, kname in [(c, k) for c in ("fixed", "legacy") for k in ("dest", "l1", "both")]:
            expert_kernel.CFG.update(saved[0] if cname == "fixed" else legacy)
            kind.update(dest=kname != "l1", l1=kname != "dest")
            for name, (expidx, bf8, fn) in cases.items():
                tm.EXPIDX["on"] = expidx
                if core.bf8_experts != bf8:
                    core._drop_fused()
                    core.bf8_experts = bf8
                ref = devs(fn(False) if name == "idx_combine" else fn(None))
                bad, nonfinite, maxdiff = 0, 0, 0.0
                for _ in range(3):
                    if name != "idx_combine":
                        poison()
                    out = devs(fn(True) if name == "idx_combine" else fn(None))
                    bad += sum(int(not torch.equal(a, b)) for a, b in zip(out, ref))
                    nonfinite += sum(int((~torch.isfinite(a)).any(-1).sum()) for a in out)
                    fin = [torch.isfinite(a) & torch.isfinite(b) for a, b in zip(out, ref)]
                    maxdiff = max([maxdiff] + [float((a - b)[f].abs().max()) for a, b, f in zip(out, ref, fin)])
                tag = f"{cname} poison={kname} {name}"
                res[tag] = {"devices_differing": bad, "nonfinite_rows": nonfinite, "calls": 3,
                                                "max_diff_finite": maxdiff, "l1_bytes": expert_kernel._POISON_L1.get(id(mesh_device)),
                                                "ref_finite": all(bool(torch.isfinite(a).all()) for a in ref)}  # fmt: skip
                logger.info(f"EXPERT DEST POISON {tag}: {res[tag]}")
    finally:
        expert_kernel.CFG.clear()
        expert_kernel.CFG.update(saved[0])
        tm.EXPIDX["on"] = saved[1]
        if core.bf8_experts != saved[2]:
            core._drop_fused()
            core.bf8_experts = saved[2]
    logger.info(f"EXPERT DEST POISON {res}")
    for k, r in res.items():
        if k.startswith("fixed") and not k.endswith("lowprec_all"):  # the unified op's kernel is not ours
            assert r["devices_differing"] == 0 and r["nonfinite_rows"] == 0 and r["ref_finite"], (k, res)


@GALAXY
@pytest.mark.timeout(1200)
def test_expert_index_kernel(mesh_device):
    """Routing index as kernels (expert_kernel.routing_index / combine_idx, MAGI2_EXPIDX) vs the index ops
    (_fused_inputs + the combine row index) at the pass test's rows (n = 14,848 per head group and device), Zipf 1.2
    and uniform routing: x_row_index (the routed entries) and counts equal, the routed part's output bit-identical;
    per-call times (synchronized, mean of 10) of the index alone and of the whole routed part, off vs on."""
    import json
    import time

    layout = _layout(mesh_device)
    core = tm.CoreMultiHeadMoE(layout)
    h, e, d, inter, hl, ec = core.num_heads, core.num_experts, core.d, core.inter, core.local_heads, core.local_experts
    gen = torch.Generator().manual_seed(11)
    state = {
        "gate": torch.randn(h * e, d, generator=gen) * 0.05,
        "router.expert_bias": torch.zeros(h * e),
        "W_gate": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_up": (torch.randn(h * e, d, inter, generator=gen) * d**-0.5).bfloat16(),
        "W_down": (torch.randn(h * e, inter, d, generator=gen) * inter**-0.5).bfloat16(),
    }
    core.load_torch_state_dict(state)
    del state
    n = int(os.environ.get("MAGI2_EXPK_N", "14848"))
    x_all = layout.replicated(torch.randn(1, hl, n, d, generator=gen), dtype=ttnn.bfloat16)
    dev_all = lambda t: [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]  # noqa: E731
    saved = (tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"], tm.EXPIDX["on"])
    fast_saved = expert_kernel.FAST["on"]
    expert_kernel.FAST["on"] = False  # FAST's dense combine sums in another order: the bitwise check is for the default
    tm.EXPERT_KERNEL["on"] = tm.COMBINE_KERNEL["on"] = True
    results = {}
    try:
        for s in (1.2, 0.0):
            wl_host = _zipf_routing(hl, n, e, ec, core.top_k, s, gen)
            wl = layout.replicated(wl_host)
            mask = ttnn.gtz(wl)
            assert expert_kernel.index_supported(wl)
            _, _, xri_ops, counts_ops = core._fused_inputs(x_all, mask)
            xri_k, counts_k, tables = expert_kernel.routing_index(wl)
            c_ops = [t.view(-1).long() for t in dev_all(counts_ops)]
            c_k = [t.view(-1).long() for t in dev_all(counts_k)]
            ref = (wl_host > 0).sum(2).view(-1).long()  # [hl * ec]
            res = {"counts_equal": all(torch.equal(a, b) for a, b in zip(c_ops, c_k)),
                   "counts_match_host": torch.equal(c_k[0], ref), "max_load": int(ref.max())}  # fmt: skip
            xo, xk = dev_all(xri_ops)[0].view(-1).long(), dev_all(xri_k)[0].view(-1).long()
            routed = torch.zeros(hl * ec * n, dtype=torch.bool)
            for g in range(hl * ec):
                routed[g * n : g * n + int(ref[g])] = True
            res["x_row_index_routed_equal"] = torch.equal(xo[routed], xk[routed])
            res["x_row_index_all_equal"] = torch.equal(xo, xk)
            for t in (xri_k, counts_k, tables[0], tables[1]):
                ttnn.deallocate(t)

            def timed(fn):  # ms per call, mean of 10 synchronized calls
                fn()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(10):
                    fn()
                ttnn.synchronize_device(mesh_device)
                return round((time.time() - t0) * 100, 3)

            def kidx():
                xri, cnt, tabs = expert_kernel.routing_index(wl)
                for t in (xri, cnt, tabs[0], tabs[1]):
                    ttnn.deallocate(t)

            res["index_ops_ms"] = timed(lambda: core._fused_inputs(x_all, mask))
            res["index_kernels_ms"] = timed(kidx)
            outs = {}
            for on in (False, True):
                tm.EXPIDX["on"] = on
                res[f"routed_and_combine_ms_{'on' if on else 'off'}"] = timed(lambda: core._fused_experts(x_all, wl, mask))
                outs[on] = dev_all(core._fused_experts(x_all, wl, mask))
            res["bit_identical"] = all(torch.equal(a, b) for a, b in zip(outs[True], outs[False]))
            res["max_diff_on_vs_off"] = max(float((a.float() - b.float()).abs().max()) for a, b in zip(outs[True], outs[False]))
            logger.info(f"EXPIDX zipf {s}: {res}")
            results[f"zipf_{s}"] = res
    finally:
        tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"], tm.EXPIDX["on"] = saved
        expert_kernel.FAST["on"] = fast_saved
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "expidx.json"), "w") as f:
            json.dump(results, f, indent=1)
    for res in results.values():
        assert res["counts_equal"] and res["counts_match_host"] and res["x_row_index_routed_equal"], res
        assert res["bit_identical"], res


@GALAXY
@pytest.mark.timeout(900)
def test_moe_router_logits(mesh_device):
    """Router logits x . g (x bf16, gate fp32) vs fp64 on the host for accumulator lane counts in DRAM and L1, at the
    pass test's rows per device (960). Asserted: every configuration at fp32 accumulation level (<= 1e-6 of
    sum |x_j g_j|) with the same top-6 (with the expert bias) as fp64; the top-k mask by scatter gives the same
    routing weights as by comparisons. Logs each configuration's time."""
    import time

    from models.tt_dit.models.transformers.magi2 import router_fpu as rf

    rf.FPU["on"] = False  # this test covers the SFPU kernel and the lanes ops (test_router_fpu: the FPU route)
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
    identical = {}
    for lanes, l1, kernel in ((16, False, False), (16, True, False), (8, True, False), (16, True, True),
                              (8, True, True)):  # fmt: skip
        mode = f"lanes{lanes}{'_l1' if l1 else ''}{'_kernel' if kernel else ''}"
        moe.router_lanes, moe.router_l1, moe.router_kernel = lanes, l1, kernel
        logits = tensor.to_torch(moe.router_logits(x_dev), mesh_axes=axes)[0].double()
        if kernel:
            assert moe.router_kernel, "router logits kernel fell back to the ttnn ops"
        if l1 and not moe.router_l1:
            logger.info(f"router {mode}: L1 fell back to DRAM")
            continue
        if lanes in first:
            identical[mode] = torch.equal(logits, first[lanes][1])
            diff = (logits - first[lanes][1]).abs().max().item()
            logger.info(f"router {mode}: logits identical to {first[lanes][0]}: {identical[mode]} (max |diff| {diff:.3g})")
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
    moe.router_lanes, moe.router_l1, moe.router_kernel, mode = 16, True, False, "lanes16_l1"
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
    moe.router_lanes, moe.router_kernel = tm.CoreMultiHeadMoE.ROUTER_LANES, True
    rf.FPU["on"] = os.environ.get("MAGI2_ROUTER_FPU", "1") == "1"
    assert same
    for mode, r in results.items():
        assert r["max_rel"] <= 1e-6 and r["top6_vs_fp64"] >= 0.9999, (mode, r)
    # the kernel is the lanes ops' arithmetic: bit-identical logits
    assert all(identical[m] for m in identical if m.endswith("_kernel")), identical


@GALAXY
@pytest.mark.timeout(900)
def test_row_sumsq(mesh_device):
    """The row sum of squares kernel (router_kernel.row_sumsq) vs fp64 on the host, at the mHC norm's width (12288)
    and the hidden width (3072), 930 rows per device (padded), and per head [1, 4, 930, 128]. Asserted: error <= 1e-6
    of the sum (fp32 accumulation level). Also logs the ttnn path's error (typecast, multiply, ttnn.sum) and both
    times."""
    import time

    from models.tt_dit.models.transformers.magi2 import layers_magi2
    from models.tt_dit.models.transformers.magi2.router_kernel import row_sumsq

    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(33)
    results = {}
    for shape in ((1, 1, 930, 12288), (1, 1, 930, 3072), (1, 4, 930, 128)):
        x = (torch.randn(*shape, generator=gen) * torch.rand(*shape[:-1], 1, generator=gen) * 3).bfloat16()
        xd = layout.replicated(x, dtype=ttnn.bfloat16)
        ref = (x.double() ** 2).sum(-1, keepdim=True)
        got = ttnn.to_torch(ttnn.get_device_tensors(row_sumsq(xd))[0]).double().view(ref.shape)
        layers_magi2.SUMSQ["on"] = False
        old = ttnn.to_torch(ttnn.get_device_tensors(layers_magi2.sumsq(xd))[0]).double().view(ref.shape)
        layers_magi2.SUMSQ["on"] = True
        times = {}
        for name, fn in (("kernel", lambda: row_sumsq(xd)), ("ttnn", lambda: layers_magi2.sumsq(xd))):
            layers_magi2.SUMSQ["on"] = name == "kernel"
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(10):
                fn()
            ttnn.synchronize_device(mesh_device)
            times[name] = round((time.time() - t0) * 100, 3)
        layers_magi2.SUMSQ["on"] = True
        rel = ((got - ref).abs() / ref).max().item()
        rel_old = ((old - ref).abs() / ref).max().item()
        results[str(shape)] = dict(max_rel=rel, ttnn_max_rel=rel_old, ms=times)
        logger.info(f"row_sumsq {shape}: {results[str(shape)]}")
    for shape, r in results.items():
        assert r["max_rel"] <= 1e-6, (shape, r)


@GALAXY
@pytest.mark.timeout(900)
def test_eltwise_kernels(mesh_device):
    """The elementwise kernels (eltwise_kernel.py) against the ttnn ops they replace, same inputs, bitwise: the RMSNorm
    apply of MultiModalityRMSNorm.exact (3 modalities and 1, bf16 and fp32 out, hidden width and per head
    [1, H, R, 128]) and MagiLinear's masked K-concatenation (the linear's output and the concatenated input) on the
    preview test geometry (rows of mixed modality and padding rows on the last devices). Logs each one's time."""
    import time

    from models.tt_dit.models.transformers.magi2 import eltwise_kernel as ek
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm

    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(34)
    tok = PreviewTokens(layout)
    sp_axes = [None, None, SP_AXIS, None]

    def host(t):
        return tensor.to_torch(t, mesh_axes=sp_axes).float()

    def compare(name, fn, flag=None):
        flag = lm.ELTWISE if flag is None else flag
        flag["on"] = False
        ref = host(fn())
        flag["on"] = True
        got = host(fn())
        assert flag["on"], f"{name}: the kernel fell back to the ttnn ops"
        times = {}
        for on in (True, False):
            flag["on"] = on
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(10):
                fn()
            ttnn.synchronize_device(mesh_device)
            times["kernel" if on else "ttnn"] = round((time.time() - t0) * 100, 3)
        flag["on"] = True
        bits_differ = (got.view(torch.int32) != ref.view(torch.int32)).sum().item()
        res = dict(equal=bits_differ == 0, bits_differ=bits_differ, value_equal=bool((got == ref).all()),
                   max_diff=float((got - ref).abs().max()), ms=times)  # fmt: skip
        logger.info(f"ELTWISE {name}: {res}")
        return res

    results = {}
    for nm in (3, 1):
        dim = tm.HIDDEN
        norm = lm.MultiModalityRMSNorm(dim, num_modality=nm, mesh_device=mesh_device)
        norm.load_torch_state_dict({"weight": torch.randn(nm * dim, generator=gen) * 0.3})
        x = tok.to_device((torch.randn(tok.n, dim, generator=gen) * 2).bfloat16())
        m = tok.masks if nm > 1 else None
        qn = lm.MultiModalityRMSNorm(tm.HEAD_DIM, num_modality=nm, mesh_device=mesh_device)
        qn.load_torch_state_dict({"weight": torch.randn(nm * tm.HEAD_DIM, generator=gen) * 0.3})
        xh = torch.randn(1, 6, tok.padded, tm.HEAD_DIM, generator=gen).bfloat16()
        xh_dev = tensor.from_torch(xh, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=sp_axes)
        for wrow in (True, False):  # weight row + broadcast, whole weight tiles
            ek.WROW["on"] = wrow
            for dt in (ttnn.bfloat16, ttnn.float32):
                name = f"norm[{nm}mod,{dim},{dt},wrow={wrow}]"
                results[name] = compare(name, lambda: norm.exact(x, m, dtype=dt))
            name = f"norm[{nm}mod,heads,wrow={wrow}]"
            results[name] = compare(name, lambda: qn.exact(xh_dev, m))
        ek.WROW["on"] = True
    for width, out in ((tm.HIDDEN, 2 * 1280), (768, tm.HIDDEN), (320, tm.HIDDEN)):
        lin = lm.MagiLinear(width, out, layout=layout, mode="replicated", num_modality=3)
        lin.load_torch_state_dict({"weight": torch.randn(3 * out, width, generator=gen) / math.sqrt(width)})
        x = tok.to_device(torch.randn(tok.n, width, generator=gen).bfloat16())
        assert lin.uses_kcat(tok.masks)
        results[f"kcat_linear[{width}]"] = compare(f"kcat_linear[{width}]", lambda: lin(x, tok.masks))
        from models.tt_dit.models.transformers.magi2.eltwise_kernel import mask_kcat

        got = host(mask_kcat(x, list(tok.masks)))
        ref = host(ttnn.concat([ttnn.multiply(x, mb) for mb in tok.masks.bf16], dim=-1))
        results[f"kcat_input[{width}]"] = dict(value_equal=bool((got == ref).all()))
        logger.info(f"ELTWISE kcat_input[{width}]: {results[f'kcat_input[{width}]']}")
    # RoPE apply (q / k after the fp32 norm): x fp32 [1, 6, R, 128] on the test geometry's tables
    xr_host = torch.randn(1, 6, tok.padded, tm.HEAD_DIM, generator=gen) * 3
    xr = tensor.from_torch(xr_host, device=mesh_device, dtype=ttnn.float32, mesh_axes=sp_axes)
    ek.ROPE_ROT["on"] = False  # the kernel with the rotation matmul's output against the ttnn ops: bitwise
    results["rope"] = compare("rope", lambda: tok.rope.apply(xr, dtype=ttnn.bfloat16), flag=ek.ROPE)
    # The rotation inside the kernel (ROPE_ROT): against the ttnn ops on the exact host rotation, bitwise (the rotation
    # matmul is not exact on fp32 x: its max difference to the exact rotation is logged)
    ek.ROPE_ROT["on"] = True
    half = tok.rope.half
    rot_h = torch.zeros_like(xr_host)
    rot_h[..., :half], rot_h[..., half : 2 * half] = -xr_host[..., half : 2 * half], xr_host[..., :half]
    rot_dev = tensor.from_torch(rot_h, device=mesh_device, dtype=ttnn.float32, mesh_axes=sp_axes)
    ref = host(ttnn.add(ttnn.multiply(xr, tok.rope.cos), ttnn.multiply(rot_dev, tok.rope.sin), dtype=ttnn.bfloat16))
    got = host(tok.rope.apply(xr, dtype=ttnn.bfloat16))
    assert ek.ROPE_ROT["on"], "rope: the in-kernel rotation fell back to the matmul"
    rot_mm = host(lm.matmul(xr, tok.rope.rot, dtype=ttnn.float32, compute=tok.rope.compute))
    times = {}
    for on in (True, False):
        ek.ROPE_ROT["on"] = on
        tok.rope.apply(xr, dtype=ttnn.bfloat16)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(10):
            tok.rope.apply(xr, dtype=ttnn.bfloat16)
        ttnn.synchronize_device(mesh_device)
        times["kernel_rot" if on else "matmul_rot"] = round((time.time() - t0) * 100, 3)
    ek.ROPE_ROT["on"] = True
    results["rope_rot"] = dict(value_equal=bool((got == ref).all()), max_diff=float((got - ref).abs().max()),
                               matmul_rot_max_diff=float((rot_mm - rot_h).abs().max()), ms=times)  # fmt: skip
    logger.info(f"ELTWISE rope_rot: {results['rope_rot']}")
    logger.info(f"ELTWISE RESULTS {results}")
    for name, r in results.items():
        assert r["value_equal"], (name, r)  # bitwise too except possibly the sign of zeros on padding rows


def _router_stats(got: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                  ref_idx: torch.Tensor) -> tuple[dict, torch.Tensor]:  # fmt: skip
    """Logits [h, n, E] vs fp64: max / mean error relative to sum |x g|, max error in fp32 ulps of the logit, and
    the fraction of (head, token) whose top-6 set (sigmoid + bias, fp64 on the host) differs from fp64's."""
    err = (got - ref).abs()
    ulp = torch.ldexp(torch.ones_like(ref), torch.frexp(ref.float())[1].to(torch.int32) - 24).double()
    idx = torch.topk(torch.sigmoid(got) + bias.double(), k=6, dim=-1).indices
    return dict(max_rel=(err / scale).max().item(), mean_rel=(err / scale).mean().item(),
                max_ulp=(err / ulp).max().item(), mean_ulp=(err / ulp).mean().item(),
                top6_changed=1.0 - _agreement(idx, ref_idx)), idx  # fmt: skip


@GALAXY
@pytest.mark.timeout(900)
def test_router_fpu(mesh_device):
    """a60: router logits on the matrix unit (router_fpu.py: block-fixed-point bf16 pieces, LoFi, fp32 dest) vs the
    exact SFPU kernel, both against fp64, at MAGI2_FPU_ROWS rows per device (default 7232, the preview's full size).
    Also: x pieces sum back to x exactly and stay in their windows; one piece pair alone matches fp64 of the same pieces
    (lane exactness). Logs errors, top-6 changes vs fp64 and times; asserts nothing."""
    import time

    from models.tt_dit.models.transformers.magi2 import router_fpu as rf

    rf.FPU["on"] = False  # "kernel" below = the SFPU kernel
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(61)
    moe = tm.CoreMultiHeadMoE(layout)
    h, d, e = moe.num_heads, moe.d, moe.num_experts
    rows_dev = int(os.environ.get("MAGI2_FPU_ROWS", "7232"))
    rows = rows_dev * layout.sp
    gate = torch.randn(h, d, e, generator=gen) / 16 * torch.exp(torch.randn(h, d, 1, generator=gen) * 0.5)
    bias = torch.randn(h, 1, e, generator=gen) * 0.01
    moe.gate.load_torch_tensor(gate)
    moe.expert_bias.load_torch_tensor(bias)
    x = _structured_hidden(rows, h * d, gen).view(rows, h, d).permute(1, 0, 2)
    x = x * torch.exp(torch.randn(1, rows, 1, generator=gen))  # row scales
    x[:, :, 7] *= 20.0  # an outlier channel
    x = x.bfloat16()  # [h, rows, d]
    axes = [None, TP_AXIS, SP_AXIS, None]
    x_dev = tensor.from_torch(x.view(1, h, rows, d), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=axes)
    ref = torch.einsum("hsd,hde->hse", x.double(), gate.double())
    scale = torch.einsum("hsd,hde->hse", x.double().abs(), gate.double().abs())
    ref_idx = torch.topk(torch.sigmoid(ref) + bias.double(), k=6, dim=-1).indices
    back = lambda t: tensor.to_torch(t, mesh_axes=axes)[0].double()  # noqa: E731
    res = {}

    def timed(fn, reps=10):
        fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) * 1000 / reps, 3)

    kern = back(moe.router_logits(x_dev))
    res["kernel"], kidx = _router_stats(kern, ref, scale, bias, ref_idx)
    res["kernel"]["ms"] = timed(lambda: moe.router_logits(x_dev))
    logger.info(f"ROUTER FPU kernel: {res['kernel']}")

    # x pieces: exact sum, windows (per row P = 2^floor(log2 max |x|))
    for wx in (7, 5):
        n = 4 if wx == 7 else 6
        pcs = [back(p) for p in rf.split_x(x_dev, wx, n, fp32=True)]
        xd = x.double()
        _, ex = torch.frexp(xd.abs().amax(-1, keepdim=True))
        p = torch.ldexp(torch.ones_like(xd[..., :1]), ex - 1)
        win, grid_ok, bf_ok = [], True, True
        for i, q in enumerate(pcs):
            g_i = p * 2.0 ** (2 - wx - wx * i)
            win.append((q.abs() / g_i).max().item())
            grid_ok &= bool(torch.equal(torch.round(q / g_i), q / g_i))
            bf_ok &= bool(torch.equal(q.float().bfloat16().double(), q))
        resid = (xd - sum(pcs)).abs() / p
        res[f"split_wx{wx}"] = dict(windows=[round(w, 3) for w in win], limit=2 ** (wx - 1), on_grid=grid_ok,
                                    bf16_exact=bf_ok, max_resid_rel_rowmax=resid.max().item())  # fmt: skip
        logger.info(f"ROUTER FPU split wx={wx}: {res[f'split_wx{wx}']}")

    # one pair alone (lane exactness): x piece 0 @ gate piece 0 vs fp64 of the same pieces
    for wx, wg, group in ((7, 5, 8), (5, 7, 8), (7, 5, 32)):
        xp = rf.split_x(x_dev, wx, 1)[0]
        gp = rf.split_gate_host(gate, wg, 1, group)[0]
        gd = tensor.from_torch(gp.float().unsqueeze(0), device=mesh_device, dtype=ttnn.bfloat16,
                               mesh_axes=[None, TP_AXIS, None, None])  # fmt: skip
        got = back(ttnn.matmul(xp, gd, dtype=ttnn.float32, compute_kernel_config=rf._lofi(mesh_device)))
        xph = back(xp)
        r64 = torch.einsum("hsd,hde->hse", xph, gp)
        s64 = torch.einsum("hsd,hde->hse", xph.abs(), gp.abs())
        er = (got - r64).abs() / s64.clamp(min=1e-30)
        res[f"pair00_wx{wx}_wg{wg}_g{group}"] = dict(max_rel=er.max().item(), mean_rel=er.mean().item())
        logger.info(f"ROUTER FPU pair (0,0) wx={wx} wg={wg} group={group}: {res[f'pair00_wx{wx}_wg{wg}_g{group}']}")

    # (wx, wg, depth, group, fused kernel, expert tiles per unit)
    variants = [(7, 5, 26, 8, True, 4), (7, 5, 26, 8, False, 4), (7, 5, 26, 8, True, 8), (7, 5, 26, 8, True, 2),
                (7, 5, 30, 8, True, 4), (7, 5, 22, 8, True, 4), (7, 5, 26, 32, True, 4)]  # fmt: skip
    for wx, wg, depth, group, kern_on, eg in variants:
        name = f"fpu_wx{wx}_wg{wg}_d{depth}_g{group}{'_k' + str(eg) if kern_on else '_ops'}"
        rf.FPU["eg"] = eg

        def run():
            return rf.router_logits_fpu(x_dev, moe.gate.data, wx, wg, depth, group, kernel=kern_on)

        try:
            got = back(run())
        except Exception as err:  # noqa: BLE001 - log and go on
            logger.info(f"ROUTER FPU {name}: failed {err}")
            continue
        st, idx = _router_stats(got, ref, scale, bias, ref_idx)
        st["pairs"] = len(rf.pairs(wx, wg, depth))
        st["top6_vs_kernel_changed"] = 1.0 - _agreement(idx, kidx)
        st["ms"] = timed(run)
        res[name] = st
        logger.info(f"ROUTER FPU {name}: {st}")
    rf.FPU["eg"] = 4
    # the epilogue (sigmoid, + bias) against ttnn.sigmoid / ttnn.add of the kernel's own logits; route() times
    try:
        bias_dev = ttnn.reshape(moe.expert_bias.data, [1, h // layout.tp, 1, e])
        lg = rf.router_logits_fk(x_dev, moe.gate.data)
        sc, sb = rf.router_logits_fk(x_dev, moe.gate.data, bias_dev)
        sc_ref = ttnn.sigmoid(lg)
        sb_ref = ttnn.add(sc_ref, bias_dev)
        res["epi"] = dict(scores_max_diff=(back(sc) - back(sc_ref)).abs().max().item(),
                          sb_max_diff=(back(sb) - back(sb_ref)).abs().max().item(),
                          ms_epi=timed(lambda: rf.router_logits_fk(x_dev, moe.gate.data, bias_dev)))  # fmt: skip
        res["route_ms_kernel"] = timed(lambda: moe.route(x_dev))
        moe.route(x_dev)
        res["route_kernel_top6_changed_vs_fp64"] = 1.0 - _agreement(_device_topk(moe, rows), ref_idx)
        rf.FPU["on"] = True
        res["route_ms_fpu"] = timed(lambda: moe.route(x_dev))
        moe.route(x_dev)
        res["route_fpu_top6_changed_vs_fp64"] = 1.0 - _agreement(_device_topk(moe, rows), ref_idx)
    except Exception as err:  # noqa: BLE001 - log and go on
        logger.info(f"ROUTER FPU epilogue / route: failed {err}")
    finally:
        rf.FPU["on"] = os.environ.get("MAGI2_ROUTER_FPU", "1") == "1"
    logger.info(f"ROUTER FPU results: {res}")


@GALAXY
@pytest.mark.timeout(900)
def test_router_fpu_time(mesh_device):
    """a60: router times at MAGI2_FPU_ROWS rows per device (default 14592, the batched CFG preview at full size): route()
    with the SFPU kernel vs the FPU route, and the FPU route's parts (row_k; the kernel alone per (gr, eg) blocking,
    logits checked bitwise against gr 1 / eg 4). Wall time over 20 calls; logged only."""
    import time

    from models.tt_dit.models.transformers.magi2 import router_fpu as rf

    rf.FPU["on"] = False  # "kernel" below = the SFPU kernel
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(62)
    moe = tm.CoreMultiHeadMoE(layout)
    h, d, e = moe.num_heads, moe.d, moe.num_experts
    rows = int(os.environ.get("MAGI2_FPU_ROWS", "14592")) * layout.sp
    moe.gate.load_torch_tensor(torch.randn(h, d, e, generator=gen) / 16)
    moe.expert_bias.load_torch_tensor(torch.randn(h, 1, e, generator=gen) * 0.01)
    x = (_structured_hidden(rows, h * d, gen).view(rows, h, d).permute(1, 0, 2)).bfloat16()
    axes = [None, TP_AXIS, SP_AXIS, None]
    x_dev = tensor.from_torch(x.reshape(1, h, rows, d), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=axes)
    back = lambda t: tensor.to_torch(t, mesh_axes=axes)  # noqa: E731

    def timed(fn, reps=20):
        fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) * 1000 / reps, 3)

    res = {"route_kernel": timed(lambda: moe.route(x_dev)), "logits_kernel": timed(lambda: moe.router_logits(x_dev))}
    kt = rf.row_k(x_dev, rf.FPU["wx"])
    res["row_k"] = timed(lambda: rf.row_k(x_dev, rf.FPU["wx"]))
    base = back(rf.router_logits_fk(x_dev, moe.gate.data, gr=1, eg=4, kt=kt))
    for gr, eg in ((1, 4), (2, 4), (2, 2), (4, 2), (1, 8), (1, 2)):
        try:
            same = bool(torch.equal(back(rf.router_logits_fk(x_dev, moe.gate.data, gr=gr, eg=eg, kt=kt)), base))
            res[f"fk_gr{gr}_eg{eg}"] = (timed(lambda: rf.router_logits_fk(x_dev, moe.gate.data, gr=gr, eg=eg, kt=kt)),
                                        same)  # fmt: skip
        except Exception as err:  # noqa: BLE001 - log and go on
            res[f"fk_gr{gr}_eg{eg}"] = f"failed {err}"
        logger.info(f"ROUTER FPU TIME fk gr={gr} eg={eg}: {res[f'fk_gr{gr}_eg{eg}']}")
    # K_0 in the kernel (no row_k ops): same grids, so bitwise equal to the row_k path
    kin = back(rf.router_logits_fk(x_dev, moe.gate.data, gr=1, eg=4))
    res["fk_kin"] = (timed(lambda: rf.router_logits_fk(x_dev, moe.gate.data, gr=1, eg=4)), bool(torch.equal(kin, base)),
                     (kin - base).abs().max().item())  # fmt: skip
    logger.info(f"ROUTER FPU TIME fk kin: {res['fk_kin']}")
    bias_dev = ttnn.reshape(moe.expert_bias.data, [1, h // layout.tp, 1, e])
    res["fk_kin_epi"] = timed(lambda: rf.router_logits_fk(x_dev, moe.gate.data, bias_dev))
    for gr, eg in ((1, 4), (2, 2)):
        res[f"fk_epi_gr{gr}_eg{eg}"] = timed(lambda: rf.router_logits_fk(x_dev, moe.gate.data, bias_dev, gr=gr, eg=eg,
                                                                         kt=kt))  # fmt: skip
    rf.FPU["on"] = True
    try:
        res["route_fpu"] = timed(lambda: moe.route(x_dev))
    finally:
        rf.FPU["on"] = os.environ.get("MAGI2_ROUTER_FPU", "1") == "1"
    logger.info(f"ROUTER FPU TIME {res}")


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
def test_mhc_mix_fpu_exact(mesh_device):
    """Mix mode 2 (exact FPU products, mode 0's SFPU adds) against mode 0, bitwise, on the model's calls (pre: h_pre in
    columns 0-3 of a 24-wide coefficient tensor; post: h_res [T, 16] + h_post at columns 4-7 of it) at the pass's and the
    batched-CFG rows, with stream values over a wide range (and some zeros). Logs both times."""
    import time

    from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix

    gen = torch.Generator().manual_seed(81)
    c, n = tm.HIDDEN, tm.MHC_STREAMS
    results = {}
    for t in (928, 1856):
        x = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen) * 3)
        x[:, :64] = 0.0
        y = torch.randn(t, c, generator=gen) * 4
        hp = torch.rand(t, 2 * n + n * n, generator=gen) * torch.tensor([1.0] * n + [2.0] * n + [1.0] * n * n)
        res = torch.rand(t, n * n, generator=gen) ** 3

        def dev(a):
            return ttnn.from_torch(a.bfloat16().view(1, 1, *a.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

        xd, yd, hpd, resd = dev(x), dev(y), dev(hp), dev(res)
        cases = {
            "pre": lambda m: mhc_mix(xd, hpd, n, mode=m, n_out=1),
            "post": lambda m: mhc_mix(xd, resd, n, y=yd, post=hpd, mode=m, n_out=n, post_off=n),
        }
        for name, fn in cases.items():
            outs, ms = {}, {}
            for m in (0, 2):
                outs[m] = ttnn.to_torch(fn(m), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(20):
                    fn(m)
                ttnn.synchronize_device(mesh_device)
                ms[m] = round((time.time() - t0) * 50, 3)
            a, b = outs[2], outs[0]
            res_ = dict(value_equal=bool((a == b).all()), bits_differ=int((a.view(torch.int32) != b.view(torch.int32)).sum()),
                        max_diff=float((a - b).abs().max()), ms_mode0=ms[0], ms_mode2=ms[2])  # fmt: skip
            results[f"{name}[{t}]"] = res_
            logger.info(f"MHC MIX FPU EXACT {name}[{t}]: {res_}")
    # recorded only: mode 2 is not bit-identical (250941: up to 1 bf16 ulp on 64 / 1248 of 2.9M values), so opt-in


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_fma(mesh_device):
    """a25: mix mode 3 (mode 0 with one SFPU addcmul per term after the first) against mode 0, bitwise, on the model's
    pre and post mixes, and mhc_post_stats(fma=True) against mhc_post_stats(fma=False) (new streams, ss, p bitwise),
    at the pass's and the batched-CFG rows, stream values over a wide range (and some zeros). Logs the times."""
    import time

    from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix
    from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_post_stats

    gen = torch.Generator().manual_seed(85)
    c, n = tm.HIDDEN, tm.MHC_STREAMS
    results = {}

    def dev(a, dtype=ttnn.bfloat16):
        a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
        return ttnn.from_torch(a.view(1, 1, *a.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def host(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(20):
            fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) * 50, 3)

    for t in (928, 1856):
        x = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen) * 3)
        x[:, :64] = 0.0
        y = torch.randn(t, c, generator=gen) * 4
        hp = torch.rand(t, 2 * n + n * n, generator=gen) * torch.tensor([1.0] * n + [2.0] * n + [1.0] * n * n)
        hp[:, 1] = -hp[:, 1]
        res = torch.rand(t, n * n, generator=gen) ** 3 - 0.1
        phi = torch.randn(n * c, 24, generator=gen) / 100
        xd, yd, hpd, resd, phid = dev(x), dev(y), dev(hp), dev(res), dev(phi.view(n * c, 24), ttnn.float32)
        cases = {
            "pre": lambda m: mhc_mix(xd, hpd, n, mode=m, n_out=1),
            "post": lambda m: mhc_mix(xd, resd, n, y=yd, post=hpd, mode=m, n_out=n, post_off=n),
        }
        for name, fn in cases.items():
            a, b = host(fn(3)), host(fn(0))
            r = dict(bitwise=bool((a.view(torch.int16) == b.view(torch.int16)).all()),
                     bits_differ=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                     max_diff=float((a.float() - b.float()).abs().max()), ms_mode0=timed(lambda: fn(0)),
                     ms_fma=timed(lambda: fn(3)))  # fmt: skip
            results[f"{name}[{t}]"] = r
            logger.info(f"MHC MIX FMA {name}[{t}]: {r}")
        ps = {f: (lambda f=f: mhc_post_stats(xd, resd, yd, hpd, phid, post_off=n, n=n, fma=f)) for f in (False, True)}
        o0, o1 = ps[False](), ps[True]()
        same = [bool((host(u).view(torch.int16 if u.dtype == ttnn.bfloat16 else torch.int32) ==
                      host(v).view(torch.int16 if v.dtype == ttnn.bfloat16 else torch.int32)).all())
                for u, v in zip(o0, o1)]  # fmt: skip
        r = dict(bitwise_streams_ss_p=same, ms_off=timed(ps[False]), ms_fma=timed(ps[True]))
        results[f"post_stats[{t}]"] = r
        logger.info(f"MHC POST STATS FMA [{t}]: {r}")
    for k, r in results.items():
        assert r.get("bitwise", True) and all(r.get("bitwise_streams_ss_p", [True])), (k, r)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_fpu_exact_coef(mesh_device):
    """mhc_coef (PreviewLayer._h's tail + _hp in one generic_op) against the ttnn ops it replaces, bitwise (h fp32, hp
    bf16), at the pass's and the batched-CFG rows. Logs both times."""
    import time

    from models.tt_dit.models.transformers.magi2.mhc_stats import coef_consts, mhc_coef

    gen = torch.Generator().manual_seed(84)
    dim, eps, w = tm.HIDDEN * tm.MHC_STREAMS, 1e-6, 24
    put = lambda a: ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device,  # noqa: E731
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    scale = torch.zeros(w)
    scale[:8] = torch.rand(8, generator=gen) * 0.02
    bias = torch.zeros(w)
    bias[:8] = torch.randn(8, generator=gen)
    factor = torch.ones(w)
    factor[4:8] = 2.0
    consts = coef_consts(put, 1.0 / dim, eps, scale, bias, factor)
    rows = [put(t.view(1, 1, 1, w)) for t in (scale, bias, factor)]
    results = {}
    for r in (928, 1856):
        ss = put((torch.rand(1, 1, r, 1, generator=gen) * dim * 3).float())
        p = put(torch.randn(1, 1, r, w, generator=gen) * 50)

        def ref():
            rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / dim), eps))
            h = ttnn.multiply(p, rs)
            return h, ttnn.typecast(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h, rows[0]), rows[1])), rows[2]),
                                    ttnn.bfloat16)  # fmt: skip

        h, hp = mhc_coef(ss, p, consts)
        h_ref, hp_ref = ref()
        ms = {}
        for name, fn in (("kernel", lambda: mhc_coef(ss, p, consts)), ("ttnn", ref)):
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(20):
                fn()
            ttnn.synchronize_device(mesh_device)
            ms[name] = round((time.time() - t0) * 50, 3)
        a, b = host(h).float(), host(h_ref).float()
        c, d = host(hp), host(hp_ref)
        res = dict(h_bits_differ=int((a.view(torch.int32) != b.view(torch.int32)).sum()),
                   h_max_diff=float((a - b).abs().max()), hp_bits_differ=int((c.view(torch.int16) != d.view(torch.int16)).sum()),
                   hp_max_diff=float((c.float() - d.float()).abs().max()), ms=ms)  # fmt: skip
        results[r] = res
        logger.info(f"MHC COEF [{r} rows]: {res}")
    for r, res in results.items():
        assert res["h_bits_differ"] == 0 and res["hp_bits_differ"] == 0, (r, res)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_fpu_exact_hres(mesh_device):
    """mhc_hres (h_res = bf16(MHCSinkhorn(h[:, 8:24])) in one generic_op) against the ttnn path, bitwise, at the pass's
    and the batched-CFG rows. Recorded (the model checks it itself on the first call and falls back if it differs)."""
    import time

    from models.tt_dit.models.transformers.magi2.mhc_stats import hres_consts, mhc_hres
    from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn

    gen = torch.Generator().manual_seed(85)
    put = lambda a: ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device,  # noqa: E731
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    sk = MHCSinkhorn(mesh_device, 0.8, torch.randn(16, generator=gen), 1.0 / math.sqrt(12288))
    hc = hres_consts(put, sk.scale, host(sk.bias).float().reshape(-1)[:32], host(sk.col_sum).float().reshape(32, 32),
                     host(sk.row_sum).float().reshape(32, 32))  # fmt: skip
    for r in (928, 1856):
        h = put(torch.randn(1, 1, r, 24, generator=gen) * 30)
        got = mhc_hres(h, hc[0], hc[1], sk.num_iters, sk.eps)
        ref = ttnn.typecast(sk(ttnn.slice(h, [0, 0, 0, 8], [1, 1, r, 24]), fused=True), ttnn.bfloat16)
        a, b = host(got), host(ref)
        ms = {}
        for name, fn in (("kernel", lambda: mhc_hres(h, hc[0], hc[1], sk.num_iters, sk.eps)),
                         ("ttnn", lambda: ttnn.typecast(sk(ttnn.slice(h, [0, 0, 0, 8], [1, 1, r, 24]), fused=True),
                                                        ttnn.bfloat16))):  # fmt: skip
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(20):
                fn()
            ttnn.synchronize_device(mesh_device)
            ms[name] = round((time.time() - t0) * 50, 3)
        same = list(a.shape) == list(b.shape) and bool((a.view(torch.int16) == b.view(torch.int16)).all())
        res = dict(shapes=(list(a.shape), list(b.shape)), bitwise=same,
                   bits_differ=int((a.view(torch.int16) != b.view(torch.int16)).sum()) if not same and a.shape == b.shape else None,
                   max_diff=float((a.float() - b.float()).abs().max()) if a.shape == b.shape else None, ms=ms)  # fmt: skip
        logger.info(f"MHC HRES [{r} rows]: {res}")


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_fpu_exact_heads(mesh_device):
    """The MoE head split / merge tile permutation (heads_kernel.py) against reshape + permute (layers_magi2
    split_heads / merge_heads), bitwise, at the pass's and the batched-CFG rows (3 local heads of 256). Logs times."""
    import time

    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2.heads_kernel import permute_heads

    gen = torch.Generator().manual_seed(83)
    hl, d = 3, 256
    results = {}
    for r in (928, 1856):
        x = torch.randn(1, 1, r, hl * d, generator=gen).bfloat16()
        xd = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
        split_k, split_t = permute_heads(xd, hl, True), lm.split_heads(xd, hl, d)
        merge_k, merge_t = permute_heads(split_t, hl, False), lm.merge_heads(split_t)
        ms = {}
        for name, fn in (("split_kernel", lambda: permute_heads(xd, hl, True)), ("split_ttnn", lambda: lm.split_heads(xd, hl, d)),
                         ("merge_kernel", lambda: permute_heads(split_t, hl, False)),
                         ("merge_ttnn", lambda: lm.merge_heads(split_t))):  # fmt: skip
            fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(20):
                fn()
            ttnn.synchronize_device(mesh_device)
            ms[name] = round((time.time() - t0) * 50, 3)
        res = dict(split_equal=bool((host(split_k) == host(split_t)).all()) and list(split_k.shape) == list(split_t.shape),
                   merge_equal=bool((host(merge_k) == host(merge_t)).all()) and list(merge_k.shape) == list(merge_t.shape),
                   merge_is_x=bool((host(merge_k) == x.float()).all()), ms=ms)  # fmt: skip
        results[r] = res
        logger.info(f"HEADS PERMUTE [{r} rows]: {res}")
    for r, res in results.items():
        assert res["split_equal"] and res["merge_equal"] and res["merge_is_x"], (r, res)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_fpu_exact_stats(mesh_device):
    """mhc_stats (the streams' row sum of squares + the mHC projection in one split-K pass) against fp64 and against the
    ops it replaces (row_sumsq + the narrow matmul), at the pass's and the batched-CFG rows, one modality (phi
    [12288, 24]) and three (phi [12288, 96]). Asserted: the sum of squares within 1e-6 of fp64 (row_sumsq's bar), the
    projection's error (relative to sum |s| |phi|) no larger than 2x the matmul's + 1e-7. Logs both times."""
    import time

    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_stats

    gen = torch.Generator().manual_seed(82)
    k = tm.HIDDEN * tm.MHC_STREAMS
    compute = lm.hifi4(mesh_device)

    def dev(a, dtype):
        return ttnn.from_torch(a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def host(a):
        return ttnn.to_torch(ttnn.get_device_tensors(a)[0]).double()

    results = {}
    for t in (928, 1856):
        s = (torch.randn(t, k, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen))).bfloat16()
        sd = dev(s.view(1, 1, t, k), ttnn.bfloat16)
        for w in (24, 96):
            phi = torch.randn(k, w, generator=gen) / 100
            phid = dev(phi, ttnn.float32)
            ss, p = mhc_stats(sd, phid)
            ss_old, p_old = lm.row_sumsq(sd), lm.matmul(sd, phid, dtype=ttnn.float32, compute=compute)
            s64 = s.double()
            ss_ref = (s64**2).sum(-1)
            p_ref, scale = s64 @ phi.double(), s64.abs() @ phi.double().abs()
            got_ss, got_p = host(ss).reshape(-1)[:t], host(p).reshape(t, -1)[:, :w]
            old_ss, old_p = host(ss_old).reshape(-1)[:t], host(p_old).reshape(t, -1)[:, :w]
            ms = {}
            for name, fn in (("fused", lambda: mhc_stats(sd, phid)),
                             ("separate", lambda: (lm.row_sumsq(sd), lm.matmul(sd, phid, dtype=ttnn.float32,
                                                                                compute=compute)))):  # fmt: skip
                fn()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(20):
                    fn()
                ttnn.synchronize_device(mesh_device)
                ms[name] = round((time.time() - t0) * 50, 3)
            r = dict(ss_rel=float(((got_ss - ss_ref).abs() / ss_ref).max()),
                     ss_rel_old=float(((old_ss - ss_ref).abs() / ss_ref).max()),
                     p_rel=float(((got_p - p_ref).abs() / scale).max()),
                     p_rel_old=float(((old_p - p_ref).abs() / scale).max()),
                     p_max_diff_vs_old=float((got_p - old_p).abs().max()), ms=ms)  # fmt: skip
            results[f"{t}x{w}"] = r
            logger.info(f"MHC STATS [{t} rows, W {w}]: {r}")

            # the post mix + statistics of its output in one op, against mhc_mix (mode 0) + fp64 statistics
            from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix
            from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_post_stats

            n = tm.MHC_STREAMS
            y = (torch.randn(t, k // n, generator=gen) * 2).bfloat16()
            res = (torch.rand(t, n * n, generator=gen) ** 2).bfloat16()
            hp = (torch.rand(t, 2 * n + n * n, generator=gen) * 2).bfloat16()
            yd, resd, hpd = (dev(a.view(1, 1, *a.shape), ttnn.bfloat16) for a in (y, res, hp))
            new, ss2, p2 = mhc_post_stats(sd, resd, yd, hpd, phid, post_off=n, n=n)
            ref_new = mhc_mix(sd, resd, n, y=yd, post=hpd, mode=0, n_out=n, post_off=n)
            got_new, exp_new = host(new).reshape(t, k), host(ref_new).reshape(t, k)
            n64 = exp_new
            ss_ref2, p_ref2, scale2 = (n64**2).sum(-1), n64 @ phi.double(), n64.abs() @ phi.double().abs()
            got_ss2, got_p2 = host(ss2).reshape(-1)[:t], host(p2).reshape(t, -1)[:, :w]
            ms = {}
            for name, fn in (("post_stats", lambda: mhc_post_stats(sd, resd, yd, hpd, phid, post_off=n, n=n)),
                             ("mix_then_stats", lambda: mhc_stats(mhc_mix(sd, resd, n, y=yd, post=hpd, n_out=n,
                                                                          post_off=n), phid)),
                             ("mix_mode0_sumsq_matmul", lambda: (lambda o: (lm.row_sumsq(o), lm.matmul(
                                 o, phid, dtype=ttnn.float32, compute=compute)))(mhc_mix(
                                 sd, resd, n, y=yd, post=hpd, mode=0, n_out=n, post_off=n)))):  # fmt: skip
                fn()
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                for _ in range(20):
                    fn()
                ttnn.synchronize_device(mesh_device)
                ms[name] = round((time.time() - t0) * 50, 3)
            bad = (got_new != exp_new).view(t // 32, 32, n, k // n // 32, 32).any(-1).any(1)  # [row tile, stream, col tile]
            r2 = dict(new_value_equal=bool((got_new == exp_new).all()), new_max_diff=float((got_new - exp_new).abs().max()),
                      bad_tiles=int(bad.sum()), bad_row_tiles=bad.any(-1).any(-1).nonzero().flatten()[:12].tolist(),
                      bad_col_tiles=bad.any(0).any(0).nonzero().flatten()[:12].tolist(),
                      ss_rel=float(((got_ss2 - ss_ref2).abs() / ss_ref2).max()),
                      p_rel=float(((got_p2 - p_ref2).abs() / scale2).max()), p_rel_old=r["p_rel_old"], ms=ms)  # fmt: skip
            results[f"post_{t}x{w}"] = r2
            logger.info(f"MHC POST STATS [{t} rows, W {w}]: {r2}")
    for name, r in results.items():
        assert r["ss_rel"] <= 1e-6, (name, r)
        assert r["p_rel"] <= 2 * r["p_rel_old"] + 1e-7, (name, r)
        assert r.get("new_value_equal", True), (name, r)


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
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("layer_ids, direct", [pytest.param([0], 0, id="mm-dense"), pytest.param([2], 0, id="moe"),
                                               pytest.param([1, 2], 0, id="mm-moe"),
                                               pytest.param([1, 2], 2, id="mm-moe-direct")])  # fmt: skip
def test_preview_block_colsplit(mesh_device, layer_ids, direct):
    """MAGI2_COLSPLIT (the mHC streams split by columns over TP, PreviewLayer._forward_colsplit) vs the replicated
    streams: same weights, same input, at the bf16 bars (lossless: only the fp32 summation order of the row statistics
    changes). [1, 2]: a multi-modality dense layer then a MoE layer (the cross-layer statistics hand-off). Also the
    stream conversion round trip (cols_local -> cols_full) bitwise."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(70 + layer_ids[-1])
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    block = tm.PreviewBlock(layout, layer_ids)
    for layer, idx in zip(block.layers, layer_ids):
        nm = 3 if idx in tm.MM_LAYERS else 1
        torch_layer = P.TransformerLayer(shim.preview_config(), idx).eval()
        shim.randomize_(torch_layer, gen)
        _tie_k_to_q(torch_layer.attention.linear_qkv, nm, tm.HEADS, tm.HEADS, tm.HEAD_DIM, gen)
        layer.load_torch_state_dict(torch_layer.state_dict())
        del torch_layer
    s = _structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    s_dev = tok.to_device(s)
    n = tm.MHC_STREAMS
    rt = tok.to_host(layout.cols_full(layout.cols_local(s_dev, n), n))
    assert torch.equal(rt, s.float()), "cols_local -> cols_full is not the identity"
    moes = [layer.mlp.moe_mlp for layer in block.layers if isinstance(layer.mlp, tm.MultiHeadMoELayer)]

    def run():  # the block's output and each MoE layer's expert choice [heads, n, k]
        o = tok.to_host(block(s_dev, tok.rope, tok.masks, tok.n))
        return o, [_device_topk(m, tok.n) for m in moes]

    saved = dict(tm.COLSPLIT)
    tm.COLSPLIT["direct"] = direct  # 2: the post mix's stats partials gathered directly (mhc_post_stats direct)
    try:
        # replicated first, twice: a MoE layer's first call ranks its experts (later calls may run hot experts in
        # another fp32 order), so the reference is a warm call; ref2 after the column-split calls shows the drift
        tm.COLSPLIT["on"] = False
        run()
        ref, ref_idx = run()
        tm.COLSPLIT["on"] = True
        assert all(layer.colsplit_ok() for layer in block.layers), "column-split path not applicable"
        fuse_before = {k: tm.LAYERFUSE[k] for k in ("on", "stats", "post")}
        out, out_idx = run()
        assert tm.COLSPLIT["on"], "the column-split path failed and fell back (see the warning above)"
        fuse_after = {k: tm.LAYERFUSE[k] for k in ("on", "stats", "post")}
        logger.info(f"COLSPLIT {layer_ids}: {dict(tm.COLSPLIT)}, LAYERFUSE before {fuse_before} after {fuse_after}")
        assert fuse_after == fuse_before, "a stats kernel failed on the column-split streams (see the warning above)"
        again, _ = run()
        tm.COLSPLIT["on"] = False
        ref2, _ = run()
        # control (a31): the replicated path with another accepted lossless fp32 order of the same row statistics
        # (row_sumsq + matmul instead of the split-K mhc_stats / mhc_post_stats kernels, a21): how many expert choices
        # a pure summation-order change flips on these weights
        saved_fuse = dict(tm.LAYERFUSE)
        tm.LAYERFUSE.update(stats=False, post=False)
        for layer in block.layers:
            layer._stats = None
        try:
            ctl, ctl_idx = run()
        finally:
            tm.LAYERFUSE.update(saved_fuse)
    finally:
        tm.COLSPLIT.update(saved)
    logger.info(f"COLSPLIT {layer_ids}: {(out != ref).float().mean().item():.3e} of outputs differ from the replicated "
                f"path, max {(out - ref).abs().max().item():.3e}; deterministic: {torch.equal(out, again)}; replicated "
                f"warm calls equal: {torch.equal(ref, ref2)}")  # fmt: skip
    details = {"tokens": tok.n, "layers": str(layer_ids)}
    # A MoE layer's expert choice is discrete: an input change of an ulp (the fp32 summation order of the row
    # statistics) can flip a near-tie, which changes that token's row only (MoE, merge and post mix are per row).
    # So: the expert-choice agreement is recorded, and the outputs are asserted on the tokens with the same choice in
    # every MoE layer and head (all of them without MoE layers); all tokens recorded.
    same = torch.ones(tok.n, dtype=torch.bool)
    ctl_same = torch.ones(tok.n, dtype=torch.bool)
    for i, (a, b, c) in enumerate(zip(ref_idx, out_idx, ctl_idx)):
        tok_same = (a.sort(-1).values == b.sort(-1).values).all(-1).all(0)  # [n]
        tok_ctl = (a.sort(-1).values == c.sort(-1).values).all(-1).all(0)
        logger.info(f"COLSPLIT {layer_ids}: MoE {i} expert choice agreement {tok_same.float().mean().item():.5f} of "
                    f"tokens, {_agreement(a, b):.5f} of (head, token) pairs; control (another lossless stats order, "
                    f"replicated): {tok_ctl.float().mean().item():.5f} of tokens, {_agreement(a, c):.5f} of pairs")  # fmt: skip
        same &= tok_same
        ctl_same &= tok_ctl
    details["same_routing_tokens"] = int(same.sum())
    check(f"preview_block_colsplit_all_tokens{layer_ids}", out, ref, pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False,
          **details)  # fmt: skip
    check(f"preview_block_colsplit_control_all_tokens{layer_ids}", ctl, ref, pcc=BF16_PCC, rmse=BF16_RMSE,
          asserted=False, **details)  # fmt: skip
    check(f"preview_block_colsplit_update{layer_ids}", (out - s.float())[same], (ref - s.float())[same], pcc=BF16_PCC,
          rmse=BF16_RMSE, asserted=False, **details)  # fmt: skip
    # agreed-routing rule: the bars on the tokens with the same expert choice; the share of such tokens may not be
    # (meaningfully) below what an accepted lossless reorder gives on the same weights (the control), nor below 50 %
    agree, ctl_agree = same.float().mean().item(), ctl_same.float().mean().item()
    assert agree >= min(0.9, ctl_agree - 0.05) and agree >= 0.5, (
        f"expert choice agrees on only {agree:.3f} of tokens (control reorder: {ctl_agree:.3f})")
    check(f"preview_block_colsplit{layer_ids}", out[same], ref[same], pcc=BF16_PCC, rmse=BF16_RMSE, **details)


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


# ---------------------------------------------------------------- real checkpoint weights


def _ref_layer_state(ref_module: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Loads checkpoint tensors into a reference module as the model's own loader does
    (`magi2_checkpointing.load_magi2_model_state_dict`): keys the module has, cast to its dtypes, the router's
    expert_bias := expert_bias_ema; strict."""
    targets = ref_module.state_dict()
    state = {k: v for k, v in state.items() if k in targets}
    for k, v in state.items():
        if v.dtype != targets[k].dtype and v.is_floating_point() and targets[k].is_floating_point():
            state[k] = v.to(targets[k].dtype)
    for k in [k for k in state if k.endswith("moe_mlp.router.expert_bias_ema")]:
        state[k[: -len("_ema")]] = state[k].clone()
    ref_module.load_state_dict(state, strict=True)


def _real_layers() -> list[int] | None:
    spec = os.environ.get("MAGI2_REAL_LAYERS")
    if not spec:
        return None
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(i) for i in spec.split(",")]


@GALAXY
@pytest.mark.timeout(3600)
def test_preview_real_weights(mesh_device):
    """The preview DiT at the real checkpoint (MAGI2_CKPT/preview), opt-in: MAGI2_REAL_LAYERS="0,2,39" or "0-39".

    Device modules are loaded by `Magi2PreviewTransformer.load_group` (load_checkpoint's per-group step); the
    reference modules (`magi2_preview`) by the model's own loader rules. Input: one first denoising step (noise video /
    audio latents, t = MAGI2_REAL_T, default 999) at the test size, with random text features (unit scale; no text
    encoder here). Compared: the RoPE table, the first layer's input (PreAdapter + time channels), each listed layer
    fed the reference's input ("local"), the device chain fed its own output ("chain"), and the PostAdapter on the
    reference's last state. The reference chain runs on CPU, one layer's weights at a time. Recorded, not asserted."""
    layers = _real_layers()
    ckpt = os.environ.get("MAGI2_CKPT")
    if layers is None or not ckpt:
        pytest.skip("set MAGI2_CKPT and MAGI2_REAL_LAYERS (opt-in real-weight comparison)")
    import time

    P, _ = shim.load()
    ckpt = os.path.join(ckpt, "preview")
    weight_map = tm._safetensors_weight_map(ckpt)
    layout = _layout(mesh_device)
    model = tm.Magi2PreviewTransformer(layout, num_layers=0)
    t_step = float(os.environ.get("MAGI2_REAL_T", "999"))
    gen = torch.Generator().manual_seed(90)

    # Adapters: device via load_group, reference via its loader rules.
    model.load_group(weight_map, "pre_adapter.", model.pre_adapter)
    model.load_group(weight_map, "post_adapter.", model.post_adapter)
    cfg = shim.preview_config()
    acfg = P.AdapterConfig(hidden_size=tm.HIDDEN, num_attention_heads=tm.HEADS, text_in_channels=5120,
                           video_in_channels=48, audio_in_channels=64, virtual_width_factor=tm.MHC_STREAMS)  # fmt: skip
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    _ref_layer_state(ref_pre, tm.Magi2PreviewTransformer.read_group(weight_map, "pre_adapter."))
    _ref_layer_state(ref_post, tm.Magi2PreviewTransformer.read_group(weight_map, "post_adapter."))

    # Geometry as the pipeline (PreviewSequence) and as the data proxy (reference coords / modality / varlen).
    thw = tuple(int(v) for v in os.environ.get("MAGI2_REAL_VIDEO", "8,16,28").split(","))
    n_audio, n_text = int(os.environ.get("MAGI2_REAL_AUDIO", "250")), int(os.environ.get("MAGI2_REAL_TEXT", "98"))
    seq = model.sequence(thw, n_audio, n_text)
    nv, n = seq.n_video, seq.n
    coords = torch.cat([
        P.get_coords(thw, thw),
        P.get_coords((n_audio, 1, 1), ((n_audio - 1) // 8 + 1, 1, 1)),
        P.get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
    ])  # fmt: skip
    check("real_coords", seq.coords, coords, pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False,
          max_abs=float((seq.coords - coords).abs().max()))  # fmt: skip
    modality = torch.tensor([0] * nv + [1] * n_audio + [2] * n_text)
    dispatcher = P.ModalityDispatcher(modality, 3)
    perm, inv = dispatcher.permute_mapping, dispatcher.inv_permute_mapping
    varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, n]), cu_seqlens_k=torch.tensor([0, n]), max_seqlen_q=n,
                             max_seqlen_k=n)  # fmt: skip
    video_idx, audio_idx = torch.arange(nv), torch.arange(nv, nv + n_audio)
    text_idx = torch.arange(nv + n_audio, n)

    video = torch.randn(nv, 48, generator=gen)
    audio = torch.randn(n_audio, 64, generator=gen)
    text = torch.randn(n_text, 5120, generator=gen)
    x_in = torch.zeros(n, 5120)
    x_in[video_idx, :48], x_in[audio_idx, :64], x_in[text_idx] = video, audio, text
    time_seq = P.sinusoidal_embedding_1d(64, torch.cat([torch.full((nv + n_audio,), t_step / 1000.0),
                                                        torch.zeros(n_text)]))  # fmt: skip
    with torch.no_grad():
        h_ref, rope_ref = ref_pre(x_in, coords, video_idx, audio_idx, text_idx, torch.zeros(0, dtype=torch.long))
        h_ref[:, :64] = time_seq
    s_ref = h_ref.bfloat16()
    rope_host = fourier_rope_table(seq.coords, tm.HEAD_DIM, model.rope_bands)
    check("real_rope_table", rope_host, rope_ref, pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False,
          max_abs=float((rope_host - rope_ref).abs().max()))  # fmt: skip

    text_rows = model.prepare_text(seq, text)
    h_dev = seq.to_host(model.embed(seq, seq.rows(model._noisy_rows(seq, video, audio)), text_rows, t_step))
    check("real_embed[all]", h_dev, h_ref, pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False)
    for name, rows in (("video", video_idx), ("audio", audio_idx), ("text", text_idx)):
        check(f"real_embed[{name}]", h_dev[rows], h_ref[rows], pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False)

    def run_ref(layer, s):
        with torch.no_grad():
            return layer(s[perm], rope_ref, varlen, dispatcher, torch.tensor([n]))[inv]

    s_chain = s_ref.clone()  # the device's free-running state (host copy)
    resume = os.environ.get("MAGI2_REAL_RESUME")
    if resume:
        saved = torch.load(resume)
        s_ref, s_chain = saved["s_ref"], saved["s_chain"]
        logger.info(f"resumed from {resume} (after layer {saved['layer']})")
    results = []
    for i in layers:
        t0 = time.time()
        prefix = f"block.layers.{i}."
        ref_layer = P.TransformerLayer(cfg, i).eval()
        _ref_layer_state(ref_layer, tm.Magi2PreviewTransformer.read_group(weight_map, prefix))
        dev_layer = tm.PreviewLayer(layout, i)
        model.load_group(weight_map, prefix, dev_layer)
        t1 = time.time()
        out_local = seq.to_host(dev_layer(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.rope, seq.masks, n))
        dev_moe = dev_layer.mlp.moe_mlp if i in tm.MOE_LAYERS else None
        dev_idx = _device_topk(dev_moe, n) if dev_moe is not None else None
        out_chain = seq.to_host(dev_layer(seq.rows(s_chain, dtype=ttnn.bfloat16), seq.rope, seq.masks, n))
        t2 = time.time()
        details = {"layer": i}
        if dev_moe is not None:
            core = ref_layer.mlp.moe_mlp
            ref_out, ref_idx = _run_with_routing(core, lambda: run_ref(ref_layer, s_ref))
            given, _ = _run_with_routing(core, lambda: run_ref(ref_layer, s_ref), dev_idx[:, perm])
            details["agreement"] = round(_agreement(dev_idx, ref_idx[:, inv]), 5)
            check(f"real_layer_local_given_routing[{i}]", out_local, given.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE,
                  asserted=False, **details)  # fmt: skip
            P._magi2_moe_registry.pop(core._moe_key, None)
        else:
            ref_out = run_ref(ref_layer, s_ref)
        ref_out = ref_out.bfloat16()
        d_dev, d_ref = out_local - s_ref.float(), ref_out.float() - s_ref.float()
        ok = check(f"real_layer_local[{i}]", out_local, ref_out.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False,
                   **details)  # fmt: skip
        check(f"real_layer_update_local[{i}]", d_dev, d_ref, pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False, **details)
        for name, rows in (("video", video_idx), ("audio", audio_idx), ("text", text_idx)):
            check(f"real_layer_update_local[{i}][{name}]", d_dev[rows], d_ref[rows], pcc=ATTN_PCC, rmse=ATTN_RMSE,
                  asserted=False, **details)  # fmt: skip
        check(f"real_layer_chain[{i}]", out_chain, ref_out.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False,
              **details)  # fmt: skip
        if os.environ.get("MAGI2_REAL_FIXMAX_AB") == "1":
            # a71: the same layer input with the ring SDPA's fixed-offset softmax the other way round; both vs the CPU
            # reference (fp32 attention), and against each other.
            was = tm.SDPA_FIXMAX["on"]
            tm.SDPA_FIXMAX["on"] = not was
            out_other = seq.to_host(dev_layer(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.rope, seq.masks, n))
            tm.SDPA_FIXMAX["on"] = was
            fix, onl = (out_other, out_local) if not was else (out_local, out_other)
            fd = {**details, "fix_c": dev_layer.attention.fix_c, "limit": tm.SDPA_FIXMAX["limit"]}
            for tag, o in (("online", onl), ("fixmax", fix)):
                check(f"real_layer_local_{tag}[{i}]", o, ref_out.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False,
                      **fd)  # fmt: skip
                check(f"real_layer_update_local_{tag}[{i}]", o - s_ref.float(), d_ref, pcc=ATTN_PCC, rmse=ATTN_RMSE,
                      asserted=False, **fd)  # fmt: skip
                for name, rows in (("video", video_idx), ("audio", audio_idx), ("text", text_idx)):
                    check(f"real_layer_update_local_{tag}[{i}][{name}]", (o - s_ref.float())[rows], d_ref[rows],
                          pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False, **fd)  # fmt: skip
            check(f"real_layer_update_fixmax_vs_online[{i}]", fix - s_ref.float(), onl - s_ref.float(), pcc=ATTN_PCC,
                  rmse=ATTN_RMSE, asserted=False, finite=bool(torch.isfinite(fix).all()), **fd)  # fmt: skip
        logger.info(f"REAL layer {i}: |s| ref {ref_out.float().abs().mean():.4g} max {ref_out.float().abs().max():.4g},"
                    f" dev {out_local.abs().mean():.4g} max {out_local.abs().max():.4g}; load {t1 - t0:.0f} s, device "
                    f"{t2 - t1:.0f} s, ref {time.time() - t2:.0f} s")  # fmt: skip
        results.append((i, ok))
        s_ref, s_chain = ref_out, out_chain.bfloat16()
        del ref_layer, dev_layer
        out_dir = os.environ.get("MAGI2_OUTPUT")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            torch.save({"s_ref": s_ref, "s_chain": s_chain, "layer": i}, os.path.join(out_dir, "real_state.pt"))

    # PostAdapter on the reference's last state, and on the device chain.
    with torch.no_grad():
        v_ref = ref_post(s_ref, video_idx, audio_idx)
    v_dev = seq.to_host(model.post_adapter(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.masks))
    check("real_post_adapter", v_dev[:, :64], v_ref, pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False)
    v_chain = seq.to_host(model.post_adapter(seq.rows(s_chain, dtype=ttnn.bfloat16), seq.masks))
    check("real_output_chain[video]", v_chain[video_idx, :48], v_ref[video_idx, :48], pcc=ATTN_PCC, rmse=ATTN_RMSE,
          asserted=False)  # fmt: skip
    check("real_output_chain[audio]", v_chain[audio_idx], v_ref[audio_idx], pcc=ATTN_PCC, rmse=ATTN_RMSE,
          asserted=False)  # fmt: skip
    logger.info(f"REAL layers below the bar: {[i for i, ok in results if not ok]}")


def _fast_mh_moe_fwd(x, gather_ids, probs, expert_offsets, W_gate, W_up, W_down):
    """`reference_shim_magi2._mh_moe_fwd` (the Triton multi-head MoE in torch) grouped per head: the head's expert
    weights converted to fp32 once, its tokens gathered once and summed with one index_add in the same expert order.
    Same math (fp32, hidden rounded to the weight dtype, bf16 out)."""
    s, hc, d = x.shape
    ec = W_gate.shape[0] // hc
    off = expert_offsets.tolist()
    ids = gather_ids.long()
    out = torch.zeros(hc, s, d)
    for h in range(hc):
        a0, b0 = off[h * ec], off[(h + 1) * ec]
        if a0 == b0:
            continue
        tok = ids[a0:b0]
        xs = x[:, h].float().index_select(0, tok)
        y = torch.empty(b0 - a0, d)
        wg, wu, wd = (w[h * ec : (h + 1) * ec].float() for w in (W_gate, W_up, W_down))
        for e in range(ec):
            a, b = off[h * ec + e] - a0, off[h * ec + e + 1] - a0
            if a == b:
                continue
            g, u = xs[a:b] @ wg[e], xs[a:b] @ wu[e]
            gc = g.clamp(max=7.0)
            act = gc * torch.sigmoid(1.702 * gc) * (u.clamp(-7.0, 7.0) + 1)
            y[a:b] = act.to(W_down.dtype).float() @ wd[e]
        out[h].index_add_(0, tok, y * probs[a0:b0].float().unsqueeze(-1))
    return out.transpose(0, 1).contiguous().to(x.dtype)


def _real_step_inputs(step: int, x0_path: str | None):
    """The pipeline test's sample() inputs for one denoising step: geometry of 1 s at 896x512, seed-42 noise (video
    then audio, as sample() draws them), the step's timestep of the 100-step flow UniPC schedule (shift 7). For a step
    > 0 with `x0_path` (a pipeline latents.pt), the noisy latent (1 - sigma) x0 + sigma noise (structured input)."""
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import (
        Magi2Config,
        Magi2Pipeline,
        flow_unipc_scheduler,
        set_flow_timesteps,
    )

    c = Magi2Config()
    (t_len, h, w), n_audio = Magi2Pipeline.latent_shape(SimpleNamespace(config=c), 1.0, 896, 512)
    gen = torch.Generator().manual_seed(42)
    latent = torch.randn(1, c.z_dim, t_len, h, w, generator=gen)
    audio = torch.randn(1, n_audio, c.audio_channels, generator=gen)
    sched = flow_unipc_scheduler(c.shift)
    set_flow_timesteps(sched, c.num_inference_steps, c.shift)
    t, sigma = float(sched.timesteps[step]), float(sched.sigmas[step])
    if step > 0 and x0_path:
        x0 = torch.load(x0_path)
        latent = (1 - sigma) * x0["video_latent"].float() + sigma * latent
        audio = (1 - sigma) * x0["audio_latent"].float().view_as(audio) + sigma * audio
    tv = latent[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
    return (t_len, h, w), n_audio, tv, audio[0], t, sigma


def _text_features(path: str) -> torch.Tensor:
    saved = torch.load(path)
    if isinstance(saved, dict):
        saved = saved["dev"]  # test_text_encoder_real_weights: the device encoder's output, as the pipeline feeds it
    return saved.reshape(-1, saved.shape[-1]).float()


@GALAXY
@pytest.mark.timeout(7200)
def test_preview_real_step(mesh_device):
    """One full denoising step of the preview DiT at the real checkpoint, real text features and the pipeline test's
    real size and noise, all 40 layers + PostAdapter, vs the CPU reference layer by layer. Opt-in:
      MAGI2_REAL_DIR     state / results folder (resumable: per-pass state after every layer, per-layer jsonl)
      MAGI2_REAL_PASSES  e.g. "cond0,uncond0,cond95": text (cond = MAGI2_REAL_TEXT_COND, uncond = ..._UNCOND, files
                         from test_text_encoder_real_weights) and step index of the 100-step schedule
      MAGI2_REAL_X0      latents.pt for steps > 0 (noisy latent built from it), MAGI2_REAL_BUDGET seconds per run
                         (stops after the layer that crosses it; the next run resumes).
    Per layer: local (device fed the reference input) and chain (device on its own outputs from its own embedding)
    PCC / RMSE/std vs the reference chain, the update's local PCC, mean |x|, MoE top-6 agreement (local, and the
    chain's routing vs the reference's). Then the velocity (PostAdapter) of both chains, and CFG-combined when both
    passes of a step are done. Recorded, not asserted."""
    import json
    import time

    out_dir, ckpt = os.environ.get("MAGI2_REAL_DIR"), os.environ.get("MAGI2_CKPT")
    passes = [p for p in os.environ.get("MAGI2_REAL_PASSES", "cond0").split(",") if p]
    if not out_dir or not ckpt:
        pytest.skip("set MAGI2_CKPT and MAGI2_REAL_DIR (opt-in real-weight full step)")
    os.makedirs(out_dir, exist_ok=True)
    budget = float(os.environ.get("MAGI2_REAL_BUDGET", "1e9"))
    perturb = os.environ.get("MAGI2_REAL_PERTURB") == "1"  # also a second reference chain (see the layer loop)
    t_start = time.time()
    torch.set_num_threads(max(torch.get_num_threads(), os.cpu_count() or 1))
    logger.info(f"CPU threads {torch.get_num_threads()}")

    P, _ = shim.load()
    P._mh_moe_fwd = _fast_mh_moe_fwd
    ckpt = os.path.join(ckpt, "preview")
    weight_map = tm._safetensors_weight_map(ckpt)
    layout = _layout(mesh_device)
    model = tm.Magi2PreviewTransformer(layout, num_layers=0)
    model.load_group(weight_map, "pre_adapter.", model.pre_adapter)
    model.load_group(weight_map, "post_adapter.", model.post_adapter)
    cfg = shim.preview_config()
    acfg = P.AdapterConfig(hidden_size=tm.HIDDEN, num_attention_heads=tm.HEADS, text_in_channels=5120,
                           video_in_channels=48, audio_in_channels=64, virtual_width_factor=tm.MHC_STREAMS)  # fmt: skip
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    _ref_layer_state(ref_pre, tm.Magi2PreviewTransformer.read_group(weight_map, "pre_adapter."))
    _ref_layer_state(ref_post, tm.Magi2PreviewTransformer.read_group(weight_map, "post_adapter."))

    def stat(out, ref):
        """(PCC, RMSE / std(ref)), as checks_magi2.metrics, without its stacked covariance copies."""
        a, b = ref.detach().flatten().double(), out.detach().flatten().double()
        rmse = (a - b).pow(2).mean().sqrt()
        a, b = a - a.mean(), b - b.mean()
        sa = a.pow(2).sum().sqrt()
        p = (a * b).sum() / (sa * b.pow(2).sum().sqrt())
        return round(p.item(), 7), round((rmse / (sa / math.sqrt(a.numel()))).item(), 5)

    for name in passes:
        kind, step = name.rstrip("0123456789"), int(name[len(name.rstrip("0123456789")) :])
        vel_path = os.path.join(out_dir, f"velocity_{name}.pt")
        if os.path.exists(vel_path):
            logger.info(f"pass {name} done already")
            continue
        state_path, jl = os.path.join(out_dir, f"state_{name}.pt"), os.path.join(out_dir, f"layers_{name}.jsonl")
        text = _text_features(os.environ[f"MAGI2_REAL_TEXT_{kind.upper()}"])
        thw, n_audio, video, audio, t_step, sigma = _real_step_inputs(step, os.environ.get("MAGI2_REAL_X0"))
        n_text = text.shape[0]
        seq = model.sequence(thw, n_audio, n_text)
        nv, n = seq.n_video, seq.n
        logger.info(f"pass {name}: {kind} text {n_text} tokens, step {step} t={t_step} sigma={sigma:.4f}, "
                    f"video {thw} audio {n_audio}: {n} tokens")  # fmt: skip
        coords = torch.cat([
            P.get_coords(thw, thw),
            P.get_coords((n_audio, 1, 1), ((n_audio - 1) // 8 + 1, 1, 1)),
            P.get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        modality = torch.tensor([0] * nv + [1] * n_audio + [2] * n_text)
        dispatcher = P.ModalityDispatcher(modality, 3)
        perm, inv = dispatcher.permute_mapping, dispatcher.inv_permute_mapping
        varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, n]), cu_seqlens_k=torch.tensor([0, n]),
                                 max_seqlen_q=n, max_seqlen_k=n)  # fmt: skip
        video_idx, audio_idx = torch.arange(nv), torch.arange(nv, nv + n_audio)
        text_idx = torch.arange(nv + n_audio, n)
        x_in = torch.zeros(n, 5120)
        x_in[video_idx, :48], x_in[audio_idx, :64], x_in[text_idx] = video, audio, text
        time_seq = P.sinusoidal_embedding_1d(64, torch.cat([torch.full((nv + n_audio,), t_step / 1000.0),
                                                            torch.zeros(n_text)]))  # fmt: skip
        with torch.no_grad():
            h_ref, rope_ref = ref_pre(x_in, coords, video_idx, audio_idx, text_idx, torch.zeros(0, dtype=torch.long))
            h_ref[:, :64] = time_seq
        text_rows = model.prepare_text(seq, text)
        h_dev = seq.to_host(model.embed(seq, seq.rows(model._noisy_rows(seq, video, audio)), text_rows, t_step))
        check(f"step_embed[{name}]", h_dev, h_ref, pcc=FP32_PCC, rmse=FP32_RMSE, asserted=False)

        def run_ref(layer, s):
            with torch.no_grad():
                return layer(s[perm], rope_ref, varlen, dispatcher, torch.tensor([n]))[inv]

        if os.path.exists(state_path):
            saved = torch.load(state_path)
            s_ref, s_chain, first = saved["s_ref"], saved["s_chain"], saved["layer"] + 1
            s_ref2 = saved.get("s_ref2")
            logger.info(f"pass {name}: resumed after layer {saved['layer']}")
        else:
            s_ref, s_chain, first = h_ref.bfloat16(), h_dev.bfloat16(), 0
            s_ref2 = h_dev.bfloat16() if perturb else None
            open(jl, "w").close()
        for i in range(first, 40):
            if time.time() - t_start > budget:
                logger.info(f"REAL STEP budget {budget:.0f} s reached before layer {i} of pass {name}: stopping")
                return
            t0 = time.time()
            prefix = f"block.layers.{i}."
            ref_layer = P.TransformerLayer(cfg, i).eval()
            _ref_layer_state(ref_layer, tm.Magi2PreviewTransformer.read_group(weight_map, prefix))
            dev_layer = tm.PreviewLayer(layout, i)
            model.load_group(weight_map, prefix, dev_layer)
            t1 = time.time()
            moe = dev_layer.mlp.moe_mlp if i in tm.MOE_LAYERS else None
            out_local = seq.to_host(dev_layer(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.rope, seq.masks, n))
            idx_local = _device_topk(moe, n) if moe is not None else None
            stats_local = list(moe.stats[-1]) if moe is not None and getattr(moe, "stats", None) else None
            out_chain = seq.to_host(dev_layer(seq.rows(s_chain, dtype=ttnn.bfloat16), seq.rope, seq.masks, n))
            idx_chain = _device_topk(moe, n) if moe is not None else None
            stats_chain = list(moe.stats[-1]) if moe is not None and getattr(moe, "stats", None) else None
            t2 = time.time()
            rec = {"pass": name, "layer": i}
            rec["nonfinite_local"] = int((~torch.isfinite(out_local)).sum())
            rec["nonfinite_chain"] = int((~torch.isfinite(out_chain)).sum())
            if moe is not None:
                # Router sanity (lead: degenerate loads in the pipeline): k distinct experts in range per token, and
                # the device MoE's (rows, max expert load, rows run, pairs) of each call.
                for tag, ix in (("local", idx_local), ("chain", idx_chain)):
                    ok_range = bool(((ix >= 0) & (ix < 256)).all())
                    distinct = ix.sort(-1).values.diff(dim=-1).ne(0).all(-1).float().mean().item()
                    rec[f"topk_{tag}"] = {"in_range": ok_range, "distinct": round(distinct, 5),
                                          "max_load": int(torch.bincount((ix + 256 * torch.arange(ix.shape[0]).view(-1, 1, 1)).flatten().clamp(0, 256 * ix.shape[0] - 1)).max())}  # fmt: skip
                rec["moe_stats_local"], rec["moe_stats_chain"] = str(stats_local), str(stats_chain)
                core = ref_layer.mlp.moe_mlp
                ref_out, ref_idx = _run_with_routing(core, lambda: run_ref(ref_layer, s_ref))
                given, _ = _run_with_routing(core, lambda: run_ref(ref_layer, s_ref), idx_local[:, perm])
                ref_idx = ref_idx[:, inv]
                rec["agree_local"] = round(_agreement(idx_local, ref_idx), 5)
                rec["agree_chain"] = round(_agreement(idx_chain, ref_idx), 5)
                rec["local_given_pcc"], rec["local_given_rmse"] = stat(out_local, given.float())
                if not perturb:
                    P._magi2_moe_registry.pop(core._moe_key, None)
            else:
                ref_out = run_ref(ref_layer, s_ref)
            ref_f = ref_out.bfloat16().float()
            rec["local_pcc"], rec["local_rmse"] = stat(out_local, ref_f)
            rec["update_pcc"], rec["update_rmse"] = stat(out_local - s_ref.float(), ref_f - s_ref.float())
            rec["chain_pcc"], rec["chain_rmse"] = stat(out_chain, ref_f)
            for mod, rows in (("video", video_idx), ("text", text_idx)):
                rec[f"chain_pcc_{mod}"] = stat(out_chain[rows], ref_f[rows])[0]
            rec["mean_abs_ref"] = round(ref_f.abs().mean().item(), 5)
            rec["mean_abs_local"] = round(out_local.abs().mean().item(), 5)
            rec["mean_abs_chain"] = round(out_chain.abs().mean().item(), 5)
            rec["max_abs_ref"], rec["max_abs_chain"] = ref_f.abs().max().item(), out_chain.abs().max().item()
            if perturb:
                # Sensitivity of the model itself: a second CPU reference chain started from the device's embedding
                # (differs from the reference's at PCC 0.9999985); and the reference fed the device chain's own state
                # (with the device chain's routing): the device's per-layer error on its own trajectory.
                if moe is not None:
                    ref2_out, ref2_idx = _run_with_routing(core, lambda: run_ref(ref_layer, s_ref2))
                    on_chain, _ = _run_with_routing(core, lambda: run_ref(ref_layer, s_chain), idx_chain[:, perm])
                    rec["agree_ref2"] = round(_agreement(ref2_idx[:, inv], ref_idx), 5)
                    P._magi2_moe_registry.pop(core._moe_key, None)
                else:
                    ref2_out, on_chain = run_ref(ref_layer, s_ref2), run_ref(ref_layer, s_chain)
                ref2_f = ref2_out.bfloat16().float()
                rec["ref2_vs_ref_pcc"], rec["ref2_vs_ref_rmse"] = stat(ref2_f, ref_f)
                rec["chain_vs_ref2_pcc"] = stat(out_chain, ref2_f)[0]
                rec["chain_local_given_pcc"], rec["chain_local_given_rmse"] = stat(out_chain, on_chain.float())
                rec["chain_update_given_pcc"] = stat(out_chain - s_chain.float(), on_chain.float() - s_chain.float())[0]
                s_ref2 = ref2_out.bfloat16()
            rec["secs"] = {"load": round(t1 - t0), "device": round(t2 - t1), "ref": round(time.time() - t2)}
            logger.info(f"REAL STEP {json.dumps(rec)}")
            with open(jl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            s_ref, s_chain = ref_out.bfloat16(), out_chain.bfloat16()
            del ref_layer, dev_layer
            torch.save({"s_ref": s_ref, "s_chain": s_chain, "s_ref2": s_ref2, "layer": i}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)

        with torch.no_grad():
            v_ref = ref_post(s_ref, video_idx, audio_idx)[:, :64].float()
        v_head = seq.to_host(model.post_adapter(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.masks))[:, :64]
        v_chain = seq.to_host(model.post_adapter(seq.rows(s_chain, dtype=ttnn.bfloat16), seq.masks))[:, :64]
        vel = {"video_ref": v_ref[video_idx, :48], "audio_ref": v_ref[audio_idx],
               "video_chain": v_chain[video_idx, :48], "audio_chain": v_chain[audio_idx],
               "inputs": {"video": video, "audio": audio, "t": t_step, "text": text, "thw": thw}}  # fmt: skip
        summary = {"pass": name, "head_local": stat(v_head[: nv + n_audio], v_ref[: nv + n_audio]),
                   "velocity_video": stat(vel["video_chain"], vel["video_ref"]),
                   "velocity_audio": stat(vel["audio_chain"], vel["audio_ref"]),
                   "std_video_ref": vel["video_ref"].std().item(), "std_video_chain": vel["video_chain"].std().item()}  # fmt: skip
        other = {"cond": "uncond", "uncond": "cond"}[kind]
        other_path = os.path.join(out_dir, f"velocity_{other}{step}.pt")
        if os.path.exists(other_path):
            o = torch.load(other_path)
            c, u = (vel, o) if kind == "cond" else (o, vel)
            cfg_ref = u["video_ref"] + 5.0 * (c["video_ref"] - u["video_ref"])
            cfg_chain = u["video_chain"] + 5.0 * (c["video_chain"] - u["video_chain"])
            summary["cfg_video"] = stat(cfg_chain, cfg_ref)
            summary["cfg_diff_video"] = stat(c["video_chain"] - u["video_chain"], c["video_ref"] - u["video_ref"])
        logger.info(f"REAL STEP VELOCITY {json.dumps(summary)}")
        with open(jl, "a") as f:
            f.write(json.dumps(summary) + "\n")
        torch.save(vel, vel_path)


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
        # a51: the refiner's block size and text spread (RF bs / spread) as RefinerSequence
        bs = tr.RF.get("bs", 64)
        natural = RefinerWindowLayout(g, layout.sp, block=bs).bps
        self.worker = (8, 8)
        self.rows = RefinerWindowLayout(g, layout.sp, blocks_per_shard=8 * math.ceil(natural / 8), block=bs,
                                        spread_tail=tr.RF.get("spread", False),
                                        side=tr.RF.get("side", False),
                                        balance_shards=tr.RF.get("sbal", False),
                                        band=tr.RF.get("band", 0))  # fmt: skip  (a63, a66, a73)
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
        self.routing["_by_heads"] = {4: dict(self.routing)}  # a51: other heads per call (gqa: 8) on first use
        self.routing["_upload"] = lambda h: self.rows.upload(layout.mesh_device, h, layout.sp_axis)
        self.k_chunk = math.ceil(vsa_k_chunk_size(self.rows.rows_per_shard) / bs) * bs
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
    # a45: MAGI2_RF_CFGS ('+'-joined RF tokens per configuration, ':'-separated): the same layer in each a45
    # configuration vs the same reference (logged, then asserted at the same bar), next to the default path above
    cfgs = [c for c in os.environ.get("MAGI2_RF_CFGS", "").split(":") if c]
    failed = []
    for cfg in cfgs:
        toks = set(cfg.split("+"))
        tr.RF.update(on="rf" in toks or "rows" in toks, rows="rows" in toks, addss="addss" in toks,
                     nochain="nochain" in toks, grid=(10, 10) if "grid10x10" in toks else None,
                     kc=next((int(t[2:]) for t in toks if t.startswith("kc") and t[2:].isdigit()), 0))  # fmt: skip
        kc = tr.RF["kc"] or tok.k_chunk
        for a in [layer.attention]:
            a.program_config, _, a.ccl_offset = tr.sdpa_setup(layout.mesh_device, q_chunk=tok.rows.block, k_chunk=kc,
                                                              reserve="column", worker=tr.RF["grid"] or tok.worker)  # fmt: skip
        if tr.RF["rows"]:
            from models.tt_dit.models.transformers.magi2 import refiner_rows as rr

            seq = SimpleNamespace(layout=layout, n_video=tok.geometry.n_video, n_text=tok.n - tok.geometry.n_video,
                                  rows=tok.rows, real=tok.real, row_token=tok.rows.token_of_row[tok.real],
                                  real_rows=torch.nonzero(tok.real).squeeze(1), n=tok.n, to_rows=tok.to_rows,
                                  rope=tok.rope, masks=tok.masks, routing=tok.routing)  # fmt: skip
            rseq = rr.RowSeq(seq)
            y = rr.layer_forward_rows(layer, rseq.upload(x.float(), in_dtype), seq, rseq, tr.RF)
            out_c = rseq.download(y)
        else:
            out_c = tok.to_host(layer(tok.to_device(x, in_dtype), tok.rope, tok.masks, tok.routing,
                                      tok.rows.padded_len))  # fmt: skip
        if not check(f"refiner_layer[{layer_idx}] {cfg}", out_c, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE,
                     asserted=False, tokens=tok.n):  # fmt: skip
            failed.append(cfg)
        check(f"refiner_layer[{layer_idx}] {cfg} vs the default path", out_c, out, pcc=0.999, rmse=0.05,
              asserted=False)  # fmt: skip
    tr.RF.update(on=False, rows=False, addss=False, nochain=False, kc=0, grid=None)
    assert not failed, failed
    check(f"refiner_layer[{layer_idx}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, tokens=tok.n, lowered=True)
    logger.info(f"refiner layer {layer_idx}: {tok.rows.rows_per_shard} rows per device, k chunk {tok.k_chunk}")


@GALAXY
@pytest.mark.timeout(900)
def test_a36_kernels(mesh_device):
    """a36 layer-chain kernels against the ttnn chains they replace, same inputs, bitwise: swiglu7 (shared expert and
    dense MLP widths), the attention gate, q / k norm + RoPE (one-modality attention at 928 and 1888 rows per device),
    and mhc_coef(res=True)'s Sinkhorn logits -> h_res. Logs each one's time (20 calls, host timed, ms per call)."""
    import time

    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2 import eltwise_kernel as ek
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2.mhc_stats import coef_consts, coef_res_consts, mhc_coef
    from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn

    gen = torch.Generator().manual_seed(36)
    results = {}

    def dev(a, dtype=ttnn.bfloat16):
        a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
        shape = list(a.shape) if a.dim() == 4 else [1] * (4 - a.dim()) + list(a.shape)
        return ttnn.from_torch(a.reshape(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(20):
            fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) * 50, 3)

    def cmp(name, fast, ref):
        got, want = fast(), ref()
        pairs = list(zip(got, want)) if isinstance(got, tuple) else [(got, want)]
        same = [a36k.bitwise(a, b) for a, b in pairs]
        diff = [float((ttnn.to_torch(ttnn.get_device_tensors(a)[0]).float()
                       - ttnn.to_torch(ttnn.get_device_tensors(b)[0]).float()).abs().max()) for a, b in pairs]  # fmt: skip
        r = dict(bitwise=all(same), max_diff=diff, ms_ttnn=timed(ref), ms_a36=timed(fast))
        results[name] = r
        logger.info(f"A36 {name}: {r}")

    for rows in (928, 1888):
        # swiglu7: shared expert (2 x 320 per device) and dense MLP (2 x 2048)
        for width in (640, 4096):
            h = dev(torch.randn(rows, width, generator=gen) * 4)
            cmp(f"swiglu[{rows}x{width}]", lambda: a36k.swiglu7(h), lambda: lm._swiglu7_halves_ops(h, ttnn.bfloat16, True))
        # attention gate: out bf16, gate fp32 (768 per device)
        o, g = dev(torch.randn(rows, 768, generator=gen)), dev(torch.randn(rows, 768, generator=gen) * 3, ttnn.float32)
        sig = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
        cmp(f"gate[{rows}]", lambda: a36k.gate_mul(o, g),
            lambda: ttnn.multiply(lm.to_f32(o), g, input_tensor_b_activations=[sig], dtype=ttnn.bfloat16))
        # q / k norm + RoPE: [1, 6, rows, 128] bf16, weights [32, 128], tables [rows, 128] (rot 96, half 48)
        q = dev((torch.randn(1, 6, rows, 128, generator=gen) * torch.exp(torch.randn(1, 6, rows, 1, generator=gen))))
        k = dev(torch.randn(1, 6, rows, 128, generator=gen) * 2)
        wq_h, wk_h = 1 + torch.randn(128, generator=gen) * 0.2, 1 + torch.randn(128, generator=gen) * 0.2
        wq, wk = (dev(w.view(1, 128).expand(32, 128).contiguous(), ttnn.float32) for w in (wq_h, wk_h))
        ang = torch.rand(rows, 48, generator=gen) * 6.28
        cos_h = torch.cat([ang.cos(), ang.cos(), torch.ones(rows, 32)], dim=-1)
        sin_h = torch.cat([-ang.sin(), ang.sin(), torch.zeros(rows, 32)], dim=-1)
        cos, sin_s = dev(cos_h, ttnn.float32), dev(sin_h, ttnn.float32)
        eps = 1e-6

        def ref_qk(x, w):
            ss = lm.sumsq(x)
            ms = ttnn.multiply(ss, 1.0 / 128, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, eps)])
            n = ek.norm_apply(x, ttnn.rsqrt(ms), w, None, dtype=ttnn.float32)
            return ek.rope_apply(n, None, cos, sin_s, half=48)

        cmp(f"qk[{rows}]", lambda: a36k.qk_norm_rope(q, k, wq, wk, cos, sin_s, eps=eps, half=48),
            lambda: (ref_qk(q, wq), ref_qk(k, wk)))
        # mhc_coef(res=True): the Sinkhorn logits, then h_res as in PreviewLayer._post
        n4 = 4
        ss = dev(torch.rand(rows, 1, generator=gen) * 12288 * 3, ttnn.float32)
        p = dev(torch.randn(rows, 24, generator=gen) * 30, ttnn.float32)
        sk = MHCSinkhorn(mesh_device, 0.9, torch.randn(16, generator=gen), 1.0 / math.sqrt(12288))
        scale, bias, factor = torch.zeros(24), torch.zeros(24), torch.ones(24)
        scale[:8] = 0.01
        bias[:8] = torch.randn(8, generator=gen)
        factor[4:8] = 2.0
        put = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device,  # noqa: E731
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
        c5 = coef_consts(put, 1.0 / 12288, 1e-6, scale, bias, factor)
        bias_h = ttnn.to_torch(ttnn.get_device_tensors(sk.bias)[0]).float().reshape(-1)[:16]
        c7 = coef_res_consts(put, 1.0 / 12288, 1e-6, scale, bias, factor, sk.scale, bias_h, off=8)

        def res_fast():
            h_, hp_, hr_ = mhc_coef(ss, p, c7, res=True)
            return h_, hp_, lm.to_bf16(sk.from_affine(hr_))

        def res_ref():
            h_, hp_ = mhc_coef(ss, p, c5)
            r_ = h_.shape[2]
            return h_, hp_, lm.to_bf16(sk(ttnn.slice(h_, [0, 0, 0, 2 * n4], [1, 1, r_, 2 * n4 + n4 * n4]), fused=True))

        cmp(f"coefres[{rows}]", res_fast, res_ref)
        # hsk: from_affine's subtract / exp / steps / slice / typecast in the Sinkhorn kernel (after ttnn.max)
        hr_l = mhc_coef(ss, p, c7, res=True)[2]
        cmp(f"hsk[{rows}]", lambda: sk.from_affine_bf16(hr_l), lambda: lm.to_bf16(sk.from_affine(hr_l)))
        # skq: the Sinkhorn kernel from the logits on half token-tiles vs whole tiles
        from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_sinkhorn_steps

        mxl = ttnn.max(hr_l, dim=-1, keepdim=True)
        skargs = (sk.col_sum, sk.row_sum, sk.num_iters, sk.eps)
        cmp(f"skq_hsk[{rows}]", lambda: mhc_sinkhorn_steps(hr_l, *skargs, mx=mxl, half=True),
            lambda: mhc_sinkhorn_steps(hr_l, *skargs, mx=mxl, half=False))
        # nrs: exact's (ss / dim + eps) and rsqrt inside norm_apply (pre-norm width 3072, bf16 and fp32 out)
        xr = dev(torch.randn(rows, 3072, generator=gen) * torch.exp(torch.randn(rows, 1, generator=gen)))
        wr = dev((1 + torch.randn(3072, generator=gen) * 0.1).view(1, 3072).expand(32, 3072).contiguous(), ttnn.float32)
        ssr = lm.sumsq(xr)
        act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, 1e-6)]
        for odt in (ttnn.bfloat16, ttnn.float32):
            cmp(f"nrs[{rows},{odt}]",
                lambda odt=odt: ek.norm_apply(xr, ssr, wr, None, dtype=odt, ss=(1.0 / 3072, 1e-6)),
                lambda odt=odt: ek.norm_apply(xr, ttnn.rsqrt(ttnn.multiply(ssr, 1.0 / 3072, activations=act)), wr,
                                              None, dtype=odt))  # fmt: skip
        # router logits, two expert tiles per unit: x [1, 3, rows, 256] bf16, gate [3, 256, 256] fp32
        from models.tt_dit.models.transformers.magi2.router_kernel import router_logits

        xh = dev(torch.randn(1, 3, rows, 256, generator=gen))
        gt = ttnn.from_torch(torch.randn(3, 256, 256, generator=gen) / 16, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                             device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
        cmp(f"router2[{rows}]", lambda: router_logits(xh, gt, 16, pair=True), lambda: router_logits(xh, gt, 16))
        cmp(f"router4[{rows}]", lambda: router_logits(xh, gt, 16, pair=4), lambda: router_logits(xh, gt, 16))
        # rtw: route()'s tail after top-k (k = 6, scale 4.9) vs the ttnn ops (mask by comparisons): close
        sc = ttnn.sigmoid(router_logits(xh, gt, 16))
        rb = ttnn.from_torch(torch.randn(1, 3, 1, 256, generator=gen) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                             device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
        _, ti = ttnn.topk(ttnn.add(sc, rb), k=6, dim=-1, sorted=True)
        iota = ttnn.from_torch(torch.arange(256, dtype=torch.float32).view(1, 1, 1, 256), dtype=ttnn.float32,
                               layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

        def rt_ref():
            try:
                idx_f = ttnn.typecast(ti, ttnn.float32)
            except RuntimeError:
                idx_f = ttnn.typecast(ttnn.typecast(ti, ttnn.uint32), ttnn.float32)
            mk = None
            for j in range(6):
                hit_ = ttnn.eq(ttnn.slice(idx_f, [0, 0, 0, j], [1, 3, rows, j + 1]), iota)
                mk = hit_ if mk is None else ttnn.add(mk, hit_)
            pr = ttnn.multiply(sc, mk)
            den = ttnn.clamp(ttnn.sum(pr, dim=-1, keepdim=True), min=1e-12)
            return ttnn.multiply(ttnn.divide(pr, den), 4.9)

        def rt_fast():
            pr = a36k.route_probs(sc, ti, 6)
            return a36k.route_divide(pr, ttnn.clamp(ttnn.sum(pr, dim=-1, keepdim=True), min=1e-12), 4.9)

        cmp(f"rtw[{rows}]", rt_fast, rt_ref)

        def rte_ref():
            s_ = ttnn.sigmoid(router_logits(xh, gt, 16))
            return s_, ttnn.add(s_, rb)

        cmp(f"rte2[{rows}]", lambda: router_logits(xh, gt, 16, pair=True, bias=rb), rte_ref)
        cmp(f"rte4[{rows}]", lambda: router_logits(xh, gt, 16, pair=4, bias=rb), rte_ref)
        ok, st = a36k.close_enough(a36k.route_weights(sc, ti, 6, 4.9), rt_ref())  # the one-op variant: close only
        logger.info(f"A36 rtw_one_op[{rows}]: close {ok} {st}")
        # post mix + stats, two outputs per dest acquire vs the default (streams, ss, p)
        from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_post_stats

        c = tm.HIDDEN
        xs = dev(torch.randn(rows, n4 * c, generator=gen) * torch.exp(torch.randn(rows, 1, generator=gen) * 2))
        ys = dev(torch.randn(rows, c, generator=gen) * 4)
        hps = dev(torch.rand(rows, 24, generator=gen) * 2)
        res4 = dev(torch.rand(rows, 16, generator=gen) ** 3 - 0.1)
        for wcols in (24, 96):
            phi = dev(torch.randn(n4 * c, wcols, generator=gen) / 100, ttnn.float32)
            cmp(f"postpair[{rows},w{wcols}]",
                lambda: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4, pair=True),
                lambda: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4))
            cmp(f"postv2[{rows},w{wcols}]",
                lambda: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4, pair="v2"),
                lambda: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4))
        # fincoef: the post-stats finish + coefficient pass (res) in one op vs the finish op + mhc_coef
        from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_fincoef

        phi24 = dev(torch.randn(n4 * c, 24, generator=gen) / 100, ttnn.float32)
        _, pend, _ = mhc_post_stats(xs, res4, ys, hps, phi24, post_off=n4, n=n4, defer=True)
        fc_fast = mhc_fincoef(pend, c7, True)
        fc_ref = mhc_coef(*pend.finish(), c7, res=True)
        same = [a36k.bitwise(a_, b_) for a_, b_ in zip(fc_fast, fc_ref)]
        results[f"fincoef[{rows}]"] = dict(bitwise=all(same), each=same)
        logger.info(f"A36 fincoef[{rows}]: {results[f'fincoef[{rows}]']}")
        # coef3: the multi-modality coefficient pass (select_rows of the 3 projection blocks in the kernel, res)
        modc = torch.randint(-1, 3, (rows,), generator=gen)
        mkc = [dev((modc == k).float().view(rows, 1), ttnn.float32) for k in range(3)]
        p3 = dev(torch.randn(rows, 96, generator=gen) * 30, ttnn.float32)

        def coef3_ref():
            sel_ = lm.select_rows([ttnn.slice(p3, [0, 0, 0, 32 * m_], [1, 1, rows, 32 * m_ + 24]) for m_ in range(3)],
                                  mkc)  # fmt: skip
            return mhc_coef(ss, sel_, c7, res=True)

        cmp(f"coef3[{rows}]", lambda: mhc_coef(ss, p3, c7, res=True, masks=mkc, width=24), coef3_ref)
        # pmss: the pre mix with partial square sums (mix output bitwise), the norm from them (close, not bitwise)
        from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix, mhc_mix_ss

        hpre = dev(torch.rand(rows, 24, generator=gen) * 2)
        cmp(f"pmss_mix[{rows}]", lambda: mhc_mix_ss(xs, hpre, n4, 4)[0], lambda: mhc_mix(xs, hpre, n4, n_out=1))
        xm, pm = mhc_mix_ss(xs, hpre, n4, 4)
        nfast = ek.norm_apply(xm, pm, wr, None, dtype=ttnn.bfloat16, ss=(1.0 / 3072, 1e-6), parts=4)
        nref = ek.norm_apply(xm, ttnn.rsqrt(ttnn.multiply(lm.sumsq(xm), 1.0 / 3072, activations=act)), wr, None,
                             dtype=ttnn.bfloat16)  # fmt: skip
        ok, st = a36k.close_enough(nfast, nref)
        results[f"pmss_norm[{rows}]"] = dict(
            bitwise=ok, close=st, ms_ttnn=timed(lambda: (mhc_mix(xs, hpre, n4, n_out=1), lm.sumsq(xm))),
            ms_a36=timed(lambda: mhc_mix_ss(xs, hpre, n4, 4)))  # fmt: skip
        logger.info(f"A36 pmss_norm[{rows}]: {results[f'pmss_norm[{rows}]']}")
        # emb: the PreAdapter's elementwise tail (2048 columns here; time channels in the first 64)
        ce = 2048
        mod = torch.randint(-1, 3, (rows,), generator=gen)
        mk3 = [dev((mod == k).float().view(rows, 1), ttnn.float32) for k in range(3)]
        nmk = dev(((mod == 0) | (mod == 1)).float().view(rows, 1), ttnn.float32)
        ve, ae, te = (dev(torch.randn(rows, ce, generator=gen) * 3, ttnn.float32) for _ in range(3))
        kp = torch.ones(1, ce)
        kp[:, :64] = 0
        et_h, e0_h = torch.zeros(1, ce), torch.zeros(1, ce)
        et_h[:, :64], e0_h[:, :64] = torch.randn(1, 64, generator=gen), torch.randn(1, 64, generator=gen)
        kp, et, e0 = (dev(t_, ttnn.float32) for t_ in (kp, et_h, e0_h))

        def emb_ref():
            hh = ttnn.add(lm.select_rows([ve, ae], mk3[:2]), te)
            tr = ttnn.add(ttnn.multiply(nmk, et), ttnn.multiply(mk3[2], e0))
            return lm.to_bf16(ttnn.add(ttnn.multiply(hh, kp), tr))

        cmp(f"emb[{rows}]", lambda: a36k.embed_rows(ve, ae, te, mk3[0], mk3[1], mk3[2], nmk, kp, et, e0), emb_ref)
        # data-movement batching ("dm"): norm_apply (pre-norm width, one modality) and row_sumsq, on vs off
        xn = dev(torch.randn(rows, c, generator=gen) * 3)
        wn = dev((1 + torch.randn(c, generator=gen) * 0.1).view(1, c).expand(32, c).contiguous(), ttnn.float32)
        rsn = dev(torch.rand(rows, 1, generator=gen) + 0.5, ttnn.float32)

        def with_dm(on, fn):
            def run():
                old = a36k.A36["dm"]
                a36k.A36["dm"] = on
                try:
                    return fn()
                finally:
                    a36k.A36["dm"] = old
            return run

        cmp(f"dm_norm[{rows}]", with_dm(True, lambda: ek.norm_apply(xn, rsn, wn, None, dtype=ttnn.bfloat16)),
            with_dm(False, lambda: ek.norm_apply(xn, rsn, wn, None, dtype=ttnn.bfloat16)))
        cmp(f"dm_sumsq[{rows}]", with_dm(True, lambda: lm.sumsq(xn)), with_dm(False, lambda: lm.sumsq(xn)))
        cmp(f"dm_sumsq12k[{rows}]", with_dm(True, lambda: lm.sumsq(xs)), with_dm(False, lambda: lm.sumsq(xs)))
    for name, r in results.items():
        assert r["bitwise"], (name, r)


@GALAXY_TRACE
@pytest.mark.timeout(900)
def test_a42_dm(mesh_device):
    """a42 data-movement batching, bitwise with traced times: mhc_post_stats(rbatch=True) (a unit's reads / writes
    per barrier) at 928 / 1888 rows per device."""
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_post_stats

    gen = torch.Generator().manual_seed(43)
    results = {}
    n4, c = 4, tm.HIDDEN

    def dev(a, dtype=ttnn.bfloat16):
        a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
        return ttnn.from_torch(a.reshape([1, 1] + list(a.shape)), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                               device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def cmp(name, fast, ref, time_ref=False):
        try:
            got, want = fast(), ref()
            pairs = list(zip(got, want)) if isinstance(got, tuple) else [(got, want)]
            r = dict(bitwise=all(a36k.bitwise(a, b) for a, b in pairs), ms_new=_traced_ms(mesh_device, fast))
            if time_ref:
                r["ms_ref"] = _traced_ms(mesh_device, ref)
        except Exception as e:  # noqa: BLE001 - record and go on
            r = dict(bitwise=False, error=f"{type(e).__name__}: {str(e)[:400]}")
        results[name] = r
        logger.info(f"A42 {name}: {r}")

    for rows in (928, 1888):
        xs = dev(torch.randn(rows, n4 * c, generator=gen) * torch.exp(torch.randn(rows, 1, generator=gen) * 2))
        ys = dev(torch.randn(rows, c, generator=gen) * 4)
        res4 = dev(torch.rand(rows, 16, generator=gen) ** 3 - 0.1)
        hps = dev(torch.rand(rows, 24, generator=gen) * 2)
        hpre = dev(torch.rand(rows, 24, generator=gen) * 2)
        # (mixrb, the mixes' reads batched per barrier, was dropped: a42dm1 no gain, 0.088 -> 0.086-0.095 ms)
        for wcols in (24, 96):
            phi = dev(torch.randn(n4 * c, wcols, generator=gen) / 100, ttnn.float32)
            post = lambda **kw: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4, **kw)  # noqa: E731
            cmp(f"postrb[{rows},w{wcols}]", lambda: post(rbatch=True), lambda: post(), time_ref=True)
            # (postrm, the row-major deal, was rejected: a42dm4 0.263 -> 0.388 ms, every core reads 6 phi chunks)
            # timing diagnostics of the deferred post (no finish op): which part of the stats costs
            t = {"base": _traced_ms(mesh_device, lambda: post(defer=True)[0])}
            for dg in (1, 2, 3):
                t[f"diag{dg}"] = _traced_ms(mesh_device, lambda dg=dg: post(defer=True, diag=dg)[0])
            t["rb"] = _traced_ms(mesh_device, lambda: post(defer=True, rbatch=True)[0])
            t["rb_diag3"] = _traced_ms(mesh_device, lambda: post(defer=True, rbatch=True, diag=3)[0])
            logger.info(f"A42 post_diag[{rows},w{wcols}]: {t}")
    # rgc4: router2 with 4 steps per SFPI pass (accumulators in LREGs), alone and with rgres
    from models.tt_dit.models.transformers.magi2 import router_kernel as rk

    def raw(a, dtype):
        return ttnn.from_torch(a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    gate = raw(torch.randn(3, 256, 256, generator=gen) * 0.05, ttnn.float32)
    bias = raw((torch.randn(1, 3, 1, 256, generator=gen) * 0.1).expand(1, 3, 32, 256).contiguous(), ttnn.float32)
    for rows in (928, 1888):
        xh = raw(torch.randn(1, 3, rows, 256, generator=gen).bfloat16(), ttnn.bfloat16)

        def run(gc4, gres, xh=xh):
            old = dict(rk.SFPI)
            rk.SFPI.update(gc4=gc4, gres=gres)
            try:
                return rk.router_logits(xh, gate, 16, pair=True, bias=bias)
            finally:
                rk.SFPI.update(old)

        if rows == 928:  # (a42dm2-4: rgc4 bitwise, 0.385 -> 0.381 ms; with rgres 0.335)
            cmp(f"rgc4gres[{rows}]", lambda: run(True, True), lambda: run(False, False))
    for name, r in results.items():
        assert r["bitwise"], (name, r)


@GALAXY_TRACE
@pytest.mark.timeout(900)
def test_a42_kernels(mesh_device):
    """a42 layer-chain kernels against the current ones, same inputs, bitwise, with traced device times (ms per call):
    mhc_post_stats postv3 / postdeep vs the default (mode 0) at 928 / 1888 rows per device, 24 / 96 projection
    columns; inputs with zero rows (padding) and zero coefficients."""
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2 import mhc_mix as mix_mod
    from models.tt_dit.models.transformers.magi2.mhc_stats import mhc_post_stats
    from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn

    gen = torch.Generator().manual_seed(42)
    results = {}
    n4, c = 4, tm.HIDDEN

    def dev(a, dtype=ttnn.bfloat16):
        a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
        return ttnn.from_torch(a.reshape([1, 1] + list(a.shape)), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                               device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def cmp(name, fast, ref, time_ref=True):
        try:
            _cmp(name, fast, ref, time_ref)
        except Exception as e:  # noqa: BLE001 - record and go on with the others
            results[name] = dict(bitwise=False, error=f"{type(e).__name__}: {str(e)[:400]}")
            logger.info(f"A42 {name}: {results[name]}")

    def _cmp(name, fast, ref, time_ref):
        got, want = fast(), ref()
        pairs = list(zip(got, want)) if isinstance(got, tuple) else [(got, want)]
        same = [a36k.bitwise(a, b) for a, b in pairs]
        r = dict(bitwise=all(same), each=same, ms_new=_traced_ms(mesh_device, fast))
        if time_ref:
            r["ms_ref"] = _traced_ms(mesh_device, ref)
        results[name] = r
        logger.info(f"A42 {name}: {r}")

    for rows in (928, 1888):
        xh = torch.randn(rows, n4 * c, generator=gen) * torch.exp(torch.randn(rows, 1, generator=gen) * 2)
        yh = torch.randn(rows, c, generator=gen) * 4
        xh[-21:], yh[-21:] = 0.0, 0.0  # padding rows
        xh[5, :100] = 0.0
        res_h = torch.rand(rows, 16, generator=gen) ** 3 - 0.1
        res_h[::7, 3] = 0.0
        hps_h = torch.rand(rows, 24, generator=gen) * 2
        hps_h[::11, 5] = 0.0
        xs, ys, res4, hps = dev(xh), dev(yh), dev(res_h), dev(hps_h)
        for wcols in (24, 96):
            phi = dev(torch.randn(n4 * c, wcols, generator=gen) / 100, ttnn.float32)
            post = lambda **kw: mhc_post_stats(xs, res4, ys, hps, phi, post_off=n4, n=n4, **kw)  # noqa: E731
            cmp(f"postv3[{rows},w{wcols}]", lambda: post(pair="v3"), lambda: post())
            cmp(f"postdeep[{rows},w{wcols}]", lambda: post(deep=True), lambda: post(), time_ref=False)
            cmp(f"postv3deep[{rows},w{wcols}]", lambda: post(pair="v3", deep=True), lambda: post(), time_ref=False)
            cmp(f"postv3ss[{rows},w{wcols}]", lambda: post(pair="v3", v3ss=True), lambda: post(), time_ref=False)
            cmp(f"postss[{rows},w{wcols}]", lambda: post(v3ss=True), lambda: post(), time_ref=False)
            cmp(f"postv3ssdeep[{rows},w{wcols}]", lambda: post(pair="v3", v3ss=True, deep=True), lambda: post(),
                time_ref=False)  # fmt: skip
            if wcols == 24:  # the mix alone (reference timings: the pre mix, the post mix without stats)
                hpre = dev(torch.rand(rows, 24, generator=gen) * 2)
                results[f"premix_ms[{rows}]"] = _traced_ms(mesh_device, lambda: mix_mod.mhc_mix(xs, hpre, n4, n_out=1))
                results[f"postmix_ms[{rows}]"] = _traced_ms(mesh_device, lambda: mix_mod.mhc_mix(
                    xs, res4, n4, y=ys, post=hps, n_out=n4, post_off=n4))  # fmt: skip
                logger.info(f"A42 mix times [{rows}]: pre {results[f'premix_ms[{rows}]']} ms, "
                            f"post (no stats) {results[f'postmix_ms[{rows}]']} ms")  # fmt: skip
                # presk: the pre mix + the Sinkhorn from the logits in one op vs the two ops (same max op first)
                sk = MHCSinkhorn(mesh_device, 1.3, torch.randn(16, generator=gen) * 0.5, 1.0 / math.sqrt(n4 * c))
                hr_h = torch.zeros(rows, 32)
                hr_h[:, :16] = torch.randn(rows, 16, generator=gen) * 3
                hr = dev(hr_h, ttnn.float32)
                cmp(f"prev3[{rows}]", lambda: mix_mod.mhc_mix(xs, hpre, n4, mode=4, n_out=1),
                    lambda: mix_mod.mhc_mix(xs, hpre, n4, mode=0, n_out=1))  # fmt: skip
                for skc, md in ((58, 0), (40, 0), (29, 0), (58, 4), (40, 4)):
                    def presk_new(skc=skc, md=md):
                        mx = ttnn.max(hr, dim=-1, keepdim=True)
                        return mix_mod.mhc_mix_sk(xs, hpre, n4, hr, mx, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps,
                                                  16, skc, half=True, mode=md)  # fmt: skip

                    def presk_ref():
                        mx = ttnn.max(hr, dim=-1, keepdim=True)
                        return (mix_mod.mhc_mix(xs, hpre, n4, n_out=1),
                                mix_mod.mhc_sinkhorn_steps(hr, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, mx=mx,
                                                           nn=16, half=True))  # fmt: skip

                    cmp(f"presk[{rows},sk{skc},m{md}]", presk_new, presk_ref, time_ref=(skc, md) == (58, 0))
    # rgres: the router kernel with the (head, pair) gate pages resident vs re-read per unit (3 heads per device)
    from models.tt_dit.models.transformers.magi2 import router_kernel as rk

    def raw(a, dtype):
        return ttnn.from_torch(a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    gate = raw(torch.randn(3, 256, 256, generator=gen) * 0.05, ttnn.float32)
    bias = raw((torch.randn(1, 3, 1, 256, generator=gen) * 0.1).expand(1, 3, 32, 256).contiguous(), ttnn.float32)
    for rows in (928, 1888):
        xh = raw(torch.randn(1, 3, rows, 256, generator=gen).bfloat16(), ttnn.bfloat16)
        for mode in (True, 4):
            def run(gres, mode=mode, xh=xh):
                old = rk.SFPI["gres"]
                rk.SFPI["gres"] = gres
                try:
                    return rk.router_logits(xh, gate, 16, pair=mode, bias=bias)
                finally:
                    rk.SFPI["gres"] = old

            cmp(f"rgres[{rows},{'r4' if mode == 4 else 'r2'}]", lambda: run(True), lambda: run(False))
    for name, r in results.items():  # postv3* (rejected, off): reported only
        if isinstance(r, dict) and not name.startswith("postv3"):
            assert r["bitwise"], (name, r)
