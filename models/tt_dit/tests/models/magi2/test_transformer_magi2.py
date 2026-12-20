# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT on a 4x8 Blackhole Galaxy vs the reference's torch modules (MAGI2_CODE), and the fused kernels
vs the ttnn op chains they replace. Attention inputs are structured so attention is peaked as in a trained model.
Real-weight tests need MAGI2_CKPT; the full step also MAGI2_FULL_SIZE=1.
"""

from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref_ops
from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.models.transformers.magi2.eltwise_kernel import (
    mask_kcat,
    moe_kcat,
    norm_apply,
    patch_row_blocks,
    patch_rows,
    rope_apply,
    row_sumsq,
)
from models.tt_dit.models.transformers.magi2.layer_kernels import (
    embed_rows,
    gate_mul,
    gate_mul_g,
    gate_mul_gseg,
    qk_norm_rope,
    qkv_heads_norm_rope,
    swiglu7,
)
from models.tt_dit.models.transformers.magi2.mhc_boundary import mhc_boundary, mhc_compact, mhc_row_codes, mhc_sinkhorn
from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix, mhc_mix_norm, mhc_mix_sk
from models.tt_dit.models.transformers.magi2.mhc_stats import (
    coef_consts,
    mhc_coef,
    mhc_fincoef,
    mhc_post_stats,
    mhc_stats,
)
from models.tt_dit.models.transformers.magi2.moe_magi2 import CoreMultiHeadMoE, MultiHeadMoELayer
from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.common import (
    BF16,
    BF16_PCC,
    FLOOR,
    FP32,
    FULL_SIZE,
    GALAXY,
    SP_AXIS,
    check,
    checkpoint_dir,
    device0,
    mesh_layout,
    replicated,
    run_with_routing,
    structured_hidden,
    tie_k_to_q,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY_TRACE = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 64_000_000}, id="4x8")],
    indirect=True,
)


@pytest.fixture(autouse=True)
def _keep_routing(monkeypatch):
    """The MoE layers keep their last routing (device_topk reads it)."""
    monkeypatch.setattr(CoreMultiHeadMoE, "keep_routing", True)


# The routed experts at HiFi2 put the MoE layer's error above the bf16 modules' 1 % bar.
MOE_RMSE = 0.015
PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT = (8, 16, 28), 250, 98
REAL_LAYERS = (0, 2, 39)  # multi-modality dense, MoE, last


def _bitwise(a, b) -> None:
    """Device 0's shards of a and b (tensors or equal-length tuples) bit-identical."""
    pairs = list(zip(a, b)) if isinstance(a, (tuple, list)) else [(a, b)]
    for i, (x, y) in enumerate(pairs):
        x, y = device0(x).contiguous(), device0(y).contiguous()
        assert list(x.shape) == list(y.shape) and x.dtype == y.dtype, (i, x.shape, y.shape, x.dtype, y.dtype)
        view = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
        differ = int((x.view(view) != y.view(view)).sum())
        assert differ == 0, f"output {i}: {differ} values differ, max {(x.float() - y.float()).abs().max():.3g}"


def _line_coords(n: int) -> torch.Tensor:
    t, z = torch.arange(n, dtype=torch.float32), torch.zeros(n)
    return torch.stack([t, z, z, torch.full((n,), float(n)), z + 1, z + 1, torch.full((n,), float(n)), z + 1, z + 1], 1)


def _ref_layer(P, layer_idx: int, gen: torch.Generator) -> torch.nn.Module:
    layer = P.TransformerLayer(shim.preview_config(), layer_idx).eval()
    shim.randomize_(layer, gen)
    tie_k_to_q(layer.attention.linear_qkv, 3 if layer_idx in tm.MM_LAYERS else 1, tm.HEADS, tm.HEADS, gen)
    return layer


def _adapter_config(P):
    return P.AdapterConfig(hidden_size=tm.HIDDEN, num_attention_heads=tm.HEADS, text_in_channels=5120,
                           video_in_channels=48, audio_in_channels=64, virtual_width_factor=tm.MHC_STREAMS)  # fmt: skip


class PreviewTokens:
    """One preview sequence in the reference's order (video, audio, text), padded at its end for the device."""

    def __init__(self, layout: lm.MeshLayout, video=PREVIEW_VIDEO, n_audio=PREVIEW_AUDIO, n_text=PREVIEW_TEXT):
        P, _ = shim.load()
        self.layout = layout
        self.n_video = math.prod(video)
        self.n = self.n_video + n_audio + n_text
        self.padded = lm.padded_len(self.n, layout.sp)
        self.coords = torch.cat([P.get_coords(video, video), _line_coords(n_audio), _line_coords(n_text)])
        self.modality = torch.tensor([0] * self.n_video + [1] * n_audio + [2] * n_text)
        self.video_idx = torch.arange(self.n_video)
        self.audio_idx = torch.arange(self.n_video, self.n_video + n_audio)
        self.text_idx = torch.arange(self.n_video + n_audio, self.n)
        self.masks = lm.modality_masks(torch.cat([self.modality, torch.full((self.padded - self.n,), -1)]), layout)
        self.rope_ref = P.ElementWiseFourierEmbed(tm.HEAD_DIM, in_pixels=False, learnable=False)(self.coords)
        self.rope = lm.PartialRope(self.pad(lm.fourier_rope_table(self.coords, tm.HEAD_DIM)), tm.HEAD_DIM, layout)
        self.dispatcher = P.ModalityDispatcher(self.modality, 3)
        self.perm, self.inv = self.dispatcher.permute_mapping, self.dispatcher.inv_permute_mapping
        self.varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                      max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip

    def call_ref(self, fn, x: torch.Tensor) -> torch.Tensor:
        """`fn` on the dispatcher's permuted order (as `Transformer.forward`); returns token order."""
        with torch.no_grad():
            return fn(x[self.perm])[self.inv].float()

    def call_layer(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return self.call_ref(lambda h: layer(h, self.rope_ref, self.varlen, self.dispatcher, torch.tensor([self.n])), x)

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (0, 0, 0, self.padded - self.n))

    def to_device(self, x: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        return self.layout.rows(self.pad(x.float()).view(1, 1, self.padded, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        return self.layout.rows_to_torch(x).float().view(self.padded, -1)[: self.n]


class RefSequence:
    """The reference's geometry of a PreviewSequence (data-proxy coords, modality dispatch) and its PreAdapter +
    time-channel embedding, layers and PostAdapter."""

    def __init__(self, P, video_thw, n_audio: int, n_text: int):
        self.P = P
        nv = math.prod(video_thw)
        self.n_video, self.n_audio, self.n_text = nv, n_audio, n_text
        self.n = nv + n_audio + n_text
        self.coords = torch.cat([
            P.get_coords(video_thw, video_thw),
            P.get_coords((n_audio, 1, 1), ((n_audio - 1) // 8 + 1, 1, 1)),
            P.get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        self.dispatcher = P.ModalityDispatcher(torch.tensor([0] * nv + [1] * n_audio + [2] * n_text), 3)
        self.perm, self.inv = self.dispatcher.permute_mapping, self.dispatcher.inv_permute_mapping
        self.varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                      max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip
        self.video_idx, self.audio_idx = torch.arange(nv), torch.arange(nv, nv + n_audio)
        self.text_idx = torch.arange(nv + n_audio, self.n)

    def embed(self, pre, video, audio, text, t: float, ref_tokens=(), special=None):
        """(first layer's input fp32 [n, 12288], RoPE table)."""
        assert not ref_tokens, "RefImagesSequence"
        x = torch.zeros(self.n, 5120)
        x[self.video_idx, :48], x[self.audio_idx, :64], x[self.text_idx] = video, audio, text
        time = torch.cat([torch.full((self.n_video + self.n_audio,), t / 1000.0), torch.zeros(self.n_text)])
        with torch.no_grad():
            h, rope = pre(
                x, self.coords, self.video_idx, self.audio_idx, self.text_idx, torch.zeros(0, dtype=torch.long)
            )
            h[:, :64] = self.P.sinusoidal_embedding_1d(64, time)
        return h, rope

    def layer(self, layer, s: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return layer(s[self.perm], rope, self.varlen, self.dispatcher, torch.tensor([self.n]))[self.inv]

    def post(self, post, s: torch.Tensor):
        """(video [nv, 48], audio [na, 64]) velocity."""
        with torch.no_grad():
            v = post(s, self.video_idx, self.audio_idx).float()
        return v[self.video_idx, :48], v[self.audio_idx, :64]


class RefImagesSequence(RefSequence):
    """RefSequence with reference images, packed by the reference data proxy itself (`SingleData`: token sequence,
    coords, modality, per-token time): video, audio, text, then per image its special token and latent tokens."""

    def __init__(self, P, video_thw, n_audio: int, n_text: int, ref_hw):
        super().__init__(P, video_thw, n_audio, n_text)
        self.video_thw, self.ref_hw = video_thw, list(ref_hw)
        sd = self._single(torch.zeros(self.n_video, 48), torch.zeros(n_audio, 64), torch.zeros(n_text, 5120), 0.0,
                          [torch.zeros(h * w, 48) for h, w in self.ref_hw], torch.zeros(len(self.ref_hw), 5120))  # fmt: skip
        self.n = sd.total_token_num
        self.coords, modality = sd.coords_mapping, sd.modality_mapping.long()
        self.dispatcher = P.ModalityDispatcher(modality, 3)
        self.perm, self.inv = self.dispatcher.permute_mapping, self.dispatcher.inv_permute_mapping
        self.varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                      max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip
        self.video_idx, self.audio_idx, self.text_idx = ((modality == m).nonzero().flatten() for m in range(3))

    def _single(self, video, audio, text, t: float, ref_tokens, special):
        t_, h, w = self.video_thw
        nv, na = self.n_video, self.n_audio
        return shim.load_data_proxy().SingleData(
            video_x_t=video.float(), audio_x_t=audio.float(), audio_feat_len=na, txt_feat=text,
            txt_feat_len=text.shape[0], t=t_, h=h, w=w, patch_size=1, t_patch_size=1,
            spatial_rope_interpolation="extra", per_token_video_t=torch.full((nv, 1), t / 1000.0),
            per_token_audio_t=torch.full((na, 1), t / 1000.0), time_channel_dim=64,
            ref_image_feats=[x.float() for x in ref_tokens], ref_image_feat_lens=[[a, b] for a, b in self.ref_hw],
            ref_image_special_tokens=[special[k : k + 1] for k in range(len(self.ref_hw))],
        )  # fmt: skip

    def embed(self, pre, video, audio, text, t: float, ref_tokens=(), special=None):
        """`Transformer.forward`'s PreAdapter and time channels on the proxy's packed sequence."""
        sd = self._single(video, audio, text, t, ref_tokens, special)
        with torch.no_grad():
            h, rope = pre(sd.token_sequence, sd.coords_mapping, self.video_idx, self.audio_idx, self.text_idx,
                          torch.zeros(0, dtype=torch.long))  # fmt: skip
            h[:, :64] = sd.time_token_sequence
        return h, rope

    def post(self, post, s: torch.Tensor):
        """(video [nv, 48], audio [na, 64]) velocity of the clip's tokens (`depack_token_sequence`)."""
        with torch.no_grad():
            v = post(s, self.video_idx, self.audio_idx).float()
        nv, na = self.n_video, self.n_audio
        return v[:nv, :48], v[nv : nv + na, :64]


# latent (h, w) of the reference images at the preview size: "original" 16:9 images (896 x 480), "square" (320 x 320)
REF_IMAGES = {
    "1-original": [(30, 56)],
    "2-original": [(30, 56)] * 2,
    "1-square": [(20, 20)],
    "2-square": [(20, 20)] * 2,
}
VIDEO_1S, AUDIO_1S = (4, 32, 56), 25  # the 1 s clip's latent and audio frames


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
@pytest.mark.parametrize("softmax", ["score_bound", "online"])
def test_preview_attention(mesh_device, layer_idx, softmax):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(10 + layer_idx)
    nm = 3 if layer_idx in tm.MM_LAYERS else 1
    torch_attn = P.TransformerLayer(shim.preview_config(), layer_idx).attention.eval()
    shim.randomize_(torch_attn, gen)
    tie_k_to_q(torch_attn.linear_qkv, nm, tm.HEADS, tm.HEADS, gen)
    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    x = structured_hidden(tok.n, tm.HIDDEN, gen).bfloat16()
    expected = tok.call_ref(lambda h: torch_attn(h, tok.rope_ref, tok.varlen, tok.dispatcher, torch.tensor([tok.n])), x)

    attn = tm.PreviewAttention(layout, num_modality=nm)
    attn.load_torch_state_dict(torch_attn.state_dict())
    if softmax == "online":
        attn.score_bound = None
    else:
        assert attn.score_bound is not None, "score bound above SDPA_SCORE_BOUND_LIMIT"
    xn = attn.pre_norm.fused(tok.to_device(x), tok.masks if nm > 1 else None, dtype=ttnn.bfloat16)
    out = tok.to_host(attn(xn, tok.rope, tok.masks, tok.n))
    assert_quality(expected, out, **FLOOR)


@GALAXY
@pytest.mark.timeout(1200)
def test_preview_mlp(mesh_device):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(20)
    torch_mlp = P.TransformerLayer(shim.preview_config(), 0).mlp.eval()
    shim.randomize_(torch_mlp, gen)
    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    x = torch.randn(tok.n, tm.HIDDEN, generator=gen).bfloat16()
    expected = tok.call_ref(lambda h: torch_mlp(h, tok.dispatcher), x)
    mlp = tm.PreviewMLP(layout, num_modality=3)
    mlp.load_torch_state_dict(torch_mlp.state_dict())
    xn = mlp.pre_norm.fused(tok.to_device(x), tok.masks, dtype=ttnn.bfloat16)
    assert_quality(expected, tok.to_host(mlp(xn, tok.masks)), **BF16)


def device_topk(moe, n: int) -> torch.Tensor:
    """The routed experts' (CoreMultiHeadMoE) last top-k choice as [heads, n, k], expert ids within each head."""
    lay = moe.layout
    routing = tensor.to_torch(moe.last_routing, mesh_axes=[None, lay.tp_axis, lay.sp_axis, None])[0]
    return routing[:, :n, : moe.top_k].to(torch.int64) % moe.num_experts


@GALAXY
@pytest.mark.timeout(1800)
def test_moe_layer(mesh_device):
    """Near-tied 6th / 7th experts can flip (the router input's bf16 rounding differs from CPU), so the output is
    checked against the reference fed the device's expert choice."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(30)
    torch_moe = P.TransformerLayer(shim.preview_config(), 2).mlp.eval()
    shim.randomize_(torch_moe, gen)
    tok = PreviewTokens(mesh_layout(mesh_device))
    x = torch.randn(tok.n, tm.HIDDEN, generator=gen).bfloat16()
    moe = MultiHeadMoELayer(tok.layout)
    moe.load_torch_state_dict(torch_moe.state_dict())
    xn = moe.pre_norm.fused(tok.to_device(x), tok.masks, dtype=ttnn.bfloat16)
    out = tok.to_host(moe(xn, tok.masks))
    dev_idx = device_topk(moe.moe_mlp, tok.n)
    run = lambda: tok.call_ref(lambda h: torch_moe(h, tok.dispatcher), x)  # noqa: E731
    independent, ref_idx = run_with_routing(torch_moe.moe_mlp, run)  # the reference routes in permuted order
    given, _ = run_with_routing(torch_moe.moe_mlp, run, dev_idx[:, tok.perm])
    # the fraction of (head, token) whose top-k sets are equal
    agreement = (dev_idx.sort(-1).values == ref_idx[:, tok.inv].sort(-1).values).all(-1).float().mean().item()
    logger.info(f"top-6 sets equal to the reference's for {agreement:.5f} of (head, token)")
    check("moe_layer_independent_routing", out, independent, pcc=BF16_PCC, rmse=MOE_RMSE, asserted=False,
          agreement=agreement)  # fmt: skip
    check("moe_layer", out, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=tok.n, agreement=agreement)
    assert agreement >= 0.99, agreement

    moe.moe_mlp.set_low_precision()
    out_lp = tok.to_host(moe(xn, tok.masks))
    assert torch.equal(
        device_topk(moe.moe_mlp, tok.n), dev_idx
    ), "the routing must not depend on the experts' precision"
    check("moe_layer_lp_experts", out_lp, given, pcc=0.999, rmse=0.05, tokens=tok.n)


@GALAXY
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-dense"), pytest.param(2, id="moe")])
def test_preview_layer(mesh_device, layer_idx):
    """MoE: vs the reference fed the device's expert choice (a near-tie can route a token differently)."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(40 + layer_idx)
    torch_layer = _ref_layer(P, layer_idx, gen)
    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    s = structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    layer = tm.PreviewLayer(layout, layer_idx)
    layer.load_torch_state_dict(torch_layer.state_dict())
    out = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
    run = lambda: tok.call_layer(torch_layer, s)  # noqa: E731
    if layer_idx in tm.MOE_LAYERS:
        dev_idx = device_topk(layer.mlp.moe_mlp, tok.n)
        expected, _ = run_with_routing(torch_layer.mlp.moe_mlp, run, dev_idx[:, tok.perm])
    else:
        expected = run()
    assert_quality(expected, out, **FLOOR)


@GALAXY
@pytest.mark.timeout(2400)
def test_preview_block(mesh_device):
    """MoE: vs the reference fed the device's expert choice."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(72)
    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    block = tm.PreviewBlock(layout, [1, 2])
    ref_layers = [_ref_layer(P, i, gen) for i in (1, 2)]
    for layer, ref_layer in zip(block.layers, ref_layers):
        layer.load_torch_state_dict(ref_layer.state_dict())
    s = structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    out = tok.to_host(block(tok.to_device(s), tok.rope, tok.masks, tok.n))
    dev_idx = device_topk(list(block.layers)[1].mlp.moe_mlp, tok.n)
    s1 = tok.call_layer(ref_layers[0], s).bfloat16()
    expected, _ = run_with_routing(ref_layers[1].mlp.moe_mlp, lambda: tok.call_layer(ref_layers[1], s1),
                                    dev_idx[:, tok.perm])  # fmt: skip
    # two layers carry two attention floors
    assert_quality(expected, out, pcc=0.9997, relative_rmse=0.025)


@GALAXY
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("chunk_rows", [2048, 4096])
def test_moe_row_chunks(mesh_device, chunk_rows):
    """The row-split residual's MoE layer on fixed row chunks (MultiHeadMoELayer.forward_chunks) vs one pass over all
    rows, on a CFG pair past BIG_ROWS rows per device with a reference image (two tail ranges, an overlapping last
    chunk): every row's routing bit-identical; the layer output equal but for the ring balancing's per-call plan
    (which SP device's bf16 combine partial sum holds a moved expert's term), logged; without ring balancing (no
    expert ever moves) bit-identical."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(77)
    layout = mesh_layout(mesh_device)
    sp, tp = layout.sp, layout.tp
    video, ref_hw = (16, 32, 64), [(30, 56)]
    seqs = [tm.PreviewSequence(layout, video, PREVIEW_AUDIO, n, ref_hw=ref_hw) for n in (PREVIEW_TEXT, 429)]
    pair = tm.PreviewSequencePair(*seqs)
    rows = sum(pair.local)
    assert rows >= lm.BIG_ROWS and rows // tp > chunk_rows // tp, rows
    block = tm.PreviewBlock(layout, [2])
    list(block.layers)[0].load_torch_state_dict(_ref_layer(P, 2, gen).state_dict())
    moe = list(block.layers)[0].mlp.moe_mlp
    xs = [structured_hidden(q.n, tm.HIDDEN * tm.MHC_STREAMS, gen) for q in seqs]
    s_host = ttnn.concat([q.rows(x, dtype=ttnn.bfloat16) for q, x in zip(seqs, xs)], dim=2)

    routings = []
    forward = moe.forward

    def recorded(x, masks=None):
        out = forward(x, masks)
        routings.append(tensor.to_torch(moe.last_routing, mesh_axes=[None, layout.tp_axis, layout.sp_axis, None]))
        return out

    moe.forward = recorded
    outs = {}
    for balance in (False, True):
        moe.ring_balance = balance
        for c in (0, chunk_rows):
            block.moe_chunk_rows = c
            routings.clear()
            out = block(ttnn.clone(s_host), pair.rope, pair.masks, pair.segments, free_input=True)
            outs[balance, c] = (pair.to_host(out), list(routings), block._chunks[3])
            ttnn.deallocate(out)
    # without ring balancing: the same but for the combine's fp32 sums of a row's 6 terms, taken in blocks of the
    # call's routed rows (block boundaries move with the other rows' expert loads): a few values in a million
    for i, (a, b) in enumerate(zip(outs[False, 0][0], outs[False, chunk_rows][0])):
        same = (a.view(-1) == b.view(-1)).float().mean().item()
        logger.info(f"MOE CHUNKS {chunk_rows} no ring balancing, sequence {i}: bit-identical values {same:.6f}, "
                    f"max |diff| {(a - b).abs().max():.3g}")  # fmt: skip
        assert same > 0.9999, (i, same)
    (full, (r_full,), _), (chunked, r_chunks, plan) = outs[True, 0], outs[True, chunk_rows]
    assert plan is not None and len(r_chunks) == len(plan.starts), (len(r_chunks), plan and plan.starts)
    rl, c = rows // tp, plan.c
    r_full = r_full.view(r_full.shape[1], sp, rows, -1)
    for start, r in zip(plan.starts, r_chunks):
        idx = torch.cat([t * rl + start + torch.arange(c) for t in range(tp)])
        r = r.view(r.shape[1], sp, tp * c, -1)
        differ = int((r != r_full[:, :, idx]).sum())
        assert differ == 0, f"chunk at {start}: {differ} routing values differ"
    for i, (a, b) in enumerate(zip(full, chunked)):
        same = (a.view(-1) == b.view(-1)).float().mean().item()
        logger.info(f"MOE CHUNKS {chunk_rows} sequence {i}: {len(plan.starts)} chunks of {c * tp} rows (starts "
                    f"{plan.starts}), bit-identical values {same:.6f}, max |diff| {(a - b).abs().max():.3g}")  # fmt: skip
        assert_quality(a, b, pcc=0.99999, relative_rmse=0.004)
    block.release_masks()


@GALAXY
@pytest.mark.timeout(1800)
def test_split_embed_post(mesh_device):
    """The row-split embedding (each device's rows in fixed row chunks, text from prepare_split_text's table) and
    PostAdapter vs the whole-row ones (embed with prepare_pair_text's rows, post_adapter), on a CFG pair past BIG_ROWS
    rows per device with a reference image: values logged (bit-identical fraction, max |diff|) and FP32-close."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(78)
    layout = mesh_layout(mesh_device)
    acfg = _adapter_config(P)
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    shim.randomize_(ref_pre, gen)
    shim.randomize_(ref_post, gen)
    model = tm.Magi2PreviewTransformer(layout, num_layers=0)
    state = {f"pre_adapter.{k}": v for k, v in ref_pre.state_dict().items()}
    state.update({f"post_adapter.{k}": v for k, v in ref_post.state_dict().items()})
    model.load_torch_state_dict(state, strict=False)
    video, ref_hw, t = (16, 32, 64), [(30, 56)], 700.0
    seqs = model.cfg_sequences(video, PREVIEW_AUDIO, (PREVIEW_TEXT, 429), ref_hw, equal_layouts=True)
    pair = tm.PreviewSequencePair(*seqs)
    assert model.row_split(pair)
    texts = [torch.randn(q.n_text, 5120, generator=gen).bfloat16() for q in seqs]
    special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16()
    vid = torch.randn(seqs[0].n_video, 48, generator=gen)
    aud = torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    refs = [torch.randn(h * w, 48, generator=gen) for h, w in ref_hw]

    def rows():
        return pair.rows([model._noisy_rows(q, vid, aud, refs) for q in seqs])

    def compare(name, a, b):
        for i, (x, y) in enumerate(zip(a, b)):
            same = (x == y).float()
            per = {m: round(same[seqs[i]._modality == m].mean().item(), 6) for m in range(3)}
            logger.info(f"SPLIT {name} sequence {i}: bit-identical {same.mean().item():.6f} (per modality video / "
                        f"audio / text {per}), max |diff| {(x - y).abs().max():.3g}")  # fmt: skip
            assert_quality(x, y, **FP32)

    old = pair.to_host(model.embed(pair, rows(), model.prepare_pair_text(pair, texts, special), t))
    split = model.prepare_split_text(pair, texts, special)
    h = model._embed_split(pair, rows(), split, t)
    new = pair.to_host(layout.rows_full(h))
    compare("embed", old, new)
    # which is closer to the embedding in float64 (the reference's math): mean |error| of each
    sd = {k: v.double() for k, v in ref_pre.state_dict().items()}
    emb = tm.sinusoidal_embedding_1d(tm.TIME_CHANNELS, torch.tensor([t / 1000.0, 0.0])).double()
    for i, q in enumerate(seqs):
        x = model._noisy_rows(q, vid, aud, refs).double()
        mod = q._modality
        nva = q.n_video + q.n_audio
        v = x[:, :48] @ sd["video_embedder.weight"].T + sd["video_embedder.bias"]
        a = x[:, :64] @ sd["audio_embedder.weight"].T + sd["audio_embedder.bias"]
        txt = torch.zeros_like(v)
        feats = torch.zeros(q.n, 5120, dtype=torch.float64)
        feats[nva : nva + q.n_text] = texts[i].double()
        feats[q.special_rows] = special.double()
        is_t = mod == 2
        txt[is_t] = feats[is_t] @ sd["text_embedder.weight"].T + sd["text_embedder.bias"]
        hh = v * (mod == 0)[:, None] + a * (mod == 1)[:, None] + txt
        hh[:, : tm.TIME_CHANNELS] = 0
        rows_ = torch.arange(q.n)
        hh[rows_ < nva, : tm.TIME_CHANNELS] += emb[0]
        hh[rows_ >= nva, : tm.TIME_CHANNELS] += emb[1]
        err = [(r.double() - hh).abs().mean().item() for r in (old[i], new[i])]
        per = {m: [round((r[mod == m].double() - hh[mod == m]).abs().mean().item(), 6) for r in (old[i], new[i])]
               for m in range(3)}  # fmt: skip
        logger.info(f"SPLIT embed sequence {i} vs float64: mean |error| whole rows {err[0]:.4g}, split {err[1]:.4g} "
                    f"(per modality [whole, split] {per})")  # fmt: skip
        assert err[1] <= err[0] * 1.001, err
    s_dev = ttnn.concat([q.rows(structured_hidden(q.n, tm.HIDDEN * tm.MHC_STREAMS, gen), dtype=ttnn.bfloat16)
                         for q in seqs], dim=2)  # fmt: skip
    compare("post", pair.to_host(model.post_adapter(s_dev, pair.masks)),
            pair.to_host(model._post_split(pair, layout.rows_local(s_dev))))
    split.release()
    model.release_run_buffers()


@GALAXY
@pytest.mark.timeout(900)
def test_ag_matmul_chunks(mesh_device):
    """MeshLayout.rows_full_mm's fused all-gather matmul on fixed row chunks (ag_chunk_rows) vs on all rows: the qkv
    linear's output on the row-split residual's rows, logged (bit-identical fraction) and close."""
    gen = torch.Generator().manual_seed(79)
    layout = mesh_layout(mesh_device)
    lin = lm.MagiLinear(tm.HIDDEN, 3 * tm.HIDDEN, layout=layout, mode="col", segments=[tm.HIDDEN] * 3)
    lin.load_torch_state_dict({"weight": torch.randn(3 * tm.HIDDEN, tm.HIDDEN, generator=gen) * 0.02})
    rows = 8704  # a CFG pair's rows per SP device past BIG_ROWS
    xn = tensor.from_torch(torch.randn(layout.tp, 1, layout.sp * rows // layout.tp, tm.HIDDEN, generator=gen),
                           device=mesh_device, dtype=ttnn.bfloat16,
                           mesh_axes=[layout.tp_axis, None, layout.sp_axis, None])  # fmt: skip
    outs = []
    for c in (0, 2048):
        layout.ag_chunk_rows = c
        xc = layout.rows_full_mm(xn, lin)
        y = lin(xc)
        outs.append(tensor.to_torch(y, mesh_axes=[layout.tp_axis, None, layout.sp_axis, None]).float())
    layout.ag_chunk_rows = 0
    a, b = outs
    logger.info(f"AG CHUNKS bit-identical {(a == b).float().mean().item():.6f}, max |diff| {(a - b).abs().max():.3g}")
    assert_quality(a, b, **BF16)


@GALAXY
@pytest.mark.timeout(1800)
def test_block_local_input(mesh_device):
    """PreviewBlock on a row-split input and output (local=True, keep_local=True: the split embedding's and
    PostAdapter's path) vs on whole rows, one forward of an MoE layer past BIG_ROWS rows per device: bit-identical."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(83)
    layout = mesh_layout(mesh_device)
    seqs = [tm.PreviewSequence(layout, (16, 32, 64), PREVIEW_AUDIO, n, ref_hw=[(30, 56)]) for n in (PREVIEW_TEXT, 429)]
    pair = tm.PreviewSequencePair(*seqs)
    block = tm.PreviewBlock(layout, [2])
    list(block.layers)[0].load_torch_state_dict(_ref_layer(P, 2, gen).state_dict())
    s = ttnn.concat([q.rows(structured_hidden(q.n, tm.HIDDEN * tm.MHC_STREAMS, gen), dtype=ttnn.bfloat16)
                     for q in seqs], dim=2)  # fmt: skip
    whole = pair.to_host(block(ttnn.clone(s), pair.rope, pair.masks, pair.segments, free_input=True))
    local = block(layout.rows_local(s), pair.rope, pair.masks, pair.segments, local=True, keep_local=True)
    split = pair.to_host(layout.rows_full(local))
    for a, b in zip(whole, split):
        assert torch.equal(a, b), f"max |diff| {(a - b).abs().max():.3g}"
    block.release_masks()


@GALAXY
@pytest.mark.timeout(900)
def test_preview_adapters(mesh_device):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(50)
    torch_pre, torch_post = P.PreAdapter(_adapter_config(P)).eval(), P.PostAdapter(_adapter_config(P)).eval()
    shim.randomize_(torch_pre, gen)
    shim.randomize_(torch_post, gen)
    layout = mesh_layout(mesh_device)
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
    assert_quality(rope, lm.fourier_rope_table(tok.coords, tm.HEAD_DIM), **FP32)

    pre, post = tm.PreAdapter(layout), tm.PostAdapter(layout)
    pre.load_torch_state_dict(torch_pre.state_dict())
    post.load_torch_state_dict(torch_post.state_dict())
    assert_quality(expected_pre, tok.to_host(pre(tok.to_device(x, dtype=ttnn.float32), tok.masks)), **FP32)
    assert_quality(expected_post, tok.to_host(post(tok.to_device(s), tok.masks)), **FP32)


@GALAXY_TRACE
@pytest.mark.timeout(2400)
def test_preview_model(mesh_device):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(60)
    layout = mesh_layout(mesh_device)
    acfg = _adapter_config(P)
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    shim.randomize_(ref_pre, gen)
    shim.randomize_(ref_post, gen)
    ref_layers = [_ref_layer(P, i, gen) for i in (0, 1)]
    state = {f"pre_adapter.{k}": v for k, v in ref_pre.state_dict().items()}
    state.update({f"post_adapter.{k}": v for k, v in ref_post.state_dict().items()})
    for i, layer in enumerate(ref_layers):
        state.update({f"block.layers.{i}.{k}": v for k, v in layer.state_dict().items()})
    model = tm.Magi2PreviewTransformer(layout, num_layers=2)
    model.load_torch_state_dict(state)

    n_texts, t = (PREVIEW_TEXT, PREVIEW_TEXT + 40), 900.0
    seqs = model.cfg_sequences(PREVIEW_VIDEO, PREVIEW_AUDIO, n_texts)
    video = torch.randn(seqs[0].n_video, 48, generator=gen)
    audio = torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    texts = [torch.randn(n, 5120, generator=gen) for n in n_texts]
    text_rows = [model.prepare_text(s, txt) for s, txt in zip(seqs, texts)]

    rs = RefSequence(P, PREVIEW_VIDEO, PREVIEW_AUDIO, n_texts[0])
    assert torch.equal(seqs[0].coords, rs.coords)
    h, rope = rs.embed(ref_pre, video, audio, texts[0], t)
    s = h.bfloat16()
    for layer in ref_layers:
        s = rs.layer(layer, s, rope).bfloat16()
    expected = rs.post(ref_post, s)

    out = model.forward(seqs[0], text_rows[0], video, audio, t)
    for e, o in zip(expected, out):
        assert_quality(e, o, **FLOOR)

    singles = [out] + [model.forward(seqs[1], text_rows[1], video, audio, t)]
    pair = tm.PreviewSequencePair(*seqs)
    outs = model.forward_cfg(pair, model.pair_text_rows(text_rows), video, audio, t)
    for single, both in zip(singles, outs):
        for a, b in zip(single, both):
            assert_quality(a, b, **BF16)

    model.trace = True
    try:
        model.forward(seqs[0], text_rows[0], video, audio, t)  # untraced: makes the per-shape constants
        traced = model.forward(seqs[0], text_rows[0], video, audio, t)
    finally:
        model.trace = False
        model.release_trace()
    for a, b in zip(out, traced):
        assert_quality(a, b, **BF16)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_stats(mesh_device):
    gen = torch.Generator().manual_seed(82)
    n, k = tm.MHC_STREAMS, tm.HIDDEN * tm.MHC_STREAMS
    compute = lm.hifi4(mesh_device)
    host = lambda a: device0(a).double()  # noqa: E731
    for t in (928, 1856):
        s = (torch.randn(t, k, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen))).bfloat16()
        sd = replicated(mesh_device, s)
        y, res = (torch.randn(t, k // n, generator=gen) * 2), torch.rand(t, n * n, generator=gen) ** 2
        hp = torch.rand(t, 2 * n + n * n, generator=gen) * 2
        yd, resd, hpd = replicated(mesh_device, y), replicated(mesh_device, res), replicated(mesh_device, hp)
        for w in (24, 96):
            phi = torch.randn(k, w, generator=gen) / 100
            phid = replicated(mesh_device, phi, ttnn.float32)
            p_mm = host(lm.matmul(sd, phid, dtype=ttnn.float32, compute=compute)).reshape(t, -1)[:, :w]

            def check_stats(streams, ss, p, mm_rel):
                s64 = streams.double()
                ss_ref, p_ref, scale = (s64**2).sum(-1), s64 @ phi.double(), s64.abs() @ phi.double().abs()
                ss_rel = ((host(ss).reshape(-1)[:t] - ss_ref).abs() / ss_ref).max().item()
                p_rel = ((host(p).reshape(t, -1)[:, :w] - p_ref).abs() / scale).max().item()
                assert ss_rel <= 1e-6 and p_rel <= 2 * mm_rel + 1e-7, (t, w, ss_rel, p_rel, mm_rel)

            s64 = s.double()
            mm_rel = ((p_mm - s64 @ phi.double()).abs() / (s64.abs() @ phi.double().abs())).max().item()
            check_stats(s, *mhc_stats(sd, phid), mm_rel)

            new, ss2, p2 = mhc_post_stats(sd, resd, yd, hpd, phid, post_off=n, n=n)
            _bitwise(new, mhc_mix(sd, resd, n, y=yd, post=hpd, n_out=n, post_off=n))
            check_stats(device0(new).reshape(t, k), ss2, p2, mm_rel)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_coef(mesh_device):
    gen = torch.Generator().manual_seed(84)
    n, dim, eps, w = tm.MHC_STREAMS, tm.HIDDEN * tm.MHC_STREAMS, 1e-6, 24
    put = lambda a: replicated(mesh_device, a, ttnn.float32)  # noqa: E731
    scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
    scale[:8] = torch.rand(8, generator=gen) * 0.02
    bias[:8] = torch.randn(8, generator=gen)
    factor[4:8] = 2.0
    sk = MHCSinkhorn(mesh_device, 0.9, torch.randn(16, generator=gen), 1.0 / math.sqrt(dim))
    consts = coef_consts(put, 1.0 / dim, eps, scale, bias, factor, sk.scale, sk.bias_host, off=2 * n)
    rows = [put(v.view(1, 1, 1, w)) for v in (scale, bias, factor)]
    for r in (928, 1856):
        ss = put(torch.rand(1, 1, r, 1, generator=gen) * dim * 3)
        p = put(torch.randn(1, 1, r, w, generator=gen) * 50)
        h, hp, hr = mhc_coef(ss, p, consts)
        h_ref = ttnn.multiply(p, ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / dim), eps)))
        hp_ref = ttnn.typecast(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h_ref, rows[0]), rows[1])), rows[2]),
                               ttnn.bfloat16)  # fmt: skip
        logits = ttnn.pad(ttnn.slice(h_ref, [0, 0, 0, 2 * n], [1, 1, r, w]), [(0, 0), (0, 0), (0, 0), (0, 16)], 0.0)
        hr_ref = ttnn.add(ttnn.multiply(logits, sk.scale), sk.bias)
        _bitwise((h, hp), (h_ref, hp_ref))
        a, b = device0(hr)[..., :16].contiguous(), device0(hr_ref)[..., :16].contiguous()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (r, (a - b).abs().max())

        modality = torch.randint(-1, 3, (r,), generator=gen)
        masks = [put((modality == m).float().view(r, 1)) for m in range(3)]
        p3 = put(torch.randn(r, 96, generator=gen) * 30)
        sel = lm.select_rows([ttnn.slice(p3, [0, 0, 0, 32 * m], [1, 1, r, 32 * m + w]) for m in range(3)], masks)
        _bitwise(mhc_coef(ss, p3, consts, masks=masks, width=w), mhc_coef(ss, sel, consts))

        xs = replicated(
            mesh_device, torch.randn(r, n * tm.HIDDEN, generator=gen) * torch.exp(torch.randn(r, 1, generator=gen))
        )
        ys = replicated(mesh_device, torch.randn(r, tm.HIDDEN, generator=gen) * 4)
        res = replicated(mesh_device, torch.rand(r, n * n, generator=gen) ** 3 - 0.1)
        hps = replicated(mesh_device, torch.rand(r, w, generator=gen) * 2)
        phi = put(torch.randn(n * tm.HIDDEN, w, generator=gen) / 100)
        # the finish op and mhc_fincoef both consume the partials: one deferred pass each
        pending = [mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)[1] for _ in range(2)]
        _bitwise(mhc_fincoef(pending[0], consts), mhc_coef(*pending[1].finish(), consts))
        # with the Sinkhorn in the coefficient op vs mhc_mix_sk's
        pending = [mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)[1] for _ in range(2)]
        h_, hp_, hr_ = mhc_fincoef(pending[0], consts)
        h_res_ref = mhc_mix_sk(xs, hp_, n, hr_, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                               tm.SINKHORN_CORES)[1]  # fmt: skip
        _bitwise(mhc_fincoef(pending[1], consts, sk=sk), (h_, hp_, h_res_ref))


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("post", [pytest.param(False, id="pre"), pytest.param(True, id="post")])
def test_mhc_mix(mesh_device, post):
    """Equal to the fp64 mix rounded once, up to the fp32 summation order."""
    gen = torch.Generator().manual_seed(77)
    t, c, n = 928, tm.HIDDEN, tm.MHC_STREAMS
    x = torch.randn(t, n * c, generator=gen).bfloat16()
    y = (torch.randn(t, c, generator=gen) * 2).bfloat16()
    comb = torch.rand(t, n * n if post else n, generator=gen).bfloat16()
    hp = (2 * torch.rand(t, n, generator=gen)).bfloat16()
    dev = lambda a: replicated(mesh_device, a)  # noqa: E731
    out = mhc_mix(dev(x), dev(comb), n, y=dev(y), post=dev(hp)) if post else mhc_mix(dev(x), dev(comb), n)
    got = device0(out).float().reshape(t, -1)
    xs = x.double().view(t, n, c)
    if post:
        exp = (
            torch.einsum("toi,tic->toc", comb.double().view(t, n, n), xs)
            + hp.double()[:, :, None] * y.double()[:, None]
        )
        exp = exp.reshape(t, n * c)
    else:
        exp = torch.einsum("ti,tic->tc", comb.double(), xs)
    exp = exp.float().bfloat16().float()
    diff = (got - exp).abs()
    assert_quality(exp, got, pcc=0.99999, relative_rmse=0.001)
    assert (diff > 0).float().mean().item() < 1e-3
    assert (diff <= exp.abs().clamp(min=1e-30) * 2.0**-7 * 1.01 + 1e-30).all()


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_sk(mesh_device):
    gen = torch.Generator().manual_seed(42)
    n, c = tm.MHC_STREAMS, tm.HIDDEN
    sk_id = MHCSinkhorn(mesh_device, 1.0, torch.zeros(n * n), 1.0)  # logits taken as they are
    for t in (928, 1888):
        xh = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen) * 2)
        xh[-21:] = 0.0  # padding rows
        xs = replicated(mesh_device, xh)
        hpre = replicated(mesh_device, torch.rand(t, 24, generator=gen) * 2)
        hr_h = torch.zeros(t, 32)
        hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
        hr = replicated(mesh_device, hr_h, ttnn.float32)
        mx = sk_id.row_max(hr)
        mix, h_res = mhc_mix_sk(xs, hpre, n, hr, mx, sk_id.col_sum, sk_id.row_sum, sk_id.num_iters, sk_id.eps, n * n,
                                tm.SINKHORN_CORES)  # fmt: skip
        _bitwise(mix, mhc_mix(xs, hpre, n, n_out=1))
        _bitwise(h_res, ttnn.typecast(sk_id(hr), ttnn.bfloat16))
        # the row maxima made in the kernel (the model's path) vs MHCSinkhorn.row_max's ttnn ops
        mix2, h_res2 = mhc_mix_sk(xs, hpre, n, hr, None, sk_id.col_sum, sk_id.row_sum, sk_id.num_iters, sk_id.eps,
                                  n * n, tm.SINKHORN_CORES)  # fmt: skip
        _bitwise(mix2, mix)
        a, b = device0(h_res2).float(), device0(h_res).float()
        logger.info(f"SK ROWMAX t={t}: bit-identical {(a == b).float().mean().item():.6f}, max |diff| "
                    f"{(a - b).abs().max():.3g}, PCC {torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]:.8f}")  # fmt: skip
        assert_quality(b, a, **BF16)
        expected = ref_ops.sinkhorn_knopp_affine(hr_h[:, :16].view(t, n, n), 1.0, torch.zeros(n, n), 1.0)
        got = device0(h_res).float().reshape(t, -1)[:, :16].view(t, n, n)
        assert_quality(expected, got, **BF16)
        # rows end normalised; columns only as far as the reference's iterations take them
        assert (got.sum(-1) - 1).abs().max() < 2e-2
        assert (got.sum(-2) - expected.sum(-2)).abs().max() < 2e-2


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_mix_norm(mesh_device):
    """mhc_mix_norm vs mhc_mix_sk + the pre-norm's exact ops (row_sumsq, norm_apply), one and three modalities (row
    tiles of one modality, of none and mixed): bit-identical."""
    gen = torch.Generator().manual_seed(43)
    n, c = tm.MHC_STREAMS, tm.HIDDEN
    sk = MHCSinkhorn(mesh_device, 0.7, torch.randn(n * n, generator=gen), 1.0)
    for t in (928, 1888):
        xh = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen) * 2)
        xh[-21:] = 0.0  # padding rows
        xs = replicated(mesh_device, xh)
        hpre = replicated(mesh_device, torch.rand(t, 24, generator=gen) * 2)
        hr_h = torch.zeros(t, 32)
        hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
        hr = replicated(mesh_device, hr_h, ttnn.float32)
        mix, h_res = mhc_mix_sk(xs, hpre, n, hr, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                tm.SINKHORN_CORES)  # fmt: skip
        # modalities: runs of rows (whole row tiles of one modality, mixed row tiles at the run ends, no-modality rows)
        modality = torch.full((t,), -1)
        bounds = [0, 300, 333, 700, t - 21]
        for m, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            modality[a:b] = m % 3
        masks = [replicated(mesh_device, (modality == m).float().view(t, 1), ttnn.float32) for m in range(3)]
        for nm in (1, 3):
            norm = lm.MultiModalityRMSNorm(c, num_modality=nm, mesh_device=mesh_device)
            norm.load_torch_state_dict({"weight": torch.randn(nm * c, generator=gen) * 0.3})
            mm = masks if nm > 1 else None
            ref = norm.exact(mix, mm, dtype=ttnn.bfloat16)
            got, h_res2 = mhc_mix_norm(xs, hpre, n, hr, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                       tm.MIX_NORM_SK_CORES, norm._weight_bcast(), mm, inv_dim=1.0 / c,
                                       norm_eps=norm.eps)  # fmt: skip
            _bitwise((got, h_res2), (ref, h_res))
            got3, none = mhc_mix_norm(xs, hpre, n, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n, 0,
                                      norm._weight_bcast(), mm, inv_dim=1.0 / c, norm_eps=norm.eps)  # fmt: skip
            assert none is None
            _bitwise(got3, ref)


def _boundary_case(mesh_device, gen, t, nm, mm=False):
    """Random inputs of one mHC boundary (t rows, the next sublayer's norm of nm modalities; mm: its mHC norm of nm
    modalities too, phi one 32-column block per modality)."""
    n, c, w = tm.MHC_STREAMS, tm.HIDDEN, 24
    put = lambda a, dtype=ttnn.bfloat16: replicated(mesh_device, a, dtype)  # noqa: E731
    scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
    scale[:8] = torch.rand(8, generator=gen) * 0.02
    bias[:8] = torch.randn(8, generator=gen)
    factor[4:8] = 2.0
    sk = MHCSinkhorn(mesh_device, 0.9, torch.randn(n * n, generator=gen), 1.0 / math.sqrt(n * c))
    consts = coef_consts(lambda a: put(a, ttnn.float32), 1.0 / (n * c), 1e-6, scale, bias, factor, sk.scale,
                         sk.bias_host, off=2 * n)  # fmt: skip
    xh = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen))
    xh[-21:] = 0.0  # padding rows
    xs, ys = put(xh), put(torch.randn(t, c, generator=gen) * 4)
    res = put(torch.rand(t, n * n, generator=gen) ** 3 - 0.1)
    hps = put(torch.rand(t, w, generator=gen) * 2)
    if mm:
        ph = torch.zeros(n * c, nm * 32)
        for m in range(nm):
            ph[:, 32 * m : 32 * m + w] = torch.randn(n * c, w, generator=gen) / 100
        phi = put(ph, ttnn.float32)
    else:
        phi = put(torch.randn(n * c, w, generator=gen) / 100, ttnn.float32)
    norm = lm.MultiModalityRMSNorm(c, num_modality=nm, mesh_device=mesh_device)
    norm.load_torch_state_dict({"weight": torch.randn(nm * c, generator=gen) * 0.3})
    masks = None
    if nm > 1:
        modality = torch.full((t,), -1)
        bounds = [0, 300, 333, 700, t - 21]
        for m, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            modality[a:b] = m % 3
        masks = [put((modality == m).float().view(t, 1), ttnn.float32) for m in range(3)]
    return SimpleNamespace(n=n, c=c, sk=sk, consts=consts, xs=xs, ys=ys, res=res, hps=hps, phi=phi, norm=norm,
                           masks=masks, codes=mhc_row_codes(masks) if masks else None, mm=mm)  # fmt: skip


def _boundary(b):
    hc = mhc_compact(b.res, b.hps, post_off=b.n)
    s_new, hp, hr, xn, hc2 = mhc_boundary(b.xs, hc, b.ys, b.phi, b.consts, b.norm._weight_bcast(), b.codes,
                                          inv_dim=1.0 / b.c, eps=b.norm.eps)  # fmt: skip
    return s_new, hp, hr, xn, mhc_sinkhorn(hr, b.sk, hc2), hc2


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("nm, mm", [(1, False), (3, False), (3, True)], ids=["nm1", "nm3", "mm3"])
def test_mhc_boundary(mesh_device, nm, mm):
    """mhc_boundary + mhc_sinkhorn vs mhc_post_stats(defer) -> mhc_fincoef -> mhc_mix_norm and mhc_mix_sk's
    Sinkhorn: bit-identical (row counts of one and several rows per group and leader). mm: the multi-modality layers' path (mhc_post_stats -> mhc_coef(masks) -> mhc_mix_norm)."""
    gen = torch.Generator().manual_seed(46)
    for t in (96, 928, 3648):
        b = _boundary_case(mesh_device, gen, t, nm, mm)
        sk = b.sk
        if mm:
            s2, ss, p = mhc_post_stats(b.xs, b.res, b.ys, b.hps, b.phi, post_off=b.n, n=b.n)
            _, hp, hr = mhc_coef(ss, p, b.consts, masks=b.masks, width=24)
        else:
            s2, pend = mhc_post_stats(b.xs, b.res, b.ys, b.hps, b.phi, post_off=b.n, n=b.n, defer=True)
            _, hp, hr = mhc_fincoef(pend, b.consts)
        xn, _ = mhc_mix_norm(s2, hp, b.n, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, b.n * b.n, 0,
                             b.norm._weight_bcast(), b.masks, inv_dim=1.0 / b.c, norm_eps=b.norm.eps)  # fmt: skip
        h_res = mhc_mix_sk(s2, hp, b.n, hr, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, b.n * b.n,
                           tm.SINKHORN_CORES)[1]  # fmt: skip
        logger.info(f"MHC BOUNDARY t={t} nm={nm}: comparing")
        got = _boundary(b)
        _bitwise(got[:5], (s2, hp, hr, xn, h_res))
        _bitwise(got[5], mhc_compact(h_res, hp, post_off=b.n))  # the next boundary's compact coefficients


@GALAXY
@pytest.mark.timeout(600, method="thread")
def test_mhc_boundary_soak(mesh_device):
    """Hang watchdog: 50 mhc_boundary calls back to back through the program cache, changing row counts and
    modalities, each call's outputs equal to the first call's of its case (a hang fails on the op timeout / this test's
    timeout, logged per call)."""
    gen = torch.Generator().manual_seed(47)
    cases = [_boundary_case(mesh_device, gen, t, nm, mm)
             for t, nm, mm in ((928, 1, False), (3648, 3, True), (1888, 1, False), (96, 3, False), (1888, 3, True))]
    first = {}
    for it in range(50):
        ci = it % len(cases)
        outs = [device0(o) for o in _boundary(cases[ci])]
        ref = first.setdefault(ci, outs)
        for a, b in zip(outs, ref):
            assert torch.equal(a, b), f"call {it} case {ci} differs from the case's first call"
        logger.info(f"MHC SOAK call {it} case {ci} ok")


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_speed(mesh_device):
    """Time per call of the mHC boundary ops at the full-size row-split shape (3,648 rows per device), 20 calls queued
    back to back (logged, MHC SPEED lines; host time: under the device profiler refs/job/mhc_prof.py reads the device
    times, the cases separated by an add)."""
    gen = torch.Generator().manual_seed(44)
    n, c, t, w = tm.MHC_STREAMS, tm.HIDDEN, 3648, 24
    put = lambda a, dtype=ttnn.bfloat16: replicated(mesh_device, a, dtype)  # noqa: E731
    xs, ys = put(torch.randn(t, n * c, generator=gen)), put(torch.randn(t, c, generator=gen))
    res, hps = put(torch.rand(t, n * n, generator=gen)), put(torch.rand(t, w, generator=gen) * 2)
    phi = put(torch.randn(n * c, w, generator=gen) / 100, ttnn.float32)
    scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
    scale[:8], factor[4:8] = 0.01, 2.0
    sk = MHCSinkhorn(mesh_device, 0.7, torch.randn(n * n, generator=gen), 1.0 / math.sqrt(n * c))
    consts = coef_consts(lambda a: put(a, ttnn.float32), 1.0 / (n * c), 1e-6, scale, bias, factor, sk.scale,
                         sk.bias_host, off=2 * n)  # fmt: skip
    hr_h = torch.zeros(t, 32)
    hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
    hr = put(hr_h, ttnn.float32)
    norm = lm.MultiModalityRMSNorm(c, num_modality=1, mesh_device=mesh_device)
    norm.load_torch_state_dict({"weight": torch.randn(c, generator=gen) * 0.3})
    mix = ttnn.slice(xs, [0, 0, 0, 0], [1, 1, t, c])

    def post():
        out, pend = mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)
        return [out, *mhc_fincoef(pend, consts)]

    def post_only():
        out, pend = mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)
        ttnn.deallocate(pend.part)
        return [out]

    def post_sk():
        out, pend = mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)
        return [out, *mhc_fincoef(pend, consts, sk=sk)]

    cases = {
        "post_stats": post_only,
        "post_stats+fincoef": post,
        "post_stats+fincoef_sk": post_sk,
        "mix_norm no sk": lambda: mhc_mix_norm(xs, hps, n, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps,
                                               n * n, 0, norm._weight_bcast(), inv_dim=1.0 / c, norm_eps=norm.eps),
        "mix_sk": lambda: mhc_mix_sk(xs, hps, n, hr, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                     tm.SINKHORN_CORES),
        "norm_exact": lambda: [norm.exact(mix, dtype=ttnn.bfloat16)],
    }
    for nm in (1, 3):
        bc = _boundary_case(mesh_device, gen, t, nm)
        bc.hc = mhc_compact(bc.res, bc.hps, post_off=n)
        cases[f"boundary nm={nm}"] = lambda bc=bc: mhc_boundary(
            bc.xs, bc.hc, bc.ys, bc.phi, bc.consts, bc.norm._weight_bcast(), bc.codes, inv_dim=1.0 / c,
            eps=bc.norm.eps)
    hr_sk, hc_sk = mhc_boundary(bc.xs, bc.hc, bc.ys, bc.phi, bc.consts, bc.norm._weight_bcast(), bc.codes,
                                inv_dim=1.0 / c, eps=bc.norm.eps)[2::2]  # fmt: skip
    cases["sinkhorn op"] = lambda: [mhc_sinkhorn(hr_sk, bc.sk, hc_sk)]
    bm = _boundary_case(mesh_device, gen, t, 3, mm=True)
    bm.hc = mhc_compact(bm.res, bm.hps, post_off=n)
    cases["boundary mm3"] = lambda: mhc_boundary(bm.xs, bm.hc, bm.ys, bm.phi, bm.consts, bm.norm._weight_bcast(),
                                                 bm.codes, inv_dim=1.0 / c, eps=bm.norm.eps)  # fmt: skip

    def mm_separate():  # the multi-modality layers' boundary before mhc_boundary took it (PreviewLayer._post / _pre)
        s2, ss, p = mhc_post_stats(bm.xs, bm.res, bm.ys, bm.hps, bm.phi, post_off=n, n=n)
        _, hp, hr = mhc_coef(ss, p, bm.consts, masks=bm.masks, width=w)
        sk = bm.sk
        return [s2, *mhc_mix_norm(s2, hp, n, hr, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                  tm.MIX_NORM_SK_CORES, bm.norm._weight_bcast(), bm.masks, inv_dim=1.0 / c,
                                  norm_eps=bm.norm.eps)]  # fmt: skip

    cases["mm3 separate"] = mm_separate
    cases["compact op"] = lambda: [mhc_compact(bc.res, bc.hps, post_off=n)]
    for skc in (16, 29):
        cases[f"mix_norm sk={skc}"] = lambda skc=skc: mhc_mix_norm(
            xs, hps, n, hr, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n, skc, norm._weight_bcast(),
            inv_dim=1.0 / c, norm_eps=norm.eps)
    grid = mesh_device.compute_with_storage_grid_size()
    calls = 4 if os.environ.get("TTNN_OP_PROFILER") else 20  # the kernels' profiler zones fill the device log fast
    marker = put(torch.zeros(32, 32))
    for name, fn in cases.items():
        ttnn.add(marker, marker)  # a case boundary in a device profile (refs/job/mhc_prof.py)
        for _ in range(2):
            outs = fn()
        ttnn.synchronize_device(mesh_device)
        del outs
        t0 = time.perf_counter()
        for _ in range(calls):
            outs = fn()
            del outs
        ttnn.synchronize_device(mesh_device)
        logger.info(f"MHC SPEED {name}: {(time.perf_counter() - t0) / calls * 1e6:.1f} us per call (grid {grid.x}x{grid.y})")
    ttnn.add(marker, marker)
    if os.environ.get("TTNN_OP_PROFILER"):
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows", [960, 1888])
def test_mhc_determinism(mesh_device, rows):
    gen = torch.Generator().manual_seed(79)
    t, c, n = rows, tm.HIDDEN, tm.MHC_STREAMS
    dev = lambda a, dtype=ttnn.bfloat16: replicated(mesh_device, a, dtype)  # noqa: E731
    x, y = dev(torch.randn(t, n * c, generator=gen)), dev(torch.randn(t, c, generator=gen))
    res, post = dev(torch.rand(t, n * n, generator=gen)), dev(torch.rand(t, n, generator=gen))
    pre = dev(torch.rand(t, 24, generator=gen))
    hr_h = torch.zeros(t, 32)
    hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
    hr = dev(hr_h, ttnn.float32)
    sk = MHCSinkhorn(mesh_device, 0.5, torch.randn(n * n, generator=gen), 1.0)
    phi = dev(torch.randn(n * c, 24, generator=gen) / 100, ttnn.float32)

    def mix_sk():
        return mhc_mix_sk(x, pre, n, hr, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n, tm.SINKHORN_CORES)

    cases = {
        "mix_post": lambda: (mhc_mix(x, res, n, y=y, post=post),),
        "mix_pre": lambda: (mhc_mix(x, pre, n, n_out=1),),
        "mix_sk": mix_sk,
        "post_stats": lambda: mhc_post_stats(x, res, y, post, phi, post_off=0, n=n),
        "sinkhorn": lambda: (sk(ttnn.slice(hr, [0, 0, 0, 0], [1, 1, t, 16])),),
    }
    first = {}
    for it in range(12):
        junk = [ttnn.multiply(x, 1.5 + it), ttnn.exp(hr)]
        for name, fn in cases.items():
            outs = [ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)) for o in fn()]
            for i, o in enumerate(outs):
                assert torch.equal(o, o[:1].expand_as(o)), f"{name}: devices disagree (call {it})"
                assert torch.equal(o, first.setdefault((name, i), o)), f"{name}: call {it} differs from the first"
        del junk


@GALAXY
@pytest.mark.timeout(900)
def test_row_sumsq(mesh_device):
    gen = torch.Generator().manual_seed(33)
    for shape in ((1, 1, 930, 12288), (1, 1, 930, 3072), (1, 4, 930, 128)):
        x = (torch.randn(*shape, generator=gen) * torch.rand(*shape[:-1], 1, generator=gen) * 3).bfloat16()
        expected = (x.double() ** 2).sum(-1, keepdim=True)
        got = device0(row_sumsq(replicated(mesh_device, x))).double().view(expected.shape)
        rel = ((got - expected).abs() / expected).max().item()
        assert rel <= 1e-6, (shape, rel)


def _norm_ttnn(x: ttnn.Tensor, norm: lm.MultiModalityRMSNorm, masks, dtype) -> ttnn.Tensor:
    """MultiModalityRMSNorm.exact as ttnn ops: row_sumsq, (ss / dim + eps), rsqrt, x * r, * the row's weight."""
    eps_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, norm.eps)]
    ms = ttnn.multiply(row_sumsq(x), 1.0 / x.shape[-1], activations=eps_act)
    y = ttnn.multiply(lm.to_f32(x), ttnn.rsqrt(ms))
    rows = [ttnn.slice(norm.weight.data, [m, 0, 0, 0], [m + 1, 1, 1, norm.dim]) for m in range(norm.num_modality)]
    w = rows[0] if norm.num_modality == 1 else lm.select_rows(rows, list(masks)[: norm.num_modality])
    return ttnn.multiply(y, w, dtype=dtype)


@GALAXY
@pytest.mark.timeout(900)
def test_norm_rope_kernels(mesh_device):
    gen = torch.Generator().manual_seed(34)
    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    sp_axes = [None, None, SP_AXIS, None]
    host = lambda t: tensor.to_torch(t, mesh_axes=sp_axes).float()  # noqa: E731

    def equal(a, b, name):
        a, b = host(a), host(b)
        assert torch.equal(a, b), f"{name}: max diff {(a - b).abs().max():.3g}"

    for nm in (3, 1):
        m = tok.masks if nm > 1 else None
        norm = lm.MultiModalityRMSNorm(tm.HIDDEN, num_modality=nm, mesh_device=mesh_device)
        norm.load_torch_state_dict({"weight": torch.randn(nm * tm.HIDDEN, generator=gen) * 0.3})
        x = tok.to_device((torch.randn(tok.n, tm.HIDDEN, generator=gen) * 2).bfloat16())
        for dt in (ttnn.bfloat16, ttnn.float32):
            equal(norm.exact(x, m, dtype=dt), _norm_ttnn(x, norm, m, dt), f"norm[{nm},{dt}]")
        qn = lm.MultiModalityRMSNorm(tm.HEAD_DIM, num_modality=nm, mesh_device=mesh_device)
        qn.load_torch_state_dict({"weight": torch.randn(nm * tm.HEAD_DIM, generator=gen) * 0.3})
        xh = tensor.from_torch(torch.randn(1, 6, tok.padded, tm.HEAD_DIM, generator=gen).bfloat16(),
                               device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=sp_axes)  # fmt: skip
        equal(qn.exact(xh, m), _norm_ttnn(xh, qn, m, ttnn.float32), f"norm[{nm},heads]")
        norm.lp_fused = True
        assert_quality(host(norm.exact(x, m, dtype=ttnn.bfloat16)), host(norm.fused(x, m, dtype=ttnn.bfloat16)),
                       **BF16)  # fmt: skip

    xr_h = torch.randn(1, 6, tok.padded, tm.HEAD_DIM, generator=gen) * 3
    xr = tensor.from_torch(xr_h, device=mesh_device, dtype=ttnn.float32, mesh_axes=sp_axes)
    half = tok.rope.half
    rot = torch.zeros_like(xr_h)
    rot[..., :half], rot[..., half : 2 * half] = xr_h[..., half : 2 * half], xr_h[..., :half]  # sin_s has the sign
    rot_dev = tensor.from_torch(rot, device=mesh_device, dtype=ttnn.float32, mesh_axes=sp_axes)
    expected = ttnn.add(ttnn.multiply(xr, tok.rope.cos), ttnn.multiply(rot_dev, tok.rope.sin_s), dtype=ttnn.bfloat16)
    equal(tok.rope.apply(xr), expected, "rope")
    equal(rope_apply(xr, tok.rope.cos, tok.rope.sin_s, half), expected, "rope_apply")


@GALAXY
@pytest.mark.timeout(900)
def test_kcat_kernels(mesh_device):
    gen = torch.Generator().manual_seed(35)
    r, c = 1024, 320
    modality = torch.randint(-1, 3, (r,), generator=gen)
    masks_h = [(modality == m).float().view(r, 1) for m in range(3)]
    masks = [replicated(mesh_device, mk, ttnn.float32) for mk in masks_h]
    xh = torch.randn(r, c, generator=gen).bfloat16()
    x = replicated(mesh_device, xh)
    full = torch.cat([xh.float() * mk for mk in masks_h], dim=-1)
    assert torch.equal(device0(mask_kcat(x, masks)).float().reshape(r, -1), full)
    n0, d0, d1, n_out = 4, 10, 20, 7
    sel = torch.cat([torch.arange(d0 * 32, (d0 + n0) * 32), torch.arange(d1 * 32, (d1 + n_out - n0) * 32)])
    got = device0(mask_kcat(x, masks, rows=(n0, d0, d1, n_out))).float().reshape(n_out * 32, -1)
    assert torch.equal(got, full[sel])

    dst_h, src_h = torch.randn(r, c, generator=gen).bfloat16(), torch.randn(n_out * 32, c, generator=gen).bfloat16()
    dst = replicated(mesh_device, dst_h)
    patch_rows(dst, replicated(mesh_device, src_h), n0, d0, d1)
    expected = dst_h.clone()
    expected[sel] = src_h
    assert torch.equal(device0(dst).reshape(r, c), expected)
    # patch_row_blocks over heads: blocks of 2 row-tiles at row-tiles 3 and 20 of each of 2 heads
    dst_h, src_h = torch.randn(2, r, c, generator=gen).bfloat16(), torch.randn(2, 4 * 32, c, generator=gen).bfloat16()
    dst = replicated(mesh_device, dst_h.view(1, 2, r, c))
    starts = [h * (r // 32) + t for h in range(2) for t in (3, 20)]
    patch_row_blocks(dst, replicated(mesh_device, src_h.view(1, 2, -1, c)), starts, 2)
    expected = dst_h.clone()
    for h in range(2):
        expected[h, 3 * 32 : 5 * 32], expected[h, 20 * 32 : 22 * 32] = src_h[h, :64], src_h[h, 64:]
    assert torch.equal(device0(dst).reshape(2, r, c), expected)

    heads, da = 3, 256
    a_h = torch.randn(1, heads, r, da, generator=gen).bfloat16()
    b_h, c_h = torch.randn(r, c, generator=gen).bfloat16(), torch.randn(r, c, generator=gen).bfloat16()
    got = device0(moe_kcat(*(replicated(mesh_device, t) for t in (a_h, b_h, c_h)), masks))
    expected = torch.cat([a_h[0].permute(1, 0, 2).reshape(r, -1).float(), b_h.float()]
                         + [c_h.float() * mk for mk in masks_h], dim=-1)  # fmt: skip
    assert torch.equal(got.float().reshape(r, -1), expected)

    layout = mesh_layout(mesh_device)
    tok = PreviewTokens(layout)
    for width, out in ((tm.HIDDEN, 2 * 1280), (768, tm.HIDDEN)):
        lin = lm.MagiLinear(width, out, layout=layout, mode="replicated", num_modality=3)
        lin.load_torch_state_dict({"weight": torch.randn(3 * out, width, generator=gen) / math.sqrt(width)})
        xd = tok.to_device(torch.randn(tok.n, width, generator=gen).bfloat16())
        got = lin(xd, tok.masks)
        xc = ttnn.concat([ttnn.multiply(xd, mb) for mb in tok.masks.bf16], dim=-1)
        same = lm.matmul(xc, lin.kcat_weight(), compute=lin.compute, dtype=ttnn.bfloat16)
        assert torch.equal(tok.to_host(got), tok.to_host(same))  # values (the sign of zeros may differ)


def _swiglu7_ttnn(h: ttnn.Tensor) -> ttnn.Tensor:
    """swiglu7 of the [gate | up] halves as two fp32 multiplies with input activations, bf16 out."""
    h = lm.to_f32(h)
    r, half = h.shape[2], h.shape[-1] // 2
    g, u = ttnn.slice(h, [0, 0, 0, 0], [1, 1, r, half]), ttnn.slice(h, [0, 0, 0, half], [1, 1, r, 2 * half])
    op, act = ttnn.UnaryOpType, ttnn.UnaryWithParam
    g_max = act(op.MINIMUM, 7.0)
    swish = ttnn.multiply(g, g, input_tensor_a_activations=[g_max],
                          input_tensor_b_activations=[g_max, act(op.MUL_UNARY_SFPU, 1.702), act(op.SIGMOID)])  # fmt: skip
    return ttnn.multiply(swish, u, dtype=ttnn.bfloat16, input_tensor_b_activations=[
        act(op.MAXIMUM, -7.0), act(op.MINIMUM, 7.0), act(op.ADD_UNARY_SFPU, 1.0)])  # fmt: skip


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows", [928, 1888])
def test_layer_kernels(mesh_device, rows):
    gen = torch.Generator().manual_seed(36)
    dev = lambda a, dtype=ttnn.bfloat16: replicated(mesh_device, a, dtype)  # noqa: E731
    sig = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)

    for width in (640, 4096):  # shared expert, dense MLP (per device)
        h_h = (torch.randn(rows, width, generator=gen) * 4).bfloat16()
        h = dev(h_h)
        got = swiglu7(h)
        _bitwise(got, _swiglu7_ttnn(h))
        expected = ref_ops.swiglu7_split(h_h[:, : width // 2], h_h[:, width // 2 :])
        assert_quality(expected, device0(got).float().reshape(rows, -1), **BF16)

    heads, d = 6, tm.HEAD_DIM
    o_h, g_h = torch.randn(rows, heads * d, generator=gen), torch.randn(rows, heads * d, generator=gen) * 3
    o, g = dev(o_h), dev(g_h, ttnn.float32)
    _bitwise(gate_mul(o, g), ttnn.multiply(lm.to_f32(o), g, input_tensor_b_activations=[sig], dtype=ttnn.bfloat16))
    g32_h = torch.zeros(rows, 32)
    g32_h[:, :heads] = torch.randn(rows, heads, generator=gen) * 3
    g32_h = g32_h.bfloat16()
    g_exp = dev(g32_h[:, :heads].float().repeat_interleave(d, dim=-1), ttnn.float32)
    gather = ttnn.multiply(lm.to_f32(o), g_exp, input_tensor_b_activations=[sig], dtype=ttnn.bfloat16)
    g32 = dev(g32_h)
    _bitwise(gate_mul_g(o, g32, d // 32), gather)
    r0 = (rows // 2) // 32 * 32
    oh = dev(torch.randn(1, heads, rows, d, generator=gen))
    segs = [ttnn.slice(oh, [0, 0, 0, 0], [1, heads, r0, d]), ttnn.slice(oh, [0, 0, r0, 0], [1, heads, rows, d])]
    _bitwise(gate_mul_gseg(segs, g32, d // 32),
             gate_mul_g(ttnn.experimental.nlp_concat_heads(ttnn.concat(segs, dim=2)), g32, d // 32))  # fmt: skip

    eps, half = 1e-6, 48
    wq, wk = (dev((1 + torch.randn(d, generator=gen) * 0.2).view(1, d).expand(32, d).contiguous(), ttnn.float32)
              for _ in range(2))  # fmt: skip
    ang = torch.rand(rows, half, generator=gen) * 6.28
    cos = dev(torch.cat([ang.cos(), ang.cos(), torch.ones(rows, d - 2 * half)], dim=-1), ttnn.float32)
    sin_s = dev(torch.cat([-ang.sin(), ang.sin(), torch.zeros(rows, d - 2 * half)], dim=-1), ttnn.float32)

    def norm_rope(x, w):
        n = norm_apply(x, row_sumsq(x), w, None, dtype=ttnn.float32, inv_dim=1.0 / d, eps=eps)
        return rope_apply(n, cos, sin_s, half)

    q = dev(torch.randn(1, heads, rows, d, generator=gen) * torch.exp(torch.randn(1, heads, rows, 1, generator=gen)))
    k = dev(torch.randn(1, heads, rows, d, generator=gen) * 2)
    _bitwise(qk_norm_rope(q, k, wq, wk, cos, sin_s, eps=eps, half=half), (norm_rope(q, wq), norm_rope(k, wk)))
    qkv = dev(torch.randn(rows, 3 * heads * d, generator=gen) * 2)
    qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=heads, num_kv_heads=heads,
                                                        transpose_k_heads=False)  # fmt: skip
    qn, kn = qk_norm_rope(qh, kh, wq, wk, cos, sin_s, eps=eps, half=half)
    for split in (rows, r0):
        bounds = [(0, split)] + ([(split, rows)] if split < rows else [])
        expected = [ttnn.slice(t, [0, 0, a, 0], [1, heads, b, d]) for a, b in bounds for t in (qn, kn, vh)]
        _bitwise(qkv_heads_norm_rope(qkv, heads, split, wq, wk, cos, sin_s, eps=eps, half=half), expected)
    # GQA: fewer k / v heads
    hk = heads // 4
    qkv = dev(torch.randn(rows, (heads + 2 * hk) * d, generator=gen) * 2)
    qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=heads, num_kv_heads=hk, transpose_k_heads=False)
    qn, kn = qk_norm_rope(qh, kh, wq, wk, cos, sin_s, eps=eps, half=half)
    _bitwise(qkv_heads_norm_rope(qkv, heads, rows, wq, wk, cos, sin_s, eps=eps, half=half, kv_heads=hk), [qn, kn, vh])

    # PreAdapter tail: (v * m0 + a * m1 + text) * keep + (noisy * e_t + m2 * e_0)
    ce = 2048
    modality = torch.randint(-1, 3, (rows,), generator=gen)
    m = [dev((modality == i).float().view(rows, 1), ttnn.float32) for i in range(3)]
    noisy = dev(((modality == 0) | (modality == 1)).float().view(rows, 1), ttnn.float32)
    v, a, text = (dev(torch.randn(rows, ce, generator=gen) * 3, ttnn.float32) for _ in range(3))
    keep_h = torch.ones(1, ce)
    keep_h[:, :64] = 0
    et_h, e0_h = torch.zeros(1, ce), torch.zeros(1, ce)
    et_h[:, :64], e0_h[:, :64] = torch.randn(1, 64, generator=gen), torch.randn(1, 64, generator=gen)
    keep, e_t, e_0 = (dev(x, ttnn.float32) for x in (keep_h, et_h, e0_h))
    hh = ttnn.add(lm.select_rows([v, a], m[:2]), text)
    tt = ttnn.add(ttnn.multiply(noisy, e_t), ttnn.multiply(m[2], e_0))
    _bitwise(embed_rows(v, a, text, m[0], m[1], m[2], noisy, keep, e_t, e_0),
             lm.to_bf16(ttnn.add(ttnn.multiply(hh, keep), tt)))  # fmt: skip


@GALAXY
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("ref_hw", list(REF_IMAGES.values()), ids=list(REF_IMAGES))
def test_preview_model_refs(mesh_device, ref_hw):
    """The CFG pair at the 1 s size with reference images (both sequences hold them) vs the reference data proxy's
    packing through the reference PreAdapter, two multi-modality layers and PostAdapter; and the text-to-video pair
    of the same model unchanged by the image path."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(61)
    layout = mesh_layout(mesh_device)
    acfg = _adapter_config(P)
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    shim.randomize_(ref_pre, gen)
    shim.randomize_(ref_post, gen)
    ref_layers = [_ref_layer(P, i, gen) for i in (0, 1)]
    state = {f"pre_adapter.{k}": v for k, v in ref_pre.state_dict().items()}
    state.update({f"post_adapter.{k}": v for k, v in ref_post.state_dict().items()})
    for i, layer in enumerate(ref_layers):
        state.update({f"block.layers.{i}.{k}": v for k, v in layer.state_dict().items()})
    model = tm.Magi2PreviewTransformer(layout, num_layers=2)
    model.load_torch_state_dict(state)

    n_texts, t = (PREVIEW_TEXT, PREVIEW_TEXT + 40), 900.0
    nv = math.prod(VIDEO_1S)
    video = torch.randn(nv, 48, generator=gen)
    audio = torch.randn(AUDIO_1S, 64, generator=gen)
    texts = [torch.randn(n, 5120, generator=gen).bfloat16() for n in n_texts]
    ref_tokens = [torch.randn(h * w, 48, generator=gen) for h, w in ref_hw]  # a VAE latent's scale (unit std)
    special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16()

    def run(hw, tokens, spec):
        """Device CFG pair vs the reference per sequence -> (outputs, worst (PCC, RMSE / std) over the outputs)."""
        seqs = model.cfg_sequences(VIDEO_1S, AUDIO_1S, n_texts, hw)
        rows = [model.prepare_text(s, txt, spec) for s, txt in zip(seqs, texts)]
        outs = model.forward_cfg(tm.PreviewSequencePair(*seqs), model.pair_text_rows(rows), video, audio, t, tokens)
        worst = (1.0, 0.0)
        for i, (seq, txt, out) in enumerate(zip(seqs, texts, outs)):
            rs = RefImagesSequence(P, VIDEO_1S, AUDIO_1S, txt.shape[0], hw)
            assert seq.n == rs.n and torch.equal(seq.coords, rs.coords)
            h, rope = rs.embed(ref_pre, video, audio, txt, t, tokens, spec)
            x = h.bfloat16()
            for layer in ref_layers:
                x = rs.layer(layer, x, rope).bfloat16()
            for name, e, o in zip(("video", "audio"), rs.post(ref_post, x), out):
                pcc = torch.corrcoef(torch.stack([e.flatten().double(), o.flatten().double()]))[0, 1].item()
                rmse = ((e.double() - o.double()).pow(2).mean().sqrt() / e.double().std()).item()
                logger.info(f"{len(hw)} images {hw}, sequence {i} ({seq.n} tokens, {seq.n_ref} reference), {name}: "
                            f"PCC {pcc:.6f} RMSE/std {rmse:.4%}")  # fmt: skip
                worst = (min(worst[0], pcc), max(worst[1], rmse))
        return outs, worst

    # the text-to-video pair first (its path: no image rows), then the same pair with the images
    t2v = model.cfg_sequences(VIDEO_1S, AUDIO_1S, n_texts)
    assert all(s.clean_mask is s.masks[2] and not s.special_rows and s.n == nv + AUDIO_1S + n for s, n in
               zip(t2v, n_texts))  # fmt: skip
    plain, t2v_worst = run([], [], None)
    outs, worst = run(ref_hw, ref_tokens, special)
    logger.info(f"worst PCC / RMSE: text-to-video {t2v_worst}, {len(ref_hw)} images {worst}")
    for a, b in zip(plain, outs):  # the images change the velocity
        assert not torch.allclose(a[0], b[0], atol=1e-3)
    # the bf16 floor at this length (the text-to-video pair's own error vs the reference sets it), and no worse than
    # the text-to-video pair beyond the longer sequence's share
    assert worst[0] >= min(FLOOR["pcc"], t2v_worst[0] - 1e-4) and worst[1] <= max(FLOOR["relative_rmse"],
                                                                                   t2v_worst[1] + 0.005), worst  # fmt: skip


def _ref_load(ref_module: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Checkpoint tensors into a reference module as the model's own loader does: the module's keys cast to its
    dtypes, the router's expert_bias := expert_bias_ema; strict."""
    targets = ref_module.state_dict()
    state = {k: v for k, v in state.items() if k in targets}
    for k, v in state.items():
        if v.dtype != targets[k].dtype and v.is_floating_point() and targets[k].is_floating_point():
            state[k] = v.to(targets[k].dtype)
    for k in [k for k in state if k.endswith("moe_mlp.router.expert_bias_ema")]:
        state[k[: -len("_ema")]] = state[k].clone()
    ref_module.load_state_dict(state, strict=True)


def _fast_mh_moe_fwd(x, gather_ids, probs, expert_offsets, W_gate, W_up, W_down):
    """`reference_shim_magi2._mh_moe_fwd` grouped per head (each head's expert weights converted to fp32 once): the
    same math, faster on CPU."""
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
            if a < b:
                g, u = (xs[a:b] @ wg[e]).clamp(max=7.0), (xs[a:b] @ wu[e]).clamp(-7.0, 7.0)
                y[a:b] = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(W_down.dtype).float() @ wd[e]
        out[h].index_add_(0, tok, y * probs[a0:b0].float().unsqueeze(-1))
    return out.transpose(0, 1).contiguous().to(x.dtype)


class _RealModel:
    """The preview checkpoint on both sides: device modules by `load_group`, reference modules by the reference's
    loader rules, one layer at a time."""

    def __init__(self, mesh_device):
        self.P, _ = shim.load()
        self.weight_map = tm._safetensors_weight_map(os.path.join(checkpoint_dir(), "preview"))
        self.layout = mesh_layout(mesh_device)
        self.model = tm.Magi2PreviewTransformer(self.layout, num_layers=0)
        acfg = _adapter_config(self.P)
        self.ref_pre, self.ref_post = self.P.PreAdapter(acfg).eval(), self.P.PostAdapter(acfg).eval()
        for name, dev, ref in (("pre_adapter.", self.model.pre_adapter, self.ref_pre),
                               ("post_adapter.", self.model.post_adapter, self.ref_post)):  # fmt: skip
            self.model.load_group(self.weight_map, name, dev)
            _ref_load(ref, tm.Magi2PreviewTransformer.read_group(self.weight_map, name))

    def layer(self, i: int):
        prefix = f"block.layers.{i}."
        ref_layer = self.P.TransformerLayer(shim.preview_config(), i).eval()
        _ref_load(ref_layer, tm.Magi2PreviewTransformer.read_group(self.weight_map, prefix))
        dev_layer = tm.PreviewLayer(self.layout, i)
        self.model.load_group(self.weight_map, prefix, dev_layer)
        return dev_layer, ref_layer

    def check_layer(self, i: int, seq, rs: RefSequence, rope_ref, s_ref: torch.Tensor):
        """Layer i fed the reference's input, vs the reference (MoE: fed the device's expert choice). Returns the
        reference's output (bf16) and the device layer (for the chain)."""
        dev_layer, ref_layer = self.layer(i)
        out = seq.to_host(dev_layer(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.rope, seq.masks, seq.n))
        run = lambda: rs.layer(ref_layer, s_ref, rope_ref)  # noqa: E731
        if i in tm.MOE_LAYERS:
            core = ref_layer.mlp.moe_mlp
            given, _ = run_with_routing(core, run, device_topk(dev_layer.mlp.moe_mlp, seq.n)[:, rs.perm])
            assert_quality(given.float(), out, **FLOOR)
            ref_out, _ = run_with_routing(core, run)
            self.P._magi2_moe_registry.pop(core._moe_key, None)
        else:
            ref_out = run()
            assert_quality(ref_out.float(), out, **FLOOR)
        return ref_out.bfloat16(), dev_layer


@GALAXY
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("ref_hw", [[], [(30, 56)]], ids=["t2v", "1-original"])
def test_preview_real_weights(mesh_device, ref_hw):
    """Embedding, layers 0 (multi-modality), 2 (MoE) and 39 and the PostAdapter with the checkpoint, each fed the
    reference's input; with a reference image (its latent tokens and special token in the sequence) too."""
    real = _RealModel(mesh_device)
    model, P = real.model, real.P
    gen = torch.Generator().manual_seed(90)
    seq = model.sequence(PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT, ref_hw)
    rs = (RefImagesSequence(P, PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT, ref_hw) if ref_hw
          else RefSequence(P, PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT))  # fmt: skip
    assert torch.equal(seq.coords, rs.coords)
    video, audio = torch.randn(seq.n_video, 48, generator=gen), torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    text, t = torch.randn(PREVIEW_TEXT, 5120, generator=gen), 999.0
    refs = [torch.randn(h * w, 48, generator=gen) for h, w in ref_hw]
    special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16() if ref_hw else None
    h_ref, rope_ref = rs.embed(real.ref_pre, video, audio, text, t, refs, special)
    assert_quality(rope_ref, lm.fourier_rope_table(seq.coords, tm.HEAD_DIM, model.rope_bands), **FP32)
    x = seq.rows(model._noisy_rows(seq, video, audio, refs))
    h_dev = seq.to_host(model.embed(seq, x, model.prepare_text(seq, text, special), t))
    assert_quality(h_ref, h_dev, **FP32)

    s_ref = h_ref.bfloat16()
    for i in REAL_LAYERS:
        s_ref, _ = real.check_layer(i, seq, rs, rope_ref, s_ref)
    expected = rs.post(real.ref_post, s_ref)
    out = seq.to_host(model.post_adapter(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.masks))
    nv, na = rs.n_video, rs.n_audio
    assert_quality(expected[0], out[:nv, :48], **FP32)
    assert_quality(expected[1], out[nv : nv + na, :64], **FP32)


@GALAXY
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_preview_real_bound_layers(mesh_device, low_precision):
    """Layers whose score bound is past 40 and that run on the fixed max under the sink rule (4, 14, 37: bounds 40.1,
    49.3, 54.4) with the checkpoint, each fed the embedding's output: the layer with its bound and with the online
    softmax (the 40 limit), both vs the reference. low_precision: the attention's LP settings (LoFi, bf8 K / V, one
    Q chunk per core, matmul row sums); the rest of the layer as lossless."""
    real = _RealModel(mesh_device)
    model, P = real.model, real.P
    gen = torch.Generator().manual_seed(90)
    seq = model.sequence(PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT)
    rs = RefSequence(P, PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT)
    video, audio = torch.randn(seq.n_video, 48, generator=gen), torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    text = torch.randn(PREVIEW_TEXT, 5120, generator=gen)
    h_ref, rope_ref = rs.embed(real.ref_pre, video, audio, text, 999.0)
    s_ref = h_ref.bfloat16()
    sdpa_lp = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False,
        packer_l1_acc=False)  # fmt: skip

    def pcc(a, b):
        return torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1].item()

    for i in (4, 14, 37):
        dev_layer, ref_layer = real.layer(i)
        att = dev_layer.attention
        if low_precision:
            att.sdpa_compute, att.kv_bf8, att.single_k_chunk, att.matmul_row_sums = sdpa_lp, True, tm.SDPA_K_CHUNK, True
            att._sdpa_configs = {}
        bound = att.prepare_score_bound()
        assert bound is not None and bound > tm.SDPA_SCORE_BOUND_LIMIT, (i, bound)

        def run():
            return seq.to_host(dev_layer(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.rope, seq.masks, seq.n))

        moe = i in tm.MOE_LAYERS
        fixed = run()
        topk_fixed = device_topk(dev_layer.mlp.moe_mlp, seq.n)[:, rs.perm] if moe else None
        att.score_bound, att._sdpa_configs = None, {}
        online = run()
        topk_online = device_topk(dev_layer.mlp.moe_mlp, seq.n)[:, rs.perm] if moe else None
        ref_run = lambda: rs.layer(ref_layer, s_ref, rope_ref)  # noqa: E731

        def reference(topk):
            if not moe:
                return ref_run()
            out, _ = run_with_routing(ref_layer.mlp.moe_mlp, ref_run, topk)  # fed the device run's expert choice
            return out

        ref_fixed, ref_online = reference(topk_fixed), reference(topk_online)
        if moe:
            P._magi2_moe_registry.pop(ref_layer.mlp.moe_mlp._moe_key, None)
        logger.info(
            f"BOUND LAYER {i} ({'low_precision' if low_precision else 'lossless'}, bound {bound}): fixed max vs "
            f"reference PCC {pcc(ref_fixed, fixed):.6f}, online vs reference {pcc(ref_online, online):.6f}, fixed vs "
            f"online {pcc(fixed, online):.6f}"
        )
        if low_precision:  # LP's own floor is today's online softmax at LP: the fixed max may not be worse
            assert pcc(ref_fixed, fixed) >= pcc(ref_online, online) - 1e-4, i
        else:
            assert_quality(ref_fixed.float(), fixed, **FLOOR)
        del dev_layer


@GALAXY
@FULL_SIZE
@pytest.mark.timeout(7200)
def test_preview_real_step(mesh_device):
    """Every layer fed the reference's input (MoE: the device's expert choice)."""
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import (
        Magi2Config,
        Magi2Pipeline,
        flow_unipc_scheduler,
        set_flow_timesteps,
    )

    real = _RealModel(mesh_device)
    model, P = real.model, real.P
    P._mh_moe_fwd = _fast_mh_moe_fwd
    c = Magi2Config()
    thw, n_audio = Magi2Pipeline.latent_shape(SimpleNamespace(config=c), 1.0, 896, 512)
    gen = torch.Generator().manual_seed(42)
    video = torch.randn(1, c.z_dim, *thw, generator=gen)[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
    audio = torch.randn(1, n_audio, c.audio_channels, generator=gen)[0]
    sched = flow_unipc_scheduler(c.shift)
    set_flow_timesteps(sched, c.num_inference_steps, c.shift)
    t, n_text = float(sched.timesteps[0]), 512
    text = torch.randn(n_text, 5120, generator=gen)

    seq = model.sequence(tuple(thw), n_audio, n_text)
    rs = RefSequence(P, tuple(thw), n_audio, n_text)
    h_ref, rope_ref = rs.embed(real.ref_pre, video, audio, text, t)
    h_dev = model.embed(seq, seq.rows(model._noisy_rows(seq, video, audio)), model.prepare_text(seq, text), t)
    s_ref, s_dev = h_ref.bfloat16(), lm.to_bf16(h_dev)
    for i in range(40):
        s_ref, dev_layer = real.check_layer(i, seq, rs, rope_ref, s_ref)
        s_dev = dev_layer(s_dev, seq.rope, seq.masks, seq.n)
        del dev_layer
    expected = rs.post(real.ref_post, s_ref)
    out = seq.to_host(model.post_adapter(s_dev, seq.masks))
    assert_quality(expected[0], out[rs.video_idx, :48], **FLOOR)
    assert_quality(expected[1], out[rs.audio_idx, :64], **FLOOR)


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("ref_hw", [[], [(30, 56)]], ids=["t2v", "1-original"])
@pytest.mark.parametrize(("video", "n_audio", "n_text"), [(VIDEO_1S, AUDIO_1S, PREVIEW_TEXT),
                         pytest.param((32, 32, 56), 250, 766, marks=FULL_SIZE)], ids=["1s", "10s"])  # fmt: skip
def test_prepare_text_tail_rows(mesh_device, ref_hw, video, n_audio, n_text):
    """prepare_text (the tail rows only) vs the whole sequence's input through the text embedder and the text mask:
    the text rows' values (the embedder's rows: the same products, other matmul blocking)."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(71)
    layout = mesh_layout(mesh_device)
    ref_pre = P.PreAdapter(_adapter_config(P)).eval()
    shim.randomize_(ref_pre, gen)
    model = tm.Magi2PreviewTransformer(layout, num_layers=0)
    model.load_torch_state_dict({f"pre_adapter.{k}": v for k, v in ref_pre.state_dict().items()}, strict=False)
    seq = model.sequence(video, n_audio, n_text, ref_hw)
    text = torch.randn(n_text, 5120, generator=gen).bfloat16()
    special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16() if ref_hw else None
    got = seq.to_host(model.prepare_text(seq, text, special))
    x = torch.zeros(seq.n, model.pre_adapter.channels[2])
    nva = seq.n_video + seq.n_audio
    x[nva : nva + seq.n_text, :5120] = text.float()
    for k, row in enumerate(seq.special_rows):
        x[row, :5120] = special[k].float()
    full = ttnn.multiply(model.pre_adapter.text_embedder(seq.rows(x), dtype=ttnn.float32), seq.masks[2])
    expected = seq.to_host(full)
    logger.info(f"prepare_text tail rows vs whole input: max |diff| {(got - expected).abs().max():.3g}, "
                f"bit-identical {torch.equal(got, expected)}")  # fmt: skip
    assert_quality(expected, got, **FP32)
    # the pair's text rows straight into one tensor == the two sequences' prepare_text concatenated per device
    seqs = model.cfg_sequences(video, n_audio, (n_text, n_text + 40), ref_hw)
    texts = (text, torch.randn(n_text + 40, 5120, generator=gen).bfloat16())
    pair = tm.PreviewSequencePair(*seqs)
    both = model.prepare_pair_text(pair, texts, special)
    singles = model.pair_text_rows([model.prepare_text(s_, t_, special) for s_, t_ in zip(seqs, texts)])
    _bitwise(both, singles)
