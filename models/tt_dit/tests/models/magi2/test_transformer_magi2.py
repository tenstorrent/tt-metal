# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT on a 4x8 Blackhole Galaxy (SP 8 on axis 1, TP 4 on axis 0): the modules vs the reference's own
torch modules on CPU (`reference_shim_magi2.py`, MAGI2_CODE = a SandAI-org/MAGI-2-preview clone at f68a0f9), and the
fused kernels vs the ttnn op chains they replace (bitwise) or torch.

Test geometry: video (8, 16, 28) = 3,584 tokens + 250 audio + 98 text (512 rows per device), the production token
order at 1/15 of the full size. Weights are seeded random at trained-model scale (`shim.randomize_`); attention
inputs are structured (low-rank token features, k projection = q projection + 15 % noise) so attention is peaked as
in a trained model. Bars: bf16 PCC 0.9999 / RMSE/std 1 %, fp32 0.99999 / 0.5 %, modules with attention the bf16 SDPA
floor 0.9998 / 2 %. Real-weight tests need MAGI2_CKPT; the full step also MAGI2_FULL_SIZE=1.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref_ops
from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.models.transformers.magi2.eltwise_kernel import (
    mask_kcat,
    moe_kcat,
    norm_apply,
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
    route_weights,
    swiglu7,
)
from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix, mhc_mix_sk
from models.tt_dit.models.transformers.magi2.mhc_stats import (
    coef_consts,
    mhc_coef,
    mhc_fincoef,
    mhc_post_stats,
    mhc_stats,
)
from models.tt_dit.models.transformers.magi2.ops_magi2 import MHCSinkhorn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import checkpoint_dir
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
GALAXY_TRACE = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 64_000_000}, id="4x8")],
    indirect=True,
)
FULL_SIZE = pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="full size: MAGI2_FULL_SIZE=1")
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
BF16 = dict(pcc=0.9999, relative_rmse=0.01)
FP32 = dict(pcc=0.99999, relative_rmse=0.005)
ATTN = dict(pcc=0.9998, relative_rmse=0.02)
PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT = (8, 16, 28), 250, 98
REAL_LAYERS = (0, 2, 39)  # multi-modality dense, MoE, last


# ---------------------------------------------------------------- helpers


def _layout(mesh_device) -> lm.MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return lm.MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _rep(mesh_device, a: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Host [..., R, C] -> replicated [1, 1, R, C] (or the 4D shape as given) device tensor."""
    a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
    shape = list(a.shape) if a.dim() == 4 else [1] * (4 - a.dim()) + list(a.shape)
    return ttnn.from_torch(a.reshape(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip


def _host(t: ttnn.Tensor) -> torch.Tensor:
    """Device 0's shard."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _bitwise(a, b) -> None:
    """Device 0's shards of a and b (tensors or equal-length tuples) bit-identical."""
    pairs = list(zip(a, b)) if isinstance(a, (tuple, list)) else [(a, b)]
    for i, (x, y) in enumerate(pairs):
        x, y = _host(x).contiguous(), _host(y).contiguous()
        assert list(x.shape) == list(y.shape) and x.dtype == y.dtype, (i, x.shape, y.shape, x.dtype, y.dtype)
        view = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
        differ = int((x.view(view) != y.view(view)).sum())
        assert differ == 0, f"output {i}: {differ} values differ, max {(x.float() - y.float()).abs().max():.3g}"


def _line_coords(n: int) -> torch.Tensor:
    t, z = torch.arange(n, dtype=torch.float32), torch.zeros(n)
    return torch.stack([t, z, z, torch.full((n,), float(n)), z + 1, z + 1, torch.full((n,), float(n)), z + 1, z + 1], 1)


def _structured_hidden(n: int, width: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3) -> torch.Tensor:
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    return z @ torch.randn(rank, width, generator=gen) + noise * torch.randn(n, width, generator=gen)


def _tie_k_to_q(linear_qkv: torch.nn.Module, num_modality: int, gen, noise=0.15) -> None:
    """k projection := q projection plus noise: peaked attention."""
    d, h = tm.HEAD_DIM, tm.HEADS
    with torch.no_grad():
        w = linear_qkv.weight.view(num_modality, 3 * h * d, -1)
        src = w[:, : h * d].float()
        w[:, h * d : 2 * h * d] = (src + noise * src.std() * torch.randn(src.shape, generator=gen)).to(w.dtype)


def _device_topk(moe, n: int) -> torch.Tensor:
    """The device router's last top-k choice as [heads, n, k]."""
    return tensor.to_torch(moe.last_indices, mesh_axes=[None, TP_AXIS, SP_AXIS, None])[0, :, :n].long()


def _run_with_routing(core: torch.nn.Module, run, indices: torch.Tensor | None = None):
    """Runs `run()` with the reference CoreMultiHeadMoE `core` routing on its own (indices None) or with the given
    expert choice and the reference's probabilities for it. Returns (output, the indices used)."""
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


def _ref_layer(P, layer_idx: int, gen: torch.Generator) -> torch.nn.Module:
    layer = P.TransformerLayer(shim.preview_config(), layer_idx).eval()
    shim.randomize_(layer, gen)
    _tie_k_to_q(layer.attention.linear_qkv, 3 if layer_idx in tm.MM_LAYERS else 1, gen)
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

    def embed(self, pre, video, audio, text, t: float):
        """(first layer's input fp32 [n, 12288], RoPE table)."""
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


# ---------------------------------------------------------------- modules


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
@pytest.mark.parametrize("softmax", ["fixed_max", "online"])
def test_preview_attention(mesh_device, layer_idx, softmax):
    """Attention of a multi-modality (0) and a one-modality (2) layer, pre-norm included; ring attention with the
    fixed softmax offset from the q / k norm weights, or the online softmax."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(10 + layer_idx)
    nm = 3 if layer_idx in tm.MM_LAYERS else 1
    torch_attn = P.TransformerLayer(shim.preview_config(), layer_idx).attention.eval()
    shim.randomize_(torch_attn, gen)
    _tie_k_to_q(torch_attn.linear_qkv, nm, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    x = _structured_hidden(tok.n, tm.HIDDEN, gen).bfloat16()
    expected = tok.call_ref(lambda h: torch_attn(h, tok.rope_ref, tok.varlen, tok.dispatcher, torch.tensor([tok.n])), x)

    attn = tm.PreviewAttention(layout, num_modality=nm)
    attn.load_torch_state_dict(torch_attn.state_dict())
    if softmax == "online":
        attn.fixed_max = None
    else:
        assert attn.fixed_max is not None, "score bound above FIXED_MAX_LIMIT"
    xn = attn.pre_norm.fused(tok.to_device(x), tok.masks if nm > 1 else None, dtype=ttnn.bfloat16)
    out = tok.to_host(attn(xn, tok.rope, tok.masks, tok.n))
    assert_quality(expected, out, **ATTN)


@GALAXY
@pytest.mark.timeout(1200)
def test_preview_mlp(mesh_device):
    """Dense swiglu7 MLP of a multi-modality layer (0), pre-norm included."""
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
    xn = mlp.pre_norm.fused(tok.to_device(x), tok.masks, dtype=ttnn.bfloat16)
    assert_quality(expected, tok.to_host(mlp(xn, tok.masks)), **BF16)


@GALAXY
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-dense"), pytest.param(2, id="moe")])
def test_preview_layer(mesh_device, layer_idx):
    """One layer with the mHC residual (4 streams x 3072). MoE layer: vs the reference fed the device's expert choice
    (a near-tie can route a token differently; the MoE's own tests cover routing)."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(40 + layer_idx)
    torch_layer = _ref_layer(P, layer_idx, gen)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    s = _structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    layer = tm.PreviewLayer(layout, layer_idx)
    layer.load_torch_state_dict(torch_layer.state_dict())
    out = tok.to_host(layer(tok.to_device(s), tok.rope, tok.masks, tok.n))
    run = lambda: tok.call_layer(torch_layer, s)  # noqa: E731
    if layer_idx in tm.MOE_LAYERS:
        dev_idx = _device_topk(layer.mlp.moe_mlp, tok.n)
        expected, _ = _run_with_routing(torch_layer.mlp.moe_mlp, run, dev_idx[:, tok.perm])
    else:
        expected = run()
    assert_quality(expected, out, **ATTN)


@GALAXY
@pytest.mark.timeout(2400)
def test_preview_block(mesh_device):
    """A multi-modality dense layer (1) then a MoE layer (2): the next layer's mHC statistics made by the post mix and
    finished inside its coefficient pass. MoE: vs the reference fed the device's expert choice."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(72)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    block = tm.PreviewBlock(layout, [1, 2])
    ref_layers = [_ref_layer(P, i, gen) for i in (1, 2)]
    for layer, ref_layer in zip(block.layers, ref_layers):
        layer.load_torch_state_dict(ref_layer.state_dict())
    s = _structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    out = tok.to_host(block(tok.to_device(s), tok.rope, tok.masks, tok.n))
    dev_idx = _device_topk(list(block.layers)[1].mlp.moe_mlp, tok.n)
    s1 = tok.call_layer(ref_layers[0], s).bfloat16()
    expected, _ = _run_with_routing(ref_layers[1].mlp.moe_mlp, lambda: tok.call_layer(ref_layers[1], s1),
                                    dev_idx[:, tok.perm])  # fmt: skip
    # two layers carry two attention floors: PCC 0.99980, RMSE/std 2.1 % (the same as the stage-4 implementation)
    assert_quality(expected, out, pcc=0.9997, relative_rmse=0.025)


@GALAXY
@pytest.mark.timeout(900)
def test_preview_adapters(mesh_device):
    """PreAdapter (per-modality fp32 linears 48 / 64 / 5120 -> 12288), the RoPE table and the PostAdapter."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(50)
    torch_pre, torch_post = P.PreAdapter(_adapter_config(P)).eval(), P.PostAdapter(_adapter_config(P)).eval()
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
    assert_quality(rope, lm.fourier_rope_table(tok.coords, tm.HEAD_DIM), **FP32)

    pre, post = tm.PreAdapter(layout), tm.PostAdapter(layout)
    pre.load_torch_state_dict(torch_pre.state_dict())
    post.load_torch_state_dict(torch_post.state_dict())
    assert_quality(expected_pre, tok.to_host(pre(tok.to_device(x, dtype=ttnn.float32), tok.masks)), **FP32)
    assert_quality(expected_post, tok.to_host(post(tok.to_device(s), tok.masks)), **FP32)


@GALAXY_TRACE
@pytest.mark.timeout(2400)
def test_preview_model(mesh_device):
    """Magi2PreviewTransformer with two multi-modality dense layers: forward (PreAdapter, time channels, layers,
    PostAdapter) vs the reference; the CFG pair in one pass (forward_cfg) vs one sequence at a time; traced vs
    untraced."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(60)
    layout = _layout(mesh_device)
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
        assert_quality(e, o, **ATTN)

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


# ---------------------------------------------------------------- mHC kernels


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_stats(mesh_device):
    """mhc_stats (row sum of squares + the mHC projection in one pass) and mhc_post_stats (the post mix and the new
    streams' statistics) vs fp64, one modality (phi [12288, 24]) and three ([12288, 96]): sums of squares within 1e-6,
    the projection's error (relative to sum |s| |phi|) at most twice the plain matmul's; the new streams bitwise equal
    to mhc_mix."""
    gen = torch.Generator().manual_seed(82)
    n, k = tm.MHC_STREAMS, tm.HIDDEN * tm.MHC_STREAMS
    compute = lm.hifi4(mesh_device)
    host = lambda a: _host(a).double()  # noqa: E731
    for t in (928, 1856):
        s = (torch.randn(t, k, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen))).bfloat16()
        sd = _rep(mesh_device, s)
        y, res = (torch.randn(t, k // n, generator=gen) * 2), torch.rand(t, n * n, generator=gen) ** 2
        hp = torch.rand(t, 2 * n + n * n, generator=gen) * 2
        yd, resd, hpd = _rep(mesh_device, y), _rep(mesh_device, res), _rep(mesh_device, hp)
        for w in (24, 96):
            phi = torch.randn(k, w, generator=gen) / 100
            phid = _rep(mesh_device, phi, ttnn.float32)
            p_mm = host(lm.matmul(sd, phid, dtype=ttnn.float32, compute=compute)).reshape(t, -1)[:, :w]

            def check(streams, ss, p, mm_rel):
                s64 = streams.double()
                ss_ref, p_ref, scale = (s64**2).sum(-1), s64 @ phi.double(), s64.abs() @ phi.double().abs()
                ss_rel = ((host(ss).reshape(-1)[:t] - ss_ref).abs() / ss_ref).max().item()
                p_rel = ((host(p).reshape(t, -1)[:, :w] - p_ref).abs() / scale).max().item()
                assert ss_rel <= 1e-6 and p_rel <= 2 * mm_rel + 1e-7, (t, w, ss_rel, p_rel, mm_rel)

            s64 = s.double()
            mm_rel = ((p_mm - s64 @ phi.double()).abs() / (s64.abs() @ phi.double().abs())).max().item()
            check(s, *mhc_stats(sd, phid), mm_rel)

            new, ss2, p2 = mhc_post_stats(sd, resd, yd, hpd, phid, post_off=n, n=n)
            _bitwise(new, mhc_mix(sd, resd, n, y=yd, post=hpd, n_out=n, post_off=n))
            check(_host(new).reshape(t, k), ss2, p2, mm_rel)


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_coef(mesh_device):
    """mhc_coef (h, h_pre / h_post, Sinkhorn logits) vs the ttnn op chain, bitwise, one modality and three (the
    per-row selection of the projection blocks in the kernel); mhc_fincoef (deferred post-mix statistics finished in
    the coefficient pass) vs the finish op + mhc_coef, bitwise."""
    gen = torch.Generator().manual_seed(84)
    n, dim, eps, w = tm.MHC_STREAMS, tm.HIDDEN * tm.MHC_STREAMS, 1e-6, 24
    put = lambda a: _rep(mesh_device, a, ttnn.float32)  # noqa: E731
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
        a, b = _host(hr)[..., :16].contiguous(), _host(hr_ref)[..., :16].contiguous()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (r, (a - b).abs().max())

        modality = torch.randint(-1, 3, (r,), generator=gen)
        masks = [put((modality == m).float().view(r, 1)) for m in range(3)]
        p3 = put(torch.randn(r, 96, generator=gen) * 30)
        sel = lm.select_rows([ttnn.slice(p3, [0, 0, 0, 32 * m], [1, 1, r, 32 * m + w]) for m in range(3)], masks)
        _bitwise(mhc_coef(ss, p3, consts, masks=masks, width=w), mhc_coef(ss, sel, consts))

        xs = _rep(
            mesh_device, torch.randn(r, n * tm.HIDDEN, generator=gen) * torch.exp(torch.randn(r, 1, generator=gen))
        )
        ys = _rep(mesh_device, torch.randn(r, tm.HIDDEN, generator=gen) * 4)
        res = _rep(mesh_device, torch.rand(r, n * n, generator=gen) ** 3 - 0.1)
        hps = _rep(mesh_device, torch.rand(r, w, generator=gen) * 2)
        phi = put(torch.randn(n * tm.HIDDEN, w, generator=gen) / 100)
        # the finish op and mhc_fincoef both consume the partials: one deferred pass each
        pending = [mhc_post_stats(xs, res, ys, hps, phi, post_off=n, n=n, defer=True)[1] for _ in range(2)]
        _bitwise(mhc_fincoef(pending[0], consts), mhc_coef(*pending[1].finish(), consts))


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("post", [pytest.param(False, id="pre"), pytest.param(True, id="post")])
def test_mhc_mix(mesh_device, post):
    """The stream mix vs the fp64 mix of the same bf16 operands rounded to bf16 once: equal up to the fp32 summation
    order (at most 1 bf16 ulp on < 0.1 % of values)."""
    gen = torch.Generator().manual_seed(77)
    t, c, n = 928, tm.HIDDEN, tm.MHC_STREAMS
    x = torch.randn(t, n * c, generator=gen).bfloat16()
    y = (torch.randn(t, c, generator=gen) * 2).bfloat16()
    comb = torch.rand(t, n * n if post else n, generator=gen).bfloat16()
    hp = (2 * torch.rand(t, n, generator=gen)).bfloat16()
    dev = lambda a: _rep(mesh_device, a)  # noqa: E731
    out = mhc_mix(dev(x), dev(comb), n, y=dev(y), post=dev(hp)) if post else mhc_mix(dev(x), dev(comb), n)
    got = _host(out).float().reshape(t, -1)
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
    """The pre mix and the Sinkhorn normalisation of h_res in one op: the mix bitwise equal to mhc_mix, h_res bitwise
    equal to MHCSinkhorn's ttnn ops on the same logits and close to the fp64 Sinkhorn (doubly stochastic)."""
    gen = torch.Generator().manual_seed(42)
    n, c = tm.MHC_STREAMS, tm.HIDDEN
    sk_id = MHCSinkhorn(mesh_device, 1.0, torch.zeros(n * n), 1.0)  # logits taken as they are
    for t in (928, 1888):
        xh = torch.randn(t, n * c, generator=gen) * torch.exp(torch.randn(t, 1, generator=gen) * 2)
        xh[-21:] = 0.0  # padding rows
        xs = _rep(mesh_device, xh)
        hpre = _rep(mesh_device, torch.rand(t, 24, generator=gen) * 2)
        hr_h = torch.zeros(t, 32)
        hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
        hr = _rep(mesh_device, hr_h, ttnn.float32)
        mx = ttnn.max(hr, dim=-1, keepdim=True)
        mix, h_res = mhc_mix_sk(xs, hpre, n, hr, mx, sk_id.col_sum, sk_id.row_sum, sk_id.num_iters, sk_id.eps, n * n,
                                tm.SINKHORN_CORES)  # fmt: skip
        _bitwise(mix, mhc_mix(xs, hpre, n, n_out=1))
        _bitwise(h_res, ttnn.typecast(sk_id(hr), ttnn.bfloat16))
        expected = ref_ops.sinkhorn_knopp_affine(hr_h[:, :16].view(t, n, n), 1.0, torch.zeros(n, n), 1.0)
        got = _host(h_res).float().reshape(t, -1)[:, :16].view(t, n, n)
        assert_quality(expected, got, **BF16)
        # rows end normalised; columns only as far as the reference's iterations take them
        assert (got.sum(-1) - 1).abs().max() < 2e-2
        assert (got.sum(-2) - expected.sum(-2)).abs().max() < 2e-2


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows", [960, 1888])
def test_mhc_determinism(mesh_device, rows):
    """The mixes and the Sinkhorn give bitwise the same output on every call and every device (same replicated input),
    with other ops churning the allocator in between."""
    gen = torch.Generator().manual_seed(79)
    t, c, n = rows, tm.HIDDEN, tm.MHC_STREAMS
    dev = lambda a, dtype=ttnn.bfloat16: _rep(mesh_device, a, dtype)  # noqa: E731
    x, y = dev(torch.randn(t, n * c, generator=gen)), dev(torch.randn(t, c, generator=gen))
    res, post = dev(torch.rand(t, n * n, generator=gen)), dev(torch.rand(t, n, generator=gen))
    pre = dev(torch.rand(t, 24, generator=gen))
    hr_h = torch.zeros(t, 32)
    hr_h[:, :16] = torch.randn(t, 16, generator=gen) * 3
    hr = dev(hr_h, ttnn.float32)
    sk = MHCSinkhorn(mesh_device, 0.5, torch.randn(n * n, generator=gen), 1.0)

    def mix_sk():
        mx = ttnn.max(hr, dim=-1, keepdim=True)
        return mhc_mix_sk(x, pre, n, hr, mx, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n, tm.SINKHORN_CORES)

    cases = {
        "mix_post": lambda: (mhc_mix(x, res, n, y=y, post=post),),
        "mix_pre": lambda: (mhc_mix(x, pre, n, n_out=1),),
        "mix_sk": mix_sk,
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


# ---------------------------------------------------------------- elementwise kernels


@GALAXY
@pytest.mark.timeout(900)
def test_row_sumsq(mesh_device):
    """row_sumsq vs fp64, at the mHC norm's width, the hidden width and per head: within 1e-6 of the sum."""
    gen = torch.Generator().manual_seed(33)
    for shape in ((1, 1, 930, 12288), (1, 1, 930, 3072), (1, 4, 930, 128)):
        x = (torch.randn(*shape, generator=gen) * torch.rand(*shape[:-1], 1, generator=gen) * 3).bfloat16()
        expected = (x.double() ** 2).sum(-1, keepdim=True)
        got = _host(row_sumsq(_rep(mesh_device, x))).double().view(expected.shape)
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
    """MultiModalityRMSNorm.exact (norm_apply) vs the ttnn ops, 3 modalities and 1, bf16 and fp32 out, hidden width
    and per head; PartialRope.apply (rope_apply, rotation in the reader) vs the ttnn ops on the exact rotation: equal
    values on the test geometry. MultiModalityRMSNorm.fused (low precision) vs exact at the bf16 bars."""
    gen = torch.Generator().manual_seed(34)
    layout = _layout(mesh_device)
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
    rot[..., :half], rot[..., half : 2 * half] = -xr_h[..., half : 2 * half], xr_h[..., :half]
    rot_dev = tensor.from_torch(rot, device=mesh_device, dtype=ttnn.float32, mesh_axes=sp_axes)
    expected = ttnn.add(ttnn.multiply(xr, tok.rope.cos), ttnn.multiply(rot_dev, tok.rope.sin), dtype=ttnn.bfloat16)
    equal(tok.rope.apply(xr), expected, "rope")
    equal(rope_apply(xr, tok.rope.cos, tok.rope.sin_s, half), expected, "rope_apply")


@GALAXY
@pytest.mark.timeout(900)
def test_kcat_kernels(mesh_device):
    """The multi-modality linears' input kernels vs torch / ttnn, equal values: mask_kcat (all rows and a row-tile
    selection), patch_rows, moe_kcat; MagiLinear's K-concatenated matmul bitwise vs the same matmul on the ttnn
    concatenation, and at the bf16 bars vs the three per-modality outputs selected per row."""
    gen = torch.Generator().manual_seed(35)
    r, c = 1024, 320
    modality = torch.randint(-1, 3, (r,), generator=gen)
    masks_h = [(modality == m).float().view(r, 1) for m in range(3)]
    masks = [_rep(mesh_device, mk, ttnn.float32) for mk in masks_h]
    xh = torch.randn(r, c, generator=gen).bfloat16()
    x = _rep(mesh_device, xh)
    full = torch.cat([xh.float() * mk for mk in masks_h], dim=-1)
    assert torch.equal(_host(mask_kcat(x, masks)).float().reshape(r, -1), full)
    n0, d0, d1, n_out = 4, 10, 20, 7
    sel = torch.cat([torch.arange(d0 * 32, (d0 + n0) * 32), torch.arange(d1 * 32, (d1 + n_out - n0) * 32)])
    got = _host(mask_kcat(x, masks, rows=(n0, d0, d1, n_out))).float().reshape(n_out * 32, -1)
    assert torch.equal(got, full[sel])

    dst_h, src_h = torch.randn(r, c, generator=gen).bfloat16(), torch.randn(n_out * 32, c, generator=gen).bfloat16()
    dst = _rep(mesh_device, dst_h)
    patch_rows(dst, _rep(mesh_device, src_h), n0, d0, d1)
    expected = dst_h.clone()
    expected[sel] = src_h
    assert torch.equal(_host(dst).reshape(r, c), expected)

    heads, da = 3, 256
    a_h = torch.randn(1, heads, r, da, generator=gen).bfloat16()
    b_h, c_h = torch.randn(r, c, generator=gen).bfloat16(), torch.randn(r, c, generator=gen).bfloat16()
    got = _host(moe_kcat(_rep(mesh_device, a_h), _rep(mesh_device, b_h), _rep(mesh_device, c_h), masks))
    expected = torch.cat([a_h[0].permute(1, 0, 2).reshape(r, -1).float(), b_h.float()]
                         + [c_h.float() * mk for mk in masks_h], dim=-1)  # fmt: skip
    assert torch.equal(got.float().reshape(r, -1), expected)

    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    for width, out in ((tm.HIDDEN, 2 * 1280), (768, tm.HIDDEN)):
        lin = lm.MagiLinear(width, out, layout=layout, mode="replicated", num_modality=3)
        lin.load_torch_state_dict({"weight": torch.randn(3 * out, width, generator=gen) / math.sqrt(width)})
        xd = tok.to_device(torch.randn(tok.n, width, generator=gen).bfloat16())
        assert lin.uses_kcat(tok.masks)
        got = lin(xd, tok.masks)
        xc = ttnn.concat([ttnn.multiply(xd, mb) for mb in tok.masks.bf16], dim=-1)
        same = lm.matmul(xc, lin.kcat_weight(), compute=lin.compute, dtype=ttnn.bfloat16)
        assert torch.equal(tok.to_host(got), tok.to_host(same))  # values (the sign of zeros may differ)
        selected = lin(xd, lm.ModalityMasks(list(tok.masks)))  # no bf16 masks: per-modality outputs selected
        assert_quality(tok.to_host(selected), tok.to_host(got), **BF16)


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
    """The fused layer kernels vs the ttnn chains they replace, bitwise: swiglu7 (also vs torch), the attention gate
    (full, per-head expanded, per-segment), q / k norm + RoPE (also with the head split and two segments), the
    PreAdapter tail; the router tail after top-k vs torch at the fp32 bars."""
    gen = torch.Generator().manual_seed(36)
    dev = lambda a, dtype=ttnn.bfloat16: _rep(mesh_device, a, dtype)  # noqa: E731
    sig = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)

    for width in (640, 4096):  # shared expert, dense MLP (per device)
        h_h = (torch.randn(rows, width, generator=gen) * 4).bfloat16()
        h = dev(h_h)
        got = swiglu7(h)
        _bitwise(got, _swiglu7_ttnn(h))
        expected = ref_ops.swiglu7_split(h_h[:, : width // 2], h_h[:, width // 2 :])
        assert_quality(expected, _host(got).float().reshape(rows, -1), **BF16)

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

    # router tail: 3 heads x 256 experts, top-6, scale 4.9
    scores = ttnn.sigmoid(dev(torch.randn(1, 3, rows, 256, generator=gen) * 2, ttnn.float32))
    bias = dev(torch.randn(1, 3, 1, 256, generator=gen) * 0.1, ttnn.float32)
    _, idx = ttnn.topk(ttnn.add(scores, bias), k=6, dim=-1, sorted=True)
    s_h, i_h = _host(scores).double(), _host(idx).long()[..., :6]
    mask = torch.zeros_like(s_h).scatter_(-1, i_h, 1.0)
    pr = s_h * mask
    expected = pr / pr.sum(-1, keepdim=True).clamp(min=1e-12) * 4.9
    assert_quality(expected, _host(route_weights(scores, idx, 6, 4.9)).double(), **FP32)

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


# ---------------------------------------------------------------- real checkpoint weights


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
        self.layout = _layout(mesh_device)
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
            given, _ = _run_with_routing(core, run, _device_topk(dev_layer.mlp.moe_mlp, seq.n)[:, rs.perm])
            assert_quality(given.float(), out, **ATTN)
            ref_out, _ = _run_with_routing(core, run)
            self.P._magi2_moe_registry.pop(core._moe_key, None)
        else:
            ref_out = run()
            assert_quality(ref_out.float(), out, **ATTN)
        return ref_out.bfloat16(), dev_layer


@GALAXY
@pytest.mark.timeout(3600)
def test_preview_real_weights(mesh_device):
    """The preview checkpoint (MAGI2_CKPT) at the test size, one denoising step at t = 999 with random text features:
    the RoPE table and first layer input (PreAdapter + time channels), layers 0, 2 and 39 each fed the reference's
    input, and the PostAdapter."""
    real = _RealModel(mesh_device)
    model, P = real.model, real.P
    gen = torch.Generator().manual_seed(90)
    seq = model.sequence(PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT)
    rs = RefSequence(P, PREVIEW_VIDEO, PREVIEW_AUDIO, PREVIEW_TEXT)
    assert torch.equal(seq.coords, rs.coords)
    video, audio = torch.randn(seq.n_video, 48, generator=gen), torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    text, t = torch.randn(PREVIEW_TEXT, 5120, generator=gen), 999.0
    h_ref, rope_ref = rs.embed(real.ref_pre, video, audio, text, t)
    assert_quality(rope_ref, lm.fourier_rope_table(seq.coords, tm.HEAD_DIM, model.rope_bands), **FP32)
    h_dev = seq.to_host(model.embed(seq, seq.rows(model._noisy_rows(seq, video, audio)), model.prepare_text(seq, text),
                                    t))  # fmt: skip
    assert_quality(h_ref, h_dev, **FP32)

    s_ref = h_ref.bfloat16()
    for i in REAL_LAYERS:
        s_ref, _ = real.check_layer(i, seq, rs, rope_ref, s_ref)
    expected = rs.post(real.ref_post, s_ref)
    out = seq.to_host(model.post_adapter(seq.rows(s_ref, dtype=ttnn.bfloat16), seq.masks))
    assert_quality(expected[0], out[rs.video_idx, :48], **FP32)
    assert_quality(expected[1], out[rs.audio_idx, :64], **FP32)


@GALAXY
@FULL_SIZE
@pytest.mark.timeout(7200)
def test_preview_real_step(mesh_device):
    """One full denoising step of the preview checkpoint (all 40 layers) at the pipeline test's geometry (1 s at
    896x512), seed-42 noise at the first timestep of the 100-step schedule, random text features: every layer fed the
    reference's input (MoE: the device's expert choice), and the velocity of the device's own chain vs the
    reference's."""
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
    assert_quality(expected[0], out[rs.video_idx, :48], **ATTN)
    assert_quality(expected[1], out[rs.audio_idx, :64], **ATTN)
