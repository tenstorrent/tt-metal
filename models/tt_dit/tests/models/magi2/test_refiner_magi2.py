# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT parts on a 4x8 Blackhole Galaxy (sequence-parallel 8 on axis 1, tensor-parallel 4 on axis 0)
against torch: the window attention against dense attention over each window's keys, the attention / MLP / one layer
against the model's own torch modules on CPU (`reference_shim_magi2.py` imports SandAI-org/MAGI-2-preview @ f68a0f9;
set MAGI2_CODE to that clone), and the refiner's kernels.

Test size: latent (16, 16, 24) = 6,144 video tokens in 48 windows of 8x4x4 (radius 2) + 100 text tokens. Weights are
seeded random at trained-model scale, attention inputs "structured" (k projection = q projection + 15 % noise: peaked
attention as in a trained model). Bars: bf16 modules PCC >= 0.9999, RMSE/std <= 1 %; modules containing attention
the lowered PCC >= 0.9998, RMSE/std <= 2 % (ttnn SDPA's bf16 floor on these inputs: 1.5-1.8 %).
MAGI2_FULL_SIZE=1 adds the window attention at the production size (1920x1088, 10 s).
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref
from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as tr
from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout, hifi4, sdpa_setup, swiglu7_halves
from models.tt_dit.models.transformers.magi2.refiner_rows import interleave_pairs
from models.tt_dit.models.transformers.magi2.rf_kernels import add_sumsq, side_merge
from models.tt_dit.models.transformers.magi2.window_attention_magi2 import (
    BLOCK,
    RefinerWindowLayout,
    refiner_window_attention,
)
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.common import BF16_PCC, BF16_RMSE, FLOOR_PCC, FLOOR_RMSE, check
from models.tt_dit.utils import tensor
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
FULL_SIZE = pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="full size: MAGI2_FULL_SIZE=1")
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
ATTN_PCC, ATTN_RMSE = FLOOR_PCC, FLOOR_RMSE
LATENT, N_TEXT = (16, 16, 24), 100
HEAD_DIM = tr.HEAD_DIM


def _layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _structured_hidden(n: int, width: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3) -> torch.Tensor:
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    return z @ torch.randn(rank, width, generator=gen) + noise * torch.randn(n, width, generator=gen)


def _tie_k_to_q(linear_qkv: torch.nn.Module, num_modality: int, gen, noise: float = 0.15) -> None:
    """k projection := q projection (kv head j <- q head j * group) plus noise, the group's other q heads the same
    q head plus their own noise: every head attends peakedly."""
    hq, hkv, d = tr.Q_HEADS, tr.KV_HEADS, HEAD_DIM
    with torch.no_grad():
        w = linear_qkv.weight.view(num_modality, (hq + 2 * hkv) * d, -1)
        group = hq // hkv
        noisy = lambda src: (src + noise * src.std() * torch.randn(src.shape, generator=gen)).to(w.dtype)  # noqa
        for j in range(hkv):
            src = w[:, j * group * d : (j * group + 1) * d].float()
            w[:, hq * d + j * d : hq * d + (j + 1) * d] = noisy(src)
            for i in range(1, group):
                w[:, (j * group + i) * d : (j * group + i + 1) * d] = noisy(src)


def _attention_inputs(kind: str, hq: int, hkv: int, n: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3):
    """q [hq, n, D], k / v [hkv, n, D] bf16 (q head i reads kv head i // (hq / hkv))."""
    if kind == "random":
        return tuple(torch.randn(h, n, HEAD_DIM, generator=gen).bfloat16() for h in (hq, hkv, hkv))
    rms = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    qs, ks, vs = [], [], []
    for _ in range(hkv):
        base = z @ torch.randn(rank, HEAD_DIM, generator=gen)
        ks.append(rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)))
        vs.append(z @ torch.randn(rank, HEAD_DIM, generator=gen) + 0.5 * torch.randn(n, HEAD_DIM, generator=gen))
        qs += [rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)) for _ in range(hq // hkv)]
    return tuple(torch.stack(t).bfloat16() for t in (qs, ks, vs))


def _replicated(mesh_device, t: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip


def _device0(t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


# ---------------------------------------------------------------- window attention


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("inputs", ["structured", "random"])
@pytest.mark.parametrize(
    ("latent", "n_text"),
    [
        pytest.param(LATENT, N_TEXT, id="test-size"),
        pytest.param((63, 68, 120), 512, id="1088x1920", marks=FULL_SIZE),
    ],
)
def test_window_attention(mesh_device, latent, n_text, inputs):
    """The refiner's window attention (GQA 8 q : 2 kv heads per device, as the model's 32:8 over TP 4; the text
    queries as side queries) vs dense attention over each window's key set, on sampled windows (corners, edges,
    random) and every text query. Run twice: the second call (the other pair of gather buffers, the side buffer
    reused) must give the same output."""
    hq, hkv = tr.Q_HEADS // 4, tr.KV_HEADS // 4
    sp = tuple(mesh_device.shape)[SP_AXIS]
    scale = HEAD_DIM**-0.5
    name = f"{latent}+{n_text},{inputs}"
    geometry = ref.RefinerWindowGeometry(latent, tr.BLOCK_SIZES, tr.RADIUS, n_text)
    layout = RefinerWindowLayout(geometry, sp, parts=4)
    logger.info(f"{geometry.n_video} video + {n_text} text tokens, {geometry.n_windows} windows {geometry.grid}, "
                f"{layout.rows_per_shard} rows per device, text blocks {layout.side_local} on shard {layout.side_shard}")  # fmt: skip
    gen = torch.Generator().manual_seed(5)
    q, k, v = _attention_inputs(inputs, hq, hkv, geometry.n_tokens, gen)
    axes = [SP_AXIS, None, None, None]
    tq, tk, tv = (tensor.from_torch(layout.to_rows(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    routing = layout.upload(mesh_device, hq, SP_AXIS)
    program_config, compute, offset = sdpa_setup(mesh_device, q_chunk=BLOCK, k_chunk=tr.K_CHUNK, reserve="column",
                                                 worker=tr.WORKER_GRID)  # fmt: skip
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)

    def run():
        out = refiner_window_attention(tq, tk, tv, routing, ccl_manager=ccl_manager, sp_axis=SP_AXIS,
                                       program_config=program_config, compute_kernel_config=compute,
                                       ccl_core_grid_offset=offset)  # fmt: skip
        return layout.from_rows(tensor.to_torch(out, mesh_axes=axes).float())

    out, again = run(), run()
    assert torch.equal(out, again), "a second call gave another output"

    nw = geometry.n_windows
    edges = {0, nw - 1, geometry.grid[2] - 1, nw // 2, nw - geometry.grid[2]}
    windows = sorted(edges | set(torch.randint(0, nw, (min(48, nw),), generator=gen).tolist()))
    rows, expected = ref.refiner_window_attention(q, k, v, geometry, windows, True, scale)
    is_text = rows >= geometry.n_video
    for label, sel in (("video rows", ~is_text), ("text rows", is_text)):
        check(f"refiner_window_attention[{name}] {label}", out[:, rows[sel]], expected[:, sel], pcc=BF16_PCC,
              rmse=BF16_RMSE, asserted=False)  # fmt: skip
    check(f"refiner_window_attention[{name}]", out[:, rows], expected, pcc=ATTN_PCC, rmse=ATTN_RMSE,
          asserted=inputs == "structured", windows=len(windows), sp=sp, lowered=True)  # fmt: skip


def test_window_layout():
    """Host-side: every token on exactly one row, text blocks on one shard at the same local block of each TP part,
    and the mask: a window block keeps its neighbour windows and the text blocks; side rows keep their shard's blocks.
    """
    sp, parts = 8, 4
    for latent, n_text in ((LATENT, N_TEXT), (LATENT, 429), ((8, 16, 24), 18)):
        g = ref.RefinerWindowGeometry(latent, tr.BLOCK_SIZES, tr.RADIUS, n_text)
        lay = RefinerWindowLayout(g, sp, parts=parts)
        tor = lay.token_of_row
        assert torch.equal(tor[tor >= 0].sort().values, torch.arange(g.n_tokens))
        m = lay.bps // parts
        assert len(lay.side_local) == math.ceil(n_text / BLOCK)
        assert {b % m for b in lay.side_local} <= set(lay.tail_local)
        blocks = tor.view(sp * lay.bps, BLOCK)[:, 0]
        win_of_token = torch.full((g.n_tokens,), -1)
        for w in range(g.n_windows):
            win_of_token[int(g.block_start[w]) : int(g.block_end[w])] = w
        col = lambda b: (b // lay.bps) * lay.nb_pad + b % lay.bps  # noqa: E731
        for b in range(sp * lay.bps):
            t = int(blocks[b])
            if t < 0 or t >= g.n_video:
                continue
            row = lay.mask[b // lay.bps, 0, b % lay.bps]
            want = set()
            nbrs = set(g.neighbours(int(win_of_token[t])))
            for c in range(sp * lay.bps):
                tc = int(blocks[c])
                if tc >= 0 and (tc >= g.n_video or int(win_of_token[tc]) in nbrs):
                    want.add(col(c))
            assert set(torch.nonzero(row).squeeze(1).tolist()) == want, b
        for s in range(sp):
            own = {col(c) for c in range(s * lay.bps, (s + 1) * lay.bps) if int(blocks[c]) >= 0}
            for j in range(len(lay.side_local)):
                assert set(torch.nonzero(lay.mask[s, 0, lay.bps + j]).squeeze(1).tolist()) == own


# ---------------------------------------------------------------- attention / MLP / layer vs the torch modules


class Reference:
    """The test-size refiner sequence on device (`RefinerSequence`) and the reference's call convention."""

    def __init__(self, layout: MeshLayout):
        P, R = shim.load()
        self.seq = tr.RefinerSequence(layout, LATENT, N_TEXT)
        g = self.seq.geometry
        shim.WindowMask.geometry = g
        video_coords = P.get_coords(LATENT, LATENT)[g.video_order()]
        assert torch.equal(self.seq.coords[: g.n_video], video_coords.float())
        self.n = g.n_tokens
        self.rope = R.ElementWiseFourierEmbed(HEAD_DIM, in_pixels=False, learnable=False)(self.seq.coords)
        self.dispatcher = R.ModalityDispatcher(torch.tensor([0] * g.n_video + [2] * N_TEXT), 3)

    def __call__(self, module, x: torch.Tensor) -> torch.Tensor:
        """The reference module on hidden states in the dispatcher's permuted order (as `Transformer.forward`), in
        token order."""
        d = self.dispatcher
        with torch.no_grad():
            if module.__class__.__name__ == "MLP":
                y = module(x[d.permute_mapping], d)
            else:
                varlen = SimpleNamespace(cu_seqlens_q=torch.tensor([0, self.n]), cu_seqlens_k=torch.tensor([0, self.n]),
                                         max_seqlen_q=self.n, max_seqlen_k=self.n)  # fmt: skip
                handler = SimpleNamespace(q_ranges=None, k_ranges=None, attn_type_map=None, max_seqlen_q=self.n)
                y = module(x[d.permute_mapping], self.rope, d.permute_mapping, d.inv_permute_mapping, varlen, handler,
                           d, [self.n])  # fmt: skip
        return y[d.inv_permute_mapping].float()


def _layers(mesh_device, layer_idx: int, seed: int):
    _, R = shim.load()
    gen = torch.Generator().manual_seed(seed)
    nm = 3 if layer_idx in tr.MM_LAYERS else 1
    torch_layer = R.TransformerLayer(shim.refiner_config(), layer_idx).eval()
    shim.randomize_(torch_layer, gen)
    _tie_k_to_q(torch_layer.attention.linear_qkv, nm, gen)
    layout = _layout(mesh_device)
    layer = tr.RefinerLayer(layout, layer_idx)
    layer.load_torch_state_dict(torch_layer.state_dict())
    return torch_layer, layer, Reference(layout), gen


@GALAXY
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
def test_refiner_attention(mesh_device, layer_idx):
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 60 + layer_idx)
    x = _structured_hidden(rf.n, tr.HIDDEN, gen)  # fp32 residual (layers >= 1)
    expected = rf(torch_layer.attention, x)
    out = rf.seq.download(layer.attention_out(rf.seq.upload(x), None, rf.seq))
    nv = rf.seq.n_video
    for label, rows in (("video rows", slice(0, nv)), ("text rows", slice(nv, rf.n))):
        check(f"refiner_attention[{layer_idx}] {label}", out[rows], expected[rows], pcc=ATTN_PCC, rmse=ATTN_RMSE,
              asserted=False)  # fmt: skip
    check(f"refiner_attention[{layer_idx}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, tokens=rf.n, lowered=True)


@GALAXY
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer_idx", [pytest.param(1, id="mm"), pytest.param(2, id="single")])
def test_refiner_mlp(mesh_device, layer_idx):
    """swiglu7 MLP, intermediate 10920: multi-modality layers by modality products, single-modality layers with the
    fused swiglu matmul."""
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 70 + layer_idx)
    x = torch.randn(rf.n, tr.HIDDEN, generator=gen)
    expected = rf(torch_layer.mlp, x)
    out = rf.seq.download(layer.mlp_out(rf.seq.upload(x), None, rf.seq))
    # the fused swiglu keeps gate / up in fp32 where the bf16 reference rounds them: measured 1.04 % vs 0.95 %
    rmse = BF16_RMSE if layer_idx in tr.MM_LAYERS else 0.0125
    check(f"refiner_mlp[{layer_idx}]", out, expected, pcc=BF16_PCC, rmse=rmse, tokens=rf.n)


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-bf16-in"), pytest.param(2, id="single-fp32-in")])
def test_refiner_layer(mesh_device, layer_idx):
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 80 + layer_idx)
    x = _structured_hidden(rf.n, tr.HIDDEN, gen)
    in_dtype = ttnn.bfloat16 if layer_idx == 0 else ttnn.float32
    if layer_idx == 0:
        x = x.bfloat16()
    expected = rf(torch_layer, x)
    y, ss = layer(rf.seq.upload(x.float(), in_dtype), None, rf.seq)
    ttnn.deallocate(ss)
    out = rf.seq.download(y)
    check(f"refiner_layer_update[{layer_idx}]", out - x.float(), expected - x.float(), pcc=ATTN_PCC, rmse=ATTN_RMSE,
          asserted=False, tokens=rf.n)  # fmt: skip
    check(f"refiner_layer[{layer_idx}]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, tokens=rf.n, lowered=True)


# ---------------------------------------------------------------- kernels


@GALAXY
@pytest.mark.timeout(600)
@pytest.mark.parametrize("ts", [128, 512])
def test_side_merge(mesh_device, ts):
    """rf_kernels.side_merge vs the fp64 merge, with partials that keep no key (max 0, sum 0) on one device."""
    sp, H, D = 8, 8, HEAD_DIM
    scale = D**-0.5
    gen = torch.Generator().manual_seed(66)
    O = torch.randn(sp, H, ts, D, generator=gen).bfloat16()
    m = (torch.randn(sp, H, ts, generator=gen) * 20).bfloat16()
    l = (torch.rand(sp, H, ts, generator=gen) * 500 + 1).bfloat16()
    l[3, :, : ts // 4] = 0
    m[3, :, : ts // 4] = 0
    st = torch.zeros(sp, H, ts, 64, dtype=torch.bfloat16)
    st[..., 0] = m
    st[..., 32] = l
    g = _replicated(mesh_device, torch.cat([O, st], dim=-1).reshape(1, sp * H, ts, D + 64))
    md, ld = m.double(), l.double()
    mg = torch.where(ld > 0, md, md - 1e30)
    w = ld * torch.exp(scale * (mg - mg.max(dim=0, keepdim=True).values))
    expected = (O.double() * w[..., None]).sum(0) / w.sum(0)[..., None]
    out = _device0(side_merge(g, H, scale))[0]
    assert torch.isfinite(out).all()
    check(f"side_merge[{ts}]", out, expected, pcc=0.99999, rmse=0.005)
    assert (out - expected).abs().max() <= expected.abs().max() / 128


@GALAXY
@pytest.mark.timeout(600)
def test_add_sumsq(mesh_device):
    """rf_kernels.add_sumsq: h = x + d exactly in fp32, ss = sum of h^2 per row (fp32 sums vs fp64)."""
    gen = torch.Generator().manual_seed(45)
    rows, c = 2048, tr.HIDDEN
    x = torch.randn(1, 1, rows, c, generator=gen) * 3
    d = torch.randn(1, 1, rows, c, generator=gen).bfloat16()
    h, ss = add_sumsq(_replicated(mesh_device, x, ttnn.float32), _replicated(mesh_device, d))
    want = x.float() + d.float()
    assert torch.equal(_device0(h).float(), want)
    expected = want.double().pow(2).sum(-1)
    got = _device0(ss)[..., 0]
    assert ((got - expected).abs() / expected).max() < 1e-4


@GALAXY
@pytest.mark.timeout(600)
@pytest.mark.parametrize("rows,n", [(1024, 11008), (256, 1024)])
def test_up_gate_swiglu(mesh_device, rows, n):
    """The MLP's up / gate linear with the clamped swiglu fused (minimal_matmul fuse_swiglu + swiglu_oai) on the
    tile-pair-interleaved weight, vs fp64 torch and vs the matmul + swiglu7 path. The fused op does not round gate /
    up to bf16 before the activation: within a bf16 ulp of the largest value of the unfused path."""
    k = tr.HIDDEN
    gen = torch.Generator().manual_seed(67)
    x = torch.randn(1, 1, rows, k, generator=gen).bfloat16()
    w = (torch.randn(1, 1, k, 2 * n, generator=gen) * (6.0 / k**0.5)).bfloat16()  # outputs well past the +-7 clamps
    xd, wd = _replicated(mesh_device, x), _replicated(mesh_device, w)
    comp = hifi4(mesh_device)
    wil = interleave_pairs(wd)
    nt = n // 32
    assert torch.equal(_device0(wil)[0, 0], w.double()[0, 0].view(k, 2, nt, 32).permute(0, 2, 1, 3).reshape(k, 2 * n))
    config = ttnn.MinimalMatmulConfig(M_block_size=8, K_block_size=8, N_block_size=8, subblock_h=2, subblock_w=2,
                                      compute_with_storage_grid_size=ttnn.CoreCoord(12, 10))  # fmt: skip
    fused = ttnn.experimental.minimal_matmul(input_tensor=xd, weight_tensor=wil, config=config,
                                             compute_kernel_config=comp, dtype=ttnn.bfloat16, fuse_swiglu=True,
                                             swiglu_oai=True)  # fmt: skip
    unfused = swiglu7_halves(ttnn.matmul(xd, wd, dtype=ttnn.bfloat16, compute_kernel_config=comp))
    y = x.double()[0, 0] @ w.double()[0, 0]
    gt = y[:, :n].clamp(max=7.0)
    expected = gt * torch.sigmoid(1.702 * gt) * (y[:, n:].clamp(-7.0, 7.0) + 1)
    f, u = _device0(fused)[0, 0], _device0(unfused)[0, 0]
    assert torch.isfinite(f).all()
    check(f"up_gate_swiglu[{rows}x{n}] fused", f, expected, pcc=0.99999, rmse=BF16_RMSE)
    check(f"up_gate_swiglu[{rows}x{n}] unfused", u, expected, pcc=0.99999, rmse=BF16_RMSE, asserted=False)
    # the unfused path rounds gate / up to bf16 before the activation: within two bf16 ulps of the largest value
    assert (f - u).abs().max() <= u.abs().max() / 64
