# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT parts on a 4x8 Blackhole Galaxy vs torch (MAGI2_CODE = the reference clone).

Attention inputs are structured (k projection = q projection + 15 % noise) so attention is peaked as in a trained
model. MAGI2_FULL_SIZE=1 adds the window attention at the production size.
"""

from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref
from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as tr
from models.tt_dit.models.transformers.magi2.eltwise_kernel import mask_kcat, norm_apply, row_sumsq
from models.tt_dit.models.transformers.magi2.layer_kernels import gate_mul_gseg, qkv_heads_norm_rope, swiglu7
from models.tt_dit.models.transformers.magi2.layers_magi2 import (
    MeshLayout,
    MultiModalityRMSNorm,
    matmul,
    reduce_scatter,
    sdpa_setup,
)
from models.tt_dit.models.transformers.magi2.rf_kernels import add_norm, add_sumsq, side_merge, sum_parts
from models.tt_dit.models.transformers.magi2.window_attention_magi2 import (
    BLOCK,
    MAX_K_PIECES,
    refiner_window_attention,
    window_k_chunk,
)
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.common import (
    BF16_PCC,
    BF16_RMSE,
    FLOOR_PCC,
    FLOOR_RMSE,
    FULL_SIZE,
    GALAXY,
    HEAD_DIM,
    NUM_LINKS,
    SP_AXIS,
    attention_inputs,
    check,
    device0,
    mesh_layout,
    replicated,
    structured_hidden,
    tie_k_to_q,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality

LATENT, N_TEXT = (16, 16, 24), 100


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("inputs", ["structured", "random"])
@pytest.mark.parametrize(
    ("latent", "n_text"),
    [
        pytest.param(LATENT, N_TEXT, id="test-size"),
        pytest.param((63, 68, 120), 512, id="1088x1920", marks=FULL_SIZE),
        # a prompt past 2,048 tokens (the reference repo's sample 1 with the image hint): 260 K pieces per shard
        pytest.param((63, 68, 120), 2525, id="1088x1920-text2525", marks=FULL_SIZE),
    ],
)
def test_window_attention(mesh_device, latent, n_text, inputs):
    """Run twice: the second call (the other gather buffers, the side buffer reused) must match."""
    hq, hkv = tr.Q_HEADS // 4, tr.KV_HEADS // 4
    sp = tuple(mesh_device.shape)[SP_AXIS]
    scale = HEAD_DIM**-0.5
    name = f"{latent}+{n_text},{inputs}"
    geometry = ref.RefinerWindowGeometry(latent, tr.BLOCK_SIZES, tr.RADIUS, n_text)
    layout = tr.window_layout(geometry, sp, 4)
    k_chunk = window_k_chunk(layout.rows_per_shard, tr.K_CHUNK)
    logger.info(f"{geometry.n_video} video + {n_text} text tokens, {geometry.n_windows} windows {geometry.grid}, "
                f"{layout.rows_per_shard} rows per device (K chunk {k_chunk}), text blocks {layout.side_local} on "
                f"shard {layout.side_shard}")  # fmt: skip
    gen = torch.Generator().manual_seed(5)
    q, k, v = attention_inputs(inputs, hq, hkv, geometry.n_tokens, gen)
    axes = [SP_AXIS, None, None, None]
    tq, tk, tv = (tensor.from_torch(layout.to_rows(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    routing = layout.upload(mesh_device, hq, SP_AXIS)
    program_config, compute, offset = sdpa_setup(mesh_device, q_chunk=BLOCK, k_chunk=k_chunk, reserve="column",
                                                 worker=tr.WORKER_GRID)  # fmt: skip
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)

    def run():
        out = refiner_window_attention(tq, tk, tv, routing, ccl_manager=ccl_manager, sp_axis=SP_AXIS,
                                       program_config=program_config, compute_kernel_config=compute,
                                       ccl_core_grid_offset=offset)  # fmt: skip
        return layout.from_rows(tensor.to_torch(out, mesh_axes=axes).float())

    t0 = time.time()
    out = run()
    ttnn.synchronize_device(mesh_device)
    t1 = time.time()
    again = run()
    ttnn.synchronize_device(mesh_device)
    logger.info(f"window attention {name}: {t1 - t0:.4f} s first, {time.time() - t1:.4f} s second (host clock)")
    assert torch.equal(out, again), "a second call gave another output"

    nw = geometry.n_windows
    edges = {0, nw - 1, geometry.grid[2] - 1, nw // 2, nw - geometry.grid[2]}
    windows = sorted(edges | set(torch.randint(0, nw, (min(48, nw),), generator=gen).tolist()))
    rows, expected = ref.refiner_window_attention(q, k, v, geometry, windows, True, scale)
    is_text = rows >= geometry.n_video
    for label, sel in (("video rows", ~is_text), ("text rows", is_text)):
        check(f"refiner_window_attention[{name}] {label}", out[:, rows[sel]], expected[:, sel], pcc=BF16_PCC,
              rmse=BF16_RMSE, asserted=False)  # fmt: skip
    check(f"refiner_window_attention[{name}]", out[:, rows], expected, pcc=FLOOR_PCC, rmse=FLOOR_RMSE,
          asserted=inputs == "structured", windows=len(windows), sp=sp, lowered=True)  # fmt: skip


def test_window_k_chunk():
    """Full size: 256-row K chunks at every prompt length (past 2,048 text tokens a shard takes 260 pieces)."""
    for n_text, k_chunk in ((429, 256), (2029, 256), (2048, 256), (2049, 256), (2525, 256), (7000, 256)):
        g = ref.RefinerWindowGeometry((63, 68, 120), tr.BLOCK_SIZES, tr.RADIUS, n_text)
        lay = tr.window_layout(g, 8, 4, text_blocks=-(-tr.text_slots(n_text) // BLOCK))
        got = window_k_chunk(lay.rows_per_shard, tr.K_CHUNK)
        assert got == k_chunk and lay.rows_per_shard // got <= MAX_K_PIECES, (n_text, lay.rows_per_shard, got)


def test_window_layout():
    sp, parts = 8, 4
    for latent, n_text in ((LATENT, N_TEXT), (LATENT, 429), ((8, 16, 24), 18)):
        g = ref.RefinerWindowGeometry(latent, tr.BLOCK_SIZES, tr.RADIUS, n_text)
        lay = tr.window_layout(g, sp, parts)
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
    tie_k_to_q(torch_layer.attention.linear_qkv, nm, tr.Q_HEADS, tr.KV_HEADS, gen)
    layout = mesh_layout(mesh_device)
    layer = tr.RefinerLayer(layout, layer_idx)
    layer.load_torch_state_dict(torch_layer.state_dict())
    return torch_layer, layer, Reference(layout), gen


def _bitwise(a, b) -> None:
    """Device 0's shards of a and b (tensors or equal-length tuples) bit-identical."""
    pairs = list(zip(a, b)) if isinstance(a, (tuple, list)) else [(a, b)]
    for i, (x, y) in enumerate(pairs):
        x, y = device0(x).contiguous(), device0(y).contiguous()
        assert list(x.shape) == list(y.shape) and x.dtype == y.dtype, (i, x.shape, y.shape, x.dtype, y.dtype)
        view = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
        assert int((x.view(view) != y.view(view)).sum()) == 0, f"output {i} differs"


def _whole(t):
    """A sublayer's output as one tensor (one-modality layers give their row parts)."""
    return tr._cat_rows(t) if isinstance(t, list) else t


@GALAXY
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm"), pytest.param(2, id="single")])
def test_refiner_attention(mesh_device, layer_idx):
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 60 + layer_idx)
    x = structured_hidden(rf.n, tr.HIDDEN, gen)  # fp32 residual (layers >= 1)
    expected = rf(torch_layer.attention, x)
    out = rf.seq.download(_whole(layer.attention_out(rf.seq.upload(x), None, rf.seq)))
    nv = rf.seq.n_video
    for label, rows in (("video rows", slice(0, nv)), ("text rows", slice(nv, rf.n))):
        check(f"refiner_attention[{layer_idx}] {label}", out[rows], expected[rows], pcc=FLOOR_PCC, rmse=FLOOR_RMSE,
              asserted=False)  # fmt: skip
    check(f"refiner_attention[{layer_idx}]", out, expected, pcc=FLOOR_PCC, rmse=FLOOR_RMSE, tokens=rf.n, lowered=True)


@GALAXY
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("layer_idx", [pytest.param(1, id="mm"), pytest.param(2, id="single")])
def test_refiner_mlp(mesh_device, layer_idx):
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 70 + layer_idx)
    x = torch.randn(rf.n, tr.HIDDEN, generator=gen)
    expected = rf(torch_layer.mlp, x)
    out = rf.seq.download(_whole(layer.mlp_out(rf.seq.upload(x), None, rf.seq)))
    check(f"refiner_mlp[{layer_idx}]", out, expected, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=rf.n)


@GALAXY
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("layer_idx", [pytest.param(0, id="mm-bf16-in"), pytest.param(2, id="single-fp32-in")])
def test_refiner_layer(mesh_device, layer_idx):
    torch_layer, layer, rf, gen = _layers(mesh_device, layer_idx, 80 + layer_idx)
    x = structured_hidden(rf.n, tr.HIDDEN, gen)
    in_dtype = ttnn.bfloat16 if layer_idx == 0 else ttnn.float32
    if layer_idx == 0:
        x = x.bfloat16()
    expected = rf(torch_layer, x)
    y, ss = layer(rf.seq.upload(x.float(), in_dtype), None, rf.seq)
    ttnn.deallocate(ss)
    out = rf.seq.download(y)
    check(f"refiner_layer_update[{layer_idx}]", out - x.float(), expected - x.float(), pcc=FLOOR_PCC, rmse=FLOOR_RMSE,
          asserted=False, tokens=rf.n)  # fmt: skip
    check(f"refiner_layer[{layer_idx}]", out, expected, pcc=FLOOR_PCC, rmse=FLOOR_RMSE, tokens=rf.n, lowered=True)


@GALAXY
@pytest.mark.timeout(600)
@pytest.mark.parametrize("ts", [128, 512])
def test_side_merge(mesh_device, ts):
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
    g = replicated(mesh_device, torch.cat([O, st], dim=-1).reshape(1, sp * H, ts, D + 64))
    md, ld = m.double(), l.double()
    mg = torch.where(ld > 0, md, md - 1e30)
    w = ld * torch.exp(scale * (mg - mg.max(dim=0, keepdim=True).values))
    expected = (O.double() * w[..., None]).sum(0) / w.sum(0)[..., None]
    out = device0(side_merge(g, H, scale)).double()[0]
    assert torch.isfinite(out).all()
    check(f"side_merge[{ts}]", out, expected, pcc=0.99999, rmse=0.005)
    assert (out - expected).abs().max() <= expected.abs().max() / 128


@GALAXY
@pytest.mark.timeout(600)
def test_add_sumsq(mesh_device):
    gen = torch.Generator().manual_seed(45)
    rows, c = 2048, tr.HIDDEN
    x = torch.randn(1, 1, rows, c, generator=gen) * 3
    d = torch.randn(1, 1, rows, c, generator=gen).bfloat16()
    h, ss = add_sumsq(replicated(mesh_device, x, ttnn.float32), replicated(mesh_device, d))
    want = x.float() + d.float()
    assert torch.equal(device0(h).float(), want)
    expected = want.double().pow(2).sum(-1)
    got = device0(ss).double()[..., 0]
    assert ((got - expected).abs() / expected).max() < 1e-4


@GALAXY
@pytest.mark.timeout(600)
def test_row_parts(mesh_device):
    """The kernels' row parts (eltwise_kernel.split_pages) against the same kernels on whole tensors: bit-identical."""
    gen = torch.Generator().manual_seed(47)
    rows, c, d, hq, hk = 2048, 1024, 128, 8, 2
    dev = lambda a, dtype=ttnn.bfloat16: replicated(mesh_device, a, dtype)  # noqa: E731
    halves = lambda t: [ttnn.slice(t, [0, 0, a, 0], [1, 1, a + rows // 2, t.shape[-1]]) for a in (0, rows // 2)]  # noqa: E731

    x = dev(torch.randn(rows, c, generator=gen) * 3, ttnn.float32)
    w = dev((1 + torch.randn(c, generator=gen) * 0.2).view(1, c).expand(32, c).contiguous(), ttnn.float32)
    ss = row_sumsq(x)
    whole = norm_apply(x, ss, w, None, inv_dim=1.0 / c, eps=1e-6)
    _bitwise(norm_apply(x, ss, w, None, inv_dim=1.0 / c, eps=1e-6, parts=2), halves(whole))

    dd = dev(torch.randn(rows, c, generator=gen))
    _bitwise(add_sumsq(x, halves(dd)), add_sumsq(x, dd))

    oh = dev(torch.randn(1, hq, rows, d, generator=gen))
    g = torch.zeros(rows, 32)
    g[:, :hq] = torch.randn(rows, hq, generator=gen) * 3
    g = dev(g)
    whole = gate_mul_gseg([oh], g, d // 32)
    _bitwise(gate_mul_gseg([oh], halves(g), d // 32, parts=2), halves(whole))
    _bitwise(gate_mul_gseg([oh], g, d // 32, parts=2), halves(whole))

    qkv = dev(torch.randn(rows, (hq + 2 * hk) * d, generator=gen) * 2)
    wq, wk = (dev((1 + torch.randn(d, generator=gen) * 0.2).view(1, d).expand(32, d).contiguous(), ttnn.float32)
              for _ in range(2))  # fmt: skip
    ang = torch.rand(rows, 48, generator=gen) * 6.28
    cos = dev(torch.cat([ang.cos(), ang.cos(), torch.ones(rows, d - 96)], dim=-1), ttnn.float32)
    sin_s = dev(torch.cat([-ang.sin(), ang.sin(), torch.zeros(rows, d - 96)], dim=-1), ttnn.float32)
    args = (hq, rows, wq, wk, cos, sin_s)
    _bitwise(qkv_heads_norm_rope(halves(qkv), *args, eps=1e-6, half=48, kv_heads=hk),
             qkv_heads_norm_rope(qkv, *args, eps=1e-6, half=48, kv_heads=hk))  # fmt: skip


@GALAXY
@pytest.mark.timeout(900)
def test_mm_row_parts(mesh_device):
    """A multi-modality layer on row parts (RefinerLayer.mm_row_parts) vs on whole tensors: bit-identical sublayer
    outputs and layer output (with its row sums of squares)."""
    _, layer, rf, gen = _layers(mesh_device, 1, 91)
    x = structured_hidden(rf.n, tr.HIDDEN, gen)
    outs = {}
    try:
        for parts in (False, True):
            layer.mm_row_parts = parts
            xd = rf.seq.upload(x)
            a = layer.attention_out(xd, None, rf.seq)
            assert isinstance(a, list) == parts
            m = layer.mlp_out(xd, None, rf.seq)
            outs[parts] = (_whole(a), _whole(m), *layer(xd, None, rf.seq))
    finally:
        layer.mm_row_parts = tr.RefinerLayer.mm_row_parts
    _bitwise(outs[True], outs[False])


def _all_devices_equal(a, b, label) -> None:
    """a and b (tensors or equal-length lists) bit-identical on every device."""
    pairs = list(zip(a, b)) if isinstance(a, (tuple, list)) else [(a, b)]
    for i, (x, y) in enumerate(pairs):
        for dev, (u, v) in enumerate(zip(ttnn.get_device_tensors(x), ttnn.get_device_tensors(y))):
            u, v = ttnn.to_torch(u).contiguous(), ttnn.to_torch(v).contiguous()
            assert list(u.shape) == list(v.shape) and u.dtype == v.dtype, (label, i, dev, u.shape, v.shape)
            view = torch.int16 if u.dtype == torch.bfloat16 else torch.int32
            bad = int((u.view(view) != v.view(view)).sum())
            assert bad == 0, f"{label}: output {i} differs on device {dev} ({bad} values)"


class _AddNormCase:
    """Random residual columns x fp32, sublayer output d bf16 (rows split over SP, columns over TP: every device's
    data differs) and a one-modality norm; the reference: add_sumsq, the TP gather and norm_apply (`tr._norm`)."""

    def __init__(self, mesh_device, rows: int, seed: int):
        self.layout = mesh_layout(mesh_device)
        gen = torch.Generator().manual_seed(seed)
        sp = self.layout.sp
        axes = [None, None, self.layout.sp_axis, self.layout.tp_axis]
        up = lambda a, dtype: tensor.from_torch(a, device=mesh_device, dtype=dtype, mesh_axes=axes)  # noqa: E731
        self.x = up(torch.randn(1, 1, sp * rows, tr.HIDDEN, generator=gen) * 3, ttnn.float32)
        self.d = up(torch.randn(1, 1, sp * rows, tr.HIDDEN, generator=gen), ttnn.bfloat16)
        self.norm = MultiModalityRMSNorm(tr.HIDDEN, num_modality=1, mesh_device=mesh_device)
        self.norm.load_torch_state_dict({"weight": torch.randn(1, tr.HIDDEN, generator=gen) * 0.2})
        h, ss = add_sumsq(self.x, self.d)
        self.want = (h, tr._norm(self.norm, h, ss, None, self.layout, parts=2))

    def run(self, d=None):
        n = self.norm
        h, xn = add_norm(self.x, self.d if d is None else d, tr._norm_weight(n, self.layout), inv_dim=1.0 / n.dim,
                         eps=n.eps, tp_axis=self.layout.tp_axis, parts=2, num_links=NUM_LINKS)  # fmt: skip
        return h, xn

    def check(self, got, label):
        _all_devices_equal([got[0], *got[1]], [self.want[0], *self.want[1]], label)
        for t in (got[0], *got[1]):
            ttnn.deallocate(t)


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize("rows", [2048, 8192, 65536], ids=["64-row-tiles", "256-row-tiles", "full-size"])
def test_add_norm(mesh_device, rows):
    """add_norm (residual add + norm with the TP sums exchanged inside the op) vs add_sumsq, the TP all-gather and
    norm_apply: bit-identical h and normed row parts on every device; d whole and as row parts."""
    case = _AddNormCase(mesh_device, rows, 101)
    case.check(case.run(), "add_norm")
    halves = [ttnn.slice(case.d, [0, 0, a, 0], [1, 1, a + rows // 2, case.d.shape[-1]]) for a in (0, rows // 2)]
    case.check(case.run(halves), "add_norm, d in row parts")


def _skew_programs(mesh_device, patterns: int, seed: int) -> list:
    """`patterns` MeshProgramDescriptors that make each device spin a different time (0 .. ~0.3 ms, a random
    permutation per pattern) on one core: the next op starts skewed across the mesh."""
    gen = torch.Generator().manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "skew_delay.cpp")
    out = []
    for _ in range(patterns):
        delays = torch.randperm(rows * cols, generator=gen).tolist()
        mpd = ttnn.MeshProgramDescriptor()
        for i in range(rows * cols):
            k = ttnn.KernelDescriptor(kernel_source=src, core_ranges=core, compile_time_args=[delays[i] * 12000],
                                      runtime_args=ttnn.RuntimeArgs(), config=ttnn.ReaderConfigDescriptor())  # fmt: skip
            coord = ttnn.MeshCoordinate(i // cols, i % cols)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        out.append(mpd)
    return out


@GALAXY
@pytest.mark.timeout(1200)
def test_add_norm_soak(mesh_device):
    """add_norm launched back to back through the program cache (two sizes interleaved, no other op between most
    launches; every other launch after a skew: each device starts it up to ~0.3 ms apart): every launch
    bit-identical to the reference (semaphore counts, receive slot reuse, rounds of peers out of step)."""
    cases = [_AddNormCase(mesh_device, 2048, 102), _AddNormCase(mesh_device, 8192, 103)]
    skews = _skew_programs(mesh_device, 4, 104)
    t0 = time.time()
    for i in range(200):
        case = cases[i % 3 == 2]
        if i % 2:
            ttnn.generic_op([case.d, case.d], skews[i % 4])
        case.check(case.run(), f"add_norm soak launch {i}")
    logger.info(f"add_norm soak: 200 launches in {time.time() - t0:.1f} s")


@GALAXY
@pytest.mark.timeout(1500)
def test_refiner_layer_add_norm(mesh_device):
    """A one-modality refiner layer with fuse_add_norm (its MLP norm and the next layer's attention norm made by the
    residual adds) vs without: bit-identical output and normed next input."""
    _, layer, rf, gen = _layers(mesh_device, 2, 92)
    nxt = tr.RefinerLayer(layer.attention.layout, 3).attention.pre_norm
    nxt.load_torch_state_dict({"weight": torch.randn(1, tr.HIDDEN, generator=gen) * 0.2})
    x = structured_hidden(rf.n, tr.HIDDEN, gen)
    res = {}
    try:
        for fuse in (False, True):
            layer.fuse_add_norm = fuse
            out, ss = layer(rf.seq.upload(x), None, rf.seq, nxt)
            assert isinstance(ss, list) == fuse
            xn = ss if fuse else tr._norm(nxt, out, ss, None, layer.attention.layout, parts=2)
            res[fuse] = [out, *xn]
    finally:
        layer.fuse_add_norm = tr.RefinerLayer.fuse_add_norm
    _all_devices_equal(res[True], res[False], "refiner layer add_norm")


@GALAXY
@pytest.mark.timeout(600)
def test_sum_parts(mesh_device):
    """sum_parts vs the slices and ttnn.add chain it replaces: bit-identical."""
    gen = torch.Generator().manual_seed(46)
    parts, rows = 4, 2048
    g = replicated(mesh_device, torch.randn(1, parts, rows, 1, generator=gen) * 100, ttnn.float32)
    want = ttnn.slice(g, [0, 0, 0, 0], [1, 1, rows, 1])
    for t in range(1, parts):
        want = ttnn.add(want, ttnn.slice(g, [0, t, 0, 0], [1, t + 1, rows, 1]))
    assert torch.equal(device0(sum_parts(g)), device0(want))


@GALAXY
@pytest.mark.timeout(600)
def test_text_block_matmul(mesh_device):
    """The multi-modality linears' text rows by the text weight block (`_col_text`, `_row_parallel`) vs the
    K-concatenated matmul over the three modalities' masked inputs: bit-identical where the two take the same K blocks,
    else within bf16."""
    layout = mesh_layout(mesh_device)
    gen = torch.Generator().manual_seed(47)
    layer = tr.RefinerLayer(layout, 0)
    att, mlp = layer.attention, layer.mlp
    text = torch.zeros(1, 1, tr.BLOCK, 1)
    text[..., :100, :] = 1  # a text block: text rows, then rows of no modality
    masks = [replicated(mesh_device, m, ttnn.float32) for m in (torch.zeros_like(text), torch.zeros_like(text), text)]
    linears = {"qkv": att.linear_qkv, "g": att.linear_g, "proj": att.linear_proj, "up_gate": mlp.up_gate_proj,
               "down": mlp.down_proj}  # fmt: skip
    for name, lin in linears.items():
        w = torch.randn(3 * lin.out_features, lin.in_features, generator=gen) * lin.in_features**-0.5
        lin.load_torch_state_dict({"weight": w})
        k = lin.in_features if lin.mode == "col" else lin.local_in
        x = replicated(mesh_device, torch.randn(1, 1, tr.BLOCK, k, generator=gen))
        kcat = matmul(mask_kcat(x, masks), lin.kcat_weight(), compute=lin.compute, dtype=ttnn.bfloat16)
        block = matmul(mask_kcat(x, [masks[tr.TEXT]]), lin.modality_weight(tr.TEXT), compute=lin.compute,
                       dtype=ttnn.bfloat16)  # fmt: skip
        a = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(kcat)])
        b = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(block)])
        logger.info(f"text block {name}: bit-identical {torch.equal(a, b)}, max diff {(a - b).abs().max():.3e}")
        assert not b[..., 100:, :].any() and not a[..., 100:, :].any(), "rows of no modality must give zeros"
        check(f"text block {name}", b, a, pcc=0.99999, rmse=0.002)


@GALAXY
@pytest.mark.timeout(600)
def test_fused_swiglu7(mesh_device):
    """The single-modality MLP's up_gate with swiglu7 fused into the all-gather matmul (GPT-OSS SwiGLU on the fp32
    products) vs the all-gather matmul then the swiglu7 kernel (on the bf16-rounded products)."""
    layout = mesh_layout(mesh_device)
    gen = torch.Generator().manual_seed(48)
    mlp = tr.RefinerLayer(layout, 2).mlp
    lin = mlp.up_gate_proj
    w = torch.randn(2 * tr.INTERMEDIATE, tr.HIDDEN, generator=gen) * 2 * tr.HIDDEN**-0.5  # products past +-7 too
    lin.load_torch_state_dict({"weight": w})
    rows = 4096
    x = tensor.from_torch(torch.randn(1, 1, rows, tr.HIDDEN, generator=gen), device=mesh_device, dtype=ttnn.bfloat16,
                          mesh_axes=[None, None, None, layout.tp_axis])  # fmt: skip
    fused = layout.ag_matmul(x, mlp.swiglu_weight(), lin.compute, swiglu_mode=ttnn.experimental.SwigluMode.Oai)
    unfused = swiglu7(layout.ag_matmul(x, lin.weight.data, lin.compute))
    a = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(unfused)])
    b = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(fused)])
    check("fused swiglu7 vs swiglu7 kernel", b, a, pcc=BF16_PCC, rmse=BF16_RMSE)


@GALAXY
@pytest.mark.timeout(600)
def test_mm_linear(mesh_device):
    """The multi-modality linears at the test size, by the video weight block on every row (the fused all-gather
    matmul / matmul + reduce-scatter) and the text blocks' rows by the text block (`_col_text`, `_row_parallel`), vs the
    K-concatenated matmul over the three modalities' masked inputs: video and text rows within bf16, rows of no
    modality in the text blocks zero (elsewhere padding rows take the video block's product, as in single-modality
    layers)."""
    layout = mesh_layout(mesh_device)
    gen = torch.Generator().manual_seed(49)
    layer = tr.RefinerLayer(layout, 0)
    seq = tr.RefinerSequence(layout, LATENT, N_TEXT)
    att, mlp = layer.attention, layer.mlp
    lins = {"qkv": att.linear_qkv, "g": att.linear_g, "proj": att.linear_proj, "up_gate": mlp.up_gate_proj,
            "down": mlp.down_proj}  # fmt: skip
    for lin in lins.values():
        w = torch.randn(3 * lin.out_features, lin.in_features, generator=gen) * lin.in_features**-0.5
        lin.load_torch_state_dict({"weight": w})
    masks = list(seq.head_masks)
    video, text = (torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(masks[m])]) > 0
                   for m in (tr.VIDEO, tr.TEXT))  # fmt: skip
    video, text = video[..., 0], text[..., 0]  # [devices, 1, rows]
    in_text_blocks = torch.zeros(video.shape[-1], dtype=torch.bool)
    for a, b in seq.text_rows:
        in_text_blocks[a:b] = True
    none = ~(video | text) & in_text_blocks

    def rows(k):
        return layout.rows(torch.randn(1, 1, seq.rows.padded_len, k, generator=gen), dtype=ttnn.bfloat16)

    def kcat(lin, x):
        return matmul(mask_kcat(x, masks), lin.kcat_weight(), compute=lin.compute, dtype=ttnn.bfloat16)

    xf = rows(tr.HIDDEN)  # all columns on every TP device
    xn = ttnn.mesh_partition(xf, 3, cluster_axis=layout.tp_axis)
    xt = tr._text_input(layout, xn, seq, gather=True)
    qkv, g = layout.ag_matmul(xn, att.qkv_gate_weight(), att.linear_qkv.compute, tr.AG_MUX_BUFFERS,
                              chunk_sizes=[att.linear_qkv.local_out, att.linear_g.local_out])  # fmt: skip
    u = layout.ag_matmul(xn, mlp.up_gate_proj.modality_weight(tr.VIDEO), mlp.up_gate_proj.compute, tr.AG_MUX_BUFFERS)
    results = {}
    for name, y in (("qkv", qkv), ("g", g), ("up_gate", u)):
        tr._col_text(lins[name], y, xt, seq)
        results[name] = (y, kcat(lins[name], xf))
    for name in ("proj", "down"):
        lin = lins[name]
        x = rows(lin.local_in)
        want = reduce_scatter(layout.ccl_manager, kcat(lin, x), dim=3, mesh_axis=layout.tp_axis)
        results[name] = (tr._row_parallel(lin, x, seq), want)
    for name, (y, want) in results.items():
        got, exp = (torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(o)]) for o in (y, want))
        assert not got[none].any(), name
        for label, sel in (("video", video), ("text", text)):
            # the fused matmul + reduce-scatter rounds its partial sums differently: within bf16's 0.4 %
            rmse = 0.004 if name in ("proj", "down") and label == "video" else 0.002
            check(f"mm_linear {name} {label} rows", got[sel], exp[sel], pcc=0.99999, rmse=rmse)


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize(("latent", "n_text"), [(LATENT, N_TEXT), pytest.param((63, 68, 120), 766, marks=FULL_SIZE)],
                         ids=["test-size", "1088x1920"])  # fmt: skip
def test_prepare_text_text_rows(mesh_device, latent, n_text):
    """prepare_text (the text blocks' rows only) vs the whole sequence's input through the text embedder and the text
    mask: the same row-split values."""
    layout = mesh_layout(mesh_device)
    gen = torch.Generator().manual_seed(81)
    model = tr.Magi2RefinerTransformer(layout, num_layers=0)
    state = {}
    for name, c in (("video_embedder", 48), ("audio_embedder", 64), ("text_embedder", 5120)):
        state[f"pre_adapter.{name}.weight"] = torch.randn(tr.HIDDEN, c, generator=gen) / c**0.5
        state[f"pre_adapter.{name}.bias"] = 0.1 * torch.randn(tr.HIDDEN, generator=gen)
    model.load_torch_state_dict(state, strict=False)
    seq = model.sequence(latent, n_text)
    text = torch.randn(n_text, 5120, generator=gen).bfloat16()
    axes = tr.rs_axes(layout)
    got = tensor.to_torch(model.prepare_text(seq, text), mesh_axes=axes)
    x = torch.zeros(seq.n, model.pre_adapter.channels[2])
    x[seq.n_video :, :5120] = text.float()
    full = model.pre_adapter.text_embedder(tr.rs_upload(layout, seq.to_rows(x)), dtype=ttnn.float32)
    expected = tensor.to_torch(ttnn.multiply(full, seq.masks[2]), mesh_axes=axes)
    logger.info(f"refiner prepare_text text rows vs whole input: max |diff| {(got - expected).abs().max():.3g}, "
                f"bit-identical {torch.equal(got, expected)}")  # fmt: skip
    assert got.shape == expected.shape
    assert_quality(expected, got, pcc=0.99999, relative_rmse=0.005)


@GALAXY
@pytest.mark.timeout(900)
@pytest.mark.parametrize(("latent", "n_text"), [(LATENT, N_TEXT), pytest.param((63, 68, 120), 766, marks=FULL_SIZE)],
                         ids=["test-size", "1088x1920"])  # fmt: skip
def test_embed_text_blocks(mesh_device, latent, n_text):
    """The refiner's embedding with prepare_text's blocks_only rows (added on the text blocks) vs its row-split rows:
    the same values (only a zero's sign may differ, on padding rows)."""
    layout = mesh_layout(mesh_device)
    gen = torch.Generator().manual_seed(82)
    model = tr.Magi2RefinerTransformer(layout, num_layers=0)
    state = {}
    for name, c in (("video_embedder", 48), ("audio_embedder", 64), ("text_embedder", 5120)):
        state[f"pre_adapter.{name}.weight"] = torch.randn(tr.HIDDEN, c, generator=gen) / c**0.5
        state[f"pre_adapter.{name}.bias"] = 0.1 * torch.randn(tr.HIDDEN, generator=gen)
    model.load_torch_state_dict(state, strict=False)
    seq = model.sequence(latent, n_text)
    text = torch.randn(n_text, 5120, generator=gen).bfloat16()
    tokens = torch.randn(seq.n_video, 48, generator=gen)
    axes = tr.rs_axes(layout)
    full = tensor.to_torch(model.embed(seq, model.prepare_text(seq, text), tokens), mesh_axes=axes).float()
    blocks = model.prepare_text(seq, text, blocks_only=True)
    got = tensor.to_torch(model.embed(seq, blocks, tokens, text_blocks=True), mesh_axes=axes).float()
    logger.info(f"REFINER TEXT BLOCKS embedding: blocks rows {blocks.shape[-2]}, equal {torch.equal(full, got)}, "
                f"max |diff| {(full - got).abs().max():.3g}")  # fmt: skip
    assert torch.equal(full, got)
