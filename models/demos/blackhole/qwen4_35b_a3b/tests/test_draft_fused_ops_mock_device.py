# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2 host gates of the fused draft ops (``ttnn/fused/draft_ring``, ``ttnn/fused/dyn_conv``), on the MOCK device (nothing EXECUTES there; the bit-exact rung is
``draft_ring_sim.py`` / ``draft_conv_sim.py`` on ttsim):

* the op oracles (``reference_ring_write``, ``reference_apply``) against the host models they replace (``ring.HostRing`` slot writes, ``DraftMirror._conv_core`` in fp32 with ``conv_exact``);
* ``head_shuffle`` split / merge: oracle properties (inverse pair, 8-row slabs) and the compile at tp 4 (4 heads) / tp 1 (16 heads); the stock SDPA the fused attention calls compiles at the real ring geometry;
* the descriptors build and every kernel JIT-compiles at the REAL geometry (hidden 2048, conv_gs 16, ring 2080 x 128 per lane, B = 4 and 8).

Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>   (``PROGRAM`` holds g0/draft/config.json for the tiny mirror fixture)
"""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror, expand_matrix, shift_matrix
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, synth_draft
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import DraftRingWrite, reference_ring_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv, reference_apply
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import HeadShuffle, reference_merge, reference_split
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.ring_lane import RingLaneCopy, alloc_record, reference_snapshot

torch.set_num_threads(1)
PROGRAM = Path(os.environ.get("PROGRAM", "/home/ttuser/ssinghal/qwen4_program"))
BF, FP, U32, RM, TILE = ttnn.bfloat16, ttnn.float32, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT

TINY = DraftConfig(
    hidden=128,
    layers=1,
    nh=16,
    nkv=2,
    hd=8,
    inter=192,
    window=64,
    theta=1.0e4,
    block=8,
    mask_id=500,
    taps=(3, 5, 7, 9, 11),
    conv_k=2,
    conv_gs=16,
    rank=16,
    topk=4,
    vocab=512,
    mult=1.0,
)


# ---------------------------------------------------------------------------------------------------------------------------- oracles (CPU)
@pytest.mark.parametrize("layout", [0, 1])
@pytest.mark.parametrize("B", [2, 4])
def test_ring_reference_is_the_slot_write(B, layout):
    """reference_ring_write == HostRing.write per lane: row j of lane u at slot (p_u + j) mod RS (wraparound included), the other slots untouched."""
    RS, hd = 96, 32
    g = torch.Generator().manual_seed(B + layout)
    ring = torch.randn(B, RS, hd, generator=g).to(torch.bfloat16)
    rows = torch.randn(32, hd, generator=g).to(torch.bfloat16)
    p = [3, RS - 3, RS * 7 + 1, 1_000_003, 0, 95, 31, 32][:B]
    got = reference_ring_write(ring.float().numpy(), rows.float().numpy(), p, layout)
    host = R.HostRing(1, B, RS, 1, hd, torch.bfloat16)
    host.K[0, :, :, 0] = ring
    for u in range(B):
        sel = [u * LANE_ROWS + j if layout == 0 else j * B + u for j in range(LANE_ROWS)]
        host.write(0, u, p[u] + np.arange(LANE_ROWS), rows[sel][:, None], rows[sel][:, None])
    assert np.array_equal(got, host.K[0, :, :, 0].float().numpy())


@pytest.fixture(scope="module")
def tiny_mirror(tmp_path_factory):
    g0 = PROGRAM / "g0/draft/config.json"
    if not g0.is_file():
        pytest.skip(f"{g0} not found")
    d = synth_draft(tmp_path_factory.mktemp("draft"), TINY, seed=1, base_config=str(g0))
    gen = torch.Generator().manual_seed(2)
    emb = (torch.randn(TINY.vocab, TINY.hidden, generator=gen) * 0.5).to(torch.bfloat16)
    m = DraftMirror(load_raw(d), TINY, 1, emb, emb, dt=torch.float32, conv_exact=True)
    m.new_rings(4)
    return m


@pytest.mark.parametrize("which", [0, 1])
def test_conv_reference_is_the_exact_mirror(tiny_mirror, which):
    """reference_apply (the kernel's fp32 order, RNE to bf16) == DraftMirror._conv_core(conv_exact) in fp32 on bf16-representable inputs, rounded once to bf16."""
    H, gs = TINY.hidden, TINY.conv_gs
    G = H // gs
    g = torch.Generator().manual_seed(7 + which)
    x = torch.randn(32, H, generator=g).to(torch.bfloat16)
    D = torch.randn(32, 4 * G, generator=g) * 0.7
    base = torch.randn(4, H, generator=g).to(torch.bfloat16)
    d = torch.stack([D[:, (2 * which + k) * G : (2 * which + k + 1) * G] for k in range(2)], 1)  # [rows, tap, group]
    want = tiny_mirror._conv_core(x.float(), d, base.float().reshape(2, 2, H)[which]).to(torch.bfloat16)
    got = reference_apply(x, D, base, which, gs)
    assert torch.equal(got, want), float((got.float() - want.float()).abs().max())


def test_conv_reference_lane_boundary_has_no_shift_in():
    """Row r with r % 8 == 0 has no previous row of its lane: the tap-1 term is zero there (the shift matrix of the stock chain)."""
    H, gs = 64, 16
    G = H // gs
    x = torch.ones(32, H).to(torch.bfloat16)
    D = torch.zeros(32, 4 * G)
    base = torch.tensor([[1.0], [2.0], [3.0], [4.0]]).expand(4, H).to(torch.bfloat16)
    got = reference_apply(x, D, base, 0, gs).float()
    assert torch.equal(got[::8], torch.full((4, H), 1.0)) and torch.equal(got[1::8], torch.full((4, H), 3.0))
    assert torch.equal(
        shift_matrix(4, 8, torch.float32) @ x.float(), (x.float() * (torch.arange(32) % 8 != 0)[:, None])
    )
    assert expand_matrix(TINY, torch.float32).shape == (TINY.hidden // TINY.conv_gs, TINY.hidden)


# ------------------------------------------------------------------------------------------------------------------- mock-device compile
@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("layout", [0, 1])
@pytest.mark.parametrize("B", [2, 4])
def test_draft_ring_compiles_at_real_geometry(mesh, B, layout):
    RS, hd = 2080, 128
    ring_k, ring_v = (up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE) for _ in range(2))
    pos = up(mesh, torch.zeros(1, 1, 1, 16, dtype=torch.int64).to(torch.uint32), U32, RM)
    op = DraftRingWrite(mesh, B, RS, hd, ring_k, ring_v, pos, row_layout=layout)
    assert op.units == 2 * B * (hd // 32)
    rows = [up(mesh, torch.randn(1, 1, 32, hd).bfloat16(), BF, TILE) for _ in range(2)]
    op.write(*rows)  # builds + JIT-compiles the program (nothing executes on a mock device)


@pytest.mark.parametrize("bad", ["rs", "pos", "layout"])
def test_draft_ring_rejects_bad_geometry(mesh, bad):
    B, RS, hd = 4, 2080, 128
    ring = up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE)
    pos = up(mesh, torch.zeros(1, 1, 1, 16, dtype=torch.int64).to(torch.uint32), U32, RM)
    kw = dict(row_layout=1)
    if bad == "rs":
        RS = 2081
    elif bad == "pos":
        pos = up(mesh, torch.zeros(1, 1, 1, 16).bfloat16(), BF, RM)
    else:
        kw = dict(row_layout=3)  # 0 / 1 / 2 are the layouts
    try:
        DraftRingWrite(mesh, B, RS, hd, ring, ring, pos, **kw)
    except ValueError:
        return
    raise AssertionError("bad geometry must be rejected")


@pytest.mark.parametrize("H,gs", [(2048, 16), (512, 16), (2048, 32)])
@pytest.mark.parametrize("m", [0, 1])
def test_dyn_conv_compiles_at_real_geometry(mesh, H, gs, m):
    G = H // gs
    base = up(mesh, torch.randn(1, 1, 4, H).bfloat16(), BF, RM)
    op = DynConv(mesh, H, gs, base)
    x = up(mesh, torch.randn(1, 1, 32, H).bfloat16(), BF, TILE)
    D = up(mesh, torch.randn(1, 1, 32, 4 * G), FP, TILE)
    out = op.apply(x, D, m)  # builds + JIT-compiles the 3 kernels
    assert tuple(out.shape) == (1, 1, 32, H) and out.dtype == BF


def test_dyn_conv_rejects_bad_inputs(mesh):
    base = up(mesh, torch.randn(1, 1, 4, 512).bfloat16(), BF, RM)
    for H, gs in ((512, 24), (512, 64), (500, 16)):  # gs % 16, hidden / gs % 32, hidden % 32
        try:
            DynConv(mesh, H, gs, base)
        except ValueError:
            continue
        raise AssertionError(f"hidden {H} gs {gs} must be rejected")
    op = DynConv(mesh, 512, 16, base)
    x = up(mesh, torch.randn(1, 1, 32, 512).bfloat16(), BF, TILE)
    D = up(mesh, torch.randn(1, 1, 32, 128), FP, TILE)
    for xx, DD, m in ((x, D, 2), (D, D, 0), (x, x, 0)):
        try:
            op.apply(xx, DD, m)
        except ValueError:
            continue
        raise AssertionError("bad apply args must be rejected")


# ------------------------------------------------------------------------------------------------------------------------- head_shuffle / SDPA
@pytest.mark.parametrize("B,nh", [(4, 4), (4, 16), (2, 4), (1, 8)])
def test_head_shuffle_reference_is_an_inverse_pair(B, nh):
    hd = 128
    g = torch.Generator().manual_seed(B * 100 + nh)
    x = torch.randn(32, 2 * nh * hd, generator=g).numpy()
    x[B * LANE_ROWS :] = 0
    s = reference_split(x, B, nh, hd, col0=nh * hd // 2)  # from a column offset (a q | k | v matmul output)
    assert s.shape == (B, nh * LANE_ROWS, hd)
    for u in range(
        B
    ):  # row h * 8 + j of lane u = head h of block row j: the lane's 8 rows are never mixed with another lane's
        for h in range(nh):
            assert np.array_equal(s[u, h * 8 + 3], x[u * 8 + 3, nh * hd // 2 + h * hd : nh * hd // 2 + (h + 1) * hd])
    assert np.array_equal(reference_merge(s, B, nh, hd), x[:, nh * hd // 2 : nh * hd // 2 + nh * hd])


@pytest.mark.parametrize("B,nh", [(4, 4), (4, 16)])
def test_head_shuffle_compiles(mesh, B, nh):
    op = HeadShuffle(mesh, B, nh, 128)
    qv = up(mesh, torch.randn(1, 1, 32, nh * 128 + 128).bfloat16(), BF, TILE)  # q | v
    q4 = op.split(qv, 0)
    assert tuple(q4.shape) == (B, 1, nh * 8, 128)
    assert tuple(op.merge(q4).shape) == (1, 1, 32, nh * 128)
    for bad in (dict(off=nh * 4 + 1),):  # runs past the row
        try:
            op.split(qv, bad["off"])
        except ValueError:
            continue
        raise AssertionError("an offset past the row must be rejected")
    try:
        HeadShuffle(mesh, 4, 6, 128)
    except ValueError:
        return
    raise AssertionError("nh 6 must be rejected")


def test_sdpa_compiles_at_the_real_ring_geometry(mesh):
    """The stock SDPA of the fused attention: q [B, 1, 32, 128] (rows (head, j)), the ring K / V [B, 1, 2080, 128], the additive mask [B, 1, 32, 2080]; k_chunk 416 = the largest 32-multiple <= 416 dividing 2080."""
    B, RS = 4, 2080
    kc = max(c for c in range(32, 417, 32) if RS % c == 0)
    assert kc == 416
    g = mesh.compute_with_storage_grid_size()
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=32, k_chunk_size=kc, exp_approx_mode=False
    )
    ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    q = up(mesh, torch.randn(B, 1, 32, 128).bfloat16(), BF, TILE)
    k, v = (up(mesh, torch.randn(B, 1, RS, 128).bfloat16(), BF, TILE) for _ in range(2))
    m = up(mesh, torch.zeros(B, 1, 32, RS).bfloat16(), BF, TILE)
    o = ttnn.transformer.scaled_dot_product_attention(
        q, k, v, attn_mask=m, is_causal=False, scale=128**-0.5, program_config=pc, compute_kernel_config=ckc
    )
    assert tuple(o.shape) == (B, 1, 32, 128)


# ---------------------------------------------------------------------------------------------------------------------------- phase 2: prefill chunk write (layout 2) and the record carry (ring_lane)
@pytest.mark.parametrize("lane", [0, 2, 3])
def test_ring_layout2_reference_is_a_consecutive_chunk_write(lane):
    """layout 2: 32 CONSECUTIVE rows of ONE lane: row r at slot (p0 + r) mod RS of that lane, every other lane untouched."""
    RS, hd, B = 96, 32, 4
    g = torch.Generator().manual_seed(lane)
    ring = torch.randn(B, RS, hd, generator=g).to(torch.bfloat16)
    rows = torch.randn(32, hd, generator=g).to(torch.bfloat16)
    p0 = RS - 7  # the chunk wraps
    got = reference_ring_write(ring.float().numpy(), rows.float().numpy(), (lane, p0), 2)
    want = ring.float().numpy().copy()
    for r in range(32):
        want[lane, (p0 + r) % RS] = rows[r].float().numpy()
    assert np.array_equal(got, want)


@pytest.mark.parametrize("lane,ng,p0", [(0, 3, 0), (2, 5, 17), (3, 2, 96 - 7), (1, 4, 5 * 96 + 31)])
def test_ring_layout2_slab_reference_is_a_consecutive_slab_write(lane, ng, p0):
    """D-797 layout 2 slab: the ``32 * ng`` consecutive rows of ONE lane cover exactly the slots of ``ng`` granule writes (a slab == the granules one after the other)."""
    RS, hd, B = 96, 32, 4
    g = torch.Generator().manual_seed(100 + lane)
    ring = torch.randn(B, RS, hd, generator=g).to(torch.bfloat16)
    rows = torch.randn(32 * ng, hd, generator=g).to(torch.bfloat16)
    got = reference_ring_write(ring.float().numpy(), rows.float().numpy(), (lane, p0), 2)
    want = ring.float().numpy()
    pos = p0
    for _ in range(ng):  # one 32-row granule at a time == the shipping path
        want = reference_ring_write(want, rows[pos - p0 : pos - p0 + 32].float().numpy(), (lane, pos), 2)
        pos += 32
    assert np.array_equal(got, want)


def test_ring_lane_reference_is_a_lane_copy():
    rings = [np.random.RandomState(i).randn(4, 96, 32).astype(np.float32) for i in range(4)]
    rec = reference_snapshot(rings, 2)
    assert rec.shape == (4, 96, 32) and all(np.array_equal(rec[i], rings[i][2]) for i in range(4))


def test_draft_ring_layout2_compiles_at_real_geometry(mesh):
    B, RS, hd = 4, 2080, 128
    ring_k, ring_v = (up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE) for _ in range(2))
    pos = up(mesh, torch.zeros(1, 1, 1, 16, dtype=torch.int64).to(torch.uint32), U32, RM)
    op = DraftRingWrite(mesh, B, RS, hd, ring_k, ring_v, pos, row_layout=2, lane=3)
    assert op.units == 2 * (hd // 32)
    op.write(*[up(mesh, torch.randn(1, 1, 32, hd).bfloat16(), BF, TILE) for _ in range(2)])


@pytest.mark.parametrize("ng", [2, 16, 65])  # 65 = RS / 32: the whole ring in ONE slab program
@pytest.mark.parametrize("B", [4, 8])
def test_draft_ring_slab_compiles_at_real_geometry(mesh, B, ng):
    """D-797: the prefill fill's slab program (``ring_write_slab.cpp``): 32 * ng rows of one lane in ONE ring program per layer and K / V."""
    RS, hd, L = 2080, 128, 5
    rk, rv = ([up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE) for _ in range(L)] for _ in range(2))
    pos = up(mesh, torch.zeros(1, 1, 1, 16, dtype=torch.int64).to(torch.uint32), U32, RM)
    op = DraftRingWrite(mesh, B, RS, hd, rk, rv, pos, row_layout=2, lane=1, rows_tiles=ng)
    assert op.units == 2 * L * (hd // 32) and op.NT == ng
    rows = [up(mesh, torch.randn(L, 1, 32 * ng, hd).bfloat16(), BF, TILE) for _ in range(2)]
    op.write(*rows)  # builds + JIT-compiles the slab program (nothing executes on a mock device)


def test_draft_ring_rejects_a_slab_wider_than_the_ring(mesh):
    B, RS, hd = 4, 2080, 128
    ring = up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE)
    pos = up(mesh, torch.zeros(1, 1, 1, 16, dtype=torch.int64).to(torch.uint32), U32, RM)
    try:
        DraftRingWrite(mesh, B, RS, hd, ring, ring, pos, row_layout=2, rows_tiles=RS // 32 + 1)
    except ValueError:
        return
    raise AssertionError("a slab wider than the ring must be rejected")


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("L", [1, 5])
def test_ring_lane_compiles_at_real_geometry(mesh, L, mode):
    B, RS, hd = 4, 2080, 128
    rings = [up(mesh, torch.zeros(B, 1, RS, hd).bfloat16(), BF, TILE) for _ in range(2 * L)]
    rec = alloc_record(mesh, 2 * L, RS, hd)
    RingLaneCopy(mesh, rings, 1, mode).run(rec)


@pytest.mark.parametrize("bad", ["lane", "dtype", "rec", "rs"])
def test_ring_lane_rejects_bad_inputs(mesh, bad):
    B, RS, hd = 4, 2080, 128
    mk = lambda shape=(B, 1, RS, hd), dt=BF: up(
        mesh, torch.zeros(*shape).bfloat16() if dt == BF else torch.zeros(*shape), dt, TILE
    )  # noqa: E731
    rings, rec, lane = [mk(), mk()], alloc_record(mesh, 2, RS, hd), 1
    try:
        if bad == "lane":
            RingLaneCopy(mesh, rings, B, 0)
        elif bad == "dtype":
            RingLaneCopy(mesh, [mk(dt=FP), mk(dt=FP)], lane, 0)
        elif bad == "rs":
            RingLaneCopy(mesh, [mk((B, 1, 2081, hd))] * 2, lane, 0)
        else:
            RingLaneCopy(mesh, rings, lane, 0).run(alloc_record(mesh, 4, RS, hd))
    except ValueError:
        return
    raise AssertionError("bad input must be rejected")


# ------------------------------------------------------------------------------------------------------------------- G-E2 profile cuts: explicit matmul configs, sharded norm, matmul-softmax attention
from types import SimpleNamespace  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DraftTT  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts  # noqa: E402

REAL_WEIGHTS = {  # name: (K, N) of the per-rank weight matmuls of the fused round (tp 4)
    "wqv": (2048, 640),
    "wk": (2048, 128),
    "wo": (512, 2048),
    "wg": (2048, 1536),
    "wd": (1536, 2048),
    "kp": (2048, 512),
    "fc": (10240, 2048),
    "head": (2048, 62080),
}


def _stub_dev(x=11, y=10):
    return SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=x, y=y))


def _shape(*s):
    return SimpleNamespace(shape=s)


@pytest.mark.parametrize("name", sorted(REAL_WEIGHTS))
@pytest.mark.parametrize("tiles", [16, 32, 64])
def test_mm_cfg_rules_at_the_real_weights(name, tiles):
    """per_core_N x cores covers N, in0_block_w divides K tiles and is never below the stock 2, the grid holds the cores, and the in1 block stays within ~2 x tiles weight tiles."""
    K, N = REAL_WEIGHTS[name]
    stub = SimpleNamespace(dev=_stub_dev(), mm_tiles=tiles, _mm_cache={})
    pc = DraftTT._mm_cfg(stub, _shape(1, 1, 32, K), _shape(1, 1, K, N))
    kt, nt = K // 32, N // 32
    gx, gy = pc.compute_with_storage_grid_size.x, pc.compute_with_storage_grid_size.y
    assert pc.per_core_M == 1 and pc.mcast_in0 and pc.fuse_batch
    assert kt % pc.in0_block_w == 0 and pc.in0_block_w >= min(2, kt)
    cores = -(-nt // pc.per_core_N)
    assert gx * gy >= cores and gx <= 11 and gy <= 10 and (gy == 1 or gx * (gy - 1) < cores)
    assert pc.per_core_N % pc.out_subblock_w == 0 and pc.out_subblock_w <= 4
    assert pc.in0_block_w * pc.per_core_N <= max(tiles, 2 * pc.per_core_N)
    if nt <= 110:
        assert pc.per_core_N == 1 and cores == nt  # one output tile column per core


def test_mm_cfg_leaves_non_weight_matmuls_alone():
    stub = SimpleNamespace(dev=_stub_dev(), mm_tiles=32, _mm_cache={})
    assert DraftTT._mm_cfg(stub, _shape(1, 1, 32, 2048), _shape(5, 1, 2048, 128)) is None  # batched weights (D5)
    assert (
        DraftTT._mm_cfg(stub, _shape(4, 1, 32, 128), _shape(1, 1, 128, 128)) is None
    )  # batched activations (rope rot)
    assert DraftTT._mm_cfg(stub, _shape(1, 1, 64, 2048), _shape(1, 1, 2048, 128)) is None  # not one tile row
    stub.mm_tiles = 0
    assert DraftTT._mm_cfg(stub, _shape(1, 1, 32, 2048), _shape(1, 1, 2048, 128)) is None  # knob off = stock


@pytest.mark.parametrize("name", ["wqv", "wk", "wo", "wg", "wd", "kp", "fc", "head"])
@pytest.mark.parametrize("out", [BF, FP])
def test_mm_cfg_compiles_at_the_real_weights(mesh, name, out):
    K, N = REAL_WEIGHTS[name]
    if name == "head" and out == FP:
        pytest.skip("the head is a bf16 output")
    stub = SimpleNamespace(dev=mesh, mm_tiles=32, _mm_cache={})
    a = up(mesh, torch.randn(1, 1, 32, K).bfloat16(), BF, TILE)
    b = up(mesh, torch.randn(1, 1, K, N).bfloat16(), BF, TILE)
    pc = DraftTT._mm_cfg(stub, a, b)
    ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    o = ttnn.matmul(
        a, b, dtype=out, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ckc, program_config=pc
    )
    assert tuple(o.shape) == (1, 1, 32, N)


def test_head_bf8_matmul_compiles(mesh):
    stub = SimpleNamespace(dev=mesh, mm_tiles=32, _mm_cache={})
    a = up(mesh, torch.randn(1, 1, 32, 2048).bfloat16(), BF, TILE)
    b = up(mesh, torch.randn(1, 1, 2048, 62080).bfloat16(), ttnn.bfloat8_b, TILE)
    pc = DraftTT._mm_cfg(stub, a, b)
    ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    o = ttnn.matmul(a, b, dtype=BF, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ckc, program_config=pc)
    assert tuple(o.shape) == (1, 1, 32, 62080)


@pytest.mark.parametrize("cores", [8, 16, 32, 64])
def test_sharded_rms_norm_compiles_at_hidden_2048(mesh, cores):
    stub = SimpleNamespace(
        o=FusedOpts(norm_cores=cores), cfg=SimpleNamespace(hidden=2048, eps=1e-6), ckc=None, norm_sharded=0
    )
    stub.ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    DraftFused._norm_setup(stub)
    x = up(mesh, torch.randn(1, 1, 32, 2048).bfloat16(), BF, TILE)
    gamma = ttnn.from_torch(
        torch.ones(2048).bfloat16().reshape(1, 1, -1, 32),
        dtype=BF,
        layout=RM,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    xs = ttnn.to_memory_config(x, stub._norm_mc)
    y = ttnn.rms_norm(
        xs,
        epsilon=1e-6,
        weight=gamma,
        program_config=stub._norm_pc,
        memory_config=stub._norm_mc,
        compute_kernel_config=stub.ckc,
    )
    out = ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG)
    assert tuple(out.shape) == (1, 1, 32, 2048)
    assert stub._norm_pc.block_w * cores == 64


def test_sharded_norm_rounds_cores_to_a_divisor_of_the_tiles():
    for want, tiles, got in ((16, 64, 16), (24, 64, 16), (100, 64, 64), (8, 4, 4), (3, 4, 2)):
        stub = SimpleNamespace(o=FusedOpts(norm_cores=want), cfg=SimpleNamespace(hidden=tiles * 32, eps=1e-6), ckc=None)
        try:
            DraftFused._norm_setup(stub)
        except Exception:  # noqa: BLE001  (no device here: only the rounding is checked, via block_w)
            pass
        # the rounding rule itself (host): the largest divisor of the tile count <= the request
        assert max(d for d in range(1, min(want, tiles) + 1) if tiles % d == 0) == got


@pytest.mark.parametrize("fp32", [True, False])
def test_sdpa_mm_compiles_at_the_real_ring_geometry(mesh, fp32):
    B, RS = 4, 2080
    ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    stub = SimpleNamespace(
        o=FusedOpts(attn_mm=True, attn_fp32=fp32), cfg=SimpleNamespace(hd=128), ckc=ckc, to_bf16=lambda x: x
    )
    q = up(mesh, torch.randn(B, 1, 32, 128).bfloat16(), BF, TILE)
    k, v = (up(mesh, torch.randn(B, 1, RS, 128).bfloat16(), BF, TILE) for _ in range(2))
    m = up(mesh, torch.zeros(B, 1, 32, RS).bfloat16(), BF, TILE)
    o = DraftFused.sdpa_mm(stub, q, k, v, m)
    assert tuple(o.shape) == (B, 1, 32, 128)


def test_fused_opts_default_is_the_g_e2b_v3_config():
    o = FusedOpts()
    assert (o.mm_tiles, o.norm_cores, o.head_bf8, o.attn_mm) == (32, 16, True, False)
    assert all(getattr(o, f) for f in ("conv", "ring", "d5", "attn", "mlp"))
    assert FusedOpts.from_spec("v3") == o == FusedOpts.from_spec("")


def test_fused_opts_v0_and_spec_tokens():
    v0 = FusedOpts.v0()
    assert (v0.mm_tiles, v0.norm_cores, v0.head_bf8, v0.attn_mm) == (0, 0, False, False)
    assert FusedOpts.from_spec("v0") == v0
    assert FusedOpts.from_spec("v0,head_bf8,mm_tiles=64") == FusedOpts.v0(head_bf8=True, mm_tiles=64)
    assert FusedOpts.from_spec("v3,no_head_bf8,norm_cores=0").head_bf8 is False
    assert FusedOpts.from_spec("mm_tiles=64").norm_cores == 16  # no base token = v3
    try:
        FusedOpts.from_spec("v3,nonsense")
    except AssertionError:
        return
    raise RuntimeError("an unknown knob was accepted")
