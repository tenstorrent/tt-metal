# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's sparse_matmul (NWT R1 / SPM, DESIGN.md §2.43 R1): ttnn.sparse_matmul's signature and semantics, run
natively. Every mode (b-sparse, a-sparse, both, indexed), every mask pattern that matters (top-k routing, all-zero,
all-active, one active, -0.0 entries, which tt-metal counts as active), nnz given or not, the expanded output (the
inactive slots zero), the compact output, the indexed output, activation / weight / output dtypes, L1 and DRAM
placements and the fallback. Each case is checked against torch (fp32 on the device-quantized operands, PCC) and
against ttnn.sparse_matmul on the same operands (PCC), and every inactive slot must be exactly zero."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}
PCC_W = {"bf16": 0.999, "fp32": 0.999, "bf8": 0.998, "bf4": 0.98}  # vs torch on the quantized operands


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return 1.0 if den == 0 else float((a @ b) / den)


def mask_of(shape, kind, k=2, seed=0):
    """A sparsity mask (bf16): topk (k random experts per row, routing-like weights), all_zero, all_one, one (a single
    active entry), negzero (top-k with every inactive entry -0.0 except one row: tt-metal counts -0.0 as active)."""
    g = torch.Generator().manual_seed(seed)
    E = shape[-1]
    rows = int(math.prod(shape[:-1]))
    m = torch.zeros(rows, E)
    if kind == "all_one":
        m[:] = 1.0
    elif kind == "one":
        m[torch.randint(0, rows, (1,), generator=g), torch.randint(0, E, (1,), generator=g)] = 0.5
    elif kind in ("topk", "negzero"):
        for r in range(rows):
            idx = torch.randperm(E, generator=g)[:k]
            m[r, idx] = torch.rand(k, generator=g) + 0.1
        if kind == "negzero":
            m[0, (m[0] == 0).nonzero()[0]] = -0.0
    return m.reshape(shape).to(torch.bfloat16)


def active(mask):
    """the entries tt-metal's kernels treat as active: any non-zero bfloat16 bit pattern (-0.0 included)"""
    return mask.view(torch.int16) != 0


def tt_cfg(device, Mt, Kt, Nt):
    """a valid MatmulMultiCoreReuseMultiCast1DProgramConfig for ttnn.sparse_matmul on these shapes (the reference)"""
    g = device.compute_with_storage_grid_size()
    # tt-metal's sparse factory needs the working cores to fill a rectangle (num_cores_with_work == its bounding box):
    # the smallest per-core width whose core count Nt / pcn factors as gx x gy within the grid
    pcn, gx, gy = Nt, 1, 1
    for p in range(1, Nt + 1):
        nc = Nt // p
        fx = [d for d in range(1, g.x + 1) if Nt % p == 0 and nc % d == 0 and nc // d <= g.y]
        if fx:
            pcn, gx, gy = p, max(fx), nc // max(fx)
            break
    ibw = max(d for d in range(1, 5) if Kt % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=ibw, out_subblock_h=1, out_subblock_w=1,
        out_block_h=Mt, out_block_w=pcn, per_core_M=Mt, per_core_N=pcn, fuse_batch=False, fused_activation=None,
        mcast_in0=True)


def to_dev(device, t, dtype, mc=ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.TILE_LAYOUT, tile=None):
    if tile is not None:
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mc, tile=tile)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mc)


def expected(a_q, b_q, mask, ids, a_sparse, b_sparse):
    """ttnn.sparse_matmul's result on the quantized operands (fp32) and the per-slot activity, in its output shape"""
    E = b_q.shape[-3]
    A = a_q.reshape(-1, *a_q.shape[-2:])
    B = b_q.reshape(E, *b_q.shape[-2:])
    if ids is not None:
        k = len(ids)
        if a_sparse:
            outs = [A[j] @ B[ids[j]] for j in range(k)]
            return torch.stack(outs).reshape(1, k, *outs[0].shape), torch.ones(1, k, dtype=torch.bool)
        outs = [A[a] @ B[ids[j]] for a in range(A.shape[0]) for j in range(k)]
        lead = list(a_q.shape[:-2]) + [1, k] if a_q.dim() > 2 else [1, k]
        return torch.stack(outs).reshape(*lead, *outs[0].shape), torch.ones(*lead, dtype=torch.bool)
    act = active(mask).reshape(-1)
    if a_sparse and b_sparse:
        outs = [A[e] @ B[e] for e in range(E)]
        shape = list(b_q.shape[:-2])
    elif a_sparse:
        outs = [A[t] @ B[t % E] for t in range(A.shape[0])]
        shape = list(a_q.shape[:-2])
    else:
        outs = [A[t // E] @ B[t % E] for t in range(A.shape[0] * E)]
        shape = list(a_q.shape[:-2]) + list(b_q.shape[:-2])
    y = torch.stack([o if act[t] else torch.zeros_like(o) for t, o in enumerate(outs)])
    return y.reshape(*shape, *outs[0].shape), act.reshape(shape)


def run_case(device, a_shape, E, K, N, mask_shape=None, kind="topk", k=2, a_sparse=False, b_sparse=True, ids=None,
             wdt="bf8", idt="bf16", odt=None, nnz=None, out_mc=ttnn.DRAM_MEMORY_CONFIG, a_mc=ttnn.DRAM_MEMORY_CONFIG,
             w_mc=ttnn.DRAM_MEMORY_CONFIG, compact=False, check_tt=True, seed=0, th=32, w_tr=False, w_t16=False):
    """th: the activation's tile height (tt-metal's tiny tiles; the output in th x 32 tiles); w_tr: the experts in
    transposed 32x32 tiles (transpose_tile=True); w_t16: the experts in 32x16 tiles (SPM7-T16; the output in [th, 16]
    tiles, tt-metal's {in0 tile height, in1 tile width}). check_tt "if_accepted": compare with ttnn.sparse_matmul where
    it runs."""
    tw = 16 if w_t16 else 32
    torch.manual_seed(seed)
    a = torch.randn(*a_shape)
    b = torch.randn(1, E, K, N) / math.sqrt(K)
    if mask_shape is None:
        mask_shape = (1, 1, 1, E)
    mask = mask_of(mask_shape, kind, k, seed) if kind else torch.zeros(mask_shape, dtype=torch.bfloat16)
    a_t = to_dev(device, a, DT[idt], a_mc, tile=ttnn.Tile([th, 32]) if th != 32 else None)
    b_t = to_dev(device, b, DT[wdt], w_mc, tile=ttnn.Tile([32, 32], transpose_tile=True) if w_tr else
                 (ttnn.Tile([32, 16]) if w_t16 else None))
    m_t = to_dev(device, mask, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ix_t = None
    if ids is not None:
        ix_t = ttnn.from_torch(torch.tensor(ids, dtype=torch.int32).reshape(1, 1, 1, -1), dtype=ttnn.uint16,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    n_act = int(active(mask).sum())
    if nnz == "exact":
        nnz = n_act
    a_q, b_q = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    ref, act_slots = expected(a_q, b_q, mask, ids, a_sparse, b_sparse)
    M = a_shape[-2]
    Mt, Kt, Nt = math.ceil(M / th), math.ceil(K / 32), math.ceil(N / tw)  # (tt-metal: Nt in in1 tile widths)
    pc = tt_cfg(device, Mt, Kt, Nt)
    ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    kw = dict(sparsity=m_t, program_config=pc, nnz=nnz, is_input_a_sparse=a_sparse, is_input_b_sparse=b_sparse,
              memory_config=out_mc, dtype=DT[odt] if odt else None, compute_kernel_config=ckc, indices=ix_t)
    out_t = None
    if compact:
        odtype = DT[odt] if odt else DT[idt]
        out_t = to_dev(device, torch.full((1, nnz, M, N), 7.0), odtype, out_mc,
                       tile=ttnn.Tile([th, tw]) if (th, tw) != (32, 32) else None)
        kw["optional_output_tensor"] = out_t
    y = amm.sparse_matmul(a_t, b_t, **kw)
    info = amm.last_info(b_t)
    assert info.get("mode") == "sparse_matmul" and not info.get("fallback"), info
    yt = ttnn.to_torch(y).float()
    assert list(y.tile.tile_shape) == [th, tw], y.tile.tile_shape  # tt-metal's output tile: {a's th, b's tw}
    floor = PCC_W[wdt] if odt not in ("bf8", "bf4") else min(PCC_W[wdt], 0.995 if odt == "bf8" else 0.97)
    if compact:
        rows = ref.reshape(-1, M, N)[active(mask).reshape(-1)][:nnz]
        assert list(yt.shape) == [1, nnz, M, N]
        p = pcc(yt.reshape(-1, M, N), rows)
        assert p >= floor, p
        return
    assert list(yt.shape) == list(ref.shape), (list(yt.shape), list(ref.shape))
    flat_y, flat_r = yt.reshape(-1, M, N), ref.reshape(-1, M, N)
    act_f = act_slots.reshape(-1)
    assert torch.all(flat_y[~act_f] == 0), "an inactive slot is not zero"
    if act_f.any():
        p = pcc(flat_y[act_f], flat_r[act_f])
        assert p >= floor, p
    if check_tt:
        kw.pop("optional_output_tensor", None)
        try:
            yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float().reshape(-1, M, N)
        except Exception:  # noqa: BLE001
            if check_tt == "if_accepted":  # (torch above is the reference; tt-metal may refuse this placement)
                return
            raise
        if check_tt == "if_accepted":
            # (torch is the reference: where ttnn.sparse_matmul runs but is itself wrong against torch, e.g. transposed-
            # tile experts (PCC 0.03) or a bf8 16 x 32 output's inactive slots not zero, exabox 289656, it is no reference)
            tt_ok = torch.all(yr[~act_f] == 0) and (not act_f.any() or pcc(yr[act_f], flat_r[act_f]) >= floor)
            if not tt_ok:
                return
        if act_f.any():
            assert pcc(flat_y[act_f], yr[act_f]) >= floor
        assert torch.all(yr[~act_f] == 0)


@pytest.mark.parametrize("kind", ["topk", "all_zero", "all_one", "one", "negzero"])
@pytest.mark.parametrize("nnz", [None, "exact"])
def test_sparse_b_masks(device, kind, nnz):
    """b-sparse (the experts' gate / up): a [1, 4, 32, K] groups x 8 experts, every mask pattern, nnz or not"""
    if kind == "all_zero" and nnz == "exact":
        pytest.skip("nnz must be >= 1 (as ttnn.sparse_matmul)")
    run_case(device, (1, 4, 32, 256), 8, 256, 512, mask_shape=(1, 4, 1, 8), kind=None if kind == "all_zero" else kind,
             nnz=nnz)


def test_sparse_last_info_plan(device):
    """SPM7: last_info reports the sparse plan that ran (price and configuration; "plan" in SP_FORCE's form), unforced
    and under a forced configuration"""
    from ttnn._experimental.automatmul import _debug

    E, K, N = 8, 256, 512
    a_t = to_dev(device, torch.randn(1, 1, 32, K), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b)
    m_t = to_dev(device, mask_of((1, 1, 1, E), "topk", 3), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    pc = tt_cfg(device, 1, K // 32, N // 32)
    ttnn.deallocate(amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc))
    li = amm.last_info(b_t)
    assert li["mode"] == "sparse_matmul" and li["fallback"] is None, li
    for k in ("t_us", "pcn", "G", "ibw", "sh", "sw", "s1", "vc", "cores", "res", "mc", "plan"):
        assert k in li, (k, li)
    assert li["t_us"] > 0 and li["cores"] == (N // 32 // li["pcn"]) * li["G"], li
    assert li["plan"] == f"{li['pcn']}:{li['G']}:{li['ibw']}:{int(li['res'])}:{int(li['mc'])}:{li['s1']}:{li['vc']}", li
    with _debug.force(SP_FORCE="2:1:2:*:*"):
        ttnn.deallocate(amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc))
    lf = amm.last_info(b_t)
    assert (lf["pcn"], lf["G"], lf["ibw"]) == (2, 1, 2), lf


@pytest.mark.parametrize("wdt", ["bf16", "bf8", "bf4"])
@pytest.mark.parametrize("out", ["dram", "l1"])
def test_sparse_b_decode(device, wdt, out):
    """b-sparse decode as qwen36 / gemma4 / gpt-oss call it: a [1, 1, M <= 32, K], 64 experts, top-8 union mask"""
    run_case(device, (1, 1, 8, 512), 64, 512, 1024, mask_shape=(1, 1, 1, 64), k=8, wdt=wdt,
             out_mc=ttnn.L1_MEMORY_CONFIG if out == "l1" else ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("lead", [(1, 8), (2, 8)])
@pytest.mark.parametrize("kind", ["topk", "all_one"])
def test_sparse_a(device, lead, kind):
    """a-sparse (the experts' down): a [A, E, M, K] one batch per (group, expert), mask over a's batches"""
    E = lead[1]
    run_case(device, (*lead, 32, 256), E, 256, 256, mask_shape=(1, 1, lead[0], E), kind=kind, k=3, a_sparse=True,
             b_sparse=False)


def test_sparse_ab(device):
    """a and b sparse (glm53's down in _block): a [1, E, M, K], mask [1, 1, 1, E], output [1, E, M, N]"""
    run_case(device, (1, 8, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=True)


@pytest.mark.parametrize("variant", ["b", "b_batched", "ab"])
def test_sparse_indexed(device, variant):
    """indexed (kolibri / gemma4 QB2 decode): k expert ids, an all-zero sparsity (checked, not read), a compact
    expert axis"""
    ids = [5, 1, 6]
    if variant == "ab":
        run_case(device, (1, 3, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=ids, a_sparse=True)
    elif variant == "b_batched":
        # (no ttnn.sparse_matmul reference: with indices and a's outer batches > 1 its in0 sender multicasts batchA x k
        # blocks while its compute loops num_active = k batches, so it hangs: exabox 289366, 2026-12-17; torch only)
        run_case(device, (1, 2, 32, 256), 8, 256, 512, mask_shape=(1, 2, 1, 8), kind=None, ids=ids, check_tt=False)
    else:
        run_case(device, (1, 1, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=ids)


def test_sparse_compact(device):
    """a caller's compact [1, nnz, M, N] output with nnz: the active items in scan order, nothing else written"""
    run_case(device, (1, 4, 32, 256), 8, 256, 512, mask_shape=(1, 4, 1, 8), k=2, nnz="exact", compact=True,
             check_tt=False)


@pytest.mark.parametrize("idt,odt", [("bf8", None), ("fp32", "fp32"), ("bf16", "bf8"), ("bf4", "bf16")])
def test_sparse_dtypes(device, idt, odt):
    """activation and output dtypes (an fp32 output: the inactive slots too)"""
    run_case(device, (1, 2, 32, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, idt=idt, odt=odt)


def test_sparse_l1_operands(device):
    """an activation, mask and output in L1, and an L1-interleaved expert weight"""
    run_case(device, (1, 2, 32, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, a_mc=ttnn.L1_MEMORY_CONFIG,
             out_mc=ttnn.L1_MEMORY_CONFIG, w_mc=ttnn.L1_MEMORY_CONFIG)


def test_sparse_many_items(device):
    """a prefill-like item space: a [1, 16, 32, K] groups x 64 experts (1024 items, rows of 128 B), top-4 per group"""
    run_case(device, (1, 16, 32, 256), 64, 256, 256, mask_shape=(1, 16, 1, 64), k=4)


def test_sparse_prefill_dense(device):
    """gemma4's dense prefill chunk: a [1, 1, 512, K], all-active mask, nnz = E"""
    run_case(device, (1, 1, 512, 256), 4, 256, 256, mask_shape=(1, 1, 1, 4), kind="all_one", nnz="exact")


@pytest.mark.parametrize("th", [32, 16, 8, 4, 1])
@pytest.mark.parametrize("variant", ["b", "ab"])
def test_sparse_indexed_bias(device, variant, th):
    """the indexed mode's per-group bias [E, 32, N] (tile row e = expert e's row, broadcast over the slot's rows); SPM4
    (F18): also with the activation in th x 32 tiles (the bias tiles stay 32 x 32, their row 0 broadcast over th rows)"""
    torch.manual_seed(0)
    E, K, N, ids = 8, 256, 512, [5, 1, 6]
    k = len(ids)
    a = torch.randn(1, k if variant == "ab" else 1, th, K)
    a_t = to_dev(device, a, ttnn.bfloat16, tile=ttnn.Tile([th, 32]) if th != 32 else None)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b)
    m_t = to_dev(device, torch.zeros(1, 1, 1, E, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ix = ttnn.from_torch(torch.tensor(ids, dtype=torch.int32).reshape(1, 1, 1, -1), dtype=ttnn.uint16,
                         layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    bias_rows = torch.randn(E, 1, N)
    bias = to_dev(device, torch.cat([bias_rows, torch.zeros(E, 31, N)], dim=1), ttnn.bfloat16)
    pc = tt_cfg(device, 1, K // 32, N // 32)
    kw = dict(sparsity=m_t, indices=ix, bias=bias, program_config=pc, is_input_a_sparse=variant == "ab")
    yd = amm.sparse_matmul(a_t, b_t, **kw)
    assert list(yd.tile.tile_shape) == [th, 32], yd.tile.tile_shape
    y = ttnn.to_torch(yd).float()
    aq, bq = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    bb = ttnn.to_torch(bias).float()[:, :1, :]
    ref = torch.stack([(aq[0, j if variant == "ab" else 0] @ bq[0, e]) + bb[e] for j, e in enumerate(ids)])
    assert pcc(y.reshape(k, th, N), ref) >= 0.998
    # ttnn.sparse_matmul as a second reference only where it is right itself (its tiny-tile bias is unverified)
    yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float()
    if th == 32 or pcc(yr.reshape(k, th, N), ref) >= 0.998:
        assert pcc(y, yr) >= 0.998


def test_sparse_fallback(device):
    """what automatmul refuses (here core_grid) runs ttnn.sparse_matmul with fallback=True and raises without"""
    torch.manual_seed(0)
    a_t = to_dev(device, torch.randn(1, 1, 32, 64), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, 4, 64, 64), ttnn.bfloat8_b)
    m_t = to_dev(device, torch.tensor([[[[1.0, 0.0, 0.5, 0.0]]]]).to(torch.bfloat16), ttnn.bfloat16,
                 layout=ttnn.ROW_MAJOR_LAYOUT)
    # (tt-metal refuses core_grid together with a program config, so the call passes core_grid alone; whatever
    # ttnn.sparse_matmul does with it, the fallback does the same)
    kw = dict(sparsity=m_t, core_grid=ttnn.CoreGrid(y=1, x=2))
    with pytest.raises(ValueError, match="core_grid"):
        amm.sparse_matmul(a_t, b_t, **kw)
    try:
        yr = ttnn.sparse_matmul(a_t, b_t, **kw)
    except Exception as e:  # noqa: BLE001
        with pytest.raises(type(e)):
            amm.sparse_matmul(a_t, b_t, fallback=True, **kw)
        return
    y = amm.sparse_matmul(a_t, b_t, fallback=True, **kw)
    assert torch.equal(ttnn.to_torch(y), ttnn.to_torch(yr))
    assert amm.last_info(b_t)["mode"] == "ttnn.sparse_matmul"


def _l1_shard(kind, E, K, N, grid=(8, 1)):
    """an L1 sharded memory config for the experts [1, E, K, N] (2D view [E K, N]): height by expert (one expert per
    core), width (N over the cores), block (K over rows, N over columns)"""
    gx, gy = grid
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    if kind == "height":
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                 ttnn.ShardSpec(crs, [E * K // (gx * gy), N], ttnn.ShardOrientation.ROW_MAJOR))
    if kind == "width":
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                 ttnn.ShardSpec(crs, [E * K, N // (gx * gy)], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                             ttnn.ShardSpec(crs, [E * K // gy, N // gx], ttnn.ShardOrientation.ROW_MAJOR))


def _dram_shard(rows, N, layout="width"):
    """a DRAM-sharded output memory config over the 8 banks (2D view [rows, N]): width (N / 8 per bank) or height"""
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    if layout == "width":
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                 ttnn.ShardSpec(crs, [rows, N // 8], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM,
                             ttnn.ShardSpec(crs, [rows // 8, N], ttnn.ShardOrientation.ROW_MAJOR))


@pytest.mark.parametrize("th", [1, 4, 8, 16])
@pytest.mark.parametrize("mode", ["b", "a", "idx"])
def test_sparse_tiny_tiles(device, th, mode):
    """SPM2: activations in th x 32 tiles (tt-metal's tiny tiles; the output in th x 32 tiles, as ttnn.sparse_matmul)"""
    if mode == "b":
        run_case(device, (1, 1, th, 512), 16, 512, 512, mask_shape=(1, 1, 1, 16), k=4, th=th, nnz="exact")
    elif mode == "a":
        run_case(device, (1, 8, th, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=False,
                 th=th)
    else:
        run_case(device, (1, 1, th, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=[5, 1, 6], th=th)


@pytest.mark.parametrize("idt,odt", [("bf8", None), ("bf16", "bf8"), ("fp32", "fp32"), ("bf16", "bf4")])
def test_sparse_tiny_tile_dtypes(device, idt, odt):
    """SPM2: 16 x 32 tiles in block-float / fp32 (64 B-aligned pages: bf8 16 x 32 = 544 B in a 576 B slot)"""
    # (ttnn.sparse_matmul fails a bf4 16 x 32 output in its zero fill's host copy, "Host tensor has different page
    # config": compared where it runs)
    run_case(device, (1, 2, 16, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, idt=idt, odt=odt, th=16,
             check_tt="if_accepted")


def test_sparse_tiny_tile_compact(device):
    """SPM2: a compact [1, nnz, M, N] output in 16 x 32 tiles"""
    run_case(device, (1, 4, 16, 256), 8, 256, 512, mask_shape=(1, 4, 1, 8), k=2, nnz="exact", compact=True,
             check_tt=False, th=16)


@pytest.mark.parametrize("mode", ["b", "a", "idx"])
@pytest.mark.parametrize("wdt", ["bf8", "bf4"])
def test_sparse_transposed_tiles(device, mode, wdt):
    """SPM2: experts stored in transposed 32 x 32 tiles (transpose_tile=True, gpt-oss's packed experts): the unpacker
    transposes them back (matmul_block)"""
    if mode == "b":
        run_case(device, (1, 1, 32, 512), 16, 512, 512, mask_shape=(1, 1, 1, 16), k=4, wdt=wdt, w_tr=True,
                 check_tt="if_accepted")
    elif mode == "a":
        run_case(device, (1, 8, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=False,
                 wdt=wdt, w_tr=True, check_tt="if_accepted")
    else:
        run_case(device, (1, 1, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=[5, 1, 6], wdt=wdt,
                 w_tr=True, check_tt="if_accepted")


@pytest.mark.parametrize("kind", ["height", "width", "block"])
@pytest.mark.parametrize("mode", ["b", "a"])
def test_sparse_l1_sharded_experts(device, kind, mode):
    """SPM2: the experts L1-sharded (by expert, by column, by block), read tile by tile through their TensorAccessor"""
    E, K, N = 8, 256, 512
    mc = _l1_shard(kind, E, K, N, grid=(4, 2) if kind == "block" else (8, 1))
    if mode == "b":
        run_case(device, (1, 2, 32, K), E, K, N, mask_shape=(1, 2, 1, E), k=3, w_mc=mc, check_tt="if_accepted")
    else:
        run_case(device, (1, E, 32, K), E, K, N, mask_shape=(1, 1, 1, E), k=3, a_sparse=True, b_sparse=False, w_mc=mc,
                 check_tt="if_accepted")


@pytest.mark.parametrize("layout", ["width", "height"])
@pytest.mark.parametrize("mode", ["b", "a", "idx", "tiny"])
def test_sparse_dram_sharded_output(device, layout, mode):
    """SPM2: a DRAM-sharded output (posted writes, each page's bank from the accessor for the fence); zero fill too"""
    if mode == "b":  # output [1, 2, 8, 32, 256]: 2D [512, 256]
        run_case(device, (1, 2, 32, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3,
                 out_mc=_dram_shard(512, 256, layout), check_tt="if_accepted")
    elif mode == "a":  # output [1, 8, 32, 256]: 2D [256, 256]
        run_case(device, (1, 8, 32, 256), 8, 256, 256, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=False,
                 out_mc=_dram_shard(256, 256, layout), check_tt="if_accepted")
    elif mode == "idx":  # output [1, 1, 8, 32, 256] (k 8): 2D [256, 256]
        run_case(device, (1, 1, 32, 256), 8, 256, 256, mask_shape=(1, 1, 1, 8), kind=None, ids=list(range(8)),
                 out_mc=_dram_shard(256, 256, layout), check_tt="if_accepted")
    else:  # 16 x 32 tiles: output [1, 2, 8, 16, 256]: 2D [256, 256]
        run_case(device, (1, 2, 16, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, th=16,
                 out_mc=_dram_shard(256, 256, layout), check_tt="if_accepted")


def test_sparse_global_cb_ignored(device):
    """SPM2: global_cb is accepted and ignored, as ttnn.sparse_matmul does (its program never reads it): the result
    equals the call without it"""
    grid = device.compute_with_storage_grid_size()
    if grid.y < 2:
        pytest.skip("needs 2 rows for a dummy global CB")
    try:
        gcb = ttnn.create_global_circular_buffer(
            device,
            [(ttnn.CoreCoord(0, 0), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(0, 1))}))],
            3200)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no global circular buffer on this device: {e}")
    torch.manual_seed(0)
    a_t = to_dev(device, torch.randn(1, 2, 32, 256), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, 8, 256, 256) / 16, ttnn.bfloat8_b)
    m_t = to_dev(device, mask_of((1, 2, 1, 8), "topk", 3), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    kw = dict(sparsity=m_t, program_config=tt_cfg(device, 1, 8, 8))
    y0 = ttnn.to_torch(amm.sparse_matmul(a_t, b_t, **kw))
    y1 = ttnn.to_torch(amm.sparse_matmul(a_t, b_t, global_cb=gcb, **kw))
    assert amm.last_info(b_t)["mode"] == "sparse_matmul"
    assert torch.equal(y0, y1)


@pytest.mark.parametrize("th", [32, 16])
def test_sparse_output_tile(device, th):
    """SPM4 (F19): output_tile. tt-metal's get_output_tile (matmul_utilities.cpp) takes an override whose height is a's
    tile height and whose width is a multiple of in1's 32 (wider only for a sharded output and th <= 16); automatmul
    writes {th, 32} tiles: output_tile=[th, 32] runs, any other raises ValueError (fallback=True: ttnn.sparse_matmul)"""
    torch.manual_seed(0)
    E, K, N = 4, 256, 256
    a_t = to_dev(device, torch.randn(1, 1, th, K), ttnn.bfloat16, tile=ttnn.Tile([th, 32]) if th != 32 else None)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b)
    m_t = to_dev(device, torch.tensor([[[[1.0, 0.0, 0.5, 0.0]]]]).to(torch.bfloat16), ttnn.bfloat16,
                 layout=ttnn.ROW_MAJOR_LAYOUT)
    pc = tt_cfg(device, 1, K // 32, N // 32)
    y = amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc, output_tile=ttnn.Tile([th, 32]))
    assert list(y.tile.tile_shape) == [th, 32]
    y0 = amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc)
    assert torch.equal(ttnn.to_torch(y), ttnn.to_torch(y0))
    # (a wider override, [th, 64], is not even constructible: ttnn.Tile raises "Tile size is not valid", QB2 291827)
    for bad in ([32 if th != 32 else 16, 32],):
        with pytest.raises(ValueError, match="output_tile"):
            amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc, output_tile=ttnn.Tile(bad))


@pytest.mark.parametrize("shard", [(1, 1, 256, 256), (1, 2, 128, 256), (1, 1, 256, 128), (1, 1, 128, 128)])
def test_sparse_nd_sharded_experts(device, shard):
    """SPM4 (F20): experts L1-sharded by an ND shard spec (some with no 2D shard_spec equivalent), read tile by tile
    through their accessor; against torch, and against ttnn.sparse_matmul where it runs and matches torch"""
    torch.manual_seed(0)
    E, K, N = 8, 256, 256
    grid = device.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(8, grid, True)
    wmc = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(
        shard_shape=ttnn.Shape(list(shard)), grid=crs, orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D))
    a_t = to_dev(device, torch.randn(1, 1, 32, K), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, wmc)
    mask = torch.zeros(1, 1, 1, E)
    mask[0, 0, 0, [1, 5, 6]] = 1.0
    m_t = to_dev(device, mask.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    pc = tt_cfg(device, 1, K // 32, N // 32)
    kw = dict(sparsity=m_t, program_config=pc)
    y = ttnn.to_torch(amm.sparse_matmul(a_t, b_t, **kw)).float().reshape(E, 32, N)
    aq, bq = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    ref = torch.stack([(aq[0, 0] @ bq[0, e]) * mask[0, 0, 0, e] for e in range(E)])
    assert pcc(y, ref) >= 0.998
    try:
        yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float().reshape(E, 32, N)
    except Exception:  # noqa: BLE001  (ttnn.sparse_matmul's own acceptance: sp_ttprobe.py records it)
        return
    if pcc(yr, ref) >= 0.998:
        assert pcc(y, yr) >= 0.998



# ------------------------------------------------------------------------------------------- SPM7-T16: 32x16 experts
# DESIGN.md §2.79: sparse_matmul with the experts in 32x16 tiles (ttnn.Tile([32, 16]), as ttnn.sparse_matmul takes
# them): read in place tile by tile (Nt in 32x16 pages, bf8 / bf4 pages 544 / 288 B in 576 / 320 B slots), matmul_block
# on the LLK's in1 32x16 MOP, the output in [32, 16] tiles. Against torch (fp32 on the quantized operands) and
# ttnn.sparse_matmul on the same tensors.


@pytest.mark.parametrize("out", ["dram", "l1"])
@pytest.mark.parametrize("wdt", ["bf16", "bf8", "bf4"])
@pytest.mark.parametrize("mode", ["b", "a", "ab", "idx", "idx_ab", "compact"])
def test_sparse_t16_modes(device, mode, wdt, out):
    """every mode with 32x16 experts, each expert dtype, DRAM and L1 outputs"""
    omc = ttnn.L1_MEMORY_CONFIG if out == "l1" else ttnn.DRAM_MEMORY_CONFIG
    kw = dict(wdt=wdt, out_mc=omc, w_t16=True)
    if mode == "b":
        run_case(device, (1, 2, 32, 512), 16, 512, 512, mask_shape=(1, 2, 1, 16), k=4, **kw)
    elif mode == "a":
        run_case(device, (1, 8, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=False,
                 **kw)
    elif mode == "ab":
        run_case(device, (1, 8, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), k=3, a_sparse=True, b_sparse=True, **kw)
    elif mode == "idx":
        run_case(device, (1, 1, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=[5, 1, 6], **kw)
    elif mode == "idx_ab":
        run_case(device, (1, 3, 32, 256), 8, 256, 512, mask_shape=(1, 1, 1, 8), kind=None, ids=[5, 1, 6],
                 a_sparse=True, **kw)
    else:
        run_case(device, (1, 4, 32, 256), 8, 256, 512, mask_shape=(1, 4, 1, 8), k=2, nnz="exact", compact=True,
                 check_tt=False, **kw)


@pytest.mark.parametrize("N", [720, 1040, 16])
def test_sparse_t16_odd_n(device, N):
    """N % 32 == 16 (and N = 16): whole 32x16 pages only, the output's last page half a 32x32 tile"""
    run_case(device, (1, 1, 32, 512), 16, 512, N, mask_shape=(1, 1, 1, 16), k=4, w_t16=True, nnz="exact")


@pytest.mark.parametrize("idt,odt", [("bf8", None), ("fp32", "fp32"), ("bf16", "fp32"), ("bf4", "bf16"), ("bf16", "bf8"),
                                     ("bf16", "bf4")])
def test_sparse_t16_dtypes(device, idt, odt):
    """activation and output dtypes with 32x16 experts (an fp32 [32, 16] page is 2048 B; bf8 / bf4 pages 544 / 288 B in
    576 / 320 B slots, the default output dtype is the activation's)"""
    run_case(device, (1, 2, 32, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, idt=idt, odt=odt, w_t16=True,
             check_tt="if_accepted" if (odt or idt) in ("bf8", "bf4") else True)


@pytest.mark.parametrize("fid", ["LoFi", "HiFi2", "HiFi4"])
def test_sparse_t16_decode(device, fid):
    """decode-shaped b-sparse (qwen36-like gate / up: 64 experts, top-8 union) with 32x16 bf8 experts, each fidelity"""
    torch.manual_seed(0)
    E, K, N = 64, 1024, 512
    a_t = to_dev(device, torch.randn(1, 1, 32, K), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, tile=ttnn.Tile([32, 16]))
    mask = mask_of((1, 1, 1, E), "topk", 8)
    m_t = to_dev(device, mask, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    kw = dict(sparsity=m_t, program_config=tt_cfg(device, 1, K // 32, N // 16), compute_kernel_config=ckc)
    y = amm.sparse_matmul(a_t, b_t, **kw)
    assert amm.last_info(b_t)["mode"] == "sparse_matmul"
    assert list(y.tile.tile_shape) == [32, 16]
    yt = ttnn.to_torch(y).float().reshape(E, 32, N)
    aq, bq = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    act = active(mask).reshape(-1)
    ref = torch.stack([aq[0, 0] @ bq[0, e] for e in range(E)])
    assert torch.all(yt[~act] == 0)
    assert pcc(yt[act], ref[act]) >= (0.99 if fid == "LoFi" else 0.998)
    yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float().reshape(E, 32, N)
    assert pcc(yt[act], yr[act]) >= 0.998


def test_sparse_t16_indexed_bias(device):
    """the indexed mode's per-group bias in 32x16 tiles ([E, 32, N], the in1 tile width, as ttnn.sparse_matmul)"""
    torch.manual_seed(0)
    E, K, N, ids = 8, 256, 512, [5, 1, 6]
    k = len(ids)
    a_t = to_dev(device, torch.randn(1, 1, 32, K), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, tile=ttnn.Tile([32, 16]))
    m_t = to_dev(device, torch.zeros(1, 1, 1, E, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ix = ttnn.from_torch(torch.tensor(ids, dtype=torch.int32).reshape(1, 1, 1, -1), dtype=ttnn.uint16,
                         layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    bias_rows = torch.randn(E, 1, N)
    bias = to_dev(device, torch.cat([bias_rows, torch.zeros(E, 31, N)], dim=1), ttnn.bfloat16,
                  tile=ttnn.Tile([32, 16]))
    kw = dict(sparsity=m_t, indices=ix, bias=bias, program_config=tt_cfg(device, 1, K // 32, N // 16))
    yd = amm.sparse_matmul(a_t, b_t, **kw)
    assert list(yd.tile.tile_shape) == [32, 16]
    y = ttnn.to_torch(yd).float().reshape(k, 32, N)
    aq, bq = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    bb = ttnn.to_torch(bias).float()[:, :1, :]
    ref = torch.stack([(aq[0, 0] @ bq[0, e]) + bb[e] for e in ids])
    assert pcc(y, ref) >= 0.998
    yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float().reshape(k, 32, N)
    assert pcc(y, yr) >= 0.998


@pytest.mark.parametrize("kind", ["l1", "l1_height", "l1_width", "l1_block", "dram_height"])
def test_sparse_t16_expert_layouts(device, kind):
    """32x16 experts L1 interleaved, L1-sharded (by expert, by column, by block) and DRAM HEIGHT_SHARDED by expert"""
    E, K, N = 8, 256, 512
    if kind == "l1":
        mc = ttnn.L1_MEMORY_CONFIG
    elif kind == "dram_height":
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM,
                               ttnn.ShardSpec(crs, [K, N], ttnn.ShardOrientation.ROW_MAJOR))
    else:
        k2 = kind.split("_")[1]
        mc = _l1_shard(k2, E, K, N, grid=(4, 2) if k2 == "block" else (8, 1))
    run_case(device, (1, 2, 32, K), E, K, N, mask_shape=(1, 2, 1, E), k=3, w_mc=mc, w_t16=True, check_tt="if_accepted")


@pytest.mark.parametrize("layout", ["width", "height"])
def test_sparse_t16_dram_sharded_output(device, layout):
    """a DRAM-sharded output in [32, 16] tiles (posted writes; each page's bank from the accessor for the fence)"""
    run_case(device, (1, 2, 32, 256), 8, 256, 256, mask_shape=(1, 2, 1, 8), k=3, w_t16=True,
             out_mc=_dram_shard(512, 256, layout), check_tt="if_accepted")


def test_sparse_t16_sharded_activation(device):
    """an L1 height-sharded activation (32x32 tiles) with 32x16 experts"""
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    amc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(crs, [32, 256], ttnn.ShardOrientation.ROW_MAJOR))
    run_case(device, (1, 2, 32, 256), 8, 256, 512, mask_shape=(1, 2, 1, 8), k=3, a_mc=amc, w_t16=True,
             check_tt="if_accepted")


def test_sparse_t16_output_tile(device):
    """output_tile [32, 16] runs (the default), [32, 32] raises ValueError"""
    torch.manual_seed(0)
    E, K, N = 4, 256, 256
    a_t = to_dev(device, torch.randn(1, 1, 32, K), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, tile=ttnn.Tile([32, 16]))
    m_t = to_dev(device, torch.tensor([[[[1.0, 0.0, 0.5, 0.0]]]]).to(torch.bfloat16), ttnn.bfloat16,
                 layout=ttnn.ROW_MAJOR_LAYOUT)
    pc = tt_cfg(device, 1, K // 32, N // 16)
    y = amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc, output_tile=ttnn.Tile([32, 16]))
    assert list(y.tile.tile_shape) == [32, 16]
    with pytest.raises(ValueError, match="output_tile"):
        amm.sparse_matmul(a_t, b_t, sparsity=m_t, program_config=pc, output_tile=ttnn.Tile([32, 32]))


@pytest.mark.parametrize("case", ["tiny_a", "transposed"])
def test_sparse_t16_refused(device, case):
    """refused before any device work (ValueError), and run by ttnn.sparse_matmul with fallback=True: an activation in
    16x32 tiles (no [16, 16] output tile here; no retile, T-2 / T-3), transposed 32x16 tiles (no transposed in1 32x16
    MOP on Blackhole)"""
    torch.manual_seed(0)
    E, K, N = 4, 256, 256
    th = 16 if case == "tiny_a" else 32
    a_t = to_dev(device, torch.randn(1, 1, th, K), ttnn.bfloat16, tile=ttnn.Tile([th, 32]) if th != 32 else None)
    tile = ttnn.Tile([32, 16], transpose_tile=True) if case == "transposed" else ttnn.Tile([32, 16])
    try:
        b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, tile=tile)
    except Exception as e:  # noqa: BLE001  (a transposed 32x16 tile may not be constructible)
        pytest.skip(f"not constructible: {e}")
    m_t = to_dev(device, torch.tensor([[[[1.0, 0.0, 0.5, 0.0]]]]).to(torch.bfloat16), ttnn.bfloat16,
                 layout=ttnn.ROW_MAJOR_LAYOUT)
    kw = dict(sparsity=m_t, program_config=tt_cfg(device, 1, K // 32, N // 16))
    with pytest.raises(ValueError):
        amm.sparse_matmul(a_t, b_t, **kw)
    try:
        yr = ttnn.sparse_matmul(a_t, b_t, **kw)
    except Exception as e:  # noqa: BLE001
        with pytest.raises(type(e)):
            amm.sparse_matmul(a_t, b_t, fallback=True, **kw)
        return
    y = amm.sparse_matmul(a_t, b_t, fallback=True, **kw)
    assert amm.last_info(b_t)["mode"] == "ttnn.sparse_matmul"
    assert torch.equal(ttnn.to_torch(y), ttnn.to_torch(yr))



@pytest.mark.parametrize("odt", ["bf8", "bf4"])
@pytest.mark.parametrize("mode", ["b", "a"])
def test_sparse_t16_bfp_out(device, mode, odt):
    """bf8 / bf4 outputs with 32x16 experts: the sparse writer moves whole 64 B-aligned [32, 16] pages (576 / 320 B
    slots, AMM_OUT_TB), so its fence read-back is 64 B-aligned (NAT8-2's dense fault was a 32 B-off read-back); 8 calls
    must agree (NAT8-2's failure was intermittent and die-dependent) and match torch, and ttnn.sparse_matmul where it is
    right itself"""
    torch.manual_seed(0)
    E, K, N = 8, 512, 512
    a_shape = (1, 2, 32, K) if mode == "b" else (1, E, 32, K)
    a_t = to_dev(device, torch.randn(*a_shape), ttnn.bfloat16)
    b_t = to_dev(device, torch.randn(1, E, K, N) / math.sqrt(K), ttnn.bfloat8_b, tile=ttnn.Tile([32, 16]))
    mask = mask_of((1, 2, 1, E) if mode == "b" else (1, 1, 1, E), "topk", 3)
    m_t = to_dev(device, mask, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    kw = dict(sparsity=m_t, program_config=tt_cfg(device, 1, K // 32, N // 16), dtype=DT[odt],
              is_input_a_sparse=mode == "a", is_input_b_sparse=mode == "b")
    a_q, b_q = ttnn.to_torch(a_t).float(), ttnn.to_torch(b_t).float()
    ref, act = expected(a_q, b_q, mask, None, mode == "a", mode == "b")
    ref, act = ref.reshape(-1, 32, N), act.reshape(-1)
    ys = []
    for _ in range(8):
        y = amm.sparse_matmul(a_t, b_t, **kw)
        assert list(y.tile.tile_shape) == [32, 16]
        ys.append(ttnn.to_torch(y).float().reshape(-1, 32, N))
    assert amm.last_info(b_t)["mode"] == "sparse_matmul"
    for y in ys[1:]:
        assert torch.equal(y, ys[0]), "calls differ"
    y = ys[0]
    assert torch.all(y[~act] == 0)
    floor = 0.995 if odt == "bf8" else 0.97
    assert pcc(y[act], ref[act]) >= floor, pcc(y[act], ref[act])
    try:
        yr = ttnn.to_torch(ttnn.sparse_matmul(a_t, b_t, **kw)).float().reshape(-1, 32, N)
    except Exception:  # noqa: BLE001
        return
    if torch.all(yr[~act] == 0) and pcc(yr[act], ref[act]) >= floor:
        assert pcc(y[act], yr[act]) >= floor
