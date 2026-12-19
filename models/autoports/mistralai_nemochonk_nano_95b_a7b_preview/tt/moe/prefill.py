"""MoE prefill stage (ARCH.md §5) over a chunk of T tokens, TP=4. API per DESIGN.md "Shared helpers and the prefill
stage API":

    w = prepare_moe_weights(mesh, block)        # on-disk caches (experts: tt/moe/layout.py files; rest: common.cached)
    z = moe_prefill(w, g, u)                    # g, u: replicated bf16 [1,1,T,3072], T % 32 == 0
                                                # -> per-chip partial [1,1,T,3072] bf16 (routed + shared), before the
                                                #    block's final all-reduce

Routed path (v1):
  router logits r = u W_gate^T on device (fp32 out, HiFi4, replicated gate) -> host: sigmoid, + bias, top-10 (stable,
  ties to the lower index), weights p/sum*3.16, expert-sorted row plan (each expert's rows padded to 32);
  x = u W_down^T (bf16, replicated) -> gather rows into expert order (ttnn.embedding) -> X_g [Npad, 768];
  experts: one generic_op (kernels/prefill_experts_*.cpp), expert-parallel, reading the decode weight layout
  (chip-local 1024 hidden slice), Y_g [Npad, 768] bf16 = this chip's partial over its hidden slice;
  combine: Y_g * w_row, gather back slot-major [10*T, 768] (embedding), sum over slots (fp32) -> all_reduce
  -> RMSNorm (routed_expert_norm) -> mesh_partition (192 latent per chip) -> W_up row-split -> routed partial.
Shared expert: W1s column-split, relu(16 tanh(./16))^2, W2s row-split (bfp8, like glue.DenseFFN).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn

from ..fused.program import crs as merged_crs  # few rectangles: launch cost scales with range count

from .. import ckpt
from ..common import all_gather, all_reduce, cached, compute_cfg, heartbeat
from . import layout as L

KDIR = Path(__file__).resolve().parent / "kernels"
CB_X, CB_W1, CB_W2, CB_H, CB_Y = 0, 1, 2, 3, 4
MT_MAX = 8  # row tiles (256 rows) per work entry; L1: x 384 KB + h 512 KB + w 122 KB + y 32 KB
MAXE = 40  # work entries per core (fixed runtime-arg count keeps the program cache hit)
RT_FIXED = 4
SCALE = 3.16


@dataclass
class MoEWeights:
    mesh: object
    block: object
    fmt: str
    gate_t: object  # [1,1,3072,128] bf16, output-column split: chip c holds experts 128c..128c+127
    bias: torch.Tensor  # fp32 [512] (host)
    down_t: object  # [1,1,3072,192] bf16, output-column split: chip c holds latent 192c..192c+191
    experts: object  # uint32 rows, layout.py, per-chip shard
    norm: object  # rms_norm gamma ROW_MAJOR [1,1,24,32] bf16 replicated
    up_t: object  # [1,1,768,3072] bf16, rows split (192 per chip)
    s1_t: object  # [1,1,3072,4096] bfp8, cols split
    s2_t: object  # [1,1,4096,3072] bfp8, rows split
    bias_t: object = None  # [1,1,32,512] fp32 tile, every row = router_biases (device router)
    fidelity: str = "hifi2"  # routed-expert matmuls
    timings: dict = field(default_factory=dict)
    gd_t: object = None  # [1,1,3072,320] bf16 per chip: [gate_c (128) | down_c (192)], one fused linear (gate_down)


def upload_experts(mesh, block_idx, fmt="bfp8"):
    with heartbeat(f"upload experts b{block_idx}", every=30):
        rows = torch.cat([L.load_chip_rows(block_idx, c, fmt) for c in range(L.TP)], dim=0)
        t = ttnn.from_torch(rows.view(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        t = ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return t


def prepare_moe_weights(mesh, block, fmt="bfp8", fidelity="hifi2") -> MoEWeights:
    pre = ckpt.sub(block, "ffn")
    tag = f"moe_b{block.idx:02d}"
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def lin_t(name):
        return lambda: ckpt.linear(pre + name).t().contiguous().unsqueeze(0).unsqueeze(0)

    if not all(os.path.exists(L.cache_path(block.idx, c, fmt)) for c in range(L.TP)):
        with heartbeat(f"convert experts b{block.idx}", every=30):
            L.convert_block(block, fmt)
    # gate and down-proj split by output column (one copy, shared with the fused decode layer); prefill all-gathers
    col = ttnn.ShardTensorToMesh(mesh, dim=3)
    gate_t = cached(mesh, f"{tag}_gate_c", lin_t("gate"), col, ttnn.bfloat16)
    down_t = cached(mesh, f"{tag}_down_c", lin_t("routed_expert_down_proj"), col, ttnn.bfloat16)
    up_t = cached(mesh, f"{tag}_up_t", lin_t("routed_expert_up_proj"), ttnn.ShardTensorToMesh(mesh, dim=2),
                  ttnn.bfloat16)
    s1_t = cached(mesh, f"{tag}_s1_t", lin_t("shared_experts.w1"), ttnn.ShardTensorToMesh(mesh, dim=3),
                  ttnn.bfloat8_b)
    s2_t = cached(mesh, f"{tag}_s2_t", lin_t("shared_experts.w2"), ttnn.ShardTensorToMesh(mesh, dim=2),
                  ttnn.bfloat8_b)
    norm = cached(mesh, f"{tag}_latnorm", lambda: ckpt.vec(pre + "routed_expert_norm.weight").reshape(1, 1, -1, 32),
                  rep, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    bias = ckpt.vec(pre + "router_biases").float()
    bias_t = cached(mesh, f"{tag}_bias_rows", lambda: bias.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(), rep,
                    ttnn.float32)
    experts = upload_experts(mesh, block.idx, fmt)

    def gd():  # chip c's columns: gate experts 128c.. | latent 192c..
        gt, dt = lin_t("gate")(), lin_t("routed_expert_down_proj")()
        ng, nx = gt.shape[-1] // L.TP, dt.shape[-1] // L.TP
        return torch.cat([torch.cat([gt[..., c * ng:(c + 1) * ng], dt[..., c * nx:(c + 1) * nx]], dim=-1)
                          for c in range(L.TP)], dim=-1)

    gd_t = cached(mesh, f"{tag}_gd_c", gd, col, ttnn.bfloat16)
    w = MoEWeights(mesh, block, fmt, gate_t, bias, down_t, experts, norm, up_t, s1_t, s2_t, bias_t, fidelity)
    w.gd_t = gd_t
    return w


# ----------------------------------------------------------------------------------------------- routing (host)
def route_host(logits: torch.Tensor, bias: torch.Tensor):
    """logits fp32 [T, 512] -> ids [T, 10] (stable: ties to the lower index, NaN key sorts first), wts [T, 10]."""
    p = torch.sigmoid(logits)
    key = p + bias
    key = torch.where(torch.isnan(key), torch.full_like(key, float("inf")), key)
    ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, : L.TOPK]
    wts = p.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * SCALE
    return ids, wts


@dataclass
class Plan:
    npad: int  # rows of X_g / Y_g (multiple of 32)
    gather_idx: torch.Tensor  # int32 [npad]: token of each X_g row (pad rows: 0)
    row_w: torch.Tensor  # fp32 [npad]: routing weight of each row (pad rows: 0)
    slot_rows: torch.Tensor  # int32 [10*T]: X_g row of (slot s, token t) at s*T + t
    entries: list  # (expert, row_tile0, mt)


def make_plan(ids: torch.Tensor, wts: torch.Tensor) -> Plan:
    T = ids.shape[0]
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=L.E)
    padded = ((counts + 31) // 32) * 32
    starts = torch.cumsum(padded, 0) - padded
    npad = int(padded.sum())
    sorted_e = flat[order]
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(flat.numel()) - first[sorted_e]
    rows = starts[sorted_e] + rank  # X_g row of order[i]
    gather_idx = torch.zeros(npad, dtype=torch.int32)
    row_w = torch.zeros(npad, dtype=torch.float32)
    gather_idx[rows] = (order // L.TOPK).int()
    row_w[rows] = wts.reshape(-1)[order].float()
    row_of_flat = torch.empty_like(rows)
    row_of_flat[order] = rows
    slot_rows = row_of_flat.reshape(T, L.TOPK).t().reshape(-1).int()
    entries = []
    for e in torch.nonzero(counts).flatten().tolist():
        mt, r0 = int(padded[e]) // 32, int(starts[e]) // 32
        n = math.ceil(mt / MT_MAX)
        base, extra = divmod(mt, n)
        for i in range(n):
            m = base + (1 if i < extra else 0)
            entries.append((e, r0, m))
            r0 += m
    return Plan(npad, gather_idx, row_w, slot_rows, entries)


def assign(entries, n_cores):
    """LPT: cost ~ max(compute, weight stream) per entry; returns per-core entry lists."""
    cost = [max(36.0 * m, 70.0) + 10.0 for _, _, m in entries]
    loads = [0.0] * n_cores
    out = [[] for _ in range(n_cores)]
    for i in sorted(range(len(entries)), key=lambda i: -cost[i]):
        c = min(range(n_cores), key=lambda c: (len(out[c]) >= MAXE, loads[c]))
        assert len(out[c]) < MAXE, "too many work entries; raise MAXE or MT_MAX"
        out[c].append(entries[i])
        loads[c] += cost[i]
    return out, max(loads)


# --------------------------------------------------------------------------------------------- experts program
def expert_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


def build_expert_program(w: MoEWeights, x_g, y_g, per_core, cores):
    tb = L.tile_bytes(w.fmt)
    wdt = ttnn.bfloat8_b if w.fmt == "bfp8" else ttnn.bfloat4_b
    crs = merged_crs(cores)
    t32 = ttnn.TileDescriptor(ttnn.Tile([32, 32]))

    def cb(idx, dt, page, n):
        return ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page, tile=t32)])

    cbs = [
        cb(CB_X, ttnn.bfloat16, 2048, MT_MAX * L.K_TILES),
        cb(CB_W1, wdt, tb, 2 * L.K_TILES),
        cb(CB_W2, wdt, tb, 2 * L.H_TILES),
        cb(CB_H, ttnn.bfloat16, 2048, MT_MAX * L.H_TILES),
        cb(CB_Y, ttnn.bfloat16, 2048, 2 * MT_MAX),
    ]
    rr = ttnn.RuntimeArgs()
    wr = ttnn.RuntimeArgs()
    cr = ttnn.RuntimeArgs()
    for c, ents in zip(cores, per_core):
        a = [x_g.buffer_address(), w.experts.buffer_address(), L.expert_stride(w.fmt), len(ents)]
        for e, r0, m in ents:
            a += [e, r0, m]
        a += [0] * (RT_FIXED + 3 * MAXE - len(a))
        rr[c.x][c.y] = a
        wr[c.x][c.y] = [y_g.buffer_address()] + a[1:]
        cr[c.x][c.y] = a
    fid = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2,
           "hifi4": ttnn.MathFidelity.HiFi4}[w.fidelity]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_experts_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_X, CB_W1, CB_W2, tb, MT_MAX], runtime_args=rr,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                                       noc=ttnn.NOC.NOC_1)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_experts_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_Y, MT_MAX], runtime_args=wr,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                       noc=ttnn.NOC.NOC_0)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_experts_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_X, CB_W1, CB_W2, CB_H, CB_Y, MT_MAX], runtime_args=cr,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run_experts(w: MoEWeights, x_g, plan: Plan):
    mesh = w.mesh
    y_g = ttnn.empty([1, 1, plan.npad, L.LATENT], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                     memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cores = expert_cores(mesh)
    per_core, _ = assign(plan.entries, len(cores))
    prog = build_expert_program(w, x_g, y_g, per_core, cores)
    ttnn.generic_op([x_g, w.experts, y_g], prog)
    return y_g


# ---------------------------------------------------------------------------------------------------- the stage
def _rep(mesh, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def moe_prefill_v1(w: MoEWeights, g, u, return_debug=False):
    mesh = w.mesh
    T = u.shape[-2]
    assert T % 32 == 0
    tm = w.timings
    hi4 = compute_cfg("hifi4")
    t0 = time.perf_counter()
    # router (fp32 logits) -> host routing plan
    logits = router_logits(w, u)
    r = ttnn.to_torch(ttnn.get_device_tensors(logits)[0]).float().reshape(T, L.E)
    ttnn.deallocate(logits)
    t1 = time.perf_counter()
    ids, wts = route_host(r, w.bias)
    plan = make_plan(ids, wts)
    t2 = time.perf_counter()
    gidx = _rep(mesh, plan.gather_idx.reshape(1, -1), ttnn.uint32)
    roww = _rep(mesh, plan.row_w.reshape(1, 1, -1, 1), ttnn.float32, ttnn.TILE_LAYOUT)
    slots = _rep(mesh, plan.slot_rows.reshape(1, -1), ttnn.uint32)
    # latent down-proj, gather rows into expert order
    x = latent_x(w, u)  # [1,1,T,768]
    x_rm = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (T, L.LATENT))
    ttnn.deallocate(x)
    x_g = ttnn.embedding(gidx, x_rm, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)  # [1, npad, 768]
    x_g = ttnn.reshape(x_g, (1, 1, plan.npad, L.LATENT))
    y_g = run_experts(w, x_g, plan)
    ttnn.deallocate(x_g)
    # combine: weight rows, back to (slot, token) order, sum slots
    y_w = ttnn.multiply(ttnn.typecast(y_g, ttnn.float32), roww)
    ttnn.deallocate(y_g)
    y_rm = ttnn.reshape(ttnn.to_layout(y_w, ttnn.ROW_MAJOR_LAYOUT), (plan.npad, L.LATENT))
    ttnn.deallocate(y_w)
    ys = ttnn.embedding(slots, y_rm, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)  # [1, 10T, 768]
    ttnn.deallocate(y_rm)
    ys = ttnn.reshape(ys, (1, L.TOPK, T, L.LATENT))
    acc = ttnn.sum(ys, dim=1, keepdim=True, compute_kernel_config=hi4)  # [1,1,T,768] fp32 chip partial
    ttnn.deallocate(ys)
    acc = all_reduce(acc)
    rn = ttnn.rms_norm(acc, epsilon=ckpt.EPS, weight=w.norm, compute_kernel_config=hi4)
    ttnn.deallocate(acc)
    rn = ttnn.typecast(rn, ttnn.bfloat16) if rn.dtype != ttnn.bfloat16 else rn
    rn_p = ttnn.mesh_partition(rn, dim=3, cluster_axis=1)  # [1,1,T,192]
    routed = ttnn.linear(rn_p, w.up_t, dtype=ttnn.bfloat16, compute_kernel_config=hi4)
    ttnn.deallocate(rn_p)
    # shared expert (sees g)
    hi2 = compute_cfg("hifi2")
    h = ttnn.linear(g, w.s1_t, dtype=ttnn.bfloat16, compute_kernel_config=hi2)
    t = ttnn.tanh(ttnn.multiply(h, 1.0 / 16.0), fast_and_approximate_mode=False)
    ttnn.deallocate(h)
    t = ttnn.relu(ttnn.multiply(t, 16.0))
    a = ttnn.multiply(t, t)
    ttnn.deallocate(t)
    shared = ttnn.linear(a, w.s2_t, dtype=ttnn.bfloat16, compute_kernel_config=hi2)
    ttnn.deallocate(a)
    z = ttnn.add(routed, shared)
    ttnn.deallocate(shared)
    tm.update(router_dev_and_read=t1 - t0, routing_host=t2 - t1, entries=len(plan.entries), npad=plan.npad)
    for tt_ in (gidx, roww, slots, x_rm):
        ttnn.deallocate(tt_)
    if return_debug:
        return z, dict(ids=ids, wts=wts, routed=routed, rn=rn, plan=plan, logits=r)
    ttnn.deallocate(routed)
    ttnn.deallocate(rn)
    return z


# ===================================================================================== v2: routing on device, no plan
MT2 = int(os.environ.get("NEMO_MOE_MT", "6"))  # row tiles per chunk (192 rows at 6)
W2W = int(os.environ.get("NEMO_MOE_W2W", "2"))  # latent tiles per W2 n-block (2: 64-tile blocks fit the L1 contract)

# L1 contract (doc/DESIGN.md): the decode step's resident buffers own the top 320 KB of every core's L1, so every
# prefill program's static CBs must fit in tt/gdp/chunked.py l1_cb_budget(mesh) bytes on every core.
# Explicit matmul program configs (bench_moe_mm, with the decode L1 reserved: the auto configs shrink their blocks once
# the top 320 KB are taken). T=8192 per chip, auto -> pinned (ms, host-timed incl. dispatch): gate 0.318 -> 0.264,
# down 0.328 -> 0.264, s1 0.376 -> 0.297 (1D, M over all cores, whole N per core, in0 block 8, out blocks of 4 row
# tiles); up 0.295 -> 0.261, s2 0.325 -> 0.258 (2D, M over grid rows, N over columns, out blocks of 4 row tiles).
MM_PIN_MIN_T = 1024


def _rowinv():
    """NEMOCHONK_PREFILL_ROWINV (tt/common.py, opt-in): per-token results independent of T (batched rows == rows one by
    one): pinned matmul configs at every T (their K blocking depends on K only) and the same gate/down path at every
    T (the split gate + down linears; the fused gate_down only above GD_FUSED_MIN_T otherwise)."""
    from .. import common

    return common._ROWINV


def _sub(obh, pn):
    sw = max(d for d in range(1, 5) if pn % d == 0)
    sh = max(d for d in range(1, 5) if obh % d == 0 and d * sw <= 4)
    return sh, sw


def mm_cfg(mesh, T, K, N, obh=4):
    """Program config of [T, K] x [K, N] for T >= MM_PIN_MIN_T (else None: auto). Narrow N (<= 320): 1D over all
    cores (in1 multicast); wide N: 2D."""
    if T < MM_PIN_MIN_T and not _rowinv():
        return None
    g = mesh.compute_with_storage_grid_size()
    m, k, n = T // 32, K // 32, N // 32
    bw = max(b for b in (1, 2, 3, 4, 6, 8) if k % b == 0)
    if N <= 320:
        pm = -(-m // (g.x * g.y))
        ob = min(obh, pm)
        pm = -(-pm // ob) * ob
        sh, sw = _sub(ob, n)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(g.x, g.y), in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
            out_block_h=ob, out_block_w=n, per_core_M=pm, per_core_N=n, fuse_batch=True, fused_activation=None,
            mcast_in0=False)
    nx = min(g.x, n)
    pn = -(-n // nx)
    pm = -(-m // g.y)
    ob = min(obh, pm)
    pm = -(-pm // ob) * ob
    sh, sw = _sub(ob, pn)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(nx, g.y), in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None, out_block_h=ob, out_block_w=pn)


def lin(x, wt, dtype, cfg):
    """ttnn.linear with the pinned program config for this shape (per chip)."""
    T, K, N = x.shape[-2], x.shape[-1], wt.shape[-1]
    return ttnn.linear(x, wt, dtype=dtype, compute_kernel_config=cfg, program_config=mm_cfg(x.device(), T, K, N))


CB_BYTES = {}  # program name -> static CB bytes per core of the last build (tests print them)
_BUDGET = {}


def cb_budget(mesh):
    from ..gdp.chunked import l1_cb_budget

    if "b" not in _BUDGET:  # one mesh per process
        _BUDGET["b"] = l1_cb_budget(mesh)
    return _BUDGET["b"]


def cbs_bytes(cbs):
    return sum((c.total_size + 31) // 32 * 32 for c in cbs)


def check_cbs(mesh, name, cbs):
    cb_budget(mesh)
    used = cbs_bytes(cbs)
    assert used <= _BUDGET["b"], f"{name}: static CBs {used} B > L1 contract budget {_BUDGET['b']} B"
    CB_BYTES[name] = (used, _BUDGET["b"])
PLAN_A = int(os.environ.get("NEMO_MOE_PLAN_A", "6"))  # item cost = max(A, row tiles) + 1: the weight read in row tiles


def _tacc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cbd(crs, idx, dt, page, n, tile=None):
    fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page,
                                 **({"tile": ttnn.TileDescriptor(ttnn.Tile(tile))} if tile else {}))
    return ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[fd])


def _rm(mesh, shape, dtype):
    return ttnn.empty(shape, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def router_layout(T, n_cores):
    """Router ranges: (rows per range (multiple of 8), number of ranges <= n_cores). A range may cover part of a
    tile row; its core then runs the sigmoid on the whole tile row but the top-k only on its rows."""
    rows = math.ceil(T / n_cores / 8) * 8
    return rows, math.ceil(T / rows)


def _tile_split(n_tr, n_cores):
    per = math.ceil(n_tr / n_cores)
    return per, math.ceil(n_tr / per)


def _cc_u2d(u2d):
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    cc.unpack_to_dest_mode = u2d
    return cc


def router_program(logits, bias_t, route_t, bcnt, blist, T, cores, G, dbg_addr=0, n_valid=None, valid=None):
    n_tr = T // 32
    capr, n_rc = router_layout(T, len(cores))
    use = cores[:n_rc]
    crs = merged_crs(use)
    CB_L, CB_B, CB_P, CB_K, CB_O = 0, 1, 2, 3, 4
    SEM_GO, SEM_DONE = 0, 1  # writer -> reader: p/key of tile row i are in; reader -> writer: its rows are done
    out_bytes = 32 * 128 + 512 * 4 + G * 64 + 64 + 512 * capr * 8
    cbs = [_cbd(crs, CB_L, ttnn.float32, 4096, 16, [32, 32]), _cbd(crs, CB_B, ttnn.float32, 4096, 16, [32, 32]),
           _cbd(crs, CB_P, ttnn.float32, 4096, 16, [32, 32]), _cbd(crs, CB_K, ttnn.float32, 4096, 16, [32, 32]),
           _cbd(crs, CB_O, ttnn.uint32, out_bytes, 1)]
    CB_V = 5  # PF_VALID: one 128 B page (the valid words of the current tile row)
    if valid is not None:
        cbs.append(_cbd(crs, CB_V, ttnn.uint32, 128, 1))
    check_cbs(logits.device(), "router", cbs)
    rr, cr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for rc, c in enumerate(use):
        r0, r1 = rc * capr, min(T, (rc + 1) * capr)
        tr0, tr1 = r0 // 32, (r1 + 31) // 32
        n = tr1 - tr0
        rr[c.x][c.y] = [logits.buffer_address(), bias_t.buffer_address(), tr0, n, r0, r1]
        cr[c.x][c.y] = [n]
        wr[c.x][c.y] = [route_t.buffer_address(), bcnt.buffer_address(), blist.buffer_address(), tr0, n, rc, r0, r1,
                        dbg_addr, T if n_valid is None else n_valid] + ([valid.buffer_address()] if valid is not None else [])
    vct, vdef = (_tacc(valid) + [CB_V], [("PF_VALID", "1")]) if valid is not None else ([], [])
    u2d = [ttnn.UnpackToDestMode.Default] * 64
    u2d[CB_L] = ttnn.UnpackToDestMode.UnpackToDestFp32
    u2d[CB_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_router_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_L, CB_B] + _tacc(logits) + _tacc(bias_t)
                              + [CB_P, CB_K, CB_O, SEM_GO, SEM_DONE], runtime_args=rr,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_router_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_L, CB_B, CB_P, CB_K], runtime_args=cr,
                              config=_cc_u2d(u2d)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_router_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_P, CB_K, CB_O, capr, G] + _tacc(route_t) + _tacc(bcnt)
                              + _tacc(blist) + [SEM_GO, SEM_DONE] + vct, defines=vdef, runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=SEM_GO, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_DONE, core_ranges=crs, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def experts_program(w: MoEWeights, bcnt, blist, x_rm, ys, T, n_rc, cores, dbg_addr=0):
    G = len(cores)
    tb = L.tile_bytes(w.fmt)
    wdt = ttnn.bfloat8_b if w.fmt == "bfp8" else ttnn.bfloat4_b
    crs = merged_crs(cores)
    (CB_LIST, CB_CTL, CB_XRM, CB_WT, CB_W1, CB_W2, CB_CNT, CB_X2, CB_H2, CB_YRM, CB_PLAN, CB_TK) = range(12)
    list_cap = MT2 * 32  # the reader gathers one work item's window of an expert's list (<= MT2 row tiles)
    capr = router_layout(T, G)[0]
    # load-balanced plan (prefill_moe_reader.cpp PF_PLAN): [G][16] totals | [G][TE] table | items scratch
    max_items = L.E + math.ceil((L.TOPK * T / 32 + L.E) / MT2) + 1
    plan_maxi = max(12, math.ceil(max_items / G) + 2)  # per-core table capacity; G * plan_maxi > every item count
    TE = 1 + 2 * plan_maxi
    plan_bytes = G * 64 + G * TE * 4 + max_items * 8
    cbs = [
        _cbd(crs, CB_LIST, ttnn.uint32, 64 + MT2 * 32 * 8, 2),  # one page per chunk
        _cbd(crs, CB_CTL, ttnn.uint32, 16, 2),
        _cbd(crs, CB_XRM, ttnn.bfloat16, 32 * 768 * 2, 1, [32, 32]),  # 2 pages when the budget allows (below)
        _cbd(crs, CB_WT, ttnn.float32, 4096, MT2, [32, 32]),
        _cbd(crs, CB_W1, wdt, tb, 3 * L.K_TILES, [32, 32]),  # 3 units: 2 reads in flight + 1 in compute
        _cbd(crs, CB_W2, wdt, tb, 2 * 32 * W2W, [32, 32]),  # 2 n-blocks: reads overlap the compute
        _cbd(crs, CB_CNT, ttnn.uint32, n_rc * 64 + 8 * capr * 8 + list_cap * 8, 1),  # counts, 8 landing slots, window
        _cbd(crs, CB_X2, ttnn.bfloat16, 2048, MT2 * L.K_TILES, [32, 32]),
        _cbd(crs, CB_H2, ttnn.bfloat16, 2048, MT2 * L.H_TILES, [32, 32]),
        _cbd(crs, CB_YRM, ttnn.bfloat16, 32 * 32 * W2W * 2, 2, [32, 32]),
        _cbd(crs, CB_PLAN, ttnn.uint32, (plan_bytes + 31) // 32 * 32, 1),
        _cbd(crs, CB_TK, ttnn.uint32, 64, 1),  # compute end-of-work page -> writer
    ]
    if cbs_bytes(cbs) + 32 * 768 * 2 <= cb_budget(w.mesh):  # second x-rows page: the gather runs a page ahead
        cbs[2] = _cbd(crs, CB_XRM, ttnn.bfloat16, 32 * 768 * 2, 2, [32, 32])
    check_cbs(w.mesh, "experts", cbs)
    SEM_IN, SEM_PLAN = 0, 1
    xy = [w.mesh.worker_core_from_logical_core(c) for c in cores]
    packed = [p.x | (p.y << 16) for p in xy]
    rr, cr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for gi, c in enumerate(cores):
        e_lo, e_hi = gi * L.E // G, (gi + 1) * L.E // G
        rr[c.x][c.y] = [bcnt.buffer_address(), blist.buffer_address(), x_rm.buffer_address(),
                        w.experts.buffer_address(), L.expert_stride(w.fmt), n_rc, gi, e_lo, e_hi, dbg_addr,
                        PLAN_A, xy[0].x, xy[0].y, SEM_IN, SEM_PLAN] + (packed if gi == 0 else [])
        cr[c.x][c.y] = []
        wr[c.x][c.y] = [ys.buffer_address(), T, e_hi - e_lo, dbg_addr, gi]
    fid = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2,
           "hifi4": ttnn.MathFidelity.HiFi4}[w.fidelity]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_moe_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_LIST, CB_CTL, CB_XRM, CB_WT, CB_W1, CB_W2, tb, MT2, list_cap, G,
                                                 CB_CNT, capr, CB_PLAN, TE] + _tacc(bcnt) + _tacc(blist) + _tacc(x_rm),
                              defines=[("PF_W2W", str(W2W))] + _abl("noread") + _abl("nox"), runtime_args=rr,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                                       noc=ttnn.NOC.NOC_1)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_moe_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_LIST, CB_YRM, MT2] + _tacc(ys) + [CB_TK],
                              defines=[("PF_W2W", str(W2W))], runtime_args=wr,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                       noc=ttnn.NOC.NOC_0)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_moe_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_CTL, CB_XRM, CB_X2, CB_WT, CB_W1, CB_W2, CB_H2, CB_YRM, MT2, CB_TK],
                              defines=[("PF_W2W", str(W2W))] + ([("PF_ROUND", "1")] if _round_acts(w) else [])
                              + _abl("nomath"), runtime_args=cr,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=SEM_IN, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_PLAN, core_ranges=crs, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


PROF = None  # set to {} to get per-stage host times (synchronizes between stages; for tests only)
ROUTER_TICKS = []  # router writer per-range phase ticks ([n_rc, 8] per call, collected with EXPERT_TICKS)
EXPERT_TICKS = None  # set to [] to collect the experts reader's per-core phase ticks ([G, 16] per call; tests only)
# NEMO_MOE_PROF=sync: per-stage synchronized times of every moe_prefill call; =host: per-stage host (enqueue) times,
# no synchronization. Both print a summary at exit (mean over the second half of the calls: after the warm-up).
_PROF_MODE = os.environ.get("NEMO_MOE_PROF", "")
_CALLS = []
if _PROF_MODE in ("sync", "host"):
    import atexit

    PROF = {}
    if _PROF_MODE == "sync":
        EXPERT_TICKS = []

    def _summary():
        if not _CALLS:
            return
        use = _CALLS[len(_CALLS) // 2:]
        keys = [k for k in use[-1] if not k.startswith("_")]
        mean = {k: sum(c.get(k, 0.0) for c in use) / len(use) * 1e3 for k in keys}
        tot = sum(v for k, v in mean.items() if k != "pre")
        print(f"RES moe_prefill {_PROF_MODE} per call (ms, mean of {len(use)} calls, T={use[-1].get('_T')}): "
              f"total {tot:.2f} " + " ".join(f"{k} {v:.2f}" for k, v in mean.items() if k != "pre"), flush=True)
        if EXPERT_TICKS:
            tks = EXPERT_TICKS[len(EXPERT_TICKS) // 2:]
            ms = lambda v: v / 1.35e6  # noqa: E731  (wall clock ticks at 1.35 GHz)
            for name, f in (("max-core total", lambda t: ms(t[:, 7].max())), ("mean-core total", lambda t: ms(t[:, 7].float().mean())),
                            ("chunks", lambda t: t[:, 8].sum()), ("max-core chunks", lambda t: t[:, 8].max()),
                            ("rows", lambda t: t[:, 9].sum()), ("experts", lambda t: t[:, 10].sum()),
                            ("max-core list", lambda t: ms(t[:, 1].max())), ("max-core x+wt", lambda t: ms(t[:, 2].max())),
                            ("max-core w1 room", lambda t: ms(t[:, 3].max())), ("max-core w1 read", lambda t: ms(t[:, 4].max())),
                            ("max-core w2 room", lambda t: ms(t[:, 5].max())), ("max-core w2 read", lambda t: ms(t[:, 6].max()))):
                v = [float(f(t)) for t in tks]
                print(f"RES experts {name}: mean {sum(v) / len(v):.3f} min {min(v):.3f} max {max(v):.3f}", flush=True)
    atexit.register(_summary)


def _mark(mesh, name):
    if PROF is not None:
        if _PROF_MODE != "host":
            ttnn.synchronize_device(mesh)
        now = time.perf_counter()
        last = PROF.get("_t", now)
        PROF[name] = PROF.get(name, 0.0) + (now - last)
        PROF["_t"] = now


def routed_v2(w: MoEWeights, u, x_rm, T, debug=None, logits=None, n_valid=None, valid=None):
    """Device router + bucketing + experts. Returns ys: row-major bf16 [10*T, 768] (weighted, slot-major), this chip's
    hidden-slice partial. n_valid: tokens [n_valid, T) are bucket padding: no experts (their ys rows stay unwritten;
    slot_sum zeroes them). A runtime arg: no new compile per value. valid: optional uint32 [T/32, 32] row-major mask
    (valid_mask()): rows with 0 get no experts either (one more kernel variant; the mask is data)."""
    mesh = w.mesh
    cores = expert_cores(mesh)
    G = len(cores)
    capr, n_rc = router_layout(T, G)
    if logits is None:
        _mark(mesh, "pre")
        logits = router_logits(w, u)
        _mark(mesh, "router_logits")
    route_t = _rm(mesh, [T, 32], ttnn.uint32)
    bcnt = _rm(mesh, [n_rc, G * 16 + 16], ttnn.uint32)  # group counts + touched bitmap per router range
    blist = _rm(mesh, [n_rc * L.E, capr * 2], ttnn.uint32)
    rdbg = _rm(mesh, [n_rc, 8], ttnn.uint32) if EXPERT_TICKS is not None else None
    ttnn.generic_op([logits, w.bias_t, route_t, bcnt, blist] + ([rdbg] if rdbg is not None else [])
                    + ([valid] if valid is not None else []),
                    router_program(logits, w.bias_t, route_t, bcnt, blist, T, cores, G,
                                   rdbg.buffer_address() if rdbg is not None else 0, n_valid=n_valid, valid=valid))
    if rdbg is not None:
        ROUTER_TICKS.append(ttnn.to_torch(ttnn.get_device_tensors(rdbg)[0]).reshape(n_rc, 8).long())
        ttnn.deallocate(rdbg)
    _mark(mesh, "router_topk_bucket")
    if debug is not None:
        debug["logits"] = ttnn.to_torch(ttnn.get_device_tensors(logits)[0]).float().reshape(T, L.E)
        rt = ttnn.to_torch(ttnn.get_device_tensors(route_t)[0]).reshape(T, 32)
        debug["ids"] = rt[:, : L.TOPK].long()
        debug["wts"] = rt[:, 16 : 16 + L.TOPK].contiguous().view(torch.float32)
    ttnn.deallocate(logits)
    ys = _rm(mesh, [L.TOPK * T, L.LATENT], ttnn.bfloat16)
    dbg_t = _rm(mesh, [G, 32], ttnn.uint32) if EXPERT_TICKS is not None else None
    ttnn.generic_op([bcnt, blist, x_rm, w.experts, ys] + ([dbg_t] if dbg_t is not None else []),
                    experts_program(w, bcnt, blist, x_rm, ys, T, n_rc, cores,
                                    dbg_t.buffer_address() if dbg_t is not None else 0))
    if dbg_t is not None:
        EXPERT_TICKS.append(ttnn.to_torch(ttnn.get_device_tensors(dbg_t)[0]).reshape(G, 32).long())
        ttnn.deallocate(dbg_t)
    _mark(mesh, "experts")
    for t in (route_t, bcnt, blist):
        ttnn.deallocate(t)
    return ys


def slotsum_program(ys, acc, T, cores, n_valid=None, valid=None):
    """acc[t] = sum over the 10 slots of ys rows (s*T + t), fp32 TILE [1,1,T,768]; rows t >= n_valid (bucket padding,
    no experts) are zero."""
    n_tr = T // 32
    rpc, n_c = _tile_split(n_tr, len(cores))
    use = cores[:n_c]
    crs = merged_crs(use)
    CB_RM, CB_T, CB_O = 0, 1, 2
    cbs = [_cbd(crs, CB_RM, ttnn.bfloat16, 32 * 768 * 2, 2, [32, 32]),
           _cbd(crs, CB_T, ttnn.bfloat16, 2048, L.TOPK * 24, [32, 32]),
           _cbd(crs, CB_O, ttnn.float32, 4096, 8, [32, 32])]
    CB_V = 3  # PF_VALID: one 128 B page
    if valid is not None:
        cbs.append(_cbd(crs, CB_V, ttnn.uint32, 128, 1))
    check_cbs(ys.device(), "slot_sum", cbs)
    rr, cr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(use):
        tr0 = i * rpc
        n = max(0, min(rpc, n_tr - tr0))
        rr[c.x][c.y] = [ys.buffer_address(), T, tr0, n, T if n_valid is None else n_valid] + (
            [valid.buffer_address()] if valid is not None else [])
        cr[c.x][c.y] = [n]
        wr[c.x][c.y] = [acc.buffer_address(), tr0, n]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_slotsum_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_RM, L.TOPK] + _tacc(ys)
                              + (_tacc(valid) + [CB_V] if valid is not None else []),
                              defines=[("PF_VALID", "1")] if valid is not None else [], runtime_args=rr,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_slotsum_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_RM, CB_T, CB_O, L.TOPK], runtime_args=cr,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                  fp32_dest_acc_en=True)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_slotsum_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_O] + _tacc(acc), runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def slot_sum(w: MoEWeights, ys, T, n_valid=None, valid=None):
    acc = ttnn.empty([1, 1, T, L.LATENT], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=w.mesh,
                     memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.generic_op([ys, acc] + ([valid] if valid is not None else []),
                    slotsum_program(ys, acc, T, expert_cores(w.mesh), n_valid, valid))
    return acc


def split_program(y, lc, xc, cores, round_x):
    """y [T, 320] fp32 (fused gate|down linear, per chip) -> lc [T, 128] fp32 and xc [T, 192] bf16 (TILE)."""
    T = y.shape[-2]
    NG, NX = lc.shape[-1] // 32, xc.shape[-1] // 32
    n_tr = T // 32
    per, n_c = _tile_split(n_tr, len(cores))
    use = cores[:n_c]
    crs = merged_crs(use)
    CB_I, CB_G, CB_X = 0, 1, 2
    cbs = [_cbd(crs, CB_I, ttnn.float32, 4096, 2 * (NG + NX), [32, 32]),
           _cbd(crs, CB_G, ttnn.float32, 4096, 2 * NG, [32, 32]), _cbd(crs, CB_X, ttnn.bfloat16, 2048, 2 * NX, [32, 32])]
    check_cbs(y.device(), "split", cbs)
    rr, cr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(use):
        tr0 = i * per
        k = max(0, min(per, n_tr - tr0))
        rr[c.x][c.y] = [y.buffer_address(), tr0, k]
        cr[c.x][c.y] = [k]
        wr[c.x][c.y] = [lc.buffer_address(), xc.buffer_address(), tr0, k]
    u2d = [ttnn.UnpackToDestMode.Default] * 64
    u2d[CB_I] = ttnn.UnpackToDestMode.UnpackToDestFp32
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_split_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_I, NG, NX] + _tacc(y), runtime_args=rr,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_split_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_I, CB_G, CB_X, NG, NX],
                              defines=[("PF_ROUND", "1" if round_x else "0")], runtime_args=cr, config=_cc_u2d(u2d)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_split_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_G, CB_X, NG, NX] + _tacc(lc) + _tacc(xc), runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


GD_FUSED = os.environ.get("NEMO_MOE_GD_FUSED", "1") == "1"
# measured (moe_pf_gd, decode L1 reserved): gate+down+all-gathers+to_layout 0.937 -> 0.790 ms at T=8192, but
# 0.249 -> 0.363 ms at T=1024 (the [T,320] fp32 linear on few cores + the split program), 0.248 -> 0.229 at 128
GD_FUSED_MIN_T = 4096


def gate_down(w: MoEWeights, u):
    """One fused linear u [T,3072] x [gate_c | down_c] (fp32 out), split on device into the chip's fp32 router logits
    and bf16 latent x (rounded to 1+6 bits with LoFi experts), then the two all-gathers. Returns (logits [1,1,T,512]
    fp32, x [1,1,T,768] bf16), replicated."""
    T = u.shape[-2]
    y = lin(u, w.gd_t, ttnn.float32, compute_cfg("hifi4", packer_l1_acc=True))
    mk = lambda n, dt: ttnn.empty([1, 1, T, n], dtype=dt, layout=ttnn.TILE_LAYOUT, device=w.mesh,  # noqa: E731
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
    lc, xc = mk(L.E // L.TP, ttnn.float32), mk(L.LATENT // L.TP, ttnn.bfloat16)
    ttnn.generic_op([y, lc, xc], split_program(y, lc, xc, expert_cores(w.mesh), _round_acts(w)))
    ttnn.deallocate(y)
    logits = all_gather(lc, dim=3)
    ttnn.deallocate(lc)
    x = all_gather(xc, dim=3)
    ttnn.deallocate(xc)
    return logits, x


def router_logits(w: MoEWeights, u):
    """fp32 router logits [1,1,T,512], replicated: each chip its 128 experts, then all-gather."""
    lc = lin(u, w.gate_t, ttnn.float32, compute_cfg("hifi4", packer_l1_acc=True))
    out = all_gather(lc, dim=3)
    ttnn.deallocate(lc)
    return out


def _abl(kind):
    """NEMO_MOE_ABL=noread|nomath|nox: timing ablations of the experts program (results are wrong; tests only)."""
    return [(f"PF_ABL_{kind.upper()}", "1")] if os.environ.get("NEMO_MOE_ABL", "") == kind else []


def _round_acts(w):
    """Experts' activations (x, H) rounded to 1+6 mantissa bits: on with LoFi experts; NEMO_MOE_ROUND=0/1 forces."""
    f = os.environ.get("NEMO_MOE_ROUND", "")
    return f == "1" if f in ("0", "1") else w.fidelity == "lofi"


def round_program(xin, xout, cores, act=False):
    """xout (bf16 TILE) = xin (fp32 TILE) rounded to 1+6 mantissa bits (exact LoFi srcB operand); same shape.
    act=True: xout = relu(16 tanh(xin/16))^2 (fp32-accurate tanh) instead."""
    n = math.prod(xin.shape) // 1024  # tiles (T * 6 / 32 per chip: even)
    assert n % 2 == 0
    per = math.ceil(n / len(cores) / 2) * 2
    use = cores[:math.ceil(n / per)]
    crs = merged_crs(use)
    CB_I, CB_O = 0, 1
    cbs = [_cbd(crs, CB_I, ttnn.float32, 4096, 8, [32, 32]), _cbd(crs, CB_O, ttnn.bfloat16, 2048, 8, [32, 32])]
    check_cbs(xin.device(), "act" if act else "round", cbs)
    rr, cr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(use):
        t0 = i * per
        k = min(per, n - t0)
        rr[c.x][c.y] = [xin.buffer_address(), t0, k]
        cr[c.x][c.y] = [k]
        wr[c.x][c.y] = [xout.buffer_address(), t0, k]
    u2d = [ttnn.UnpackToDestMode.Default] * 64
    u2d[CB_I] = ttnn.UnpackToDestMode.UnpackToDestFp32
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_round_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_I] + _tacc(xin), runtime_args=rr,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_round_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_I, CB_O], defines=[("PF_ACT", "1" if act else "0")],
                              runtime_args=cr, config=_cc_u2d(u2d)),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "prefill_round_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_O] + _tacc(xout), runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def latent_x(w: MoEWeights, u):
    """latent x = W_down u [1,1,T,768] bf16, replicated: each chip its 192 columns, then all-gather. With LoFi experts
    the fp32 result is rounded to 1+6 mantissa bits first (exact srcB operand of the experts' first matmul)."""
    lofi = _round_acts(w)
    xc = lin(u, w.down_t, ttnn.float32 if lofi else ttnn.bfloat16, compute_cfg("hifi4", packer_l1_acc=True))
    if lofi:
        xr = ttnn.empty(list(xc.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=w.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.generic_op([xc, xr], round_program(xc, xr, expert_cores(w.mesh)))
        ttnn.deallocate(xc)
        xc = xr
    out = all_gather(xc, dim=3)
    ttnn.deallocate(xc)
    return out


# Bucket-padded prefill chunks (model.prefill_pad): rows [n_valid, T) are padding and get no experts (they cost no
# expert reads or compute; their routed output is 0). Default on after job moe_padskip (7a1a576): valid rows
# bit-identical to the unpadded run (T 1280 / n_valid 1100, 8192 / 6145), padded rows finite; T=8192 with 2047 padded
# rows 10.85 -> 10.27 ms. NEMO_MOE_PAD_SKIP=0 turns it off.
PAD_SKIP = os.environ.get("NEMO_MOE_PAD_SKIP", "1") == "1"
# Per-token valid mask (default on after job moe_vmask at d3359c4101a: valid rows bit-identical to the all-rows run at
# T 1024 / 8192 with inner pads and n_valid = T-3, masked routed rows 0; NEMO_MOE_VALID_MASK=0 ignores valid): moe_prefill(valid=valid_mask(mesh, v)) for inner padding (the
# pad rows between batched prefill rows carry real activations and would route to real experts): rows with v = 0 get
# no experts (router buckets skip them) and a zero routed output (slot_sum zeroes them), as rows >= n_valid. The mask
# is a device tensor: one kernel variant (PF_VALID), no compile per mask. Off: valid is ignored.
VALID_MASK = os.environ.get("NEMO_MOE_VALID_MASK", "1") == "1"


def valid_mask(mesh, v):
    """v: torch bool/int [T] (T % 32 == 0), nonzero = real token -> replicated uint32 [T/32, 32] row-major DRAM
    tensor (page = tile row), for moe_prefill(valid=...). Build once per prefill call and reuse it for every block.
    None when every row is valid: moe_prefill(valid=None) runs the unmasked programs exactly as before (the mask
    variant is only for calls that have masked rows)."""
    T = v.numel()
    assert T % 32 == 0
    if bool((v != 0).all()):
        return None
    return ttnn.from_torch((v.reshape(T // 32, 32) != 0).to(torch.int32), dtype=ttnn.uint32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def moe_prefill(w: MoEWeights, g, u, return_debug=False, n_valid=None, valid=None):
    """n_valid: real tokens of a padded chunk (the rest is padding; used only with NEMO_MOE_PAD_SKIP=1). valid:
    valid_mask() tensor, rows with 0 are padding anywhere in the chunk (used only with NEMO_MOE_VALID_MASK=1)."""
    mesh = w.mesh
    T = u.shape[-2]
    assert T % 32 == 0
    nv = n_valid if (PAD_SKIP and n_valid is not None and n_valid < T) else None
    vm = valid if VALID_MASK else None
    assert vm is None or list(vm.shape) == [T // 32, 32], (list(vm.shape), T)
    hi4 = compute_cfg("hifi4")
    dbg = {} if return_debug else None
    dump = os.environ.get("NEMO_MOE_DUMP")  # dir: save u (and g) of the blocks in NEMO_MOE_DUMP_BLOCKS once per T
    if dump and str(w.block.idx) in os.environ.get("NEMO_MOE_DUMP_BLOCKS", "3").split(","):
        f = os.path.join(dump, f"ug_b{w.block.idx}_T{T}.pt")
        if not os.path.exists(f):
            os.makedirs(dump, exist_ok=True)
            torch.save({"u": ttnn.to_torch(ttnn.get_device_tensors(u)[0]).reshape(T, -1).bfloat16(),
                        "g": ttnn.to_torch(ttnn.get_device_tensors(g)[0]).reshape(T, -1).bfloat16()}, f)
    global PROF
    if _PROF_MODE in ("sync", "host"):
        PROF = {"_T": T}
        _CALLS.append(PROF)
    _mark(mesh, "pre")
    if GD_FUSED and w.gd_t is not None and T >= GD_FUSED_MIN_T and not _rowinv():
        logits, x = gate_down(w, u)
        _mark(mesh, "gate_down")
    else:
        logits = None
        x = latent_x(w, u)  # [1,1,T,768]
    x_rm = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (T, L.LATENT))
    ttnn.deallocate(x)
    _mark(mesh, "latent_x")
    ys = routed_v2(w, u, x_rm, T, dbg, logits=logits, n_valid=nv, valid=vm)
    ttnn.deallocate(x_rm)
    acc = slot_sum(w, ys, T, nv, vm)  # [1,1,T,768] fp32 chip partial
    ttnn.deallocate(ys)
    _mark(mesh, "slot_sum")
    acc = all_reduce(acc)
    _mark(mesh, "all_reduce_latent")
    rn = ttnn.rms_norm(acc, epsilon=ckpt.EPS, weight=w.norm, compute_kernel_config=hi4)
    ttnn.deallocate(acc)
    rn = ttnn.typecast(rn, ttnn.bfloat16) if rn.dtype != ttnn.bfloat16 else rn
    rn_p = ttnn.mesh_partition(rn, dim=3, cluster_axis=1)  # [1,1,T,192]
    routed = lin(rn_p, w.up_t, ttnn.bfloat16, compute_cfg("hifi4", packer_l1_acc=True))
    ttnn.deallocate(rn_p)
    _mark(mesh, "norm_up")
    sh = shared_expert(w, g)
    _mark(mesh, "shared")
    z = ttnn.add(routed, sh)
    ttnn.deallocate(sh)
    _mark(mesh, "add")
    if return_debug:
        dbg.update(routed=routed, rn=rn, plan=None)
        return z, dbg
    ttnn.deallocate(routed)
    ttnn.deallocate(rn)
    return z


def shared_expert(w: MoEWeights, g, fidelity="hifi4", s1=None, s2=None, cfg=None):
    # HiFi4: HiFi2 truncates the activations and biases the output by -0.65% (gain 0.9935 vs fp32; HiFi4 1.0016),
    # and no norm follows the shared expert
    hi2 = compute_cfg(fidelity, packer_l1_acc=True) if cfg is None else cfg
    # h in fp32, activation in one SFPU pass with the fp32-accurate tanh (the bf16 ttnn tanh chain biased the output
    # by +0.16%: its polynomial tanh has ~1e-3 relative error, squared by the activation)
    h = lin(g, w.s1_t if s1 is None else s1, ttnn.float32, hi2)
    a = ttnn.empty(list(h.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=w.mesh,
                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.generic_op([h, a], round_program(h, a, expert_cores(w.mesh), act=True))
    ttnn.deallocate(h)
    out = lin(a, w.s2_t if s2 is None else s2, ttnn.bfloat16, hi2)
    ttnn.deallocate(a)
    return out
