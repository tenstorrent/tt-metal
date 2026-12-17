# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_QKH_KVFUSE=1 (default OFF): qk_heads (tt/attn_pre.qk_heads) and the paged KV step (tt/paged_ops.paged_kv_step, split
kernel) as ONE program. In a plain decode layer the two run back to back (5.4 + 6.4 us and a launch gap at B=8 k=3); the KV step's
index build does not need q_rot, and its ring row is q_rot row 0, which qk_heads copies from the normed kv (columns 0..13) and
RoPEs (columns 14, 15, the two rope cores of each row).

Fused program:
  * the qk_heads kernels unchanged (copy cores, rope cores; same cores, same CBs); the rope writer (define QKH_KVSIG) increments
    semaphore 0 of the KV-step core that writes the row's last ring slice after its tiles are in q_rot;
  * the KV-step kernel (paged_kv_step_split.cpp, define KVS_QKH) on BRISC of the copy cores and of free cores (never a rope core):
    reads chunks 0..13 of the ring row from the normed kv itself (the bits qk_heads copies), builds its index slice and the latent
    write first, then (last part) waits for both rope cores of its row and reads chunks 14, 15 from q_rot.
Same split as the stock KV step (DSV41_KVSTEP_SPLIT / DSV41_L4_KVSPLIT), halved only while the KV cores do not fit beside the rope
cores (T = 16 at 130 cores: 8 -> 4). Every written value is the stock one: bit-exact by construction (q_rot, ring row, latent row,
index row; checked on ttsim by lat2's sim/qkf_sim.py).

The layer defers qk_heads (``Deferred``) from ``_qkv_q`` to ``_paged_attend``; in indexer layers that moves qk_heads after the
indexer (which reads the q LoRA output, not q_rot). Not covered (stock two programs, logged once): T > 32, rows != T, the single-core
KV step, a layout that does not fit."""

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
from models.demos.blackhole.deepseek_v41_flash.tt.attn_fused import _acc, _cb, _hash, _kernel

KV_CB = 8
_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_QKH_KVFUSE", "0") == "1"


def _log_once(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        print(f"DSV41_QKH_KVFUSE: {msg}", flush=True)


class Deferred:
    """qk_heads inputs held until the paged step, which runs qk_heads and the KV step as one program (or qk_heads alone)."""

    __slots__ = ("kvn", "q", "ch", "sh", "T")

    def __init__(self, kvn, q, ch, sh, T):
        self.kvn, self.q, self.ch, self.sh, self.T = kvn, q, ch, sh, T

    def run(self):
        from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

        return qk_heads(self.kvn, self.q, self.ch, self.sh, self.T)


def qkh_kv_step(
    d, pool, lat, pos, page_table, ids, *, ring_base, layer_key, ratio, src_off, topk_out, ring_rows, nq, qks=None
):
    """``qk_heads(d...)`` + ``paged_kv_step(pool, q_rot, lat, pos, page_table, ids, ...)`` (kv_mode 0, default window / page
    tokens, write_kv) as one program -> (q_rot, indices), or None when not covered (the caller runs the two stock ops).

    qks (DSV41_KF_ATTN_QKS, tt/kf_attn_qks.py): the core layout from kf_attn_qks.choose_layout; the program's parts are
    returned (dict) instead of run, the copy / rope / KV kernels with the signals to the sparse SDPA cores of the same
    program.
    """
    kvn, q, ch, sh, T = d.kvn, d.q, d.ch, d.sh, d.T
    md = pool.device()
    rows = int(pos.shape[-1])
    maxp = int(page_table.shape[-1])
    has_lat = lat is not None
    bf = ttnn.bfloat16
    why = None
    if rows != T or T > 32:
        why = f"rows {rows} T {T}"
    elif q.dtype != bf or kvn.dtype != bf or kvn.layout != ttnn.TILE_LAYOUT or list(kvn.shape)[-2:] != [T, P.HEAD_DIM]:
        why = f"kv {list(kvn.shape)} {kvn.dtype}"
    elif pool.dtype not in (ttnn.bfloat16, ttnn.fp8_e4m3) or pos.dtype != ttnn.int32 or page_table.dtype != ttnn.int32:
        why = f"pool {pool.dtype}"
    elif has_lat and (lat.dtype != bf or lat.layout != ttnn.TILE_LAYOUT):
        why = "latent layout"
    if why is None and qks is not None:
        # the layout of kf_attn_qks.choose_layout (same per-tile arithmetic, same KV-step values for any split)
        upc, upr, nsplit = qks["upc"], qks["upr"], qks["nsplit"]
        ca_, cb_, kv_cores = qks["ca"], qks["cb"], qks["kv"]
        grid = md.compute_with_storage_grid_size()
        jobs_a = [(n, t0, min(upc, T - t0)) for n in range(14) for t0 in range(0, T, upc)]
        jobs_b = [(n, t0, min(upr, T - t0)) for n in (14, 15) for t0 in range(0, T, upr)]
        assert (len(jobs_a), len(jobs_b), len(kv_cores)) == (len(ca_), len(cb_), rows * nsplit)
    if why is None and qks is None:
        # qk_heads layout (as tt/attn_pre.qk_heads)
        upc = max(1, min(T, int(os.environ.get("DSV41_QKH_UPC", "8"))))
        upr = max(1, min(T, int(os.environ.get("DSV41_QKH_UPR", "4"))))
        if os.environ.get("DSV41_L4_QKH", "0") == "1":
            upc, upr = max(1, upc // 2), max(1, upr // 2)
        grid = md.compute_with_storage_grid_size()
        allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
        jobs_a = [(n, t0, min(upc, T - t0)) for n in range(14) for t0 in range(0, T, upc)]
        jobs_b = [(n, t0, min(upr, T - t0)) for n in (14, 15) for t0 in range(0, T, upr)]
        na, nb = len(jobs_a), len(jobs_b)
        if upc > 8 or upr > 8 or na + nb > len(allc):
            why = f"qk_heads layout upc {upc} upr {upr}"
    if why is None and qks is None:
        ca_, cb_ = allc[:na], allc[na : na + nb]
        # KV split (as paged_kv_step), then halved while the KV cores do not fit beside the rope cores
        nsplit = int(os.environ.get("DSV41_KVSTEP_SPLIT", "1"))
        l4_split = int(os.environ.get("DSV41_L4_KVSPLIT", "0") or 0)
        nsplit = l4_split or nsplit
        cap = len(allc) if l4_split else 80
        while nsplit in (4, 8) and rows * nsplit > cap:
            nsplit //= 2
        if nsplit not in (2, 4, 8) or rows * nsplit > cap or topk_out % (16 * nsplit):
            why = f"single-core KV step (split {nsplit})"
    if why is None and qks is None:
        free = allc[na + nb :] + ca_  # idle cores first, then BRISC of the copy cores
        while nsplit in (4, 8) and rows * nsplit > len(free):
            nsplit //= 2
        if nsplit not in (2, 4, 8) or rows * nsplit > len(free) or topk_out % (16 * nsplit):
            why = f"KV cores do not fit beside the rope cores (T {T})"
    if why is not None:
        _log_once(f"stock qk_heads + paged_kv_step ({why})")
        return None

    l4_ranges = os.environ.get("DSV41_L4_RANGES", "0") == "1"
    if l4_ranges:
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set as cset
    else:
        cset = lambda cs: ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cs]
        )
    if qks is None:
        kv_cores = free[: rows * nsplit]  # core i: row i // nsplit, part i % nsplit
    seta, setb, setk = cset(ca_), cset(cb_), cset(kv_cores)

    # ---- outputs (as qk_heads / paged_kv_step)
    qrot = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, T, 9, 512]),
        bf,
        ttnn.TILE_LAYOUT,
        md,
        ttnn.L1_MEMORY_CONFIG
        if os.environ.get("DSV41_QKH_L1", os.environ.get("DSV41_SDPA_L1")) == "1"
        else ttnn.DRAM_MEMORY_CONFIG,
    )
    idx = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, topk_out]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        md,
        ttnn.L1_MEMORY_CONFIG
        if os.environ.get("DSV41_IDX_L1", os.environ.get("DSV41_SDPA_L1")) == "1"
        else ttnn.DRAM_MEMORY_CONFIG,
    )

    # ---- qk_heads kernels (tt/attn_pre.qk_heads); the rope writer also signals the KV core of each of its rows
    vxy = [md.worker_core_from_logical_core(ttnn.CoreCoord(*kv_cores[t * nsplit + nsplit - 1])) for t in range(T)]
    rta, rtb = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), j in zip(ca_, jobs_a):
        rta[cx][cy] = list(j)
    for (cx, cy), (n, t0, nt) in zip(cb_, jobs_b):
        rtb[cx][cy] = [n, t0, nt] + sum([[vxy[t0 + i].x, vxy[t0 + i].y] for i in range(nt)], [])
    SRC, X, R, S, O = range(5)
    cbs = [
        _cb(seta, SRC, 9, 2048, bf),
        _cb(seta, X, upc, 2048, bf),
        _cb(setb, SRC, 9, 2048, bf),
        _cb(setb, X, upr, 2048, bf),
        _cb(setb, R, upr, 2048, bf),
        _cb(setb, S, 1, 2048, bf),
        _cb(setb, O, upr, 2048, bf),
    ]
    tens = [kvn, q, qrot, ch, sh]
    common = [t.buffer_address() for t in tens]
    accs = sum([_acc(t) for t in tens], [])
    # qks: the copy cores and the rope writers count q_rot tile columns on the SDPA cores of their rows (sem_q)
    s2sig = []
    if qks is not None:
        s2sig = [("QKH_S2SIG", "1"), ("QKH_S2_G", str(qks["G"])), ("QKH_S2_W", str(qks["w"]))]
        s2sig.append(("QKH_S2_SEM", str(qks["sem_q"])))
    rdA = _kernel(
        "qkh_reader.cpp", seta, [0, SRC, X, R, S] + accs, rta, ttnn.ReaderConfigDescriptor(), common, defines=s2sig
    )
    rdB = _kernel("qkh_reader.cpp", setb, [1, SRC, X, R, S] + accs, rtb, ttnn.ReaderConfigDescriptor(), common)
    wrB = _kernel(
        "qkh_writer.cpp",
        setb,
        [O] + _acc(qrot),
        rtb,
        ttnn.WriterConfigDescriptor(),
        common,
        defines=[("QKH_KVSIG", "1")] + s2sig,
    )
    cpB = _kernel(
        "qkh_compute.cpp",
        setb,
        [X, R, O],
        rtb,
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
    )

    # ---- KV-step kernel (tt/paged_ops.paged_kv_step, split kernel), kv = q_rot, + the normed kv accessor
    lat_t = lat if has_lat else qrot
    ids_t = ids if ids is not None else pos
    pt_prefix = os.environ.get("DSV41_KVSTEP_PTPREFIX", "0") == "1"
    kv_fast = os.environ.get("DSV41_L4_KVFAST", "0") == "1"
    pos_b = (rows * 4 + 63) // 64 * 64
    total = pos_b + 16384 + 16384 + (maxp * 4 + 63) // 64 * 64 + 2048 + 1024 + 1024 + topk_out * 4
    total = (total + 63) // 64 * 64
    cbs.append(
        ttnn.CBDescriptor(
            total_size=total,
            core_ranges=setk,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=KV_CB, data_format=ttnn.int32, page_size=total)],
        )
    )
    ct = [
        rows,
        nq,
        ring_rows,
        P.WINDOW,
        ratio,
        src_off,
        P.PAGE_TOKENS,
        P.PAGE_ROWS,
        topk_out,
        maxp,
        int(has_lat),
        0,
        1,
        KV_CB,
        int(pool.dtype == ttnn.fp8_e4m3),
        nsplit,
    ]
    ct += P._acc(qrot) + P._acc(lat_t) + P._acc(pos) + P._acc(page_table) + P._acc(ids_t) + P._acc(pool) + P._acc(idx)
    ct += P._acc(kvn)
    rtk = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(kv_cores):
        rtk[cx][cy] = [i]
    # qks: each KV core counts its index slice on the SDPA cores of its row and its pool writes at the hub (KV core
    # qks["hub"]), which then sets the SDPA cores' pool semaphore with one multicast per rectangle of their layout
    kv_s2, kv_s2_common, hub_set = [], [], None
    if qks is not None:
        hub_xy = kv_cores[qks["hub"]]
        hv = md.worker_core_from_logical_core(ttnn.CoreCoord(*hub_xy))
        kv_s2 = [("KVS_S2", "1")] + [
            (f"KVS_S2_{k.upper()}", str(int(qks[k])))
            for k in ("G", "w", "sem_idx", "sem_hub", "sem_one", "sem_pool", "hub")
        ]
        kv_s2.append(("KVS_S2_NKV", str(len(kv_cores))))
        kv_s2_common = [hv.x, hv.y, len(qks["rects"])]
        for x0, y0, x1, y1 in qks["rects"]:
            a = md.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
            b = md.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
            kv_s2_common += [a.x, a.y, b.x, b.y, (x1 - x0 + 1) * (y1 - y0 + 1)]
        hub_set = cset([hub_xy])
    kvk = ttnn.KernelDescriptor(
        kernel_source=f"{P.KDIR}/paged_kv_step_split.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=setk,
        compile_time_args=ct,
        defines=[("KVS_QKH", "1")]
        + ([("KVS_PT_PREFIX", "1")] if pt_prefix else [])
        + ([("KVS_FAST", "1")] if kv_fast else [])
        + kv_s2,
        runtime_args=rtk,
        common_runtime_args=[
            qrot.buffer_address(),
            lat_t.buffer_address(),
            pos.buffer_address(),
            page_table.buffer_address(),
            ids_t.buffer_address(),
            pool.buffer_address(),
            idx.buffer_address(),
            ring_base,
            kvn.buffer_address(),
        ]
        + kv_s2_common,
        config=ttnn.WriterConfigDescriptor(),
    )
    sem = ttnn.SemaphoreDescriptor(id=0, core_ranges=cset(cb_ + kv_cores), initial_value=0)
    if qks is not None:
        # (the hub's count of the other KV cores, and a word holding 1: the source of its multicast set)
        sems = [
            sem,
            ttnn.SemaphoreDescriptor(id=qks["sem_hub"], core_ranges=hub_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=qks["sem_one"], core_ranges=hub_set, initial_value=1),
        ]
        io = []
        for t in [kvn, q, ch, sh, lat_t, pos, page_table, ids_t, pool, qrot, idx]:
            if not any(t is u for u in io):
                io.append(t)
        key = (T, upc, upr, nsplit, tuple(accs), tuple(ct), layer_key, l4_ranges, pt_prefix, kv_fast)
        key += (int(grid.x), int(grid.y))
        key += (tuple(ca_), tuple(cb_), tuple(kv_cores), tuple(s2sig), tuple(kv_s2), tuple(kv_s2_common))
        return dict(kernels=[rdA, rdB, wrB, cpB, kvk], cbs=cbs, sems=sems, io=io, qrot=qrot, idx=idx, key=key)
    prog = ttnn.ProgramDescriptor(kernels=[rdA, rdB, wrB, cpB, kvk], semaphores=[sem], cbs=cbs)
    prog.custom_program_hash = _hash(
        0xA7B,
        T,
        upc,
        upr,
        tuple(accs),
        tuple(ct),
        layer_key,
        l4_ranges,
        pt_prefix,
        kv_fast,
        int(grid.x),
        int(grid.y),
    )
    io = []
    for t in [kvn, q, ch, sh, lat_t, pos, page_table, ids_t, pool, qrot, idx]:
        if not any(t is u for u in io):
            io.append(t)
    ttnn.generic_op(io, prog)
    return qrot, idx
