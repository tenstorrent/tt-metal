# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Pass 2 of the custom_mm audit, functional rung: gate|up (custom_mm + SFPU epilogue) -> down (custom_mm) on short tiles (M = rows <= 8) vs the
host oracle on the device's BFP4 weights, ONE chip or the simulator (``sim.sh run``).  Rows >= ``rows`` of x hold junk (they must never be read).
  bench_cmm_pcc.py --rows 8 --actives 1,2,5,20 --out f.jsonl [--save f.pt | --ref f.pt]
Every exception is recorded verbatim (a finding) and the script exits 1.  --save/--ref: the bits of act and out of every case (silicon vs sim)."""

import argparse
import dataclasses
import json
import traceback

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--actives", default="1,2,5,20")
ap.add_argument("--calls", type=int, default=1)
ap.add_argument("--readers", type=int, default=2)
ap.add_argument("--stage", default="both", choices=["gate_up", "both"])
ap.add_argument("--no_junk", action="store_true", help="zeros (not junk) in x rows >= rows")
ap.add_argument("--out", required=True)
ap.add_argument("--save", default="")
ap.add_argument("--ref", default="")
ap.add_argument(
    "--bad_id",
    type=int,
    default=-1,
    help="corrupt the id of this expert slot to 9999 (out of range): the kernels must treat it as a zero contribution (audit 2 E4)",
)
ap.add_argument(
    "--kernel_dir", default="", help="mutant kernels (a copy of the kernel dir with one edit): the failure must be seen"
)
ap.add_argument(
    "--dirty_dest",
    type=float,
    default=0.0,
    help="audit 2 finding 5 on the sim: before every gate|up / down call run a program that leaves both DEST halves holding this junk value (committed, never released); a kernel that relies on a zero DEST at acquire fails",
)
ap.add_argument(
    "--poison_kb",
    type=int,
    default=0,
    help="simulator: before every gate|up / down call fill this many KB of user L1 of the op cores with random bit patterns (silicon L1 is not zeroed)",
)
ap.add_argument("--poison_mode", default="random", choices=["random", "nan", "inf", "mixed"])
ap.add_argument(
    "--exclude_col",
    type=int,
    default=-1,
    help="simulator: keep this worker column unused (11 = emulate the 11-wide harvested chip on the 12-wide sim)",
)
ap.add_argument(
    "--route",
    default="host",
    choices=["host", "dev", "both"],
    help="host: ids / scores built by stream_routing (the shipped pass 2). dev: decoded on device from moe_front-style idx / scores L1 shards (K2a R-A1). both: host, then dev, and the act / out bits of the two must be equal",
)
ap.add_argument(
    "--real_routing",
    default="",
    help="a .pt with route_idx {layer: [steps, users, 8]}: real-text routings, 4 chips' local slices in turn",
)
ap.add_argument(
    "--routings", type=int, default=44, help="with --real_routing: this many real routings, then 4 synthetic edge cases"
)
ap.add_argument(
    "--shared",
    action="store_true",
    help="K2a-2: the down program adds a random shared partial [1,1,32,H] (rows < rows in DEST) and writes the full tile; the out tensor is pre-filled with junk each call",
)
ap.add_argument("--shared_scale", type=float, default=0.5, help="--shared: std of the random shared partial")
ap.add_argument(
    "--trim",
    type=float,
    default=1.0,
    help="K2a-2: the tail's TRIM of the kept scores (device-side routing applies it; the host path gets the same integer formula on its S)",
)
ap.add_argument(
    "--edges_first",
    action="store_true",
    help="with --real_routing: run the 4 synthetic edge cases (A = 1 first) before the real routings (a silicon smoke starts with the smallest case)",
)
ap.add_argument(
    "--cmm_set",
    action="append",
    default=[],
    help="mutant hook: NAME=INT sets cmm.NAME before the ops are built (e.g. ROUTE_PAGE_BYTES=1280)",
)
ap.add_argument(
    "--per_device_lo_delta",
    type=int,
    default=None,
    help="F3: run the MeshProgramDescriptor path of the device-routed ops with experts_tail.PER_DEVICE_LOCAL_LO = [geo.local_lo + DELTA] (1 device): 0 must be bit-equal to the "
    "SPMD run, any other value must FAIL the dev-vs-host compare (the per-device local_lo is the one the kernels decode with)",
)
ap.add_argument(
    "--probe_rewrite",
    action="store_true",
    help="mutant probe (audit N5 / A8): with --route both, rewrite the routing shards with another routing between the device-routed xg and xd calls (must FAIL the dev-vs-host compare, no hang)",
)
ap.add_argument(
    "--vs_k2a8",
    action="store_true",
    help="K-M, rows 32 + --shared: the exact gate. For each 8-row block m run the SHIPPED K2a rows-8 program (readers 2) on x rows 8m..8m+7 with the SAME ids page and the block's score columns + shared rows; the act pages and the out rows of block m must be BIT-equal to the row-group result",
)
ap.add_argument(
    "--max_cases",
    type=int,
    default=0,
    help="run only the first N cases (a silicon rung starts with the smallest one: --edges_first --max_cases 1 = A = 1)",
)
ap.add_argument(
    "--time",
    type=int,
    default=0,
    help="1: trace-replay time of the gate|up and down programs per A (a chip; profiler off)",
)
a = ap.parse_args()

geo = es.ep4()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps({"rows": a.rows, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def trim_bits(scores, trim_k):
    """experts_tail.emulate_score_tiles' integer trim on the bf16 bits of the scores (non-zero only)."""
    if not trim_k:
        return scores
    b = scores.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    b = b + torch.where(b != 0, ((128 + (b & 127)) * trim_k + (1 << 19)) >> 20, torch.zeros_like(b))
    return b.to(torch.int16).view(torch.bfloat16)


def real_cases(path, R, n, geo):
    """n real-text routings (route_idx [steps, users, 8] of random layers / steps / R consecutive users; scores = softmax of sorted random
    logits) on the 4 chips' slices in turn, then 4 synthetic edge cases: nothing local, a zero-score local pick (not active), every row the
    same 8 local experts (duplicates across rows), the most distinct local experts R rows can pick."""
    d = torch.load(path, mmap=True, weights_only=False)
    layers = sorted(d["route_idx"])
    g = torch.Generator().manual_seed(7)

    def sc(logits):
        return torch.softmax(logits.sort(dim=-1, descending=True).values, dim=-1).to(torch.bfloat16)

    out = []
    for i in range(n):
        ri = d["route_idx"][layers[int(torch.randint(len(layers), (1,), generator=g))]]
        step, u0 = int(torch.randint(ri.shape[0], (1,), generator=g)), int(
            torch.randint(ri.shape[1] - R + 1, (1,), generator=g)
        )
        chip = i % 4
        out.append(
            (
                f"real{i}_c{chip}",
                ri[step, u0 : u0 + R].to(torch.int32),
                sc(torch.randn(R, 8, generator=g) * 2),
                64 * chip,
            )
        )
    lo, E = geo.local_lo, geo.local_experts
    nonlocal_ = torch.arange(8) + lo + E  # ids above the slice (global_experts = 256 >= lo + E + 8 for chip 1)
    out.append(("edge_none_local", nonlocal_.repeat(R, 1).to(torch.int32), sc(torch.randn(R, 8, generator=g)), lo))
    z = torch.arange(8).repeat(R, 1) + lo
    zs = sc(torch.randn(R, 8, generator=g))
    zs[0, 3] = 0.0  # expert lo + 3 stays active through the other rows
    zs[:, 5] = 0.0  # expert lo + 5: every pick has score 0 -> not active
    out.append(("edge_zero_score", z.to(torch.int32), zs, lo))
    out.append(
        ("edge_same8", (torch.arange(8) * 7 + lo).repeat(R, 1).to(torch.int32), sc(torch.randn(R, 8, generator=g)), lo)
    )
    perms = torch.cat(
        [torch.randperm(E, generator=g) for _ in range(-(-R * 8 // E))]
    )  # E % 8 == 0: every row of 8 stays distinct
    allp = (perms[: R * 8] + lo).reshape(R, 8)
    out.append(("edge_max_distinct", allp.to(torch.int32), sc(torch.randn(R, 8, generator=g)), lo))
    return out


for kv in a.cmm_set:
    _k, _v = kv.split("=")
    assert hasattr(cmm, _k), f"cmm has no {_k}"
    setattr(cmm, _k, int(_v))
if a.kernel_dir:
    import pathlib

    cmm.KERNEL_DIR = pathlib.Path(a.kernel_dir)
if a.exclude_col >= 0:
    _orig_placement = xs.row_placement
    xs.row_placement = lambda m, per_bank, exclude=(): _orig_placement(
        m, per_bank, list(exclude) + [(a.exclude_col, y) for y in range(10)]
    )
    xs.EXCLUDE_EXTRA[:] = [(a.exclude_col, y) for y in range(10)]  # the K-M row-group placement
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", actives=a.actives, readers=a.readers)
rc = 0
SAVED, MISMATCH, ROUTE_MISMATCH = [], [], []
K8 = {}
try:
    R, H, I = a.rows, geo.hidden, geo.inter
    TL, NB = cmm._geom(R)  # short tile height, row blocks (16 rows = 2 blocks of 8)
    w0, w1, w2 = es.slice_weights(geo, *es.make_weights(geo, seed=0))
    banks = mesh.dram_grid_size().x
    trim_k = int(round((a.trim - 1.0) * (1 << 20)))
    gu = cmm.GateUpStreamCmm(
        mesh, H, I, geo.local_experts, rows=R, readers=a.readers, trim=a.trim if a.route != "host" else 1.0
    )
    dn = cmm.DownStreamCmm(
        mesh, H, I, geo.local_experts, rows=R, readers=a.readers, gu=gu
    )  # gu=: xd checks it gets xg's Route object (G7)
    w_gu = xs.to_stream_tensor(mesh, xs.gate_up_layout(w0[0], w1[0], banks))
    w_dn = xs.to_stream_tensor(mesh, xs.down_layout(w2[0], banks))
    ident = cmm.identity_tile(mesh)
    act_t = cmm.act_tensor(mesh, I, R)
    out_t = cmm.block_out_tensor(mesh, H) if a.shared else cmm.out_tensor(mesh, H, R)

    def up(t, dtype, layout):
        return ttnn.from_torch(
            t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )

    x_t = up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    x_probe = x_t
    sh_t = up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT) if a.shared else None
    shk = {"shared": sh_t} if a.shared else {}
    rec(
        ev="bufs",
        shared_addr=sh_t.buffer_address() if a.shared else None,
        out_addr=out_t.buffer_address(),
        distinct=(not a.shared) or sh_t.buffer_address() != out_t.buffer_address(),
        trim_k=gu.trim_k,
    )  # A1: shared and out are distinct DRAM interleaved buffers (asserted again in DownStreamCmm.check_tensors)
    gj_out = torch.Generator().manual_seed(21)

    def junk_out():
        """a.shared: the persistent out tensor holds the previous call's rows: every page must be rewritten in full"""
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                (torch.randn(1, 1, 32, H, generator=gj_out) * 30).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=rep,
            ),
            out_t,
        )

    def read_out():
        """-> ([R, H] float rows < R, the bf16 bits of the whole result, rows >= R as float)"""
        if a.shared:
            full = ttnn.to_torch(out_t).float().reshape(32, H)
            return full[:R], full.to(torch.bfloat16).view(torch.int16).clone(), full[R:]
        pages = ttnn.to_torch(out_t).float().reshape(H // 32, R * 32)
        return cmm.short_pages_to_rows(pages, R), pages.to(torch.bfloat16).view(torch.int16).clone(), None

    poison = None
    if a.poison_kb:  # same construction as bench_stream.py --poison_kb
        pages = a.poison_kb * 1024 // 2048
        pbits = torch.randint(
            -32768, 32768, (pages, 1024), dtype=torch.int16, generator=torch.Generator().manual_seed(99)
        )
        if a.poison_mode == "nan":
            pbits[:] = 0x7FC1
        elif a.poison_mode == "inf":
            pbits[:] = 0x7F80
        elif a.poison_mode == "mixed":
            pbits[::3] = 0x7FC1
            pbits[1::3] = -128
        poison_src = up(pbits.view(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        pcores = gu.cores.merge(dn.cores) if a.stage == "both" else gu.cores
        poison_rt = ttnn.RuntimeArgs()
        for asg in list(gu.assignments) + (list(dn.assignments) if a.stage == "both" else []):
            poison_rt[asg[0].x][asg[0].y] = [poison_src.buffer_address()]
        poison_prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(cmm.KERNEL_DIR / "l1_poison.cpp"),
                    core_ranges=pcores,
                    compile_time_args=[0, pages, 2048] + ttnn.TensorAccessorArgs(poison_src).get_compile_time_args(),
                    runtime_args=poison_rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                )
            ],
            semaphores=[],
            cbs=[
                ttnn.CBDescriptor(
                    total_size=pages * 2048,
                    core_ranges=pcores,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
                    ],
                )
            ],
        )

        def do_poison():
            ttnn.generic_op([poison_src, act_t], poison_prog)
            ttnn.synchronize_device(mesh)

        poison = do_poison
        rec(ev="poison", kb=a.poison_kb, mode=a.poison_mode)
    dirty = None
    if a.dirty_dest:
        import struct

        junk_bits = struct.unpack("<I", struct.pack("<f", a.dirty_dest))[0]
        dcores = gu.cores.merge(dn.cores) if a.stage == "both" else gu.cores
        dirty_cb = ttnn.CBDescriptor(
            total_size=2048,
            core_ranges=dcores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        dirty_prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(cmm.KERNEL_DIR / "dest_dirty.cpp"),
                    core_ranges=dcores,
                    compile_time_args=[0, junk_bits],
                    runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                )
            ],
            semaphores=[],
            cbs=[dirty_cb],
        )

        def dirty():
            ttnn.generic_op([x_probe, act_t], dirty_prog)
            ttnn.synchronize_device(mesh)

    ids_t = up(torch.zeros(1, 128, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    sc_t = up(torch.zeros(geo.local_experts, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    route = None
    if (
        a.route != "host"
    ):  # moe_front-style routing shards: [1, 32, 8] uint16 / bf16, ONE core (not one of the op cores)
        busy = {(c.x, c.y) for c, *_ in list(gu.assignments) + list(dn.assignments)}
        drain = (
            next(  # A1 / C2: x != y in NoC (virtual) coordinates, or a swapped x / y in the kernels would be invisible
                ttnn.CoreCoord(x, y)
                for x in range(12)
                for y in range(10)
                if (x, y) not in busy
                and x != a.exclude_col
                and (lambda c: int(c.x) != int(c.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
            )
        )
        l1cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [32, 8], ttnn.ShardOrientation.ROW_MAJOR),
        )

        def l1_up(t, dtype):
            return ttnn.from_torch(
                t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=l1cfg, mesh_mapper=rep
            )

        idx_l1 = l1_up(torch.zeros(1, 32, 8, dtype=torch.int32), ttnn.uint16)
        sc_l1 = l1_up(torch.zeros(1, 32, 8), ttnn.bfloat16)
        if a.per_device_lo_delta is not None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

            et.PER_DEVICE_LOCAL_LO = [
                geo.local_lo + a.per_device_lo_delta
            ]  # set_route re-sets it per case (the real cases use the 4 chips' slices in turn)
        route = cmm.make_route(mesh, idx_l1, sc_l1, geo.local_lo)
        # audit C2: the drain core is no op core and its virtual (NoC) coordinates are logged (a swapped x / y is only visible when x != y)
        assert (drain.x, drain.y) not in busy, "the drain core must not be an op core"
        assert route.drain_x != route.drain_y, "A1: the drain core's NoC x == y: a swapped x / y would not be seen"
        rec(
            ev="route_core",
            drain_logical=[drain.x, drain.y],
            drain_virtual=[route.drain_x, route.drain_y],
            x_ne_y=route.drain_x != route.drain_y,
            local_lo=geo.local_lo,
        )

        def set_route(idx, scores, lo):
            """rows >= len(idx): junk picks (local, non-zero score): the kernels must read only the live rows"""
            gj = torch.Generator().manual_seed(11)
            full_i = (lo + torch.randint(0, geo.local_experts, (32, 8), generator=gj)).to(torch.int32)
            full_s = torch.rand(32, 8, generator=gj).to(torch.bfloat16) + 0.5
            full_i[: idx.shape[0]], full_s[: idx.shape[0]] = idx, scores
            for dst, src, dt in (
                (idx_l1, full_i.reshape(1, 32, 8), ttnn.uint16),
                (sc_l1, full_s.reshape(1, 32, 8), ttnn.bfloat16),
            ):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(src, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), dst
                )

            if a.per_device_lo_delta is not None:
                et.PER_DEVICE_LOCAL_LO = [lo + a.per_device_lo_delta]
            return dataclasses.replace(route, local_lo=lo)

    rk = {}  # extra kwargs of the main (oracle-checked) calls
    rec(ev="ready", gu_cores=len(gu.assignments), dn_cores=len(dn.assignments), dn_cols=dn.cols)
    q0, q1, q2 = (es.quantize_like_device(w[0], ttnn.bfloat4_b) for w in (w0, w1, w2))
    ref = torch.load(a.ref) if a.ref else None

    g = torch.Generator().manual_seed(5)
    geo_r = dataclasses.replace(
        geo, tokens=R
    )  # routing of the R live rows only: exactly n distinct local experts (n <= 8 R)
    if a.real_routing:
        cases = real_cases(a.real_routing, R, a.routings, geo)
        if a.edges_first:
            cases = cases[-4:] + cases[:-4]
    else:
        cases = [
            (f"active{n}",) + es.route_active(g, geo_r, n) + (geo.local_lo,)
            for n in [int(v) for v in a.actives.split(",") if v]
        ]
    if a.max_cases:
        cases = cases[: a.max_cases]
    for name, idx, scores, lo in cases:
        x = torch.randn(32, H, generator=g).to(torch.bfloat16)
        if not a.no_junk:
            x[R:] = (torch.randn(32 - R, H, generator=g) * 50).to(
                torch.bfloat16
            )  # never read: junk must not change a live row
        else:
            x[R:] = 0
        if a.shared:
            shr = (torch.randn(32, H, generator=gj_out) * a.shared_scale).to(
                torch.bfloat16
            )  # not from g: the x / routing stream stays the same with and without --shared
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    shr.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
                ),
                sh_t,
            )
        ids, S = xs.stream_routing(
            lo, geo.local_experts, idx, trim_bits(scores, trim_k)
        )  # S [E_local, R] (trimmed as the device does)
        S32 = torch.zeros(geo.local_experts, 32, dtype=torch.bfloat16)
        S32[:, :R] = S
        if (
            a.bad_id >= 0
        ):  # the clamped read of a bad id (id >= E_LOCAL -> expert 0) must find NON-zero scores, or the writer's zeroing of the bad slot's score row is invisible (mutant no_bad_zero)
            S32[0, :R] = 0.25
        for dst, src, dt, lay in (
            (x_t, x.reshape(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (ids_t, ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT),
            (sc_t, S32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(src, dtype=dt, layout=lay, mesh_mapper=rep), dst)
        A = int(ids[0, 0])
        if route:
            rt_case = set_route(idx, scores, lo)
            rk = {"route": rt_case} if a.route == "dev" else {}
        if a.bad_id >= 0:
            assert a.bad_id < A, "--bad_id must name an active slot"
            ids[0, 1 + a.bad_id] = 9999
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(ids, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), ids_t
            )
        bad = {j for j in range(A) if int(ids[0, 1 + j]) >= geo.local_experts}
        for rpt in range(a.calls):
            if poison:
                poison()
            if dirty:
                dirty()
            hk = (
                {"scores_pretrimmed": True} if (gu.trim_k and not rk) else {}
            )  # the host leg: its scores tensor already carries trim_bits (A5 / G3)
            gu(x_t, ids_t, sc_t, w_gu, ident, act_t, **rk, **hk)
            ttnn.synchronize_device(mesh)
            act_pages = ttnn.to_torch(act_t).float().reshape(xs.MAX_ACTIVE * NB * (I // 32), TL * 32)
            row = dict(ev="cmm_pcc", case=name, call=rpt, active=A)
            # gate|up oracle, per expert slot
            pa, ga, fin = [], [], True
            for j in range(A):
                e = int(ids[0, 1 + j])
                if j in bad:  # out-of-range id: the slot's act tiles must be exactly zero
                    got = cmm.act_to_rows(act_pages, j, I // 32, R)
                    assert float(got.abs().max()) == 0.0, f"bad id slot {j}: act is not zero"
                    continue
                xr = x[:R].float()
                ref_act = (
                    S32[e, :R].float()[:, None] * torch.nn.functional.silu(xr @ q0[e].float()) * (xr @ q1[e].float())
                )
                got = cmm.act_to_rows(act_pages, j, I // 32, R)
                fin &= bool(torch.isfinite(got).all())
                if (
                    float(ref_act.abs().max()) == 0.0
                ):  # an all-zero oracle (no local pick has a score): the output must be exactly zero
                    assert float(got.abs().max()) == 0.0, f"slot {j}: act is not zero for an all-zero oracle"
                    pa.append(1.0)
                    ga.append(1.0)
                    continue
                pa.append(es.pcc(got, ref_act))
                ga.append(float((got * ref_act).sum() / (ref_act * ref_act).sum()))
            row.update(
                act_pcc_min=round(min(pa), 5) if pa else None,
                act_gain_min=round(min(ga), 4) if ga else None,
                act_gain_max=round(max(ga), 4) if ga else None,
                act_finite=fin,
                bad_slots=sorted(bad),
            )
            bits = [act_pages[: A * NB * (I // 32)].to(torch.bfloat16).view(torch.int16).clone()]
            if a.stage == "both":
                if poison:
                    poison()
                if dirty:
                    dirty()
                if a.shared:
                    junk_out()
                dn(act_t, ids_t, w_dn, out_t, **rk, **shk)
                ttnn.synchronize_device(mesh)
                got, out_bits, dead = read_out()
                ref_out = torch.zeros(R, H)
                for j in range(A):
                    e = int(ids[0, 1 + j])
                    if j in bad:
                        continue
                    xr = x[:R].float()
                    mid = (
                        (
                            S32[e, :R].float()[:, None]
                            * torch.nn.functional.silu(xr @ q0[e].float())
                            * (xr @ q1[e].float())
                        )
                        .to(torch.bfloat16)
                        .float()
                    )
                    ref_out += mid @ q2[e].float()
                if (
                    a.shared
                ):  # routed oracle + shared rows (bf16 rounding of the sum happens once on device: compare in float)
                    ref_out = ref_out + shr[:R].float()
                    dead_ok = bool(torch.equal(dead, shr[R:].float()))
                    row.update(dead_rows_equal_shared=dead_ok)
                    assert dead_ok, f"{name}: rows >= {R} of the block partial are not the shared rows"
                zero_ref = float(ref_out.abs().max()) == 0.0
                if zero_ref:
                    assert float(got.abs().max()) == 0.0, "out is not zero for an all-zero oracle"
                row.update(
                    out_pcc=1.0 if zero_ref else round(es.pcc(got, ref_out), 5),
                    out_gain=1.0 if zero_ref else round(float((got * ref_out).sum() / (ref_out * ref_out).sum()), 4),
                    out_finite=bool(torch.isfinite(got).all()),
                    out_rel_l2=round(float((got - ref_out).norm() / ref_out.norm().clamp_min(1e-30)), 5),
                )
                bits.append(out_bits)
            if a.route == "both":
                gu(x_t, ids_t, sc_t, w_gu, ident, act_t, route=rt_case)
                ttnn.synchronize_device(mesh)
                if a.probe_rewrite:  # N5: the shards change between the xg and the xd program
                    set_route(
                        ((idx.to(torch.int64) - lo + 1) % geo.local_experts + lo).to(idx.dtype), scores, lo
                    )  # every pick moves to the next local expert: the ACTIVE SET changes (a row roll keeps the union, i.e. A / ids: inert for xd)
                act2 = ttnn.to_torch(act_t).float().reshape(xs.MAX_ACTIVE * NB * (I // 32), TL * 32)
                same = torch.equal(act2[: A * NB * (I // 32)].to(torch.bfloat16).view(torch.int16), bits[0])
                if a.stage == "both":
                    if a.shared:
                        junk_out()
                    dn(act_t, ids_t, w_dn, out_t, route=rt_case, **shk)
                    ttnn.synchronize_device(mesh)
                    same &= torch.equal(read_out()[1], bits[1])
                row.update(route_dev_equal=bool(same), A=A)
                if not same:
                    ROUTE_MISMATCH.append(name)
            if a.vs_k2a8:
                assert (
                    R == 32 and a.shared and a.stage == "both" and a.trim == 1.0
                ), "--vs_k2a8: rows 32, --shared, both stages, trim 1"
                if not K8:
                    K8.update(
                        gu=cmm.GateUpStreamCmm(mesh, H, I, geo.local_experts, rows=8, readers=2),
                        dn=cmm.DownStreamCmm(mesh, H, I, geo.local_experts, rows=8, readers=2),
                        x=up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                        sc=up(torch.zeros(geo.local_experts, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                        sh=up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                        act=cmm.act_tensor(mesh, I, 8),
                        out=cmm.block_out_tensor(mesh, H),
                    )
                    K8["dn"].gu = K8["gu"]
                rg_act = act_pages[: A * NB * (I // 32)].to(torch.bfloat16).view(torch.int16)
                rg_out = out_bits.view(torch.int16).reshape(32, H)
                eq = []
                for m in range(NB):
                    xm = x.clone()
                    xm[:8] = x[8 * m : 8 * m + 8]
                    sm = torch.zeros_like(S32)
                    sm[:, :8] = S32[:, 8 * m : 8 * m + 8]
                    shm = shr.clone()
                    shm[:8] = shr[8 * m : 8 * m + 8]
                    for dst, src, dt, lay in (
                        (K8["x"], xm.reshape(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                        (K8["sc"], sm, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                        (K8["sh"], shm.reshape(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                    ):
                        ttnn.copy_host_to_device_tensor(
                            ttnn.from_torch(src, dtype=dt, layout=lay, mesh_mapper=rep), dst
                        )
                    K8["gu"](K8["x"], ids_t, K8["sc"], w_gu, ident, K8["act"])
                    ttnn.synchronize_device(mesh)
                    a8 = ttnn.to_torch(K8["act"]).float().reshape(xs.MAX_ACTIVE * (I // 32), 8 * 32)
                    a8 = a8[: A * (I // 32)].to(torch.bfloat16).view(torch.int16)
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(
                            (torch.randn(1, 1, 32, H, generator=gj_out) * 30).to(torch.bfloat16),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            mesh_mapper=rep,
                        ),
                        K8["out"],
                    )
                    K8["dn"](K8["act"], ids_t, w_dn, K8["out"], shared=K8["sh"])
                    ttnn.synchronize_device(mesh)
                    o8 = ttnn.to_torch(K8["out"]).float().to(torch.bfloat16).view(torch.int16).reshape(32, H)
                    # row-group act pages (j * NB + m) * it + c  <->  K2a-8 pages j * it + c
                    ra = torch.cat([rg_act[(j * NB + m) * (I // 32) : (j * NB + m + 1) * (I // 32)] for j in range(A)])
                    eq.append((bool(torch.equal(ra, a8)), bool(torch.equal(rg_out[8 * m : 8 * m + 8], o8[:8]))))
                row.update(vs_k2a8_act_out_equal=eq)
                assert all(
                    u and v for u, v in eq
                ), f"{name}: row-group result differs from the K2a rows-8 program per block: {eq}"
            SAVED.append(bits)
            if ref is not None:
                same = len(ref) > len(SAVED) - 1 and all(torch.equal(u, v) for u, v in zip(bits, ref[len(SAVED) - 1]))
                row["sim_equal"] = bool(same)
                if not same:
                    MISMATCH.append(f"{name}#{rpt}")
                if len(SAVED) == 1:  # audit 2 C6: the FIRST call after open vs the sim bits (DEST must start zero)
                    rec(ev="first_call_vs_sim", case=name, equal=bool(same))
            if a.time:
                tk = (
                    {"route": rt_case} if route else {}
                )  # time the shipped form: device-side routing when there is a Route
                for label, fn in (
                    ("gate_up", lambda: gu(x_t, ids_t, sc_t, w_gu, ident, act_t, **tk)),
                    ("down", lambda: dn(act_t, ids_t, w_dn, out_t, **tk, **shk)),
                ):
                    if label == "down" and a.stage != "both":
                        continue
                    _first, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=12)
                    row[f"{label}_us"] = dict(
                        median=round(med, 2), min=round(mn, 2), max=round(mx, 2), tag="replay-only"
                    )
            rec(**row)
            assert row["act_finite"] and (row["act_pcc_min"] is None or row["act_pcc_min"] > 0.999), f"anomaly: {row}"
            if a.stage == "both":
                assert row["out_finite"] and row["out_pcc"] > 0.999, f"anomaly: {row}"
    if a.route == "both":
        rec(ev="route_dev_vs_host", compared=len(SAVED), mismatch=ROUTE_MISMATCH)
        assert SAVED and not ROUTE_MISMATCH, f"device-decoded routing differs from the host routing: {ROUTE_MISMATCH}"
    if a.save:
        torch.save(SAVED, a.save)
    if ref is not None:  # audit 2 E8: no event (not an empty "no mismatch") when nothing was compared
        rec(ev="sim_ref", compared=len(SAVED), mismatch=MISMATCH)
except Exception as e:  # noqa: BLE001  a finding, verbatim
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1500:])
    rc = 1
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
