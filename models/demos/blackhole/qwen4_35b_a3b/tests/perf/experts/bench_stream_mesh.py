# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""F3 cell: the K2 stream path (gate|up + down, shared + trim, device-routed) on a REAL multi-device mesh (1 x 4) with a per-device expert slice.

Device d holds the weights of slice d (distinct random weights per slice, so a wrong ``local_lo`` / a wrong weight shard is visible), the SAME routing shards
(moe_front's global expert ids and scores, replicated, on one drain core), a per-device random shared partial.  ``experts_tail.PER_DEVICE_LOCAL_LO`` = the first
expert of each device column; ``cmm._launch`` builds ONE program per device (``MeshProgramDescriptor``), differing only in the ``local_lo`` runtime args.

Per case, per device: the host-routed leg (ids / scores built on the host for THAT slice, one SPMD program) and the device-routed leg (Route, per-device programs):
act and the whole [32, H] out BITS must be equal; the out rows vs a torch oracle of THAT slice (PCC, signed gain); rows >= live rows == the device's shared rows.
Cases: the single-device edge cases, "everything on device d" (the other devices hold A = 1), the slice boundaries (ids 63 / 64 / 127 / 128 / 191 / 192 / 0 / 255 in one
row), and real-text routings (``--real_routing``).  ``--mesh 1x1 --chip c`` runs the same script on ONE device (simulator) holding slice c.
``--per_device_lo_delta D`` (mutant): the per-device list used by the programs is shifted by D (the host leg keeps the true slices): the device leg MUST then differ.

Run (silicon, 4 chips claimed): ``PYTHONPATH=<wt> python bench_stream_mesh.py --mesh 1x4 --out f.jsonl``; every exception is recorded verbatim (exit 1).
"""

import argparse
import json
import os
import traceback

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default="1x4", choices=["1x4", "1x1"])
ap.add_argument("--chip", type=int, default=1, help="--mesh 1x1: the slice this device holds")
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--real_routing", default="")
ap.add_argument("--routings", type=int, default=8)
ap.add_argument("--trim", type=float, default=1.009082)
ap.add_argument("--shared_scale", type=float, default=0.5)
ap.add_argument("--per_device_lo_delta", type=int, default=0)
ap.add_argument("--readers", type=int, default=2)
ap.add_argument("--out", required=True)
a = ap.parse_args()
fo = open(a.out, "a")
R = a.rows
N = 4 if a.mesh == "1x4" else 1
CHIPS = list(range(4)) if N == 4 else [a.chip]
TRIM_K = int(round((a.trim - 1.0) * (1 << 20)))


def rec(**k):
    s = json.dumps({"rows": R, "mesh": a.mesh, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def trim_bits(scores, trim_k):
    """experts_tail.emulate_score_tiles' integer trim on the bf16 bits of the scores (non-zero only)."""
    b = scores.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    b = b + torch.where(b != 0, ((128 + (b & 127)) * trim_k + (1 << 19)) >> 20, torch.zeros_like(b))
    return b.to(torch.int16).view(torch.bfloat16)


def sc(logits):
    return torch.softmax(logits.sort(dim=-1, descending=True).values, dim=-1).to(torch.bfloat16)


def cases(geos):
    """[(name, idx [R, 8] global expert ids int32, scores [R, 8] bf16)]"""
    g = torch.Generator().manual_seed(7)
    out = []
    E = geos[0].local_experts
    if N > 1:
        for d in range(N):  # everything on device d: the others hold nothing local (A = 1)
            ids = (torch.randperm(E, generator=g)[:8] + geos[d].local_lo).int()
            out.append((f"all_on_dev{d}", ids.repeat(R, 1), sc(torch.randn(R, 8, generator=g))))
        bd = torch.tensor(
            [63, 64, 127, 128, 191, 192, 0, 255], dtype=torch.int32
        )  # the slice boundaries: two picks per device
        out.append(("edge_boundaries", bd.repeat(R, 1), sc(torch.randn(R, 8, generator=g))))
    else:
        lo = geos[0].local_lo
        out.append(
            (
                "edge_none_local",
                ((torch.arange(8) + lo + E) % 256).int().repeat(R, 1),
                sc(torch.randn(R, 8, generator=g)),
            )
        )
        out.append(("edge_same8", (torch.arange(8) * 7 + lo).int().repeat(R, 1), sc(torch.randn(R, 8, generator=g))))
    if a.real_routing:
        d = torch.load(a.real_routing, mmap=True, weights_only=False)
        layers = sorted(d["route_idx"])
        for i in range(a.routings):
            ri = d["route_idx"][layers[int(torch.randint(len(layers), (1,), generator=g))]]
            step, u0 = int(torch.randint(ri.shape[0], (1,), generator=g)), int(
                torch.randint(ri.shape[1] - R + 1, (1,), generator=g)
            )
            out.append((f"real{i}", ri[step, u0 : u0 + R].to(torch.int32), sc(torch.randn(R, 8, generator=g) * 2)))
    return out


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, N), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
shard0 = ttnn.ShardTensorToMesh(mesh, dim=0)
rec(ev="open", loadavg=os.getloadavg(), devices=int(mesh.get_num_devices()))
rc = 0
try:
    cfg = es.load_config()
    geos = [es.Geo.from_config(cfg, ep=4, chip=c) for c in CHIPS]
    H, I, E = geos[0].hidden, geos[0].inter, geos[0].local_experts
    true_los = [g.local_lo for g in geos]
    et.PER_DEVICE_LOCAL_LO = [
        lo + a.per_device_lo_delta for lo in true_los
    ]  # also on ONE device: the MeshProgramDescriptor path with one column
    rec(ev="slices", local_lo=true_los, programs_local_lo=et.PER_DEVICE_LOCAL_LO, inter=I, experts=E)
    banks = mesh.dram_grid_size().x
    # per-device weights (distinct per slice)
    Wd = [
        es.slice_weights(g, *es.make_weights(g, seed=100 + c)) for g, c in zip(geos, CHIPS)
    ]  # [(w0, w1, w2)] each [1, E, ...]
    gu_l = torch.cat([xs.gate_up_layout(w[0][0], w[1][0], banks) for w in Wd], 0)
    dn_l = torch.cat([xs.down_layout(w[2][0], banks) for w in Wd], 0)

    def stream_w(
        layout,
    ):  # per-device stream weights: bfp4 TILE, WIDTH_SHARDED over the DRAM banks, shard d of the stacked layout -> device d
        return ttnn.from_torch(
            layout, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=xs.stream_memory_config(mesh, layout.shape[0] // N), mesh_mapper=shard0,
        )  # fmt: skip

    w_gu, w_dn = stream_w(gu_l), stream_w(dn_l)
    q = [
        tuple(es.quantize_like_device(t[0], ttnn.bfloat4_b) for t in w) for w in Wd
    ]  # (q0, q1, q2) per device [E, ...]
    gu = cmm.GateUpStreamCmm(mesh, H, I, E, rows=R, readers=a.readers, trim=a.trim)
    dn = cmm.DownStreamCmm(mesh, H, I, E, rows=R, readers=a.readers, gu=gu)
    ident = cmm.identity_tile(mesh)
    act_t = cmm.act_tensor(mesh, I, R)
    out_t = cmm.block_out_tensor(mesh, H)

    def up(t, dtype, layout, mapper=rep, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mc, mesh_mapper=mapper)

    def put(dst, t, dtype, layout, mapper=rep):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper), dst)

    x_t = up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    sh_t = up(torch.zeros(N, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT, shard0)
    ids_t = up(torch.zeros(N, 128, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, shard0)
    sc_t = up(torch.zeros(N * E, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, shard0)
    # moe_front-style routing shards: [1, 32, 8] uint16 / bf16 on ONE core (no op core), the same bytes on every device
    busy = {(c.x, c.y) for c, *_ in list(gu.assignments) + list(dn.assignments)}
    drain = next(
        ttnn.CoreCoord(x, y) for x in range(12) for y in range(10)
        if (x, y) not in busy and int(mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)).x) != int(mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)).y)
    )  # fmt: skip
    l1cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
        ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [32, 8], ttnn.ShardOrientation.ROW_MAJOR),
    )  # fmt: skip
    idx_l1 = up(torch.zeros(1, 32, 8, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, rep, l1cfg)
    sc_l1 = up(torch.zeros(1, 32, 8), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, rep, l1cfg)
    route = cmm.make_route(
        mesh, idx_l1, sc_l1, true_los[0] + a.per_device_lo_delta if N > 1 else true_los[0]
    )  # N > 1: column 0's value of the list
    assert route.drain_x != route.drain_y, "the drain core's NoC x == y"
    rec(ev="route_core", drain_logical=[drain.x, drain.y], drain_virtual=[route.drain_x, route.drain_y], x_ne_y=route.drain_x != route.drain_y,
        local_lo=route.local_lo)  # fmt: skip
    gj = torch.Generator().manual_seed(21)
    gx = torch.Generator().manual_seed(5)
    gs = torch.Generator().manual_seed(33)

    def junk_out():
        put(out_t, (torch.randn(1, 1, 32, H, generator=gj) * 30).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def read(t, d):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[d]).float()

    mism, summ = [], []
    for name, idx, scores in cases(geos):
        x = torch.randn(32, H, generator=gx).to(torch.bfloat16)
        x[R:] = (torch.randn(32 - R, H, generator=gx) * 50).to(torch.bfloat16)  # never read
        shr = (torch.randn(N, 32, H, generator=gs) * a.shared_scale).to(torch.bfloat16)
        put(x_t, x.reshape(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        put(sh_t, shr.reshape(N, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT, shard0)
        # routing shards (global ids; rows >= R: junk picks that the kernels must not read)
        gj2 = torch.Generator().manual_seed(11)
        full_i = torch.randint(0, 256, (32, 8), generator=gj2).to(torch.int32)
        full_s = torch.rand(32, 8, generator=gj2).to(torch.bfloat16) + 0.5
        full_i[:R], full_s[:R] = idx, scores
        put(idx_l1, full_i.reshape(1, 32, 8), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        put(sc_l1, full_s.reshape(1, 32, 8), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        # the host-routed inputs of every device's slice (the trimmed scores, as the device derives them)
        ids_l, S32_l, As = [], [], []
        for g in geos:
            ids, S = xs.stream_routing(g.local_lo, E, idx, trim_bits(scores, TRIM_K))
            S32 = torch.zeros(E, 32, dtype=torch.bfloat16)
            S32[:, :R] = S
            ids_l.append(ids)
            S32_l.append(S32)
            As.append(int(ids[0, 0]))
        put(ids_t, torch.cat(ids_l, 0), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, shard0)
        put(sc_t, torch.cat(S32_l, 0), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, shard0)
        bits = {}
        for leg in ("host", "dev"):
            junk_out()
            if leg == "host":
                gu(x_t, ids_t, sc_t, w_gu, ident, act_t, scores_pretrimmed=True)
            else:
                gu(x_t, ids_t, sc_t, w_gu, ident, act_t, route=route)
            ttnn.synchronize_device(mesh)
            act_b = [read(act_t, d).to(torch.bfloat16).view(torch.int16).clone() for d in range(N)]
            if leg == "host":
                dn(act_t, ids_t, w_dn, out_t, shared=sh_t)
            else:
                dn(act_t, ids_t, w_dn, out_t, route=route, shared=sh_t)
            ttnn.synchronize_device(mesh)
            outs = [read(out_t, d).reshape(32, H) for d in range(N)]
            bits[leg] = (act_b, outs)
        per = []
        for d in range(N):
            A = As[d]
            tl, nb = cmm._geom(R)
            n_pages = A * nb * (I // 32)
            act_eq = bool(
                torch.equal(
                    bits["host"][0][d].reshape(-1, tl * 32)[:n_pages], bits["dev"][0][d].reshape(-1, tl * 32)[:n_pages]
                )
            )
            out_h, out_d = bits["host"][1][d], bits["dev"][1][d]
            out_eq = bool(
                torch.equal(out_h.to(torch.bfloat16).view(torch.int16), out_d.to(torch.bfloat16).view(torch.int16))
            )
            # oracle of slice d
            ids_d, S32 = ids_l[d], S32_l[d]
            q0, q1, q2 = q[d]
            ref = torch.zeros(R, H)
            xr = x[:R].float()
            for j in range(A):
                e = int(ids_d[0, 1 + j])
                mid = (
                    (S32[e, :R].float()[:, None] * torch.nn.functional.silu(xr @ q0[e].float()) * (xr @ q1[e].float()))
                    .to(torch.bfloat16)
                    .float()
                )
                ref += mid @ q2[e].float()
            ref = ref + shr[d, :R].float()
            got = out_d[:R]
            zero = float((ref - shr[d, :R].float()).abs().max()) == 0.0
            per.append(dict(
                dev=d, A=A, act_dev_eq_host=act_eq, out_dev_eq_host=out_eq,
                out_pcc=1.0 if zero else round(es.pcc(got, ref), 5),
                out_gain=1.0 if zero else round(float((got * ref).sum() / (ref * ref).sum()), 4),
                dead_rows_equal_shared=bool(torch.equal(out_d[R:], shr[d, R:].float())),
                finite=bool(torch.isfinite(out_d).all()),
            ))  # fmt: skip
            if not (act_eq and out_eq):
                mism.append(f"{name}:dev{d}")
        rec(ev="case", case=name, per_device=per)
        summ.append(per)
    rec(ev="mesh_vs_host", compared=len(summ), devices=N, mismatch=mism)
except Exception as e:  # noqa: BLE001  a finding, verbatim
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1800:])
    rc = 1
finally:
    rec(ev="closing")
    et.PER_DEVICE_LOCAL_LO = None
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
