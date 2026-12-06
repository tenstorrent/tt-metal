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


if a.kernel_dir:
    import pathlib

    cmm.KERNEL_DIR = pathlib.Path(a.kernel_dir)
if a.exclude_col >= 0:
    _orig_placement = xs.row_placement
    xs.row_placement = lambda m, per_bank, exclude=(): _orig_placement(
        m, per_bank, list(exclude) + [(a.exclude_col, y) for y in range(10)]
    )
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", actives=a.actives, readers=a.readers)
rc = 0
SAVED, MISMATCH = [], []
try:
    R, H, I = a.rows, geo.hidden, geo.inter
    w0, w1, w2 = es.slice_weights(geo, *es.make_weights(geo, seed=0))
    banks = mesh.dram_grid_size().x
    gu = cmm.GateUpStreamCmm(mesh, H, I, geo.local_experts, rows=R, readers=a.readers)
    dn = cmm.DownStreamCmm(mesh, H, I, geo.local_experts, rows=R, readers=a.readers)
    w_gu = xs.to_stream_tensor(mesh, xs.gate_up_layout(w0[0], w1[0], banks))
    w_dn = xs.to_stream_tensor(mesh, xs.down_layout(w2[0], banks))
    ident = cmm.identity_tile(mesh)
    act_t, out_t = cmm.act_tensor(mesh, I, R), cmm.out_tensor(mesh, H, R)

    def up(t, dtype, layout):
        return ttnn.from_torch(
            t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )

    x_t = up(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    x_probe = x_t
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
    rec(ev="ready", gu_cores=len(gu.assignments), dn_cores=len(dn.assignments), dn_cols=dn.cols)
    q0, q1, q2 = (es.quantize_like_device(w[0], ttnn.bfloat4_b) for w in (w0, w1, w2))
    ref = torch.load(a.ref) if a.ref else None

    g = torch.Generator().manual_seed(5)
    geo_r = dataclasses.replace(
        geo, tokens=R
    )  # routing of the R live rows only: exactly n distinct local experts (n <= 8 R)
    cases = [(f"active{n}",) + es.route_active(g, geo_r, n) for n in [int(v) for v in a.actives.split(",") if v]]
    for name, idx, scores in cases:
        x = torch.randn(32, H, generator=g).to(torch.bfloat16)
        if not a.no_junk:
            x[R:] = (torch.randn(32 - R, H, generator=g) * 50).to(
                torch.bfloat16
            )  # never read: junk must not change a live row
        else:
            x[R:] = 0
        ids, S = xs.stream_routing(geo.local_lo, geo.local_experts, idx, scores)  # S [E_local, R]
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
            gu(x_t, ids_t, sc_t, w_gu, ident, act_t)
            ttnn.synchronize_device(mesh)
            act_pages = ttnn.to_torch(act_t).float().reshape(xs.MAX_ACTIVE * (I // 32), R * 32)
            row = dict(ev="cmm_pcc", case=name, call=rpt, active=A)
            # gate|up oracle, per expert slot
            pa, ga, fin = [], [], True
            for j in range(A):
                e = int(ids[0, 1 + j])
                if j in bad:  # out-of-range id: the slot's act tiles must be exactly zero
                    got = cmm.short_pages_to_rows(act_pages[j * (I // 32) : (j + 1) * (I // 32)], R)
                    assert float(got.abs().max()) == 0.0, f"bad id slot {j}: act is not zero"
                    continue
                xr = x[:R].float()
                ref_act = (
                    S32[e, :R].float()[:, None] * torch.nn.functional.silu(xr @ q0[e].float()) * (xr @ q1[e].float())
                )
                got = cmm.short_pages_to_rows(act_pages[j * (I // 32) : (j + 1) * (I // 32)], R)
                fin &= bool(torch.isfinite(got).all())
                pa.append(es.pcc(got, ref_act))
                ga.append(float((got * ref_act).sum() / (ref_act * ref_act).sum()))
            row.update(
                act_pcc_min=round(min(pa), 5) if pa else None,
                act_gain_min=round(min(ga), 4) if ga else None,
                act_gain_max=round(max(ga), 4) if ga else None,
                act_finite=fin,
                bad_slots=sorted(bad),
            )
            bits = [act_pages[: A * (I // 32)].to(torch.bfloat16).view(torch.int16).clone()]
            if a.stage == "both":
                if poison:
                    poison()
                if dirty:
                    dirty()
                dn(act_t, ids_t, w_dn, out_t)
                ttnn.synchronize_device(mesh)
                out_pages = ttnn.to_torch(out_t).float().reshape(H // 32, R * 32)
                got = cmm.short_pages_to_rows(out_pages, R)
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
                row.update(
                    out_pcc=round(es.pcc(got, ref_out), 5),
                    out_gain=round(float((got * ref_out).sum() / (ref_out * ref_out).sum()), 4),
                    out_finite=bool(torch.isfinite(got).all()),
                    out_rel_l2=round(float((got - ref_out).norm() / ref_out.norm().clamp_min(1e-30)), 5),
                )
                bits.append(out_pages.to(torch.bfloat16).view(torch.int16).clone())
            SAVED.append(bits)
            if ref is not None:
                same = len(ref) > len(SAVED) - 1 and all(torch.equal(u, v) for u, v in zip(bits, ref[len(SAVED) - 1]))
                row["sim_equal"] = bool(same)
                if not same:
                    MISMATCH.append(f"{name}#{rpt}")
                if len(SAVED) == 1:  # audit 2 C6: the FIRST call after open vs the sim bits (DEST must start zero)
                    rec(ev="first_call_vs_sim", case=name, equal=bool(same))
            if a.time:
                for label, fn in (
                    ("gate_up", lambda: gu(x_t, ids_t, sc_t, w_gu, ident, act_t)),
                    ("down", lambda: dn(act_t, ids_t, w_dn, out_t)),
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
