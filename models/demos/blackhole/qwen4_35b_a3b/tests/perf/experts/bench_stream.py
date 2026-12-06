# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS P2 bench: the streaming expert kernels (experts_stream) on ONE chip.  Run ONLY as
  chips.sh run b2-experts -- env PYTHONPATH=<worktree> python bench_stream.py --mode gu_pcc|gu_perf --out <jsonl> [...]
One JSON line per record.  --variant full|stream_only|compute_only (kernel defines), --readers R per DRAM bank."""

import argparse
import json
import os
import subprocess
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["gu_pcc", "gu_perf"])
ap.add_argument("--readers", type=int, default=2)
ap.add_argument("--variant", default="full", choices=["full", "stream_only", "compute_only"])
ap.add_argument("--fidelity", default="LoFi")
ap.add_argument("--defs", default="")  # extra kernel defines, comma list NAME[=VAL]
ap.add_argument("--xrows", type=int, default=32)  # compute_only experiments: in0 tile height
ap.add_argument("--fp32acc", action="store_true", default=True)
ap.add_argument("--actives", default="8,20,41,64")
ap.add_argument(
    "--cases", type=int, default=0, help="gu_pcc: only the first N routing cases (0 = all; the simulator is slow)"
)
ap.add_argument("--calls", type=int, default=2, help="gu_pcc: calls per routing case")
ap.add_argument(
    "--pcc_active",
    default="",
    help="gu_pcc: instead of the routing cases, exactly A active local experts for each A in this comma list",
)
ap.add_argument(
    "--poison_kb",
    type=int,
    default=0,
    help="gu_pcc (simulator): before every call fill this many KB of user L1 of the 16 cores with random bit patterns (silicon L1 is not zeroed)",
)
ap.add_argument("--poison_mode", default="random", choices=["random", "nan", "inf", "mixed"])
ap.add_argument(
    "--exclude_col",
    type=int,
    default=-1,
    help="simulator: keep this worker column unused (11 = emulate the 11-wide harvested chip on the 12-wide sim)",
)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--windows", type=int, default=12)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
a = ap.parse_args()

geo = es.ep4()
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)
).stdout.strip()
META = dict(
    commit=commit,
    chips=os.environ.get("TT_VISIBLE_DEVICES"),
    readers=a.readers,
    variant=a.variant,
    defs=a.defs,
    xrows=a.xrows,
    fidelity=a.fidelity,
    fp32acc=a.fp32acc,
    tag=a.tag,
    experts=geo.local_experts,
    hidden=geo.hidden,
    inter=geo.inter,
)


def rec(**k):
    s = json.dumps({**META, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def bound_us(active, gbps, fraction=2 / 3):  # gate|up is 2/3 of an expert's bytes
    return active * geo.expert_bytes_bfp4 * fraction / (gbps * 1e3)


defines = {"full": [], "stream_only": [("STREAM_ONLY", "1")], "compute_only": [("COMPUTE_ONLY", "1")]}[a.variant]
defines += [tuple((d.split("=") + ["1"])[:2]) for d in a.defs.split(",") if d]
if a.exclude_col >= 0:
    _orig_placement = xs.row_placement
    xs.row_placement = lambda m, per_bank, exclude=(): _orig_placement(
        m, per_bank, list(exclude) + [(a.exclude_col, y) for y in range(10)]
    )
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open")
try:
    t0 = time.time()
    w0, w1, w2 = es.slice_weights(geo, *es.make_weights(geo, seed=0))
    gu = xs.GateUpStream(
        mesh,
        geo.hidden,
        geo.inter,
        readers=a.readers,
        fidelity=getattr(ttnn.MathFidelity, a.fidelity),
        fp32_acc=a.fp32acc,
        defines=defines,
        x_rows=a.xrows,
    )
    banks = mesh.dram_grid_size().x
    w_gu = xs.to_stream_tensor(mesh, xs.gate_up_layout(w0[0], w1[0], banks))
    rec(
        ev="weights_ready",
        secs=round(time.time() - t0, 1),
        cores=len(gu.assignments),
        grid=[mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y],
        placement=[[c.x, c.y, b, r, vc] for c, b, r, vc in gu.assignments],
    )

    def up(t, dtype, layout):
        return ttnn.from_torch(
            t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )

    x_t = up(torch.zeros(1, 1, 32, geo.hidden), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    ids_t = up(torch.zeros(1, 128, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    sc_t = up(torch.zeros(geo.local_experts, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    act_t = up(torch.zeros(1, 1, xs.MAX_ACTIVE * 32, geo.inter), ttnn.bfloat16, ttnn.TILE_LAYOUT)

    def set_inputs(x, idx, scores):
        ids, S = xs.stream_routing(geo.local_lo, geo.local_experts, idx, scores)
        for dst, src, dt, lay in (
            (x_t, x.reshape(1, 1, 32, geo.hidden), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (ids_t, ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT),
            (sc_t, S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(src, dtype=dt, layout=lay, mesh_mapper=rep), dst)
        return ids, S

    def run():
        return gu(x_t, ids_t, sc_t, w_gu, act_t)

    if a.poison_kb:
        pages = a.poison_kb * 1024 // 2048
        bits = torch.randint(
            -32768, 32768, (pages, 1024), dtype=torch.int16, generator=torch.Generator().manual_seed(99)
        )
        if a.poison_mode == "nan":
            bits[:] = 0x7FC1  # bf16 NaN
        elif a.poison_mode == "inf":
            bits[:] = 0x7F80  # bf16 +Inf
        elif a.poison_mode == "mixed":
            bits[::3] = 0x7FC1
            bits[1::3] = -128  # 0xFF80 = bf16 -Inf
        poison_src = up(bits.view(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        poison_cb = ttnn.CBDescriptor(
            total_size=pages * 2048,
            core_ranges=gu.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        poison_rt = ttnn.RuntimeArgs()
        for core, *_ in gu.assignments:
            poison_rt[core.x][core.y] = [poison_src.buffer_address()]
        poison_prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(xs.KERNEL_DIR / "l1_poison.cpp"),
                    core_ranges=gu.cores,
                    compile_time_args=[0, pages, 2048] + ttnn.TensorAccessorArgs(poison_src).get_compile_time_args(),
                    runtime_args=poison_rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                )
            ],
            semaphores=[],
            cbs=[poison_cb],
        )

        def poison():
            ttnn.generic_op([poison_src, act_t], poison_prog)
            ttnn.synchronize_device(mesh)

        rec(ev="poison", kb=a.poison_kb, mode=a.poison_mode)

    if a.mode == "gu_pcc":
        q0, q1 = es.quantize_like_device(w0[0], ttnn.bfloat4_b), es.quantize_like_device(w1[0], ttnn.bfloat4_b)
        gcase = torch.Generator().manual_seed(3)
        cases_pcc = (
            [(f"active{n}",) + es.route_active(gcase, geo, n) for n in [int(v) for v in a.pcc_active.split(",") if v]]
            if a.pcc_active
            else es.routing_cases(geo)[: a.cases or None]
        )
        for name, idx, scores in cases_pcc:
            x = torch.randn(32, geo.hidden).to(torch.bfloat16)
            ids, S = set_inputs(x, idx, scores)
            A = int(ids[0, 0])
            for rpt in range(a.calls):
                if a.poison_kb:
                    poison()
                run()
                ttnn.synchronize_device(mesh)
                got = ttnn.to_torch(act_t).float().reshape(xs.MAX_ACTIVE, 32, geo.inter)
                pccs, gains, finite = [], [], True
                for j in range(A):
                    e = int(ids[0, 1 + j])
                    g = x.float() @ q0[e].float()
                    u = x.float() @ q1[e].float()
                    ref = S[e].float()[:, None] * torch.nn.functional.silu(g) * u
                    finite &= bool(torch.isfinite(got[j]).all())
                    pccs.append(es.pcc(got[j], ref))
                    gains.append(float((got[j] * ref).sum() / (ref * ref).sum()))
                rec(
                    ev="gu_pcc",
                    case=name,
                    call=rpt,
                    active=A,
                    pcc_min=round(min(pccs), 5),
                    pcc_mean=round(sum(pccs) / A, 5),
                    gain_min=round(min(gains), 4),
                    gain_max=round(max(gains), 4),
                    finite=finite,
                )
    else:
        gen = torch.Generator().manual_seed(7)
        for A in [int(v) for v in a.actives.split(",")]:
            idx, scores = es.route_active(gen, geo, A)
            set_inputs(torch.randn(32, geo.hidden).to(torch.bfloat16), idx, scores)
            first_ms, med, mn, mx = es.time_trace(mesh, run, reps=a.reps, windows=a.windows)
            rec(
                ev="gu_perf",
                active=A,
                first_ms=round(first_ms, 1),
                median_us=round(med, 2),
                min_us=round(mn, 2),
                max_us=round(mx, 2),
                gu_bound_us_511=round(bound_us(A, 511.5), 1),
                gu_pct_511=round(100 * bound_us(A, 511.5) / med, 1),
                gu_bytes_mb=round(A * geo.expert_bytes_bfp4 * 2 / 3 / 1e6, 2),
                gbps=round(A * geo.expert_bytes_bfp4 * 2 / 3 / med / 1e3, 1),
            )
finally:
    ttnn.close_mesh_device(mesh)
