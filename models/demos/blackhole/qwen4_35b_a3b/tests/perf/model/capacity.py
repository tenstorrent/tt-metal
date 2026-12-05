# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL capacity test: ONE chip's slice of the whole decode step in DRAM, ALLOCATION ONLY (no kernel is ever launched).

Run:  chips.sh run <task> -- python_env/bin/python models/demos/blackhole/qwen4_35b_a3b/tests/perf/model/capacity.py --chip 3

Everything one chip of the TP4 design holds for B=32 decode (the slice is identical on the 4 chips, so this is the capacity per chip of the
ring): weights of the 40 layers + global (embedding, LM head shard, final mixer) from the converter files (``to_device`` writes only),
GDN fp32 state + conv ring x30, PLE ring state, residual scratch, and QSA KV pool + index rows for 16 users x10 layers at several contexts
(``allocate_tensor_on_device``: uninitialised, no write). Allocator view (``ttnn.get_memory_view``) after every stage -> jsonl.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model")


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.state import StateSpec, allocate  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit, WeightLoader, unit_names  # noqa: E402

GIB = 1 << 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
    ap.add_argument("--chip", type=int, default=3, help="converter slice (mesh position) whose files are loaded")
    ap.add_argument("--trace-mb", type=int, default=0, help="trace region reserved at open (DRAM)")
    ap.add_argument("--contexts", default="8192,16384,32768")
    ap.add_argument("--users", type=int, default=32)
    ap.add_argument("--out", default=str(OUT / "capacity.jsonl"))
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--layers", type=int, default=None, help="load only the first N layers (smoke)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def rec(**k):
        line = json.dumps(k, default=str)
        print(line, flush=True)
        with open(out, "a") as f:
            f.write(line + "\n")

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    dev = mesh.get_device(0) if hasattr(mesh, "get_device") else mesh
    try:
        view_dev = mesh
        ttnn.get_memory_view(view_dev, ttnn.BufferType.DRAM)
    except Exception:
        view_dev = dev

    def view(tag, **extra):
        mv = ttnn.get_memory_view(view_dev, ttnn.BufferType.DRAM)
        n = mv.num_banks
        d = dict(
            tag=tag,
            banks=n,
            total_bytes=mv.total_bytes_per_bank * n,
            allocated_bytes=mv.total_bytes_allocated_per_bank * n,
            free_bytes=mv.total_bytes_free_per_bank * n,
            largest_free_per_bank=mv.largest_contiguous_bytes_free_per_bank,
            allocated_per_bank=mv.total_bytes_allocated_per_bank,
            free_gib=round(mv.total_bytes_free_per_bank * n / GIB, 3),
            allocated_gib=round(mv.total_bytes_allocated_per_bank * n / GIB, 3),
            **extra,
        )
        rec(**d)
        return d

    cfg = CFG
    keep = {}  # name -> device tensors (held for the whole run: allocation stays live)
    t0 = time.time()
    rec(event="start", chip_slice=a.chip, trace_mb=a.trace_mb, root=a.root, layers=a.layers, users=a.users)
    base = view("open")
    ldr = WeightLoader(mesh, cfg, a.root, chip=a.chip)

    # ---- weights ------------------------------------------------------------------------------------------------------
    names = unit_names(cfg, mtp=False)
    if a.layers is not None:
        names = names[: 1 + a.layers]
    prev = base["allocated_bytes"]
    for u in names:
        t = time.time()
        keep[u] = ldr.load_unit(u)
        v = view(f"weights:{u}")
        disk = sum(ldr.loaded[f"{u}/{n}"] for n in keep[u])
        rec(
            event="unit",
            unit=u,
            disk_bytes=disk,
            dram_delta_bytes=v["allocated_bytes"] - prev,
            overhead_pct=round(100 * (v["allocated_bytes"] - prev - disk) / disk, 2),
            secs=round(time.time() - t, 2),
            tensors={n: ldr.loaded[f"{u}/{n}"] for n in keep[u]},
        )
        prev = v["allocated_bytes"]
    w_end = view("weights:all(40 layers + global, no mtp)")

    # ---- states for B=32 decode (shape-independent of context) -----------------------------------------------------------
    spec = StateSpec.from_config(cfg, users=a.users, context=8192)
    st = []
    for _ in range(spec.gdn_layers):
        st.append([allocate(mesh, b) for b in spec.gdn])
    view("state:gdn x30 (fp32 state + 4 ring slots, DRAM)")
    ple = [allocate(mesh, b) for b in spec.ple]
    view("state:ple ring 9 slots")
    res = [allocate(mesh, b) for b in spec.residual]
    view("state:residual x3")
    ppl_end = view("state:B32 (no qsa pools)")

    # ---- QSA KV + index at each context ---------------------------------------------------------------------------------
    results = {}
    for ctx in [int(c) for c in a.contexts.split(",")]:
        sp = StateSpec.from_config(cfg, users=a.users, context=ctx)
        qs = [[allocate(mesh, b) for b in sp.qsa] for _ in range(sp.qsa_layers)]
        v = view(
            f"qsa x10 @ctx{ctx} ({sp.qsa_users} users/chip, alloc rows {sp.ctx})",
            analytic_qsa_layer_bytes=sp.qsa_layer_bytes,
        )
        results[ctx] = v
        if (
            not a.no_probe
        ):  # one allocation of ~97 % of the remaining free space proves it is usable (and frees it again)
            free = v["free_bytes"]
            per_bank_free = v["largest_free_per_bank"]
            probe_bytes = int(min(free, per_bank_free * v["banks"]) * 0.97) // 4096 * 4096
            rows = probe_bytes // 2048
            try:
                p = ttnn.allocate_tensor_on_device(
                    ttnn.Shape((1, 1, rows, 1024)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                ok = True
                view(f"probe @ctx{ctx}: one tensor of {probe_bytes / GIB:.3f} GiB allocated")
                ttnn.deallocate(p)
            except Exception as e:  # noqa: BLE001
                ok = False
                rec(event="probe_failed", ctx=ctx, error=str(e)[:300])
            rec(event="probe", ctx=ctx, probe_gib=round(probe_bytes / GIB, 3), ok=ok)
        for layer in qs:
            for t in layer:
                ttnn.deallocate(t)
        view(f"qsa @ctx{ctx} freed")

    # ---- MTP layer (separate): weights + one QSA pool per context ---------------------------------------------------------
    pre_mtp = view("before mtp0")["allocated_bytes"]
    keep["mtp0"] = ldr.load_unit("mtp0")
    mtp_w = view("weights:mtp0")
    rec(
        event="mtp",
        weights_dram_bytes=mtp_w["allocated_bytes"] - pre_mtp,
        disk_bytes=sum(ldr.loaded[f"mtp0/{n}"] for n in keep["mtp0"]),
    )
    for ctx in sorted(results):
        sp = StateSpec.from_config(cfg, users=a.users, context=ctx)
        before = view(f"mtp pool @ctx{ctx}: before")["allocated_bytes"]
        pool = [allocate(mesh, b) for b in sp.qsa]
        after = view(f"mtp pool @ctx{ctx}: after")["allocated_bytes"]
        rec(event="mtp_pool", ctx=ctx, dram_bytes=after - before)
        for t in pool:
            ttnn.deallocate(t)

    rec(event="done", secs=round(time.time() - t0, 1), spec_total_state_bytes_8k=spec.total_bytes)
    for u in list(keep):
        for t in keep[u].values() if isinstance(keep[u], dict) else []:
            ttnn.deallocate(t)
    ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
