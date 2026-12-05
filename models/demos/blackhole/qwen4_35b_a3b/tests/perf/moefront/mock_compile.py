# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""moe_front on the MOCK device: static plan checks + JIT compile of every kernel (no hardware, no /dev/tenstorrent open).

``python mock_compile.py [flag=value ...]`` (one variant per process; flags = ``FrontOpts`` fields, bools as 0 / 1).
The mock cluster descriptor must be in the environment BEFORE ``import ttnn`` and ``TT_VISIBLE_DEVICES`` unset; a private
``TT_METAL_CACHE`` keeps stale binaries out.  Prints ``PLAN OK`` and ``COMPILED`` or the failures.  Programs do not run on the
mock device: this checks syntax, linking, kernel / CB / runtime-arg consistency, not behaviour."""

import os
import re
import sys
import tempfile

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "MF_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault("TT_METAL_CACHE", tempfile.mkdtemp(prefix="mf_jit_"))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf  # noqa: E402

L1_BUDGET = 1_000_000  # CBs of one core must leave room for the persistent L1 tensors (combine buffer 128 KB, ...)


def cores_of(rangeset):
    return {
        (x, y) for r in rangeset.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
    }


def check_plan(plan, layout, opts):
    problems = []
    cb_by_index = {}
    for cb in plan.cbs:
        for fd in cb.format_descriptors:
            cb_by_index.setdefault(fd.buffer_index, []).append(cb)
    # (1) names, runtime-arg counts, CB coverage per kernel
    expect_args = {
        "mf_worker_dm": None,  # 8 + 2 nw: nw = the 5th runtime arg
        "mf_worker_weights": 15,
        "mf_red_writer": 6,
        "mf_g_writer": 4,
        "mf_rg_writer": 4,
        "mf_red_reader": 2,
        "mf_red_compute": 1,
        "mf_g_compute": 0,
        "mf_worker_compute": 2,
    }
    seen_risc = {}
    for k in plan.kernels:
        name = os.path.basename(k.kernel_source)[:-4]
        src = open(k.kernel_source).read()
        named = dict(k.named_compile_time_args)
        used = set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', src))
        for u in sorted(used - set(named)):
            problems.append(f"{name}: named compile-time arg {u} is not passed")
        literal = [int(v) for v in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src)]
        kcores = cores_of(k.core_ranges)
        per_core_args = {}
        ra = k.runtime_args
        for x in range(16):  # indexed by core coordinates (len() is the number of populated cores)
            for y in range(16):
                try:
                    per_core_args[(x, y)] = list(ra[x][y])
                except IndexError:
                    pass
        for core, args in per_core_args.items():
            if core not in kcores:
                problems.append(f"{name}: runtime args for a core outside the kernel's core set: {core}")
            want = expect_args[name]
            if want is None:
                want = 8 + 2 * args[4]
            if len(args) != want:
                problems.append(f"{name}: {len(args)} runtime args on {core}, expected {want}")
            if literal and max(literal) >= len(args):
                problems.append(f"{name}: reads runtime arg {max(literal)} of {len(args)}")
        if expect_args[name] != 0 and set(per_core_args) != kcores:
            problems.append(f"{name}: runtime args for {len(per_core_args)} cores, kernel on {len(kcores)}")
        for u in sorted(used):
            if u.startswith("cb_") and u in named:
                decl = cb_by_index.get(named[u])
                covered = set()
                for cb in decl or []:
                    covered |= cores_of(cb.core_ranges)
                if not decl:
                    problems.append(f"{name}: CB {u} (index {named[u]}) is declared nowhere")
                elif not kcores <= covered:
                    problems.append(
                        f"{name}: CB {u} (index {named[u]}) is not declared on {sorted(kcores - covered)[:4]}..."
                    )
        risc = k.config.__class__.__name__
        for c in kcores:
            key = (c, risc if "Compute" in risc else (risc,))
            if key in seen_risc and seen_risc[key] != name:
                problems.append(f"{name} and {seen_risc[key]} share {risc} of core {c}")
            seen_risc[key] = name
    # (2) L1 per core
    per_core = {}
    for cb in plan.cbs:
        for c in cores_of(cb.core_ranges):
            per_core[c] = per_core.get(c, 0) + cb.total_size
    worst = max(per_core.values())
    if worst > L1_BUDGET:
        problems.append(f"a core declares {worst} B of CBs (> {L1_BUDGET})")
    # (3) roles and the multicast rectangle
    roles = (
        layout.workers
        + layout.reducers[: (mf.NT if opts.do_shared else mf.NR)]
        + ([layout.gather] if opts.do_shared else [])
    )
    if len(set(roles)) != len(roles):
        problems.append("core roles overlap")
    rect_cores = cores_of(layout.rect_set)
    if layout.gather in rect_cores or any(r in rect_cores for r in layout.reducers):
        problems.append("a multicast sender is inside the worker rectangle")
    if not set(layout.workers) <= rect_cores:
        problems.append("a worker is outside the rectangle")
    nocs = {layout.noc[c] for c in rect_cores}
    x0, y0, x1, y1 = layout.rect
    if len(nocs) != (x1 - x0 + 1) * (y1 - y0 + 1):
        problems.append("rectangle is not dense in NoC coordinates")
    return problems, worst


def main(argv):
    kw = {}
    for a in argv:
        k, v = a.split("=")
        kw[k] = (
            v
            if k.endswith("dtype") or k in ("routing_format", "shared_fidelity")
            else (
                float(v)
                if k in ("part_delay_us", "shared_delay_us", "end_delay_us")
                else (int(v) if k in ("part_chunk", "spin_limit") else bool(int(v)))
            )
        )
    opts = mf.FrontOpts(**kw)
    dev = ttnn.open_device(device_id=int(os.environ.get("MF_MOCK_CHIP", "0")))
    try:
        g = dev.compute_with_storage_grid_size()
        noc = mf.api_noc_map(dev)  # the device's own worker grid for the mock cluster descriptor
        expected_rule = {(x, y): ((x + 1) if x <= 6 else (x + 3), y + 2) for x in range(g.x) for y in range(g.y)}
        if noc != expected_rule:
            print("PLAN PROBLEM: device NoC map differs from the translated Blackhole layout", flush=True)
            os._exit(1)
        try:  # the drain core moe_compute really uses on this (mock) device
            real = mf.routing_l1_config(dev)
            g0 = real.shard_spec.grid.ranges()[0].start
            drain = (g0.x, g0.y)
            print(f"drain core (get_moe_tilize_drain_core) = {drain}", flush=True)
        except Exception as e:  # noqa: BLE001
            drain = (10, 9)
            print(f"drain core: get_moe_tilize_drain_core failed ({e!r}), using {drain}", flush=True)
        shard = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*drain), ttnn.CoreCoord(*drain))}),
                [32, 8],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        torch.manual_seed(0)
        w = mf.upload_weights(
            dev,
            torch.randn(256, 2048) * 0.02,
            torch.randn(128, 2048) * 0.02,
            torch.randn(128, 2048) * 0.02,
            torch.randn(1, 2048) * 0.02,
            torch.randn(2048, 128) * 0.02,
            opts,
        )
        layout = mf.Layout(noc, drain, (g.x, g.y))
        n = mf.check_layout_against(layout, mf.api_noc_map(dev), (g.x, g.y))
        print(f"NOC OK ({n} coordinates checked against the device grid {g.x} x {g.y})", flush=True)
        front = mf.MoeFront(dev, w, shard, opts, layout=layout)
        x = ttnn.from_torch(torch.randn(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        t = dict(
            x=x, wr=w["wr"], ws=w["ws"], wd=w["wd"], x_rows=front.x_rows, idx=front.idx, scores=front.scores, idx_l1=front.idx_l1,
            scores_l1=front.scores_l1, out=front.shared, dbg=front.dbg, status=front.status,
        )  # fmt: skip
        _prog, plan = mf.build_program(opts, layout, t)
        problems, worst = check_plan(plan, layout, opts)
        for p in problems:
            print("PLAN PROBLEM:", p, flush=True)
        if problems:
            os._exit(1)
        print(f"PLAN OK (max CB bytes on one core {worst})", flush=True)
        front(x)  # JIT-compiles every kernel (the program itself does not run on the mock device)
        print("COMPILED", opts, flush=True)
        os._exit(0)  # the mock device's teardown can hang or crash after programs that never ran: skip it
    finally:
        pass


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
