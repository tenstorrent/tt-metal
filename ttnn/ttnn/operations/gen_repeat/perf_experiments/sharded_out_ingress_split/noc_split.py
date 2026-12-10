# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""sharded_out_ingress_split experiment: per-core NoC choice for the page_replicate reader / writer.

Monkeypatches gen_repeat_program_descriptor._build_page_descriptor in this process only (the op's files are
untouched). The kernels are the op's own (they use noc_index everywhere); only the KernelDescriptor's config
changes: the cores are grouped by (reader NoC, writer NoC) and each group gets its own reader + writer kernel
with a DataMovementConfigDescriptor naming the NoC.

Env:
  EXP_WNOC  def | 0 | 1 | alt | route   writer (BRISC) NoC; def = op's (NoC1); alt = by core index parity;
                                        route = greedy over the link-load model below
  EXP_RNOC  def | 0 | 1 | alt | pair | route   reader (NCRISC) NoC; def = op's (NoC0); pair = 1 - writer NoC
  EXP_ONLY_SHARDED_OUT=1   apply only when the out is sharded in L1 (else the op's descriptor is used)
  EXP_ORDER def | row      row: drop the column-major core order of a sharded x
  EXP_REPORT=1             print the model's per-NoC max link / NIU load (bytes) for the chosen assignment

Link-load model (Blackhole NoC torus 17 x 12, NoC0 coordinates): NoC0 routes +x then +y, NoC1 routes -y then
-x, both wrap. A write loads every link of the src->dst route plus the dst NIU ingress of that NoC; a read
response loads the responder->requester route of the issuing NoC plus the requester's ingress.
"""

from __future__ import annotations

import os
from collections import defaultdict

import ttnn
import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as gd

NX, NY = 17, 12
_orig_build = gd._build_page_descriptor
_orig_make = gd._make_page_plan


def _route(noc, s, d):
    """Directed links ((x, y), dir) of a route on noc from s to d (NoC0 coordinates)."""
    links = []
    x, y = s
    if noc == 0:
        while x != d[0]:
            links.append(((x, y), "E"))
            x = (x + 1) % NX
        while y != d[1]:
            links.append(((x, y), "S"))
            y = (y + 1) % NY
    else:
        while y != d[1]:
            links.append(((x, y), "N"))
            y = (y - 1) % NY
        while x != d[0]:
            links.append(((x, y), "W"))
            x = (x - 1) % NX
    return links


class Load:
    def __init__(self):
        self.link = [defaultdict(int), defaultdict(int)]
        self.niu_in = [defaultdict(int), defaultdict(int)]
        self.niu_out = [defaultdict(int), defaultdict(int)]

    def add(self, noc, src, dst, b, sign=1):
        for l in _route(noc, src, dst):
            self.link[noc][l] += sign * b
        self.niu_in[noc][dst] += sign * b
        self.niu_out[noc][src] += sign * b

    def peak(self):
        vals = [0]
        for n in (0, 1):
            vals += list(self.link[n].values()) + list(self.niu_in[n].values()) + list(self.niu_out[n].values())
        return max(vals)

    def summary(self):
        out = {}
        for n in (0, 1):
            out[f"noc{n}_link"] = max(self.link[n].values(), default=0)
            out[f"noc{n}_in"] = max(self.niu_in[n].values(), default=0)
            out[f"noc{n}_out"] = max(self.niu_out[n].values(), default=0)
        return out


def _phys(device, core):
    c = device.worker_core_from_logical_core(core)
    return (int(c.x), int(c.y))


def _traffic(plan, input_tensor, output_tensor):
    """Per core: (write list [(dst phys, bytes)], read list [(src phys, bytes)]) of the page plan."""
    device = input_tensor.device()

    def page_core(tensor, page):
        try:
            return _phys(device, _shard_core(tensor, page))
        except Exception:  # noqa: BLE001
            return None

    out_dims = [d * r for d, r in plan.dims]
    strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    res = {}
    for core, uf, uc, pf, pc in plan.core_ranges:
        writes, reads = [], []
        for u in range(uf, uf + uc):
            i, j = divmod(u, plan.rep_total)
            # out page of (i, j): digits of i over D, j over R
            page = 0
            for k in range(len(plan.dims) - 1, -1, -1):
                d, r = plan.dims[k]
                i, ik = divmod(i, d)
                j, jk = divmod(j, r)
                page += (ik + jk * d) * strides[k]
            dst = page_core(output_tensor, page)
            if dst is not None:
                writes.append((dst, plan.out_page_bytes))
        for p in range(pf, pf + pc):
            src = page_core(input_tensor, p)
            if src is not None:
                reads.append((src, plan.x_page_bytes))
        res[(core.x, core.y)] = (_phys(device, core), writes, reads)
    return res


def _shard_core(tensor, page):
    """Logical core holding a page of a HEIGHT-sharded (row-major orientation) L1 tensor; raises otherwise."""
    mc = tensor.memory_config()
    if not mc.is_sharded() or mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        raise ValueError("not height sharded")
    shard_h = int(mc.shard_spec.shape[0])
    if tensor.layout == ttnn.TILE_LAYOUT:
        tw = int(tensor.padded_shape[-1]) // 32
        pages_per_shard = (shard_h // 32) * tw
    else:
        pages_per_shard = shard_h
    cores = ttnn.corerange_to_cores(mc.shard_spec.grid, row_wise=True)
    return cores[page // pages_per_shard]


def _choose(plan, input_tensor, output_tensor):
    wmode = os.environ.get("EXP_WNOC", "def")
    rmode = os.environ.get("EXP_RNOC", "def")
    cores = [c for c, *_ in plan.core_ranges]
    assign = {}

    def geo(mode, c):
        # rowge:K -> NoC0 on grid rows >= K, NoC1 below; colge:K likewise on columns
        kind, k = mode.split(":")
        v = c.y if kind == "rowge" else c.x
        return 0 if v >= int(k) else 1

    for idx, c in enumerate(cores):
        w = geo(wmode, c) if ":" in wmode else {"def": 1, "0": 0, "1": 1, "alt": idx % 2}.get(wmode, 1)
        r = geo(rmode, c) if ":" in rmode else {"def": 0, "0": 0, "1": 1, "alt": idx % 2, "pair": 1 - w}.get(rmode, 0)
        assign[(c.x, c.y)] = [r, w]
    traffic = None
    if "route" in (wmode, rmode) or os.environ.get("EXP_REPORT") == "1":
        traffic = _traffic(plan, input_tensor, output_tensor)

    def build_load():
        L = Load()
        for key, (me, writes, reads) in traffic.items():
            r, w = assign[key]
            for dst, b in writes:
                L.add(w, me, dst, b)
            for src, b in reads:
                L.add(r, src, me, b)
        return L

    if "route" in (wmode, rmode):
        # Greedy: start from the default NoCs, then repeatedly flip the core/RISC NoC that lowers the peak most.
        L = build_load()
        for _ in range(3):
            improved = False
            for key, (me, writes, reads) in sorted(traffic.items(), key=lambda kv: -len(kv[1][1])):
                for role, mode in ((1, wmode), (0, rmode)):
                    if mode != "route":
                        continue
                    cur = assign[key][role]
                    items = writes if role == 1 else reads
                    if not items:
                        continue
                    before = L.peak()
                    for t, b in items:
                        s, d = (me, t) if role == 1 else (t, me)
                        L.add(cur, s, d, b, -1)
                        L.add(1 - cur, s, d, b, +1)
                    if L.peak() < before:
                        assign[key][role] = 1 - cur
                        improved = True
                    else:
                        for t, b in items:
                            s, d = (me, t) if role == 1 else (t, me)
                            L.add(1 - cur, s, d, b, -1)
                            L.add(cur, s, d, b, +1)
                if rmode == "pair":
                    assign[key][0] = 1 - assign[key][1]
            if not improved:
                break
        if rmode == "pair":
            for key in assign:
                assign[key][0] = 1 - assign[key][1]
    if os.environ.get("EXP_REPORT") == "1" and traffic is not None:
        L = build_load()
        n_w0 = sum(1 for v in assign.values() if v[1] == 0)
        n_r0 = sum(1 for v in assign.values() if v[0] == 0)
        print(
            f"EXP_MODEL wnoc={wmode} rnoc={rmode} writers_on_noc0={n_w0}/{len(assign)} "
            f"readers_on_noc0={n_r0}/{len(assign)} {L.summary()}",
            flush=True,
        )
    return assign


def _rects(cores):
    """The cores as few rectangles: column runs of consecutive y, then neighbouring columns with equal runs."""
    by_x = defaultdict(list)
    for c in cores:
        by_x[c.x].append(c.y)
    spans = []  # (x, y0, y1)
    for x in sorted(by_x):
        ys = sorted(by_x[x])
        y0 = prev = ys[0]
        for y in ys[1:]:
            if y != prev + 1:
                spans.append((x, y0, prev))
                y0 = y
            prev = y
        spans.append((x, y0, prev))
    rects = []  # [x0, x1, y0, y1]
    for x, y0, y1 in spans:
        for r in rects:
            if r[1] == x - 1 and r[2] == y0 and r[3] == y1:
                r[1] = x
                break
        else:
            rects.append([x, x, y0, y1])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects])


def _applies(output_tensor):
    if os.environ.get("EXP_ONLY_SHARDED_OUT") == "1":
        mc = output_tensor.memory_config()
        return mc.is_sharded() and mc.buffer_type == ttnn.BufferType.L1
    return True


def patched_build(plan, input_tensor, output_tensor):
    desc = _orig_build(plan, input_tensor, output_tensor)
    if (
        os.environ.get("EXP_WNOC", "def") == "def"
        and os.environ.get("EXP_RNOC", "def") == "def"
        and os.environ.get("EXP_REPORT") != "1"
        and os.environ.get("EXP_DYN") != "1"
    ) or not _applies(output_tensor):
        return desc
    assign = _choose(plan, input_tensor, output_tensor)
    reader0, writer0 = desc.kernels[0], desc.kernels[1]
    if os.environ.get("EXP_DYN") == "1":
        return _dyn_build(plan, desc, assign, reader0, writer0)
    groups = defaultdict(list)
    for core, uf, uc, pf, pc in plan.core_ranges:
        groups[tuple(assign[(core.x, core.y)])].append((core, uf, uc, pf, pc))
    kernels = []
    for (r, w), members in sorted(groups.items()):
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in members])
        if os.environ.get("EXP_MERGE", "1") == "1":
            crs = _rects([c for c, *_ in members])
        rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, uf, uc, pf, pc in members:
            rrt[core.x][core.y] = [pf, pc]
            wrt[core.x][core.y] = [uf, uc, pc]
        for src, rt, proc, noc in (
            (reader0, rrt, ttnn.DataMovementProcessor.RISCV_1, r),
            (writer0, wrt, ttnn.DataMovementProcessor.RISCV_0, w),
        ):
            kernels.append(
                ttnn.KernelDescriptor(
                    defines=list(src.defines),
                    kernel_source=src.kernel_source,
                    core_ranges=crs,
                    compile_time_args=list(src.compile_time_args),
                    runtime_args=rt,
                    common_runtime_args=list(src.common_runtime_args),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=proc,
                        noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
                        noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC,
                    ),
                )
            )
    print(f"EXP_GROUPS {{(rnoc, wnoc): cores}} = { {k: len(v) for k, v in groups.items()} }", flush=True)
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=list(desc.cbs))


def _dyn_build(plan, desc, assign, reader0, writer0):
    """One reader + one writer kernel over every core in DM_DYNAMIC_NOC mode (kernels_dyn/): the per-core NoC is a
    runtime arg (GR_RNOC_RT / GR_WNOC_RT), GR_WALT / GR_RALT alternate per transfer. Defines from EXP_DEFS."""
    extra = [(d, "1") for d in filter(None, os.environ.get("EXP_DEFS", "").split(","))]
    rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, uf, uc, pf, pc in plan.core_ranges:
        r, w = assign[(core.x, core.y)]
        rrt[core.x][core.y] = [pf, pc, r]
        wrt[core.x][core.y] = [uf, uc, pc, w]
    kernels = []
    for src, rt, proc, noc in (
        (reader0, rrt, ttnn.DataMovementProcessor.RISCV_1, 0),
        (writer0, wrt, ttnn.DataMovementProcessor.RISCV_0, 1),
    ):
        kernels.append(
            ttnn.KernelDescriptor(
                defines=list(src.defines) + extra,
                kernel_source=src.kernel_source,
                core_ranges=plan.all_cores,
                compile_time_args=list(src.compile_time_args),
                runtime_args=rt,
                common_runtime_args=list(src.common_runtime_args),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=proc,
                    noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
                    noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC
                    if os.environ.get("EXP_DEDICATED") == "1"
                    else ttnn.NOC_MODE.DM_DYNAMIC_NOC,
                ),
            )
        )
    print(
        f"EXP_DYN dedicated={os.environ.get('EXP_DEDICATED', '0')} defines={extra} writers_noc0={sum(1 for v in assign.values() if v[1] == 0)} "
        f"readers_noc0={sum(1 for v in assign.values() if v[0] == 0)}",
        flush=True,
    )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=list(desc.cbs))


def patched_make(input_tensor, output_tensor, in_shape, reps):
    if os.environ.get("EXP_ORDER", "def") == "row" and input_tensor.is_sharded():
        orig = gd._column_major
        gd._column_major = lambda device, ranges: (len(ranges), None, ranges)
        try:
            plan = _orig_make(input_tensor, output_tensor, in_shape, reps)
        finally:
            gd._column_major = orig
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in plan.core_ranges])
        import dataclasses

        return dataclasses.replace(plan, all_cores=cores)
    return _orig_make(input_tensor, output_tensor, in_shape, reps)


def install():
    gd._build_page_descriptor = patched_build
    gd._BUILDERS[gd.REGIME_PAGES] = patched_build
    gd._make_page_plan = patched_make
    print(
        f"EXP_INSTALL wnoc={os.environ.get('EXP_WNOC', 'def')} rnoc={os.environ.get('EXP_RNOC', 'def')} "
        f"order={os.environ.get('EXP_ORDER', 'def')} only_sharded_out={os.environ.get('EXP_ONLY_SHARDED_OUT', '0')}",
        flush=True,
    )
