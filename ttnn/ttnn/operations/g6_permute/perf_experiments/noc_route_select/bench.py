"""noc_route_select bench host: the blocks_rm_bank_coalesced descriptor of the op (same plan, same kernels
copied here) plus per-(core, bank) NoC shares computed from the physical route of every bank endpoint.

Variants (reader rule / writer rule):
  base       op as shipped: every bank run split 1/2 over the NoCs; writes all on the writer's NoC (NoC1)
  minhop     reads: the NoC with fewer hops endpoint -> core (ties 1/2); writes: base
  prop       reads: NoC1 share = h0 / (h0 + h1) in eighths; writes: base
  lp         reads: shares minimizing the most loaded link (LP over the grid), eighths; writes: base
  *_w        same reader rule; writes: the NoC with fewer hops core -> endpoint (ties: NoC1)
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import ttnn

from ttnn.operations.g6_permute import g6_permute_blocks_rm_gather as regime
from ttnn.operations.g6_permute.g6_permute_program_descriptor import READER_KERNEL_INDEX, WRITER_KERNEL_INDEX

HERE = Path(__file__).parent
KDIR = HERE / "kernels"
TT_METAL_HOME = HERE.parents[5]
SOC_YAML = TT_METAL_HOME / "tt_metal" / "soc_descriptors" / "blackhole_140_arch.yaml"


# ---------------------------------------------------------------- topology (physical, NoC0 frame)
def probe_topology(device):
    """Physical NoC0-frame coordinate of every worker (from its NOC_NODE_ID register) and the translated
    DRAM endpoint of every (bank, NoC) (from the firmware bank table), by one probe program."""
    import torch

    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
    out = ttnn.from_torch(
        torch.zeros(len(cores), 64, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    nb = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    k = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "coord_probe.cpp"),
        core_ranges=crs,
        compile_time_args=[nb, *ttnn.TensorAccessorArgs(out).get_compile_time_args()],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=256,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=256)],
    )
    ttnn.generic_op([out, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    r = ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF
    core_phys = {}
    for i, c in enumerate(cores):
        n0 = int(r[i, 0])
        core_phys[(c.x, c.y)] = (n0 & 63, (n0 >> 6) & 63)
    dram_cols = _soc_dram()
    banks = {}
    for b in range(nb):
        banks[b] = tuple(_dram_translated_to_physical(int(r[0, 8 + 16 * noc + b]), dram_cols) for noc in (0, 1))
    return core_phys, banks


def _soc_dram():
    text = SOC_YAML.read_text()
    block = text[text.index("dram:") : text.index("]", text.index("dram:") + 10) + 1]
    block = text[text.index("dram:") :]
    block = block[: block.index("\n\n")]
    chans = re.findall(r"\[([^\[\]]*)\]", block)
    return [[tuple(int(v) for v in ep.strip().split("-")) for ep in ch.split(",") if ep.strip()] for ch in chans]


def _dram_translated_to_physical(packed, dram):
    """Blackhole DRAM translation: x 17 / 18 = west / east DRAM column, y = 12 + 3 * channel_in_column + endpoint."""
    x, y = packed & 63, (packed >> 6) & 63
    col = x - 17
    k, s = divmod(y - 12, 3)
    return dram[col * 4 + k][s]


# ---------------------------------------------------------------- routes and rules
GX, GY = 17, 12


def path(src, dst, noc):
    (x, y), (tx, ty) = src, dst
    links = []
    if noc == 0:
        while x != tx:
            nx = (x + 1) % GX
            links.append(((x, y), (nx, y), 0))
            x = nx
        while y != ty:
            ny = (y + 1) % GY
            links.append(((x, y), (x, ny), 0))
            y = ny
    else:
        while y != ty:
            ny = (y - 1) % GY
            links.append(((x, y), (x, ny), 1))
            y = ny
        while x != tx:
            nx = (x - 1) % GX
            links.append(((x, y), (nx, y), 1))
            x = nx
    return links


def read_shares(rule, cores, banks):
    """{core: [NoC1 share in eighths per bank]} for the reads (payload endpoint -> core)."""
    if rule == "base":
        return None
    if rule == "lp":
        return _lp_shares(cores, banks)
    out = {}
    for c in cores:
        sh = []
        for b in sorted(banks):
            e0, e1 = banks[b]
            h0, h1 = len(path(e0, c, 0)), len(path(e1, c, 1))
            if rule == "minhop":
                sh.append(8 if h1 < h0 else 0 if h0 < h1 else 4)
            elif rule == "prop":
                sh.append(round(8 * h0 / (h0 + h1)) if h0 + h1 else 4)
            else:
                raise ValueError(rule)
        out[c] = sh
    return out


def write_shares(rule, cores, banks):
    """{core: [NoC0 share in eighths per bank]} for the writes (payload core -> endpoint); writer NoC is 1."""
    if rule == "base":
        return None
    out = {}
    for c in cores:
        sh = []
        for b in sorted(banks):
            e0, e1 = banks[b]
            h0, h1 = len(path(c, e0, 0)), len(path(c, e1, 1))
            sh.append(8 if h0 < h1 else 0)
        out[c] = sh
    return out


def _lp_shares(cores, banks):
    import numpy as np
    from scipy.optimize import linprog

    pairs = [(c, b) for c in cores for b in sorted(banks)]
    coef = defaultdict(lambda: defaultdict(float))
    const = defaultdict(float)
    for k, (c, b) in enumerate(pairs):
        e0, e1 = banks[b]
        for l in path(e0, c, 0):
            const[l] += 1.0
            coef[l][k] -= 1.0
        for l in path(e1, c, 1):
            coef[l][k] += 1.0
    links = sorted(set(const) | set(coef))
    n = len(pairs)
    A = np.zeros((len(links), n + 1))
    bv = np.zeros(len(links))
    for i, l in enumerate(links):
        for k, v in coef[l].items():
            A[i, k] = v
        A[i, n] = -1
        bv[i] = -const[l]
    cost = np.zeros(n + 1)
    cost[n] = 1
    res = linprog(cost, A_ub=A, b_ub=bv, bounds=[(0, 1)] * n + [(0, None)], method="highs")
    out = defaultdict(list)
    for k, (c, b) in enumerate(pairs):
        out[c].append(int(round(8 * res.x[k])))
    return dict(out)


def max_link(shares, cores, banks, direction="read"):
    load = defaultdict(float)
    for c in cores:
        for b in sorted(banks):
            e0, e1 = banks[b]
            s1 = 0.5 if shares is None else shares[c][b] / 8
            for noc, s, e in ((0, 1 - s1, e0), (1, s1, e1)):
                if s:
                    for l in path(e, c, noc):
                        load[l] += s
    return max(load.values())


def pack(sh):
    v = 0
    for b, s in enumerate(sh):
        assert 0 <= s <= 8
        v |= s << (4 * b)
    return v


# ---------------------------------------------------------------- descriptor (op's, plus route args)
def create_descriptor(plan, input_tensor, output_tensor, core_phys, rshares, wshares):
    desc = regime.create_program_descriptor(plan, input_tensor, output_tensor)
    reader = desc.kernels[READER_KERNEL_INDEX]
    writer = desc.kernels[WRITER_KERNEL_INDEX]
    route_r = int(rshares is not None)
    route_w = int(wshares is not None)

    _, _, _, W, I, _ = plan.shape

    def base_rt(which, core, start, count):
        if which == "r":
            assert not plan.bank_stagger
            return [start * W * I, count, 0, 0]
        return [count, *regime._first_output_page(plan, start)]

    def rebuild(k, src, route, shares, which):
        ct = list(k.compile_time_args)
        ct.insert(19, route)
        rt = ttnn.RuntimeArgs()
        for core, start, count in plan.assignment:
            args = base_rt(which, core, start, count)
            if route:
                args.append(pack(shares[core_phys[(core.x, core.y)]]))
            rt[core.x][core.y] = args
        return ttnn.KernelDescriptor(
            kernel_source=str(KDIR / src),
            core_ranges=k.core_ranges,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=list(k.common_runtime_args),
            config=k.config,
        )

    kernels = [None, None]
    kernels[READER_KERNEL_INDEX] = rebuild(reader, "g6_permute_blocks_reader.cpp", route_r, rshares, "r")
    kernels[WRITER_KERNEL_INDEX] = rebuild(writer, "g6_permute_blocks_writer.cpp", route_w, wshares, "w")
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=list(desc.cbs))


VARIANTS = {
    "base": ("base", "base"),
    "minhop": ("minhop", "base"),
    "prop": ("prop", "base"),
    "lp": ("lp", "base"),
    "base_w": ("base", "minhop"),
    "minhop_w": ("minhop", "minhop"),
    "prop_w": ("prop", "minhop"),
    "lp_w": ("lp", "minhop"),
}

TOPO_CACHE = HERE / "topology_cache.json"


def topology(device):
    if TOPO_CACHE.exists():
        d = json.loads(TOPO_CACHE.read_text())
        return (
            {tuple(map(int, k.split(","))): tuple(v) for k, v in d["cores"].items()},
            {int(k): (tuple(v[0]), tuple(v[1])) for k, v in d["banks"].items()},
        )
    core_phys, banks = probe_topology(device)
    TOPO_CACHE.write_text(
        json.dumps(
            {
                "cores": {f"{k[0]},{k[1]}": v for k, v in core_phys.items()},
                "banks": {str(k): v for k, v in banks.items()},
            },
            indent=1,
        )
    )
    return core_phys, banks


def run(device, shape, variant, memory_config=ttnn.DRAM_MEMORY_CONFIG, dims=(0, 1, 4, 2, 5, 3)):
    import torch

    core_phys, banks = topology(device)
    torch.manual_seed(5)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    tin = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    out_shape = [shape[d] for d in dims]
    tout = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, memory_config
    )
    plan = regime.build_plan(tin, dims)
    assert plan.direct_gather and plan.coalesced, plan.regime
    rrule, wrule = VARIANTS[variant]
    cores_used = sorted({core_phys[(c.x, c.y)] for c, _, _ in plan.assignment})
    if memory_config.buffer_type != ttnn.BufferType.DRAM:
        rrule = "base"
    rsh = read_shares(rrule, cores_used, banks)
    wsh = write_shares(wrule, cores_used, banks) if plan.write_group_units else None
    print(
        f"NRS variant={variant} shape={list(shape)} cores={len(cores_used)} "
        f"model_max_read_link={max_link(rsh, cores_used, banks):.1f} (base {max_link(None, cores_used, banks):.1f})"
    )
    desc = create_descriptor(plan, tin, tout, core_phys, rsh, wsh)
    ttnn.generic_op([tin, tout], desc)
    actual = ttnn.to_torch(tout)
    expected = torch.permute(x, dims).contiguous()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), "not bit-exact"
