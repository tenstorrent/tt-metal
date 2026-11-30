# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay the persistent MoE's phase-1 gate_up DRAM reads on one chip and time each core.

Phase 1 of the TP12 persistent MoE (fused_experts, 6-expert path, routed split 2, shared split 2) on the 12x8 grid:
  * group g owns columns 2g, 2g+1 (rows 0-7);
  * producer (2g, c) and partner (2g+1, c), c < 6, each read two K-pieces (46 KB of bfp4 [40, 2] tiles) of I-tile c
    of the group's expert: the producer pieces 0-1, the partner 2-3; piece k of I-tile c is on bank (6k + c) % 8;
    odd groups read their two pieces in reverse order; both pieces in flight, then a barrier;
  * cores (2g, 6) and (2g, 7) stream half the K of shared I-tile g (bf8 [160, 2], bank g) in 8 chunks of 21.25 KB,
    one read + barrier at a time; in the op they start before the routing ids, so here the routed reads start
    --shared-lead-us after them;
  * every reader is on NoC 0.
All 96 cores start together (arrive on (0, 0), which multicasts "go"); each records its wall clock at go and when its
reads land. A spec can put some pieces on NoC 1: those are read by a second kernel on the core's RISCV_1 (as the op's
writer could). Run on silicon, or on ttsim-perf (TT_METAL_SIMULATOR=.../bh_perf/libttsim.so,
TT_METAL_SLOW_DISPATCH_MODE=1).

  python bench_gate_up_reads.py [--layouts default,partner_noc1] [--device N] [--search N] [--json out.json]
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from collections import defaultdict

import torch

import ttnn

GRID_X, GRID_Y = 12, 8
NUM_BANKS = 8
NUM_GROUPS = 6
NUM_ITILES = 6  # routed I-tiles per expert per chip (TP12)
PIECE_BYTES = 40 * 2 * 576  # [40, 2] bfp4_b tiles
SHARED_CHUNK_BYTES = 10 * 2 * 1088  # [10, 2] bf8_b tiles
SHARED_CHUNKS = 8  # per shared core: K / 2 / 10
SHARED_PAGE_BYTES = 160 * 2 * 1088  # one shared I-tile's whole-K shard
STAMP_WORDS = 16
F_BARRIER = 1
F_SHARED = 2
SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
MAX_ARGS = 14 + 4 * (SHARED_CHUNKS + 4)

KERNEL = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t buf_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t routed_page = get_compile_time_arg_val(2);
    constexpr uint32_t shared_page = get_compile_time_arg_val(3);
    constexpr uint32_t second = get_compile_time_arg_val(4);  // the RISCV_1 / NoC 1 instance
    constexpr auto r_args = TensorAccessorArgs<5>();
    constexpr auto s_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t r_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t slot = get_arg_val<uint32_t>(a++);
    const uint32_t coord_x = get_arg_val<uint32_t>(a++);
    const uint32_t coord_y = get_arg_val<uint32_t>(a++);
    const uint32_t is_coord = get_arg_val<uint32_t>(a++);
    const uint32_t n_cores = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t delay = get_arg_val<uint32_t>(a++);
    const uint32_t n_reads = get_arg_val<uint32_t>(a++);

    const auto routed = TensorAccessor(r_args, r_addr, routed_page);
    const auto shared = TensorAccessor(s_args, s_addr, shared_page);
    const auto out = TensorAccessor(o_args, o_addr, 64);

    const uint32_t buf = get_write_ptr(cb_buf);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + buf_bytes + (second ? 64u : 0u));
    for (uint32_t i = 0; i < 16; ++i) {
        stamps[i] = 0;
    }

    const uint32_t arrive_addr = get_semaphore(0);
    const uint32_t go_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
    if (!second) {
        noc_semaphore_inc(get_noc_addr(coord_x, coord_y, arrive_addr), 1);
    }
    if (is_coord) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_addr), n_cores);
        *go = 1;
        noc_semaphore_set_multicast(go_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, go_addr), n_cores - 1);
    } else {
        noc_semaphore_wait(go, 1);
    }
    const uint64_t t_go = get_timestamp();
    while (get_timestamp() - t_go < delay) {
    }
    const uint64_t t0 = get_timestamp();

    uint32_t dst = buf;
    uint32_t nb = 0;
    for (uint32_t r = 0; r < n_reads; ++r) {
        const uint32_t page = get_arg_val<uint32_t>(a++);
        const uint32_t offset = get_arg_val<uint32_t>(a++);
        const uint32_t bytes = get_arg_val<uint32_t>(a++);
        const uint32_t flags = get_arg_val<uint32_t>(a++);
        if (dst + bytes > buf + buf_bytes) {
            dst = buf;
        }
        const uint64_t src = (flags & 2u) ? shared.get_noc_addr(page, offset) : routed.get_noc_addr(page, offset);
        noc_async_read(src, dst, bytes);
        dst += bytes;
        if (flags & 1u) {
            noc_async_read_barrier();
            if (nb < 10) {
                stamps[6 + nb] = get_timestamp_32b();
            }
            ++nb;
        }
    }
    noc_async_read_barrier();
    const uint64_t t1 = get_timestamp();
    stamps[0] = static_cast<uint32_t>(t_go);
    stamps[1] = static_cast<uint32_t>(t_go >> 32);
    stamps[2] = static_cast<uint32_t>(t1);
    stamps[3] = static_cast<uint32_t>(t1 >> 32);
    stamps[4] = n_reads ? static_cast<uint32_t>(t0 - t_go) : 0u;
    stamps[5] = n_reads;
    noc_async_write(reinterpret_cast<uint32_t>(stamps), out.get_noc_addr(slot), 64);
    noc_async_write_barrier();
}
"""


# ---------------------------------------------------------------------------------------------------------------
# A spec is, per group, a list of NUM_ITILES dicts (one per I-tile c):
#   row:   the grid row of the I-tile's two cores (columns 2g and 2g+1);
#   split: SPLITS index, which K-pieces go together on one core;
#   swap:  0 -> the even column reads the split's first half, 1 -> the second;
#   rev:   (even, odd) read their two pieces in reverse;
#   noc:   bit k set -> piece k is read on NoC 1.
# The shared expert's two cores take the even column of the two rows no I-tile uses.


def routed_bank(c, k):
    return (6 * k + c) % NUM_BANKS


def routed_bank_of(it, k):
    return routed_bank(it["c"], k)


def default_spec(reverse_odd=True):
    return [
        [dict(row=c, split=0, swap=0, rev=[bool(reverse_odd and g & 1)] * 2, noc=0) for c in range(NUM_ITILES)]
        for g in range(NUM_GROUPS)
    ]


def spec_with(fn, base=None):
    spec = copy.deepcopy(base or default_spec())
    for g, items in enumerate(spec):
        for c, it in enumerate(items):
            fn(g, c, it)
    return spec


NAMED = {
    "default": lambda: default_spec(),
    "no_reverse": lambda: default_spec(reverse_odd=False),
    # The partner's pieces (2, 3) on NoC 1.
    "partner_noc1": lambda: spec_with(lambda g, c, it: it.update(noc=0b1100)),
    # Keep each bank's stream in its own half of the grid: banks 0-3 sit in the west DRAM column, 4-7 in the east
    # one. NoC 0 runs east from an endpoint, NoC 1 west, so the west half (groups 0-2) reads east banks on NoC 1
    # and the east half (groups 3-5) reads west banks on NoC 1.
    "side_noc": lambda: spec_with(side_noc),
    "side_noc_no_reverse": lambda: spec_with(side_noc, default_spec(reverse_odd=False)),
}


def side_noc(g, c, it):
    it["noc"] = "side"


def west_cols_of(harvest_mask):
    """Logical grid columns in the west half (physical x 1-7) given the Tensix column harvesting mask (bit i: the
    i-th of the 14 physical Tensix columns, x = 1..7, 10..16, is fused off)."""
    return 7 - (1 if harvest_mask & 0x7F else 0)


WEST_COLS = west_cols_of(int(os.environ.get("TTSIM_BH_HARVEST_MASK", os.environ.get("BENCH_HARVEST_MASK", "0x40")), 0))


def piece_noc(it, k, x):
    """NoC of piece k read by the core in logical column x: an int spec is a bit mask; "side" keeps the bank's
    stream in its own half (NoC 0 runs east from an endpoint, NoC 1 west; banks 0-3 are in the west DRAM column)."""
    if it["noc"] == "side":
        return int((routed_bank_of(it, k) < 4) != (x < WEST_COLS))
    return (it["noc"] >> k) & 1


def build_layout(spec, shared=True):
    """{(x, y): {0: reads, 1: reads}}, reads = [((tensor, bank, key), offset, bytes, barrier)]."""
    cores = defaultdict(lambda: {0: [], 1: []})
    for g, items in enumerate(spec):
        used = set()
        for c, it in enumerate(items):
            y = it["row"]
            assert y not in used, f"group {g}: row {y} used twice"
            used.add(y)
            halves = SPLITS[it["split"]]
            if it["swap"]:
                halves = halves[::-1]
            for side, x in enumerate((2 * g, 2 * g + 1)):
                ks = halves[side][::-1] if it["rev"][side] else halves[side]
                per_noc = {0: [], 1: []}
                for k in ks:
                    per_noc[piece_noc(dict(it, c=c), k, x)].append(k)
                for noc, kk in per_noc.items():
                    for i, k in enumerate(kk):
                        cores[(x, y)][noc].append(
                            (("r", routed_bank(c, k), (g, c, k)), 0, PIECE_BYTES, i == len(kk) - 1)
                        )
        if shared:
            free = [y for y in range(GRID_Y) if y not in used][:2]
            for half, y in enumerate(free):
                for ch in range(SHARED_CHUNKS):
                    off = (half * SHARED_CHUNKS + ch) * SHARED_CHUNK_BYTES
                    cores[(2 * g, y)][0].append((("s", g % NUM_BANKS, g), off, SHARED_CHUNK_BYTES, True))
    return dict(cores)


def assign_pages(layout):
    """Give each distinct (tensor, bank, key) a page on that bank: page = bank + 8 * j."""
    pages = {}
    count = defaultdict(int)
    for v in layout.values():
        for reads in v.values():
            for (t, bank, key), *_ in reads:
                if (t, bank, key) not in pages:
                    pages[(t, bank, key)] = bank + NUM_BANKS * count[(t, bank)]
                    count[(t, bank)] += 1
    return pages


class Bench:
    def __init__(self, device, mhz, shared_lead_us):
        self.device = device
        self.mhz = mhz
        self.delay = int(shared_lead_us * mhz)
        grid = device.compute_with_storage_grid_size()
        assert grid.x >= GRID_X and grid.y >= GRID_Y, f"need a {GRID_X}x{GRID_Y} grid, got {grid.x}x{grid.y}"
        # Enough pages for any spec: every (g, c, k) piece and every shared tile, 8-bank round robin.
        n_r = NUM_GROUPS * NUM_ITILES * 4 + 4 * NUM_BANKS
        self.routed = self._dram(n_r, PIECE_BYTES)
        self.shared = self._dram(2 * NUM_BANKS, SHARED_PAGE_BYTES)
        self.n_cores = GRID_X * GRID_Y
        self.out = ttnn.from_torch(
            torch.zeros(2 * self.n_cores, STAMP_WORDS, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.n_r = n_r

    def _dram(self, n_pages, page_bytes):
        t = torch.zeros(n_pages, page_bytes // 2, dtype=torch.bfloat16)
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def program(self, layout):
        pages = assign_pages(layout)
        assert all(p < (self.n_r if t == "r" else 2 * NUM_BANKS) for (t, _, _), p in pages.items())
        dev = self.device
        one = lambda x, y: ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID_X - 1, GRID_Y - 1))])
        buf_bytes = 2 * PIECE_BYTES
        cb = ttnn.CBDescriptor(
            total_size=buf_bytes + 128,
            core_ranges=full,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=buf_bytes + 128)
            ],
        )
        coord = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        c1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(GRID_X - 1, GRID_Y - 1))
        accessors = []
        for t in (self.routed, self.shared, self.out):
            accessors += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        kernels = []
        for second in (0, 1):
            rt = ttnn.RuntimeArgs()
            cs = []
            for x in range(GRID_X):
                for y in range(GRID_Y):
                    reads = layout.get((x, y), {0: [], 1: []})[second]
                    if second and not reads:
                        continue
                    cs.append((x, y))
                    shared_core = any(r[0][0] == "s" for r in reads)
                    args = [
                        self.routed.buffer_address(),
                        self.shared.buffer_address(),
                        self.out.buffer_address(),
                        second * self.n_cores + x * GRID_Y + y,
                        coord.x,
                        coord.y,
                        int((x, y) == (0, 0) and not second),
                        self.n_cores,
                        coord.x,
                        coord.y,
                        c1.x,
                        c1.y,
                        0 if shared_core else self.delay,
                        len(reads),
                    ]
                    for (t, bank, key), off, nbytes, barrier in reads:
                        args += [
                            pages[(t, bank, key)],
                            off,
                            nbytes,
                            (F_BARRIER if barrier else 0) | (F_SHARED if t == "s" else 0),
                        ]
                    # Fixed length: a cached program only takes runtime args of the size it was built with.
                    assert len(args) <= MAX_ARGS
                    rt[x][y] = args + [0] * (MAX_ARGS - len(args))
            if not cs:
                continue
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=ttnn.CoreRangeSet([one(x, y) for x, y in cs]),
                    compile_time_args=[0, buf_bytes, PIECE_BYTES, SHARED_PAGE_BYTES, second] + accessors,
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1 if second else ttnn.DataMovementProcessor.RISCV_0,
                        noc=ttnn.NOC.NOC_1 if second else ttnn.NOC.NOC_0,
                    ),
                )
            )
        return ttnn.ProgramDescriptor(
            kernels=kernels,
            semaphores=[
                ttnn.SemaphoreDescriptor(id=0, core_ranges=full, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=full, initial_value=0),
            ],
            cbs=[cb],
        )

    def run(self, layout, iters=1):
        program = self.program(layout)
        results = []
        for _ in range(iters):
            ttnn.generic_op([self.routed, self.shared, self.out], program)
            ttnn.synchronize_device(self.device)
            s = ttnn.to_torch(self.out).to(torch.int64) & 0xFFFFFFFF
            results.append(self._times(layout, s))
        return results

    def _times(self, layout, s):
        """{(x, y): (kind, start_us, end_us)} from the go of the earliest core; kind 'r' or 's'."""
        t_go = (s[:, 1] << 32) | s[:, 0]
        t_end = (s[:, 3] << 32) | s[:, 2]
        go = int(t_go[: self.n_cores].min())
        per = {}
        for (x, y), v in layout.items():
            i = x * GRID_Y + y
            ends, starts = [], []
            for second in (0, 1):
                if v[second]:
                    j = second * self.n_cores + i
                    starts.append(int(t_go[j]) + int(s[j, 4]) - go)
                    ends.append(int(t_end[j]) - go)
            if ends:
                kind = "s" if any(r[0][0] == "s" for r in v[0]) else "r"
                per[(x, y)] = (kind, min(starts) / self.mhz, max(ends) / self.mhz)
        return per


def metrics(per, lead_us):
    r = [v for v in per.values() if v[0] == "r"]
    s = [v for v in per.values() if v[0] == "s"]
    routed_end = max(v[2] for v in r) - lead_us
    rb = PIECE_BYTES * NUM_GROUPS * NUM_ITILES * 4
    return dict(
        routed_us=routed_end,
        routed_gbs=rb / routed_end / 1e3,
        shared_us=max(v[2] for v in s) if s else 0.0,
        skew_us=max(v[1] for v in r) - lead_us - min(v[1] for v in r) + lead_us,
    )


def report(label, per, lead_us):
    m = metrics(per, lead_us)
    print(
        f"== {label}: routed done {m['routed_us']:.2f} us after its start ({m['routed_gbs']:.0f} GB/s), "
        f"shared done {m['shared_us']:.2f} us after go, routed start skew {m['skew_us']:.2f} us"
    )
    print("   end (us from the routed start; shared *, from go)")
    for y in range(GRID_Y):
        cells = []
        for x in range(GRID_X):
            v = per.get((x, y))
            if not v:
                cells.append("     - ")
            elif v[0] == "s":
                cells.append(f"{v[2]:6.1f}*")
            else:
                cells.append(f"{v[2] - lead_us:6.1f} ")
        print(f"   y{y}: " + " ".join(cells))
    return m


# ---------------------------------------------------------------------------------------------------------------
# Search: greedy local search over the spec (deterministic under ttsim, so one run per candidate).


def mutate(spec, rng, allowed):
    spec = copy.deepcopy(spec)
    g = rng.randrange(NUM_GROUPS)
    items = spec[g]
    c = rng.randrange(NUM_ITILES)
    it = items[c]
    move = rng.choice(allowed)
    if move == "row":
        rows = [i["row"] for i in items]
        target = rng.randrange(GRID_Y)
        if target in rows:
            other = rows.index(target)
            items[other]["row"], it["row"] = it["row"], target
        else:
            it["row"] = target
    elif move == "split":
        it["split"] = rng.randrange(len(SPLITS))
    elif move == "swap":
        it["swap"] ^= 1
    elif move == "rev":
        side = rng.randrange(2)
        it["rev"][side] = not it["rev"][side]
    elif move == "noc" and it["noc"] != "side":
        it["noc"] ^= 1 << rng.randrange(4)
    return spec


def search(bench, start, n, lead_us, allowed, seed, log):
    """Runs vary by ~0.5 us, so a candidate that looks better on one run is re-run twice and judged on the mean."""
    rng = random.Random(seed)
    mean = lambda runs: sum(metrics(p, lead_us)["routed_us"] for p in runs) / len(runs)
    best = start
    best_us = mean(bench.run(build_layout(best), 3))
    best_m = {"routed_us": best_us}
    print(f"search start: {best_us:.2f} us", flush=True)
    for i in range(n):
        cand = mutate(best, rng, allowed)
        first = bench.run(build_layout(cand))
        us = mean(first)
        better = False
        if us < best_us - 0.2:
            us = mean(first + bench.run(build_layout(cand), 2))
            better = us < best_us - 0.1
        if better:
            best, best_us = cand, us
            best_m = {"routed_us": us}
        print(f"  {i:4d}: {us:.2f} us {'*' if better else ''} (best {best_us:.2f})", flush=True)
        if log:
            with open(log, "w") as f:
                json.dump({"best": best, "metrics": best_m, "step": i}, f)
    return best, best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", default="default", help=f"comma list of {sorted(NAMED)} or spec .json files")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--no-shared", action="store_true")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--shared-lead-us", type=float, default=8.0)
    ap.add_argument("--mhz", type=float, default=float(os.environ.get("BENCH_AICLK_MHZ", "1350")))
    ap.add_argument("--search", type=int, default=0, help="greedy search steps from the first layout")
    ap.add_argument("--moves", default="row,split,swap,rev,noc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the per-core results (or the search's best spec) here")
    args = ap.parse_args()

    specs = []
    for name in args.layouts.split(","):
        if name.endswith(".json"):
            with open(name) as f:
                d = json.load(f)
            specs.append((name, d.get("best", d)))
        else:
            specs.append((name, NAMED[name]()))

    device = ttnn.open_device(device_id=args.device)
    out = {}
    try:
        g = device.compute_with_storage_grid_size()
        # worker_core_from_logical_core returns BH translated coords (harvesting hidden), so the west/east split
        # comes from BENCH_HARVEST_MASK (tt-smi -s: ~ENABLED_TENSIX_COL & 0x3fff for this chip).
        print(f"west logical columns: {WEST_COLS}", flush=True)
        print(
            f"grid {g.x}x{g.y}, sim={os.environ.get('TT_METAL_SIMULATOR', '-')}, "
            f"harvest={os.environ.get('TTSIM_BH_HARVEST_MASK', '-')}, clock {args.mhz} MHz",
            flush=True,
        )
        bench = Bench(device, args.mhz, args.shared_lead_us)
        if args.search:
            t = time.time()
            best, m = search(
                bench, specs[0][1], args.search, args.shared_lead_us, args.moves.split(","), args.seed, args.json
            )
            print(f"search done in {time.time() - t:.0f} s: {m}")
            report("best", bench.run(build_layout(best))[0], args.shared_lead_us)
            print(json.dumps(best))
        else:
            for name, spec in specs:
                layout = build_layout(spec, not args.no_shared)
                runs = bench.run(layout, args.iters)
                out[name] = []
                for i, per in enumerate(runs):
                    out[name].append(
                        {f"{x},{y}": v for (x, y), v in per.items()}
                        | {"metrics": report(f"{name} iter {i}", per, args.shared_lead_us)}
                    )
            if args.json:
                with open(args.json, "w") as f:
                    json.dump(out, f, indent=1)
    finally:
        ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
