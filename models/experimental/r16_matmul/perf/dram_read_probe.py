# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""How fast cores can read a DRAM tensor: by reader placement, NoC, request size and window.

Readers only read and discard. Nothing else is on the NoC, so the rates are an upper bound for
what a matmul's operand movers can get.

    TT_METAL_DEVICE_PROFILER=1 python models/experimental/r16_matmul/perf/dram_read_probe.py
    TT_METAL_DEVICE_PROFILER=1 python models/experimental/r16_matmul/perf/dram_read_probe.py \
        --layout senders --nocs 01 --request-tiles 4

Without arguments it runs a standard set of cases.
"""

import argparse
import csv
import os
from collections import defaultdict

import torch

import ttnn

KERNEL = "models/experimental/r16_matmul/kernels/dram_read_probe.cpp"
PROFILER_CSV = os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated/profiler/.logs/profile_log_device.csv")
TILE_BYTES = 2048
CB = 0
RUNS = 3

# Reader cores on the 8x8 grid. "senders" is where R16 reads operands for an 8x8 plan: one core
# per row and per column for A, and the same for B.
LAYOUTS = {
    "one": [(3, 3)],
    "column": [(3, y) for y in range(8)],
    "row": [(x, 3) for x in range(8)],
    "diagonal": [(i, i) for i in range(8)],
    "senders": [(i, i) for i in range(8)] + [(i, (i + 1) % 8) for i in range(8)],
    "two_rows": [(x, y) for y in (1, 5) for x in range(8)],
    "all": [(x, y) for y in range(8) for x in range(8)],
}

STANDARD = [
    # request size: one reader on one bank, one reader on all banks, R16's reader cores
    *[dict(layout="one", nocs="0", banks=1, request_tiles=r) for r in (1, 2, 4)],
    *[dict(layout="one", nocs="0", request_tiles=r, window_tiles=64) for r in (1, 2, 4)],
    *[dict(layout="senders", nocs="0", request_tiles=r) for r in (1, 2, 4)],
    # placement and NoC
    *[
        dict(layout=layout, nocs=nocs)
        for nocs in ("0", "1")
        for layout in ("diagonal", "row", "column", "senders", "all")
    ],
    dict(layout="two_rows", nocs="0"),
    dict(layout="senders", nocs="01"),
    # requests on their way per reader
    *[dict(layout="senders", nocs="0", window_tiles=w) for w in (4, 8, 32, 64)],
]


def program(tensor, num_banks, layout, nocs, request_tiles, window_tiles, tiles, banks):
    """ProgramDescriptor and the bytes it reads. Every reader kernel gets its own pages."""
    cores = LAYOUTS[layout]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    window = max(1, window_tiles // request_tiles)
    num_requests = tiles // request_tiles
    banks = banks or num_banks
    # Pages a reader walks through: whole runs of request_tiles pages in every bank.
    run_pages = num_banks * request_tiles
    span = -(-num_requests // banks) * run_pages
    total_pages = tensor.volume() // 1024
    compile_time_args = [CB, request_tiles, window, banks, *ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]
    kernels = []
    stream = 0
    processors = ((0, ttnn.DataMovementProcessor.RISCV_1), (1, ttnn.DataMovementProcessor.RISCV_0))
    for noc, processor in processors:
        runtime_args = ttnn.RuntimeArgs()
        for x, y in cores:
            active = str(noc) in nocs
            first_page = (stream * span) % (total_pages - span) // run_pages * run_pages if active else 0
            stream += active
            runtime_args[x][y] = [tensor.buffer_address(), first_page, num_requests if active else 0]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                core_ranges=core_set,
                compile_time_args=compile_time_args,
                runtime_args=runtime_args,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=processor, noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1
                ),
            )
        )
    fmt = ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
    cb = ttnn.CBDescriptor(
        total_size=window * request_tiles * TILE_BYTES, core_ranges=core_set, format_descriptors=[fmt]
    )
    stream_bytes = num_requests * request_tiles * TILE_BYTES
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb]), stream_bytes


def read_zones():
    """Per run, in run order: {(core, risc): (start, end)} of the reader zone."""
    with open(PROFILER_CSV) as f:
        f.readline()
        reader = csv.reader(f)
        col = {name.strip(): i for i, name in enumerate(next(reader))}
        runs = defaultdict(lambda: defaultdict(dict))
        for row in reader:
            row = [x.strip() for x in row]
            if len(row) <= col["zone name"] or row[col["zone name"]] != "PROBE-READ":
                continue
            key = (row[col["core_x"]], row[col["core_y"]], row[col["RISC processor type"]])
            runs[int(row[col["run host ID"]])][key][row[col["type"]]] = int(row[col["time[cycles since reset]"]])
    return [runs[run] for run in sorted(runs)]


def report(case, stream_bytes, zones):
    start = min(z["ZONE_START"] for z in zones.values())
    end = max(z["ZONE_END"] for z in zones.values())
    parts = [f"{len(zones) * stream_bytes / (end - start):6.1f} B/cycle"]
    # The NCRISC kernel reads on NoC 0, the BRISC kernel on NoC 1.
    for noc, risc in ((0, "NCRISC"), (1, "BRISC")):
        ends = [z["ZONE_END"] for key, z in zones.items() if key[2] == risc]
        if ends and len(case["nocs"]) > 1:
            parts.append(f"NoC {noc} {len(ends) * stream_bytes / (max(ends) - start):6.1f}")
    print(
        f"PROBE {case['layout']:9s} NoC {case['nocs']:2s} banks {case['banks'] or 'all':>3} "
        f"request {case['request_tiles']} tiles, window {case['window_tiles']:2d} tiles, "
        f"{len(zones):2d} readers x {stream_bytes // 1024} KB: " + ", ".join(parts)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=sorted(LAYOUTS), help="reader cores; without it the standard set runs")
    parser.add_argument("--nocs", choices=("0", "1", "01"), default="0", help="NoCs the cores read on")
    parser.add_argument("--request-tiles", type=int, default=1, help="tiles per read request (4 is the NoC's most)")
    parser.add_argument("--window-tiles", type=int, default=16, help="tiles requested between two waits")
    parser.add_argument("--tiles", type=int, default=192, help="tiles each reader kernel reads")
    parser.add_argument("--banks", type=int, default=0, help="banks a reader uses: 0 for all, 1 for a single one")
    args = parser.parse_args()
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit("set TT_METAL_DEVICE_PROFILER=1")
    defaults = dict(nocs="0", request_tiles=1, window_tiles=16, tiles=192, banks=0)
    cases = [{**defaults, **case} for case in STANDARD]
    if args.layout:
        cases = [{name: getattr(args, name) for name in ("layout", *defaults)}]

    device = ttnn.open_device(device_id=0)
    try:
        tensor = ttnn.from_torch(
            torch.zeros(1, 1, 2048, 4096),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        dram_grid = device.dram_grid_size()
        num_banks = dram_grid.x * dram_grid.y
        stream_bytes = []
        for case in cases:
            descriptor, case_bytes = program(tensor, num_banks, **case)
            stream_bytes.append(case_bytes)
            for _ in range(RUNS):
                ttnn.generic_op([tensor, out], descriptor)
    finally:
        ttnn.close_device(device)

    runs = read_zones()
    assert len(runs) == RUNS * len(cases), f"{len(runs)} profiled runs for {len(cases)} cases"
    for i, case in enumerate(cases):
        report(case, stream_bytes[i], runs[RUNS * i + RUNS - 1])


if __name__ == "__main__":
    main()
