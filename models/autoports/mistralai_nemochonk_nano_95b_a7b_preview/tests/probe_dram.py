"""DRAM write / read rate probe (residual X' writes ran at ~210 GB/s): cores per bank, burst size, writes in flight,
posted vs non-posted, NoC, and writes mixed with reads. Each core streams between L1 and its own bank only (the
residual's access pattern), cores placed as tt/residual.placement. Rates are per chip (GB/s = 1e9 B/s).

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.probe_dram [CONFIG ...]
CONFIG = name:per_bank:burst:inflight:posted:wnoc:rd  (wnoc 0 / 1 / mix; rd = 0 none, 1 reads beside on NOC0,
2 reads only); default list below.
"""
import sys
import time
from pathlib import Path

import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import crs
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.residual import placement

KERNEL = str(Path(__file__).resolve().parents[1] / "tt" / "residual_kernels" / "probe_dram.cpp")
ROWS, COLS = 32768, 3072
TOT = ROWS * COLS * 2  # bytes per buffer (bf16)

DEFAULT = [
    # writers per bank (residual: 13 per bank, 16 KB bursts, 3 in flight, NOC1)
    "w1:1:16384:4:0:1:0", "w2:2:16384:4:0:1:0", "w4:4:16384:4:0:1:0", "w8:8:16384:4:0:1:0",
    "w13:13:16384:4:0:1:0", "res:13:16384:3:0:1:0",
    # burst size
    "b2k:4:2048:8:0:1:0", "b4k:4:4096:8:0:1:0", "b8k:4:8192:8:0:1:0", "b64k:4:65536:2:0:1:0",
    "b2k13:13:2048:8:0:1:0", "b8k13:13:8192:4:0:1:0",
    # in flight
    "i1:4:16384:1:0:1:0", "i2:4:16384:2:0:1:0", "i8:4:16384:8:0:1:0", "i8x13:13:16384:8:0:1:0",
    # posted
    "p4:4:16384:4:1:1:0", "p13:13:16384:4:1:1:0", "p2:2:16384:4:1:1:0",
    # NoC
    "n0w4:4:16384:4:0:0:0", "n0w13:13:16384:4:0:0:0", "mix4:4:16384:4:0:mix:0", "mix13:13:16384:4:0:mix:0",
    # reads only (NOC0) for comparison
    "r2:2:16384:4:0:1:2", "r4:4:16384:4:0:1:2", "r13:13:16384:4:0:1:2",
    # writes + reads at the same time (reader NOC0 on the same cores)
    "wr2:2:16384:4:0:1:1", "wr4:4:16384:4:0:1:1", "wr13:13:16384:4:0:1:1", "wr4p:4:16384:4:1:1:1",
    "wr13mix:13:16384:4:0:mix:1",
]


def run(mesh, cfg, bufw, bufr):
    name, pb, burst, infl, posted, wnoc, rd = cfg.split(":")
    pb, burst, infl, posted, rd = int(pb), int(burst), int(infl), int(posted), int(rd)
    slots = placement(mesh, pb)
    G = len(slots)
    per_core = (TOT // (G * pb)) // burst * burst
    nb = per_core // burst
    cores = [slots[k][m] for m in range(pb) for k in range(G)]
    rs = crs(cores)
    cbs = [ttnn.CBDescriptor(total_size=infl * burst, core_ranges=rs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=burst)]) for i in (0, 1)]
    kernels = []

    def kd(write, proc, noc, cb, rt, base):
        named = [("burst", burst), ("nbursts", nb), ("inflight", infl), ("write", write), ("posted", posted),
                 ("cb", cb)]
        k = ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs([c for c, _ in rt]), compile_time_args=[],
                                  named_compile_time_args=named, defines=[], runtime_args=rt,
                                  common_runtime_args=[base],
                                  config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc))
        kernels.append(k)

    N = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
    R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    rt = {0: [], 1: []}
    for m in range(pb):
        n = 1 if wnoc == "1" else 0 if wnoc == "0" else (0 if m % 2 else 1)
        for k in range(G):
            rt[n].append((slots[k][m], [k, m * per_core]))
    moved = 0
    if rd != 2:
        for n in (0, 1):
            if rt[n]:
                kd(1, R0, N[n], 0, rt[n], bufw.buffer_address())
        moved += per_core * G * pb
    if rd:
        kd(0, R1, N[0], 1, [(slots[k][m], [k, m * per_core]) for m in range(pb) for k in range(G)],
           bufr.buffer_address())
        moved += per_core * G * pb
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = [bufw, bufr]
    ttnn.generic_op(io, pd)
    ttnn.synchronize_device(mesh)
    it = 5
    t0 = time.time()
    for _ in range(it):
        ttnn.generic_op(io, pd)
    ttnn.synchronize_device(mesh)
    dt = (time.time() - t0) / it
    print(f"PROBE {name:8s} per_bank {pb:2d} ({G * pb:3d} cores) burst {burst:6d} inflight {infl} posted {posted} "
          f"wnoc {wnoc:3s} {['writes', 'writes+reads', 'reads'][rd]:12s}: {moved / 1e6:.0f} MB in {dt * 1e3:.3f} ms "
          f"= {moved / dt / 1e9:.0f} GB/s", flush=True)


def main():
    cfgs = sys.argv[1:] or DEFAULT
    mesh = open_mesh()
    try:
        bufw = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ROWS, COLS]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                              ttnn.DRAM_MEMORY_CONFIG)
        bufr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ROWS, COLS]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                              ttnn.DRAM_MEMORY_CONFIG)
        for c in cfgs:
            run(mesh, c, bufw, bufr)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
