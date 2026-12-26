"""What do waiting cores cost? Watts per chip while all RISCs of the grid wait in different ways and nothing else runs. The prefill is held at the
board's power limit, so energy of waiting is time. Usage: SECONDS [NAME:DM:TRISC ..]; DM, TRISC = how those cores wait:
0 return at once (asleep until the next program), 1 poll an L1 word as cb_wait_front does, 2 the same with a pause of 32 nops, 3 with 256 nops,
4 wall clock only, 5 with a chain of 8 dependent divisions between polls."""
import sys, time
import numpy as np, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests import power_read as W
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

BODY = """
static inline uint32_t clk() { return *reinterpret_cast<volatile uint32_t*>(0xFFB121F0); }
template <int N> inline void nops() { asm volatile(".rept %0\\n nop\\n .endr" :: "i"(N)); }
void kernel_main() {
#if POLL_MODE
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(POLL_ADDR);
    uint32_t t0 = clk(), done = 0;
    while (done < TICKS) {
#if POLL_MODE != 4
#ifdef POLL_DM
        invalidate_l1_cache();
#endif
        if (*p == 0xdeadbeef) break;
#endif
#if POLL_MODE == 2
        nops<32>();
#elif POLL_MODE == 3
        nops<256>();
#elif POLL_MODE == 5
        uint32_t x = 0xfffffff1, y = 3;
        for (int i = 0; i < 8; ++i) asm volatile("divu %0, %0, %1" : "+r"(x) : "r"(y));
#endif
        const uint32_t t = clk();
        if (t - t0 >= 1u << 20) { t0 = t; ++done; }
    }
#endif
}
"""
sec = float(sys.argv[1])
VARIANTS = "asleep:0:0 poll:1:1 poll_dm:1:0 poll_trisc:0:1 nop32:2:2 nop256:3:3 clock:4:4 div:5:5"
mesh = open_mesh()
try:
    g = mesh.compute_with_storage_grid_size()
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    one = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    io = ttnn.from_torch(__import__("torch").zeros(1, 1, g.x * g.y, 16).int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                         memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [1, 16], ttnn.ShardOrientation.ROW_MAJOR)),
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    ticks = int(sec * 1.35e9 / (1 << 20))
    for v in sys.argv[2:] or VARIANTS.split():
        name, dm, tr = v.split(":")

        def kernel(cfg, mode, where, src_dm):
            head = '#include "api/dataflow/dataflow_api.h"\n#define POLL_DM 1\n' if src_dm else '#include "api/compute/common.h"\n'
            return ttnn.KernelDescriptor(kernel_source=head + BODY, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=where, compile_time_args=[],
                                         defines=[("POLL_MODE", str(mode)), ("POLL_ADDR", str(io.buffer_address())), ("TICKS", str(ticks))], runtime_args=ttnn.RuntimeArgs(), config=cfg)  # fmt: skip

        ks = [kernel(ttnn.ReaderConfigDescriptor(), dm, grid, True), kernel(ttnn.WriterConfigDescriptor(), dm, grid, True), kernel(ttnn.ComputeConfigDescriptor(), tr, grid, False)]
        if dm == tr == "0":  # one core keeps the program, and so the clock, going
            rest = grid.subtract(one)
            ks = [kernel(ttnn.ReaderConfigDescriptor(), 4, one, True), kernel(ttnn.ReaderConfigDescriptor(), 0, rest, True)]
        ttnn.generic_op([io, io], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[]))
        time.sleep(0.8)
        x = W.sample(sec - 1.6)
        ttnn.synchronize_device(mesh)
        print(f"POLL {name}: " + "; ".join(f"chip {c} {x[c][1]:.0f} W {x[c][0]:.0f} MHz {x[c][3]:.0f} mV" for c in range(len(x))) + f"; mean {np.mean([r[1] for r in x]):.1f} W", flush=True)
finally:
    close_mesh(mesh)
