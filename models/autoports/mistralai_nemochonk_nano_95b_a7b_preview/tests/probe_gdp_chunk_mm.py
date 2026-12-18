"""Matrix-engine probe for the chunked GDP prefill kernel (tt/gdp/README.md "Chunked recurrence kernel"): time per
repetition of the per-chunk matmul shapes on one core (fp32 CBs -> tf32 operands, HiFi4, fp32 DST), from the
difference of two iteration counts (launch overhead cancels).

  NEMOCHONK_MESH=1x2 python tests/probe_gdp_chunk_mm.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

PROBE = Path(__file__).resolve().parents[1] / "tt" / "gdp" / "kernels" / "probe"

CASES = [  # name, Mt, Nt, Kt, split (1: two A operands = hi/lo exact-fp32 split)
    ("scan S'=A S+B, one v tile, hi/lo", 4, 1, 4, 1),
    ("scan S'=A S+B, both v tiles, hi/lo", 4, 2, 4, 1),
    ("scan S'=A S+B, both v tiles, tf32", 4, 2, 4, 0),
    ("A_c = K~^T W, L=96", 4, 4, 3, 0),
    ("A_c = K~^T W, L=192", 4, 4, 6, 0),
    ("K K^T, L=96", 3, 3, 4, 0),
    ("W = T K, L=96", 3, 4, 3, 0),
    ("U = T V, L=96", 3, 2, 3, 0),
]


def program(core, Mt, Nt, Kt, split, iters):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    tb = 4096
    na, nb = 2 * Mt * Kt, Kt * Nt
    cbs = [
        ttnn.CBDescriptor(total_size=na * tb, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=tb)]),
        ttnn.CBDescriptor(total_size=nb * tb, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.float32, page_size=tb)]),
        ttnn.CBDescriptor(total_size=4 * tb, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=tb)]),
    ]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(PROBE / "mm_probe_reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=[], runtime_args=[(core, [na, nb, tb])],
        config=ttnn.ReaderConfigDescriptor())
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(PROBE / "mm_probe_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=[], runtime_args=[(core, [Mt, Nt, Kt, split, iters])], config=cc)
    return ttnn.ProgramDescriptor(kernels=[reader, compute], semaphores=[], cbs=cbs)


def main():
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    try:
        dummy = ttnn.allocate_tensor_on_device(ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)
        dummy2 = ttnn.allocate_tensor_on_device(ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                                ttnn.DRAM_MEMORY_CONFIG)
        core = ttnn.CoreCoord(0, 0)
        for name, Mt, Nt, Kt, split in CASES:
            ts = {}
            for iters in (64, 1088):
                mpd = ttnn.MeshProgramDescriptor()
                mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = program(
                    core, Mt, Nt, Kt, split, iters)
                ttnn.generic_op([dummy, dummy2], mpd)
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                for _ in range(3):
                    ttnn.generic_op([dummy, dummy2], mpd)
                ttnn.synchronize_device(mesh)
                ts[iters] = (time.time() - t0) / 3
            per = (ts[1088] - ts[64]) / 1024 * 1e6
            nmm = Mt * Nt * Kt * (1 + split)
            print(f"[probe] RESULT {name:36s} {nmm:3d} tile-mm: {per:6.2f} us/rep = {1e3 * per / nmm:5.0f} ns per "
                  f"tile-mm ({per * 1350 / nmm:5.0f} cycles @1.35 GHz)", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
