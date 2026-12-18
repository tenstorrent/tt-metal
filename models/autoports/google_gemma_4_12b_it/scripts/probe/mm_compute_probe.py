import time

import ttnn

KS = __file__.replace("mm_compute_probe.py", "mm_compute_kernel.cpp")
dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
from models.autoports.google_gemma_4_12b_it.tt.cores import m_cores

cores = m_cores(dev)
crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
dummy = ttnn.from_torch(__import__("torch").zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
FID = {"LoFi": ttnn.MathFidelity.LoFi, "HiFi2": ttnn.MathFidelity.HiFi2, "HiFi4": ttnn.MathFidelity.HiFi4}
for TH in (8, 16, 32):
    for w in ("bfp8", "bfp4"):
        for fid in ("LoFi", "HiFi2", "HiFi4"):
            for CT in (4, 8):
                K, NB = 120, 8
                REPS = max(1, 2_000_000 // (K * CT * NB * 50))
                wdt = ttnn.bfloat8_b if w == "bfp8" else ttnn.bfloat4_b
                wsz = 1088 if w == "bfp8" else 576
                t0 = ttnn.Tile([TH, 32])
                t1 = ttnn.Tile([32, 32])
                cbs = [
                    ttnn.CBDescriptor(
                        total_size=K * TH * 64,
                        core_ranges=crs,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(
                                buffer_index=0,
                                data_format=ttnn.bfloat16,
                                page_size=TH * 64,
                                tile=ttnn.TileDescriptor(t0),
                            )
                        ],
                    ),
                    ttnn.CBDescriptor(
                        total_size=K * CT * wsz,
                        core_ranges=crs,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(
                                buffer_index=1, data_format=wdt, page_size=wsz, tile=ttnn.TileDescriptor(t1)
                            )
                        ],
                    ),
                    ttnn.CBDescriptor(
                        total_size=CT * TH * 64,
                        core_ranges=crs,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(
                                buffer_index=16,
                                data_format=ttnn.bfloat16,
                                page_size=TH * 64,
                                tile=ttnn.TileDescriptor(t0),
                            )
                        ],
                    ),
                ]
                kd = ttnn.KernelDescriptor(
                    kernel_source=KS,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=[K, CT, NB, REPS],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=FID[fid], fp32_dest_acc_en=False, math_approx_mode=False
                    ),
                )
                pd = ttnn.ProgramDescriptor(kernels=[kd], cbs=cbs, semaphores=[])
                ttnn.generic_op([dummy, dummy], pd)
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for _ in range(3):
                    ttnn.generic_op([dummy, dummy], pd)
                ttnn.synchronize_device(dev)
                dt = (time.perf_counter() - t) / 3
                n = REPS * NB * K * CT
                print(f"TH={TH:2d} {w} {fid:5s} CT={CT}: {dt*1e9/n:6.2f} ns/tile-mm  ({dt*1e3:.2f} ms)", flush=True)
ttnn.close_device(dev)
