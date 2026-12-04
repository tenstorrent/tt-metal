# Knob sweep on the ROW_MAJOR block-sharded group_norm form (g6 loses 1.54x to native).
import statistics, torch, ttnn
from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved as g6
from ttnn.operations.g6_sharded_to_interleaved.g6_sharded_to_interleaved_program_descriptor import Knobs

dev = ttnn.open_device(device_id=0)


def G(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


B = ttnn.TensorMemoryLayout.BLOCK_SHARDED
mc = ttnn.MemoryConfig(B, ttnn.BufferType.L1, ttnn.ShardSpec(G(7, 7), (256, 80), ttnn.ShardOrientation.COL_MAJOR))
x = ttnn.from_torch(
    torch.randn((1, 1, 2048, 640)).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
)
V = {
    "native": None,
    "auto": None,
    "default": Knobs(),
    "derived": Knobs(derive_core_args=True),
    "dual": Knobs(dual_noc=True, derive_core_args=True),
    "stagger": Knobs(bank_stagger=True, derive_core_args=True),
    "lanes2": Knobs(writer_lanes=2),
    "lanes2_derived": Knobs(writer_lanes=2, derive_core_args=True),
}
for omc_name, omc in (("l1", ttnn.L1_MEMORY_CONFIG), ("dram", ttnn.DRAM_MEMORY_CONFIG)):
    for name, kn in V.items():
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        ttnn.get_latest_programs_perf_data()
        for _ in range(8):
            o = ttnn.sharded_to_interleaved(x, omc) if name == "native" else g6(x, omc, _knobs=kn)
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        progs = sorted(
            list(next(iter(ttnn.get_latest_programs_perf_data().values()))),
            key=lambda p: p.program_execution_uid.runtime_id,
        )
        ks = [p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration for p in progs][-6:]
        print(f"RES {omc_name:4s} {name:10s} {statistics.median(ks):9.1f}")
ttnn.close_device(dev)
