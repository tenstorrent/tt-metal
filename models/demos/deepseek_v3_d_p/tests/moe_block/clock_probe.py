"""Diagnostic replay timing on an unmodified captured trace."""
import json
import os
import time
from pathlib import Path
import glob
import ttnn


def read_clocks():
    clocks = {}
    for p in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            clocks[p.split("/")[-2].split("!")[-1]] = int(Path(p).read_text())
        except (ValueError, OSError):
            continue
    return clocks


def save(label, **data):
    with (Path(os.environ["PROFILE_DIR"]) / "clocks.jsonl").open("a") as f:
        print(json.dumps(dict(label=label, **data)), file=f)


def probe(mesh, tid, key):
    for label, prelude in [("rest", 0), ("loaded", 64), ("steady", 32)]:
        if prelude:
            for _ in range(prelude):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
        else:
            time.sleep(0.30)
        raw = []
        drops = []
        def collect(batch):
            drops.append(batch.dropped)
            for r in batch.records:
                if r.runtime_id:
                    raw.append((int(r.chip_id), int(r.start_timestamp), int(r.end_timestamp),
                                float(r.frequency), int(r.runtime_id), tuple(str(s) for s in r.kernel_sources)))
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
        try:
            before = read_clocks()
            t0 = time.perf_counter_ns()
            if label == "steady":
                for _ in range(20):
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
            else:
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            t1 = time.perf_counter_ns()
            after = read_clocks()
            time.sleep(.09)
        finally:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        records = []
        for chip, start, end, f, ident, kernels in raw:
            op = next((name for name in ("routed_experts_combine", "moe_head", "moe_tail", "sparse_dispatch_2d")
                       if any("/moe_block/" + name + "/" in path for path in kernels)), "other")
            records.append([chip, start, end, f, ident, op])
        try:
            pcie = {chip: ttnn.GetPCIeDeviceID(chip) for chip in {r[0] for r in records}}
        except Exception:
            pcie = {}
        save(label, pcie=pcie, key=key, host_us=(t1-t0)/1e3, before=before, after=after, drops=sum(drops), records=records)
        print("CLOCK_PROBE",key,label,(t1-t0)/1e3,len(records),sum(drops),flush=True)
