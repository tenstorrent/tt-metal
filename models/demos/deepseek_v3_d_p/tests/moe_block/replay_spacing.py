"""After the regular measurements, perturb the quiet time between unchanged trace replays."""

import json
import time

import numpy as np
import ttnn

clock = time.perf_counter_ns


def sweep(mesh, tid, mon, out, avg):
    # -1 is the normal queued burst. 0 synchronizes but adds no explicit sleep.
    # Revisit intermediate gaps in reverse order to check for hysteresis.
    chunks = [
        (-1, 128),
        (0, 80),
        (40, 64),
        (80, 64),
        (150, 64),
        (240, 64),
        (350, 64),
        (500, 64),
        (700, 64),
        (1000, 64),
        (550, 64),
        (240, 64),
        (80, 64),
        (-1, 96),
    ]
    rec = []
    dropped = []
    ops = {}
    segments = []

    def collect(batch):
        dropped.append(batch.dropped)
        for r in batch.records:
            ident = r.runtime_id
            if not ident:
                continue
            if ident not in ops:
                ops[ident] = next(
                    (k.split("/moe_block/")[1].split("/")[0] for k in r.kernel_sources if "/moe_block/" in k),
                    "other",
                )
            if r.chip_id < 16 and ops[ident] != "other":
                rec.append((r.chip_id, r.start_timestamp, r.end_timestamp, r.frequency, ident, ops[ident]))

    handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(collect)
    try:
        seconds = sum(n * ((avg / 32 * 1.25 + 0.25) * 1e-3 + max(us, 0) * 1e-6) for us, n in chunks) + 0.25
        mon.start(seconds, period_ns=20000)
        time.sleep(0.003)
        before = clock()
        for gap, count in chunks:
            t0 = clock()
            for _ in range(count):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                if gap >= 0:
                    ttnn.synchronize_device(mesh)
                    until = clock() + gap * 1000
                    while clock() < until:
                        pass
            ttnn.synchronize_device(mesh)
            segments.append((gap, count, t0, clock()))
        after = clock()
        samples = mon.finish()
        time.sleep(0.35)
    finally:
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
    print("SPACING", len(rec), sum(dropped), len(samples["0"]), (after - before) * 1e-9, seconds, flush=True)
    np.savez(out / "spacing.npz", **samples)
    (out / "spacing.json").write_text(
        json.dumps(dict(before=before, after=after, rec=rec, dropped=sum(dropped), segments=segments))
    )
