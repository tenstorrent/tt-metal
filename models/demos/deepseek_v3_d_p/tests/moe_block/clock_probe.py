import json
import os
import sys
import time
from pathlib import Path

import ttnn

sys.path.insert(0, os.environ["CLKTOOLS"])
from allchips import Monitor, measure


def probe(mesh, tid, key):
    out = Path(os.environ["PROFILE_DIR"])
    mon = Monitor(mesh)
    coord = mon.coord
    tick = time.perf_counter_ns

    def snapshot():
        return [(tick(), ttnn.cluster.read_reg(i, coord.x, coord.y, 0xFFB121F0), tick()) for i in range(16)]

    class Trace:
        def replay(self, sync=False):
            for _ in range(32):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)

    ct = Trace()
    counts = [snapshot()]
    t = [tick()]
    for _ in range(9):
        ct.replay()
        ttnn.synchronize_device(mesh)
        t.append(tick())
        counts.append(snapshot())
    avg = (t[-1] - t[2]) / 7e6
    measure(mon, ct, mesh, 0, avg, out)
    (out / "step0.json").write_text(json.dumps(dict(t=t, counters=counts, traced_input=True, first=3, layers=32)))
    if os.getenv("REPLAY_SPACING") == "1":
        import traceback

        try:
            from replay_spacing import sweep

            sweep(mesh, tid, mon, out, avg)
        except Exception:
            traceback.print_exc()
