"""SC4 diagnostic. Preserve _D2DStageClock's fences, buffer timing until shutdown.

The caller replaces _D2DStageClock only in the diagnostic run. UTC only
connects hosts. Each duration uses perf_counter_ns on one process.
"""

import gc
import json
import os
import socket
import time
from pathlib import Path

import ttnn


class Clock:
    def __init__(self, mesh):
        self.mesh = mesh
        self.rows = []
        self.gc_events = []
        self.epoch = time.time_ns() - time.perf_counter_ns()
        gc.callbacks.append(self.track_gc)

    def track_gc(self, event, info):
        self.gc_events.append((event, info["generation"], time.perf_counter_ns()))

    def mark(self, label):
        self.row[label] = (time.perf_counter_ns(), time.thread_time_ns())

    def mark_post(self):
        self.row = {}
        self.mark("loop")
        self.event = ttnn.record_event(self.mesh)
        self.mark("posted")

    def wait_post(self):
        self.mark("wait")
        ttnn.event_synchronize(self.event)
        self.mark("post")

    def mark_recv(self):
        self.mark("recv")

    def wait_free(self):
        self.mark("reclaim")
        ttnn.event_synchronize(ttnn.record_event(self.mesh))
        self.mark("free")

    def log(self, rank, c, meta=None):
        self.mark("finish")
        self.rows.append((c, meta["actual_start"] if meta is not None else -1, self.row))
        if meta is None:
            gc.callbacks.remove(self.track_gc)
            end_epoch = time.time_ns() - time.perf_counter_ns()
            root = Path(os.environ["FINE_DIR"])
            root.mkdir(exist_ok=True, parents=True)
            leg = "drisc" if os.environ.get("MOE_FLAT_DRISC_GU") == "1" else "ordinary"
            out = root / f"boundary-{leg}-{rank}.json"
            out.write_text(
                json.dumps(
                    dict(
                        leg=leg,
                        rank=rank,
                        host=socket.gethostname(),
                        epoch=self.epoch,
                        end_epoch=end_epoch,
                        rows=self.rows,
                        gc=self.gc_events,
                    )
                )
            )
            print("SC4_BOUNDARY", rank, leg, len(self.rows), end_epoch - self.epoch, flush=True)
