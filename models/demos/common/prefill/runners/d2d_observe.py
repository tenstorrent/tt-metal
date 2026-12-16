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


def local_ranges(mesh):
    """The fast-dispatch wait dereferences every coordinate in the event.

    The local bounding box can contain holes. In that case record one range
    per local chip. Every range remains on the original command queue.
    """
    view = mesh.get_view()
    box = view.get_local_mesh_coord_range()
    if all(view.is_local(p) for p in box):
        return (box,)
    ranges = tuple(ttnn.MeshCoordinateRange(p, p) for p in box if view.is_local(p))
    assert ranges
    return ranges


class Clock:
    def __init__(self, mesh):
        self.mesh = mesh
        self.ranges = local_ranges(mesh)
        self.rows = []
        self.gc_events = []
        self.epoch = time.time_ns() - time.perf_counter_ns()
        gc.callbacks.append(self.track_gc)

    def track_gc(self, event, info):
        self.gc_events.append((event, info["generation"], time.perf_counter_ns()))

    def mark(self, label):
        self.row[label] = (time.perf_counter_ns(), time.thread_time_ns())

    def record(self):
        return tuple(ttnn.record_event(self.mesh, device_range=box) for box in self.ranges)

    def mark_post(self):
        self.row = {}
        self.mark("loop")
        self.events = self.record()
        self.mark("posted")

    def wait_post(self):
        self.mark("wait")
        for event in self.events:
            ttnn.event_synchronize(event)
        self.mark("post")

    def mark_recv(self):
        self.mark("recv")

    def wait_free(self):
        self.mark("reclaim")
        for event in self.record():
            ttnn.event_synchronize(event)
        self.mark("free")

    def log(self, stage, c, meta=None):
        self.mark("finish")
        self.rows.append((c, meta["actual_start"] if meta is not None else -1, self.row))
        if meta is None:
            gc.callbacks.remove(self.track_gc)
            end_epoch = time.time_ns() - time.perf_counter_ns()
            root = Path(os.environ["FINE_DIR"])
            root.mkdir(exist_ok=True, parents=True)
            leg = "drisc" if os.environ.get("MOE_FLAT_DRISC_GU") == "1" else "ordinary"
            # _run_d2d passes the logical pipeline stage here. A split stage
            # has two distributed ranks sharing one artifact directory.
            rank = int(ttnn.distributed_context_get_rank())
            out = root / f"boundary-{leg}-{rank}.json"
            out.write_text(
                json.dumps(
                    dict(
                        leg=leg,
                        rank=rank,
                        stage=stage,
                        host=socket.gethostname(),
                        epoch=self.epoch,
                        end_epoch=end_epoch,
                        ranges=[repr(box) for box in self.ranges],
                        rows=self.rows,
                        gc=self.gc_events,
                    )
                )
            )
            print("SC4_BOUNDARY", rank, leg, len(self.rows), end_epoch - self.epoch, flush=True)
