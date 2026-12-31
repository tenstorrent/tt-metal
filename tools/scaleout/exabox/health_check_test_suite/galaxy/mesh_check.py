# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""mesh_check.py: what l1_read.py and math_same.py share. Each runs its check on every worker core of every chip and
prints one FAIL line per bad chip or core, with the chip's PCI address and tray. chunk_load.py runs them on its open mesh;
each is also a program of its own, which opens the mesh without fabric, so a bad link does not stop it. Exit code: 0,
4 with a FAIL, 3 when a chip hung."""
from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import traceback

sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import stop_signal  # noqa: E402
from chunk_sched import short, tray_of  # noqa: E402

DONE_S = 60  # a launch takes about two seconds
WORDS = 16  # result words a core
BDF_LINE = re.compile(r"\s+(\d+):\s*[\"']?([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\b")
HALT = re.compile(r"Chip (\d+) core .*?BRISC halted on .*")


class Stuck(Exception):
    """a chip, by its number in the mesh, that did not end a launch"""


def bdfs_of(descriptor):
    """{metal id: PCI address}, the chip_pci_bdfs section of a UMD cluster descriptor (yaml)"""
    out = {}
    for ln in descriptor.partition("chip_pci_bdfs:")[2].splitlines()[1:]:
        m = BDF_LINE.match(ln)
        if not m:
            break  # the next section
        out[int(m[1])] = m[2]
    return out


def name(bdf):
    return f"{short(bdf)} (tray {tray_of(bdf) or '?'})"


def words(ttnn, mesh, out):
    """After a launch: per chip the result words of every core, from the L1 tensor out. A sync, and to_torch on a chip's
    tensor, wait for the whole mesh: so one event a chip after the launch, then one after each chip's read. They end in
    order, and the first late one is the stuck chip's."""

    def wait(events):
        for chip, e in enumerate(events):
            got = []

            def run():
                try:
                    got.append(ttnn.event_synchronize(e))
                except Exception as err:  # noqa: BLE001
                    got.append(err)

            t = threading.Thread(target=run, daemon=True)
            t.start()
            t.join(DONE_S)
            if not got:
                raise Stuck(chip)
            if got[0]:
                raise got[0]

    at = [ttnn.MeshCoordinate(r, c) for r in range(mesh.shape[0]) for c in range(mesh.shape[1])]
    event = lambda c: ttnn.record_event(mesh, device_range=ttnn.MeshCoordinateRange(c, c))  # noqa: E731
    wait([event(c) for c in at])
    reads = [(t.cpu(blocking=False), event(c)) for c, t in zip(at, ttnn.get_device_tensors(out))]
    wait([e for _, e in reads])
    return [[[v & 0xFFFFFFFF for v in w] for w in ttnn.to_torch(t).reshape(-1, WORDS).tolist()] for t, _ in reads]


def worker_cores(ttnn, mesh):
    """(every worker core's logical x, y, row by row; their CoreRangeSet)"""
    g = mesh.compute_with_storage_grid_size()
    span = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    return [(x, y) for y in range(g.y) for x in range(g.x)], span


def l1_tensor(ttnn, mesh, span, rows, cols, dtype, layout):
    """an L1 tensor with a shard of rows x cols on every core of span, not written"""
    spec = ttnn.ShardSpec(span, (rows, cols), ttnn.ShardOrientation.ROW_MAJOR)
    where = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    shape = ttnn.Shape([1, 1, rows * span.num_cores(), cols])
    return ttnn.allocate_tensor_on_device(shape, dtype, layout, mesh, where)


def run(tag, check, ttnn, mesh, wall_s, beat):
    """check(ttnn, mesh, bdfs, wall_s, beat) on an open mesh, whether a chip failed; ends the process when a chip hung or a
    core halted. tag: what the check's own FAIL and WARN lines start with"""
    with open(ttnn.cluster.serialize_cluster_descriptor()) as f:
        by_id = bdfs_of(f.read())
    bdfs = [by_id[i] for i in mesh.get_device_ids()]
    try:
        return bool(check(ttnn, mesh, bdfs, wall_s, beat))
    except Stuck as e:
        who = name(bdfs[e.args[0]])
        print(f"NOC FAIL {who}: the chip did not end a launch within {DONE_S} s: its cores or NoC are stuck")
        print(f"HANG EXIT {who} hung", flush=True)
        os._exit(3)  # no close: it can block on this chip
    except Exception as e:  # noqa: BLE001
        halt = HALT.search(str(e))
        if halt:
            print(f"L1 ECC FAIL {name(by_id.get(int(halt[1])))}: {halt[0]}", flush=True)
            os._exit(4)  # no close: it waits for the halted core, which the next open releases
        traceback.print_exc()
        print(f"{tag} WARN not checked to the end: {type(e).__name__}: {' '.join(str(e).split())[:200]}", flush=True)
        return bool(getattr(e, "failed", 0))  # found before the error


def main(tag, check, doc, argv=None):
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--wall-s", type=float, default=10, help="seconds of the check, after the mesh is open")
    ap.add_argument("--beat", help="a file written at each launch: the caller sees that the program moves")
    ap.add_argument("--mesh", default="4x8", help="rows x columns")
    a = ap.parse_args(argv)

    def beat(what):
        if a.beat:
            with open(a.beat, "w") as f:
                f.write(f"{what}\n")

    beat("open")
    import ttnn

    stop_signal.install("CHECK")  # TERM/INT: the finally below closes the mesh
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*map(int, a.mesh.split("x"))))
    try:
        stop_signal.arm()
        bad = run(tag, check, ttnn, mesh, a.wall_s, beat)
    finally:
        with stop_signal.closing():
            ttnn.close_mesh_device(mesh)
    return 4 if bad else 0
