# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WR.1 (HOST_WORKER_REPIN, tt/worker_repin.py): the op-level probe and its checks, on the held mesh (no model).

Checks (ISOLATION_TEST: the gate's served units run the shipped on only; this reaches the off path, the restore and
the fail-soft branch):
  - a synthetic busy-poller (a child process pinned to a free CPU X, spinning) and a thread of this process pinned to
    X: on finds X contended (the live scan), moves our thread to a free CPU (not contended, its SMT sibling not
    contended, no pinned thread of ours on it); every moved thread was on a contended CPU; off puts every moved thread
    back on its CPU;
  - the setting read per call (ensure) follows a call-time switch;
  - TtDS41Model.begin_chunk / begin_packed apply it at every chunk's begin (their own code on a stand-in model that
    stops right after the ensure: no model load);
  - a refused sched_setaffinity warns once, moves nothing, stays off, and is not retried (fail-soft);
  - the quick accuracy probe: an engram upload piece's bytes read back equal either way.
Timing (the section the dispatch workers' placement acts on, the model's real shape): one engram upload piece
(copy_host_to_device_tensor of [1, 1, 128, 6144] bfloat8_b a chip, 26.8 MB over 32 chips: its enqueue holds every
dispatch worker in one parallel_for, HW.3 / DS41-545), WR1_ROUNDS (21) rounds, on / off in a seeded order each round;
the enqueue (host call) and enqueue + sync. Prints the medians, the paired on - off median and the rounds on faster
(WR1 lines).
"""

from __future__ import annotations

import importlib
import os
import random
import subprocess
import sys
import threading
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only test: the resident runner's held mesh)
ISOLATION_TEST = True  # (F339 / DS41-540: reaches worker_repin's off path, restore and fail-soft)

_SPIN = "import os, sys\nos.sched_setaffinity(0, {int(sys.argv[1])})\nwhile True:\n    pass\n"


def _wr():
    """tt/worker_repin from sys.modules (DS41-547: the resident runner's purge leaves the package attribute that
    ``from ..tt import worker_repin`` would return stale); importing it rebinds the attribute for the model too."""
    return importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.worker_repin")


def _aff(tid: int) -> set:
    return set(os.sched_getaffinity(tid))


def _checks():
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

    WR = _wr()

    workers0 = WR.pinned_workers()
    before = {t: _aff(t) for _, t in workers0}
    base = WR.busy_foreign_cpus()
    load = {}
    for c, _, ns in WR.pinned_threads():
        load[c] = load.get(c, 0) + ns
    free = WR.free_cpus(base, load, WR._allowed())
    assert len(free) >= 2, ("no free CPU", base, sorted(WR._allowed()))
    x = free[-1]  # (the most loaded free CPU: not a first pick)
    child = subprocess.Popen([sys.executable, "-I", "-c", _SPIN, str(x)])
    go, stop, box = threading.Event(), threading.Event(), {}

    def pinned():
        os.sched_setaffinity(0, {x})
        box["tid"] = threading.get_native_id()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.005:  # (has run: on-CPU > 0)
            pass
        go.set()
        stop.wait()

    th = threading.Thread(target=pinned, daemon=True)
    th.start()
    try:
        assert go.wait(10)
        time.sleep(0.3)  # (the child pinned and spinning)
        tid = box["tid"]
        assert WR.apply("on") == "on"
        contended = set(WR._STATE["contended"])
        assert x in contended, (x, contended)
        mv = WR.moves()
        assert tid in mv and mv[tid][0] == x, (tid, mv)
        for t, (c, dst) in mv.items():
            assert c in contended, (t, c, contended)
            assert dst not in contended and not (WR._siblings(dst) & contended), (t, dst, contended)
            assert _aff(t) == {dst}, (t, _aff(t), dst)
        assert len({d for _, d in mv.values()}) == len(mv), mv  # (one moved thread a CPU)
        print(f"WR1 on: contended {sorted(contended)}, moved {mv}", flush=True)
        assert WR.apply("off") == "off" and not WR.moves()
        assert _aff(tid) == {x}, _aff(tid)
        assert all(_aff(t) == a for t, a in before.items()), "off did not put the workers back"

        # the call-time switch (the model's ensure at load / every chunk's begin)
        with _pc.switch("HOST_WORKER_REPIN", "on"):
            assert WR.ensure() == "on" and _aff(tid) != {x}
        with _pc.switch("HOST_WORKER_REPIN", "off"):
            assert WR.ensure() == "off" and _aff(tid) == {x}

        # every chunk's begin applies the run's value: TtDS41Model.begin_chunk / begin_packed, their own code, on a
        # stand-in model that stops at its first model attribute read (right after the ensure; no model load)
        from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model

        class _Stop(Exception):
            pass

        class _Model:
            def __getattr__(self, name):
                raise _Stop(name)

        begins = {
            "begin_chunk": lambda: TtDS41Model.begin_chunk(_Model(), torch.zeros(8, dtype=torch.int64), 0),
            "begin_packed": lambda: TtDS41Model.begin_packed(_Model(), None, torch.zeros(8, dtype=torch.int64), []),
        }
        for name, begin in begins.items():
            for side in ("on", "off"):
                with _pc.switch("HOST_WORKER_REPIN", side):
                    try:
                        begin()
                    except _Stop:
                        pass
                    assert WR.applied() == side, (name, side, WR.applied())
                    assert (_aff(tid) == {x}) == (side == "off"), (name, side, _aff(tid), x)
            print(f"WR1 {name}: applies the call-time switch (on moves, off restores)", flush=True)

        # fail-soft: a refused move warns once, moves nothing, stays off; no retry, no second warning
        real = os.sched_setaffinity

        def refuse(pid, cpus):
            if pid != 0:
                raise PermissionError(1, "Operation not permitted")
            return real(pid, cpus)

        os.sched_setaffinity = refuse
        try:
            with pytest.warns(RuntimeWarning, match="sched_setaffinity"):
                assert WR.apply("on") == "off"
            assert WR._STATE["failed"] and not WR.moves()
            assert WR.apply("on") == "off"
        finally:
            os.sched_setaffinity = real
            WR._STATE["failed"] = False
        assert _aff(tid) == {x} and all(_aff(t) == a for t, a in before.items()), "a refused move changed a thread"
    finally:
        WR.apply("off")
        stop.set()
        th.join(5)
        child.kill()
        child.wait()


@mesh_parametrize
def test_wr1_worker_repin(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    WR = _wr()

    keep = WR.applied()
    WR.apply("off")
    try:
        _checks()

        # ---- the section: one engram upload piece at the model's shape, on / off interleaved
        n = int(mesh_device.get_num_devices())
        rows, width = 128, 6144
        torch.manual_seed(7)
        src = torch.randn(1, 1, rows * n, width, dtype=torch.bfloat16)
        host = ttnn.from_torch(
            src, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2)
        )
        dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, width]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        comp = ttnn.ConcatMeshToTensor(mesh_device, dim=2)
        try:
            # quick accuracy probe: the same bytes either way (the move changes only where a worker runs)
            outs = {}
            for side in ("on", "off"):
                WR.apply(side)
                ttnn.copy_host_to_device_tensor(host, dev)
                ttnn.synchronize_device(mesh_device)
                outs[side] = ttnn.to_torch(dev, mesh_composer=comp)
            assert torch.equal(outs["on"], outs["off"]), "upload differs on vs off"
            assert torch.equal(outs["off"], ttnn.to_torch(host, mesh_composer=comp)), "upload differs from the host"

            rounds = int(os.environ.get("WR1_ROUNDS", "21"))
            reps = int(os.environ.get("WR1_REPS", "8"))
            rng = random.Random(67)
            for _ in range(3):
                ttnn.copy_host_to_device_tensor(host, dev)
            ttnn.synchronize_device(mesh_device)
            ms = {s: {"enq": [], "all": []} for s in ("off", "on")}
            for _ in range(rounds):
                for side in rng.sample(["off", "on"], 2):
                    WR.apply(side)
                    ttnn.synchronize_device(mesh_device)
                    enq = 0.0
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        a = time.perf_counter()
                        ttnn.copy_host_to_device_tensor(host, dev)
                        enq += time.perf_counter() - a
                    ttnn.synchronize_device(mesh_device)
                    ms[side]["enq"].append(enq * 1e3 / reps)
                    ms[side]["all"].append((time.perf_counter() - t0) * 1e3 / reps)
            WR.apply("off")
            for k in ("enq", "all"):
                d = sorted(a - b for a, b in zip(ms["on"][k], ms["off"][k]))
                med = {s: sorted(v[k])[len(v[k]) // 2] for s, v in ms.items()}
                faster = sum(1 for v in d if v < 0)
                print(
                    f"WR1 upload piece {rows}x{width} bfp8 x {n} chips ({k}, ms a piece, {reps} a round): off "
                    f"{med['off']:.3f}, on {med['on']:.3f}, paired on - off median {d[len(d) // 2]:+.3f}, on faster "
                    f"{faster}/{rounds}",
                    flush=True,
                )
                metrics.record(f"wr1_upload_{k}_off_ms", round(med["off"], 4))
                metrics.record(f"wr1_upload_{k}_on_ms", round(med["on"], 4))
        finally:
            ttnn.deallocate(dev)
    finally:
        WR.apply(keep)
