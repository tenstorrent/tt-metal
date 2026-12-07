# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""UC.1 (HOST_UCLAMP, tt/host_clamp.py): the op-level probe and its checks, host only (no device op).

Checks (ISOLATION_TEST: the gate's served units run the shipped on only): on puts util_min 1024 on every thread of the process; a Python thread and the engram C++ pool's workers that
start while on carry it; a pool worker started from a thread without the clamp sets it itself (engram_host.cpp
apply_uclamp_self); off puts every thread back to the value it had; the setting read per call (ensure) follows a
call-time switch; a value the kernel refuses warns once and changes no thread (fail-soft).
Timing (the changed section at the model's shapes): the engram lookup's C++ pack of a layer's rows (8192 rows x 256,
HOST_HIDE_THREADS threads, the pool's workers asleep first) after the caller blocked UC1_SLEEP_MS (5, 30) ms, as the
engram worker / chain do between chunks; UC1_ROUNDS (21) rounds, on / off in a seeded random order each round.
Prints the medians and the paired on - off median per sleep (UC1 lines).
"""

from __future__ import annotations

import os
import random
import threading
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics

BATCH_SHARED = True
ISOLATION_TEST = True  # (F339: reaches host_clamp's off path, restore and fail-soft, which the shipped-on units cannot)


def _ums():
    from models.demos.deepseek_v41_flash_d_p.tt import host_clamp as HC

    out = {}
    for t in os.listdir("/proc/self/task"):
        v = HC.get_util_min(int(t))
        if v is not None:
            out[int(t)] = v
    return out


def test_uc1_host_clamp():
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as EHC
    from models.demos.deepseek_v41_flash_d_p.tt import host_clamp as HC
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    keep = HC.applied()
    HC.apply("off")
    before = _ums()
    assert before, "sched_getattr refused"
    lib = EHC.build()
    try:
        # ---- checks
        assert HC.apply("on") == "on", "sched_setattr(util_min) refused (unprivileged)"
        assert set(_ums().values()) == {1024}, _ums()
        box = {}
        t = threading.Thread(target=lambda: box.update(v=HC.get_util_min(threading.get_native_id())))
        t.start()
        t.join()
        assert box["v"] == 1024, box
        # a pool grown from a thread without the clamp: the workers set it themselves (engram_host.cpp)
        w = torch.randint(0, 255, (8192, 256), dtype=torch.uint8)
        s = torch.randint(110, 135, (8192, 8), dtype=torch.uint8)
        known = set(_ums())

        def grow():
            HC.set_util_min(threading.get_native_id(), 0)
            EHC.pack_rows(w, s, threads=64)

        g = threading.Thread(target=grow)
        g.start()
        g.join()
        new = {k: v for k, v in _ums().items() if k not in known}
        assert new and set(new.values()) == {1024}, new
        assert HC.apply("off") == "off"
        after = _ums()
        assert all(after[k] == before[k] for k in before if k in after), "off did not restore the previous clamp"
        assert 1024 not in after.values() or 1024 in before.values(), after
        with _pc.switch("HOST_UCLAMP", "on"):
            assert HC.ensure() == "on" and HC.get_util_min(threading.get_native_id()) == 1024
        with _pc.switch("HOST_UCLAMP", "off"):
            assert HC.ensure() == "off" and HC.get_util_min(threading.get_native_id()) == before[min(before)]

        # ---- fail-soft: a value the kernel refuses (EINVAL above 1024) warns once, changes nothing, stays off
        HC.UCLAMP_MAX = 1025
        try:
            with pytest.warns(RuntimeWarning, match="sched_setattr"):
                assert HC.apply("on") == "off"
            assert HC._STATE["failed"]
            assert all(v == before.get(k, v) for k, v in _ums().items()), "a refused clamp changed a thread"
            assert HC.apply("on") == "off"  # (refused once: no retry, no second warning)
        finally:
            HC.UCLAMP_MAX = 1024
            HC._STATE["failed"] = False

        # ---- the quick accuracy probe: the same bytes either way (the clamp moves only the clock)
        outs = {}
        for side in ("on", "off"):
            HC.apply(side)
            outs[side] = EHC.pack_rows(w, s, threads=int(settings.get("HOST_HIDE_THREADS")))
        assert all(torch.equal(a, b) for a, b in zip(outs["on"], outs["off"])), "pack output differs on vs off"
        HC.apply("off")

        # ---- timing
        threads = int(settings.get("HOST_HIDE_THREADS"))
        rounds = int(os.environ.get("UC1_ROUNDS", "21"))
        sleeps = [float(x) for x in os.environ.get("UC1_SLEEP_MS", "5,30").split(",")]
        rng = random.Random(61)
        for _ in range(3):
            EHC.pack_rows(w, s, threads=threads)
        res = {}
        for sl in sleeps:
            ms = {"off": [], "on": []}
            for _ in range(rounds):
                for side in rng.sample(["off", "on"], 2):
                    HC.apply(side)
                    EHC.pack_rows(w, s, threads=threads)
                    time.sleep(sl / 1e3)
                    t0 = time.perf_counter()
                    EHC.pack_rows(w, s, threads=threads)
                    ms[side].append((time.perf_counter() - t0) * 1e3)
            HC.apply("off")
            d = sorted(a - b for a, b in zip(ms["on"], ms["off"]))
            med = {k: sorted(v)[len(v) // 2] for k, v in ms.items()}
            faster = sum(1 for x in d if x < 0)
            res[sl] = (med["off"], med["on"], d[len(d) // 2], faster)
            print(
                f"UC1 pack {8192}x256 {threads} threads after {sl:g} ms asleep: off {med['off']:.3f} ms, on "
                f"{med['on']:.3f} ms, paired on - off median {d[len(d) // 2]:+.3f} ms, on faster {faster}/{rounds}",
                flush=True,
            )
            metrics.record(f"uc1_pack_off_ms_s{int(sl)}", round(med["off"], 4))
            metrics.record(f"uc1_pack_on_ms_s{int(sl)}", round(med["on"], 4))
        del lib
    finally:
        HC.apply(keep)
