# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1 (``QWEN4_QSA_ONE_INDEX``) LONE SMOKE, ONE device process on ONE chip OR the ttsim simulator (D-190: every cell of the rung inside one process; D-219 / audit ``qsa_one_index_audit.md`` section 7).
Driven by ``b2-qsa/slot_k1.sh`` (claim, canary, watcher pass first, then the plain pass); runnable alone on the sim: ``bin/sim.sh run b2-qsa -- python k1_silicon_smoke.py --repeat 2 ...``.
``--stage rung`` (default; nothing here can hang a correct kernel set):
  1. ``sim_k1_rungs`` cases (lanes 2 .. 32 x block phase 0 .. 3, rpu 3 / 4, merged tails_fused 4 / 8 lanes), K1 vs the K0 row programs, ``--repeat`` launches each, every element of iq / ring / cache (+ sparse query / KV pool),
  2. ``sim_k1_extra`` (slot collisions, special values, back-to-back passes, rpu = 1 vs the pre-K1 kernels), ``--extra-repeat`` launches each,
  3. the TIMING PERTURBATIONS (correct protocol, a busy-wait of N loop iterations in one RISC at one protocol step, ``k1_variants.py`` ``dly_*``): expect EQUAL, ``--variant-repeat`` launches on ``--variant-cases``.
``--stage mutants`` (a SEPARATE process, run only after the rung passed: a removed barrier / wait can corrupt or hang): the TIMING MUTANTS of audit section 6 (``wb_nobarrier``, ``cache_nobarrier``, ``ringw_pop_early``,
``no_rope_ready_wait``, ``key_wait_off_by_one``, alone and with delays): recorded, never a failure by themselves (ttsim cannot see them; a silicon mismatch proves the rung CAN see a race, equal = silicon timing is lenient).
One JSON event per case in ``--out`` (``case``, ``stage``, ``ok``, fields), a ``start`` event with the environment, and a ``closing`` event in a finally block (the process closed the device; an exception is
recorded as an ``exception`` event).  Exit 0 = every ok, 3 = a result differs, 1 = exception."""

import argparse
import json
import os
import sys
import time
import traceback

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import sim_k1_extra as k1x
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import sim_k1_rungs as k1r

DELAYS = (300, 3000)  # loop iterations (about 1 and 10 us)
TIMING_VARIANTS = [
    f"{v}@{n}"
    for n in DELAYS
    for v in (
        "dly_reader_push",
        "dly_compute_pop",
        "dly_writer_pre_ring",
        "dly_writer_ring",
        "dly_writer_cache",
        "dly_writer_handoff",
        "dly_rope_handoff",
        "dly_rope_compute",
        "dly_all",
    )
]
TIMING_MUTANTS = [
    "wb_nobarrier",
    "cache_nobarrier",
    "ringw_pop_early",
    "no_rope_ready_wait",
    "key_wait_off_by_one",
    "wb_nobarrier+dly_writer_ring@300",
    "ringw_pop_early+dly_writer_pre_ring@3000",
    "no_rope_ready_wait+dly_rope_compute@3000",
    "no_rope_ready_wait+dly_rope_compute@300",
    "key_wait_off_by_one+dly_writer_handoff@3000",
    "cache_nobarrier+dly_writer_cache@300",
]
VARIANT_CASES = "l8_p0,l8_p3,l32_p3,r3u2_p3,r4u2_p3,merged_l8_p3"


class Events:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)
        self.stage = ""
        self.ok = True
        self.n = 0

    def emit(self, **kw):
        self.f.write(json.dumps(dict(t=round(time.time(), 1), **kw), default=str) + "\n")

    def hook(self):
        """Route every ``sim_k1_rungs.summary`` line (also those of sim_k1_extra) into the event file."""
        orig = k1r.summary

        def summary(case, ok, **kw):
            res = orig(case, ok, **kw)
            self.emit(ev="case", stage=self.stage, case=case, ok=bool(res), **kw)
            self.n += 1
            self.ok &= bool(res)
            return res

        k1r.summary = summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="rung", choices=("rung", "mutants"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=200, help="rung: K1 launches per case")
    ap.add_argument("--extra-repeat", type=int, default=20)
    ap.add_argument("--variant-repeat", type=int, default=100)
    ap.add_argument("--cases", default=",".join(k1r.CASES))
    ap.add_argument("--variant-cases", default=VARIANT_CASES)
    ap.add_argument(
        "--variants",
        default=",".join(TIMING_VARIANTS),
        help="stage rung: timing perturbations (expect EQUAL); '' = none",
    )
    ap.add_argument("--mutants", default=",".join(TIMING_MUTANTS), help="stage mutants: timing mutants (recorded)")
    ap.add_argument("--no-extra", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ev = Events(a.out)
    ev.hook()
    ev.emit(
        ev="start",
        argv=sys.argv[1:],
        sim=k1r.SIM,
        env={k: v for k, v in os.environ.items() if k.startswith(("TT_METAL", "QWEN4", "TT_VISIBLE"))},
    )
    rc = 0
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        if a.stage == "rung":
            ev.stage = "rung"
            for name in a.cases.split(","):
                k1r.run_case(mesh, name, None, a.seed, a.repeat)
            if not a.no_extra:
                ev.stage = "extra"
                k1x.run(mesh, a.extra_repeat)
            ev.stage = "timing"
            for spec in [v for v in a.variants.split(",") if v]:
                for name in a.variant_cases.split(","):
                    k1r.run_case(mesh, name, None, a.seed, a.variant_repeat, variant=spec, expect="equal")
        else:
            ev.stage = "mutants"
            for spec in [v for v in a.mutants.split(",") if v]:
                for name in a.variant_cases.split(","):
                    k1r.run_case(mesh, name, None, a.seed, a.variant_repeat, variant=spec, expect="info")
        rc = 0 if ev.ok else 3
    except BaseException as e:  # noqa: BLE001  (a finding, not a hang: the device is still closed below)
        ev.emit(ev="exception", type=type(e).__name__, msg=str(e)[:400], tb=traceback.format_exc()[-1500:])
        rc = 1
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        finally:
            ev.emit(ev="closing", stage=a.stage, cases=ev.n, ok=ev.ok, rc=rc)
    print("K1_SMOKE", a.stage, "PASS" if rc == 0 else f"rc={rc}", f"cases={ev.n}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
