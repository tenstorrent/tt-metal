# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Weight-ring sweep of one layer program: tests/time_layer_cp.py (per-stage critical path) with the builder's
default ring budget (MkBuilder ring_kb, bytes per reader split over the weight formats in use) and readers per bank
(rpb) overridden, one subprocess per value (the job holds the boards for all of them).
  python -m models.autoports.qwen_qwen4_35b_a3b.tests.time_ring_sweep --ring-kb 400 800 1200 --rpb 3 -- \
      --layer 2 --B 1 8 --steps 2 --tiny
Without --ring-kb / --rpb values of its own a child run uses QMK_RING_KB / QMK_RPB (env) as the defaults."""

import os
import subprocess
import sys


def _child():
    from models.autoports.qwen_qwen4_35b_a3b.tests import test_mk_layer as L
    from models.autoports.qwen_qwen4_35b_a3b.tests import time_layer_cp as T  # noqa: F401 (installs the CP print)
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder

    kw = MkBuilder.__init__.__kwdefaults__
    if os.environ.get("QMK_RING_KB"):
        kw["ring_kb"] = int(os.environ["QMK_RING_KB"])
    if os.environ.get("QMK_RPB"):
        kw["rpb"] = int(os.environ["QMK_RPB"])
    if os.environ.get("QMK_LANES") == "auto":  # scratch: the last two free cores of the first layer free_cores call
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage, layer

        orig, st = layer.free_cores, {}

        def fc(b, exclude=()):
            if "lanes" not in st:
                free = orig(b, [c for c in exclude if tuple(c) not in {tuple(x) for x in far_stage.DEFAULT_LANES}])
                st["lanes"] = tuple(free[-2:])
                print(f"SWEEP auto lanes {st['lanes']} (free {len(free)})", flush=True)
                far_stage.FabricAllReduceStage.__init__.__kwdefaults__["lanes"] = st["lanes"]
            return orig(b, list(exclude) + list(st["lanes"]))

        layer.free_cores = fc
    elif os.environ.get("QMK_LANES"):  # scratch: the AR lane pair "x,y;x,y" (every AR stage of the program)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage, layer

        lanes = tuple(tuple(int(v) for v in c.split(",")) for c in os.environ["QMK_LANES"].split(";"))
        far_stage.DEFAULT_LANES = layer.DEFAULT_LANES = lanes
        far_stage.FabricAllReduceStage.__init__.__kwdefaults__["lanes"] = lanes
    print(f"SWEEP ring_kb={kw['ring_kb']} rpb={kw['rpb']} lanes={os.environ.get('QMK_LANES')}", flush=True)
    _install_balance(L)
    L.main()


def _install_balance(L):
    """per reader stage: the readers' output (NCRISC) end, min / median / max over the readers (load balance), and
    the time from the stage's x arrival (the previous non-reader stage end) to its slowest reader"""
    prev = L.stage_times
    done = set()

    def st(h):
        out = prev(h)
        key = (id(h.prog), h.b.batch)
        if key in done:
            return out
        done.add(key)
        m = h.prog.marks()[0]
        rd = [tuple(c) for c in h.b.readers.cores]
        t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
        print(f"LB B={h.b.batch} readers {len(rd)}: stage  min / median / max reader output end (us)  span", flush=True)
        for s in h.b.stages:
            if s.index not in h.mark_slot:
                continue
            k = h.mark_slot[s.index]
            v = sorted((int(m[c][32 + k]) - t0) / L.AICLK for c in rd if c in m and int(m[c][32 + k]) > t0)
            if len(v) < len(rd) // 2:
                continue
            print(f"LB {s.name:22s} {v[0]:7.1f} {v[len(v) // 2]:7.1f} {v[-1]:7.1f}  {v[-1] - v[0]:5.1f}", flush=True)
        return out

    L.stage_times = st


def main():
    argv = sys.argv[1:]
    if "--child" in argv:
        sys.argv = [sys.argv[0]] + [a for a in argv if a != "--child"]
        _child()
        return
    rest = argv[argv.index("--") + 1 :] if "--" in argv else []
    own = argv[: argv.index("--")] if "--" in argv else argv

    def vals(flag):
        if flag not in own:
            return [None]
        i = own.index(flag) + 1
        out = []
        while i < len(own) and not own[i].startswith("--"):
            out.append(own[i])
            i += 1
        return out

    rc = 0
    for kb, rpb, lanes in [(k, r, ln) for k in vals("--ring-kb") for r in vals("--rpb") for ln in vals("--lanes")]:
        if True:
            env = dict(os.environ)
            if lanes:
                env["QMK_LANES"] = lanes
            if kb:
                env["QMK_RING_KB"] = kb
            if rpb:
                env["QMK_RPB"] = rpb
            r = subprocess.run([sys.executable, "-m", "models.autoports.qwen_qwen4_35b_a3b.tests.time_ring_sweep",
                                "--child"] + rest, env=env)  # fmt: skip
            print(f"SWEEP ring_kb={kb} rpb={rpb} lanes={lanes} rc={r.returncode}", flush=True)
            rc |= r.returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
