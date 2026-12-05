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
    print(f"SWEEP ring_kb={kw['ring_kb']} rpb={kw['rpb']}", flush=True)
    L.main()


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
    for kb in vals("--ring-kb"):
        for rpb in vals("--rpb"):
            env = dict(os.environ)
            if kb:
                env["QMK_RING_KB"] = kb
            if rpb:
                env["QMK_RPB"] = rpb
            r = subprocess.run([sys.executable, "-m", "models.autoports.qwen_qwen4_35b_a3b.tests.time_ring_sweep",
                                "--child"] + rest, env=env)  # fmt: skip
            print(f"SWEEP ring_kb={kb} rpb={rpb} rc={r.returncode}", flush=True)
            rc |= r.returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
