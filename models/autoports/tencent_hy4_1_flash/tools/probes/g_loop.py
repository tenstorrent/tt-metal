# SPDX-License-Identifier: Apache-2.0
"""Token written on a chip -> rows of all four engram layers in L1 of all four chips. Random tokens, so every lookup is
cold. The host writes chip 0 first and chip 3 last, and each chip can only time its own tokens: the publisher is swept
over the chips, the last one gives the time until all four have their rows.
(loading the tables takes 20 s and more, inside the device job)
python tools/probes/g_loop.py <ram|file> <steps> <gap us> <busy threads> <cpus, e.g. -1,-1> <case> [case ...]
case = users,fmt(raw|tile),push|pull,publisher[,ordering[,cpus as 7:15]]"""
import subprocess
import sys
import time

import numpy as np

from models.autoports.tencent_hy4_1_flash.tools.probes import common as P
from models.autoports.tencent_hy4_1_flash.tools.probes.loop_rig import E, Rig

mode, steps, gap, busy, cpus = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), [int(c) for c in sys.argv[5].split(",")]


def quant(h, unit, qs=(0.5, 0.99, 0.999, 1.0)):
    c = np.cumsum(h)
    return " / ".join(f"{(int(np.searchsorted(c, q * c[-1])) + 1) * unit:.1f}" for q in qs)


t0 = time.time()
tables = E.Tables(ram=mode == "ram", keep_warm=20)
print(f"tables ({mode}) {time.time() - t0:.0f} s", flush=True)
load = [subprocess.Popen([sys.executable, "-c", "import numpy as np\na=np.random.rand(4000,4000)\nwhile 1: a=a[::-1]*1.0000001"])
        for _ in range(busy)]  # fmt: skip
try:
    with P.mesh() as m:
        for case in sys.argv[6:]:
            f = case.split(",")
            users, fmt, pull, pub = int(f[0]), int(f[1] == "tile"), f[2] == "pull", int(f[3])
            r = Rig(m, tables, fmt, pull, ordering=int(f[4]) if len(f) > 4 else 2,
                    cpus=[int(c) for c in f[5].split(":")] if len(f) > 5 else cpus)  # fmt: skip
            la = open("/proc/loadavg").read().split()[0]
            r.start(steps, gap, users, [[1, 2, 3 + b] for b in range(users)], publisher=pub)
            w = r.result()
            hf, ha = r.loop.host_times()
            R = w[pub].numpy()
            assert all(int(x[0]) == 1 and int(x[3]) == r.seq for x in w), [x[:4].tolist() for x in w]
            n = int(R[2])
            h = R[16:2064]
            over = [int(h[int(v * 1350 / 128) :].sum()) for v in (50, 120)]
            sl = sorted((R[4113:4624:2][: min(n, 256)] / 1350).tolist(), reverse=True)[:5]
            print(f"{case:24s} us median / p99 / p99.9 / max: layer 1 {quant(R[16:2064], 128 / 1350)} | all {quant(R[2064:4112], 128 / 1350)}"
                  f" | host {quant(hf, .05)}, {quant(ha, .05)} | late {[int(x[1]) for x in w]} | layer 1 later than 50 / 120 us: {over[0]} / {over[1]} of {steps}, first slow ones {[round(v) for v in sl]} | load {la}", flush=True)  # fmt: skip
            r.close()
finally:
    for p in load:
        p.kill()
