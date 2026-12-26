# SPDX-License-Identifier: Apache-2.0
"""The token loop's host threads alone (no device, no ttnn): answers under load, thread counts and pinning.
python tools/probes/h_threads.py <ram|file> <steps> <gap us> <users> <cpus> [cpus ...]   cpus e.g. -1 -1,-1 7,15"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tt/engram"))
import engram as E

steps, gap, users = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
t0 = time.time()
t = E.Tables(ram=sys.argv[1] == "ram")
print(f"tables {time.time() - t0:.1f} s", flush=True)


def waits():
    """seconds each thread of this process has waited for a CPU"""
    return {i: int(open(f"/proc/self/task/{i}/schedstat").read().split()[1]) / 1e9 for i in os.listdir("/proc/self/task")}


for c in sys.argv[5:]:
    r = E.TokenLoop(t, [], [(0, 0, 0, 0, 0)] * 4, cpus=[int(v) for v in c.split(",")])
    w0 = waits()
    b = r.selftest(users, steps, gap)
    w = [round(v - w0.get(i, 0), 2) for i, v in waits().items() if i not in w0]
    n = len(b)
    q = [round(float(b[min(n - 1, int(n * p))]), 1) for p in (0.5, 0.99, 0.999, 1)] if n else []
    print(f"cpus {c:8s} {users} users gap {gap:.0f} us: {n} of {steps} answered; us median / p99 / p99.9 / max {q}; later than 120 us "
          f"{int((b > 120).sum())}, 1 ms {int((b > 1000).sum())}, 10 ms {int((b > 10000).sum())}; threads waited for a CPU {w} s; load "
          f"{os.getloadavg()[0]:.0f}", flush=True)  # fmt: skip
    r.close()
