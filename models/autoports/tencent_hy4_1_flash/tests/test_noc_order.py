# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does a kernel use its own L1 where one of its own NoC writes has not landed yet? On the host, from the kernels' own source, no boards.
A multicast with loopback, or a write to the own core, lands some time after noc_async_writes_flushed, which says only that the data has
left; lengths are rounded up to 16 B, so it also covers words behind the data. The hub core of decode's sparse layers appended the token's own
group behind such a list, and the list's late landing took it away again (fixed in 88d229b476c).

The hub's whole item (histogram rounds, cut, lists) runs against noc_standin.h; hub_standin.cpp plays the other cores, chips and the compute
threads. Every case runs with writes that land at once, as late as the code allows, and at random. Reported: this core, or another one, writes,
or a compute thread reads, where a write has not landed; a source that changes before it has left; a final list that is not the 511 best
groups and the own one, worked out from the scores directly. Must pass: one user (d_b.hpp), 16 users (s_d_b.hpp). Must be reported: the hub as it was before the fix, and both
without the barrier that waits for the hub's own histogram.

What it cannot see:
- paths that the cases do not take: one row in a 16-user job, one chip, the hub's data movement B only; not the lanes, not the other cores
- a read of the kernel's own where a write has not landed, as such: only if it makes the final list wrong
- how likely an order is: it says what the code allows, not what the boards do
- stores of the RISC that a NoC command overtakes: a flag stored and sent without reading it back in between (dec_root_dm.cpp and bnd_dm.cpp
  bcast, dec_lane.cpp to_all, k_a.cpp and d_dm.h sequence words). Expected there: a wait that never ends, not a wrong value; never seen
- the data cache, reads that have not arrived, circular buffers, anything else that the real compute threads do
- counts that overtake data of the same kind: unicast writes and counts share a channel here

Multicasts in place that are safe by time only, not by order. Their senders never wait for their own copy; this test would report them if the
sender wrote there again, so they are listed here instead (by reading, build 8c3ef958bc6; times estimated, not measured):
  file              what                                        next write to the same place
  dec_root_dm.cpp   HDR (with ROPE)                             the next step's start
  dec_root_dm.cpp   X, Q                                        owners / own compute, after they have had this multicast and computed
  s_/u_hub_dm.cpp   HDR, ROPE (with PARM)                       the next step's start
  s_/u_hub_dm.cpp   UNI                                         the next MoE layer
  s_/u_hub_dm.cpp   X, K, Q, MX, MS, QF                         other cores, after they have had this multicast and computed
  s_/u_hub_dm.cpp   SCORES, then MS at the same place           after the choice of the experts and the experts themselves
  bnd_dm.cpp        K, XALL (test only)                         the next iteration
The landing copy has the values that are there already, and nothing is appended behind it: only a write that comes before the landing would be
lost. Between them lie at least a multicast's way to another core and that core's work, microseconds; the landing takes well under one.

  python tests/test_noc_order.py [cases]"""
import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
M = "models/autoports/tencent_hy4_1_flash"
ROOT, KERNELS = HERE[: -len(f"/{M}/tests")], f"{M}/tt/kernels"
FILES = {"one user": ("d_b.hpp", "d_dm.h", "d_map.h"), "16 users": ("s_d_b.hpp", "s_d_dm.h", "s_d_map.h", "d_map.h")}
BARRIER = "        noc_async_write_barrier();\n"


def variant(d, name, users, commit=None, without=None, cases=300):
    """-> (name, what the run printed, its exit code)"""
    k = f"{d}/{name.replace(' ', '_')}/{KERNELS}"
    os.makedirs(k)
    for f in FILES[users]:
        text = subprocess.check_output(["git", "show", f"{commit}:{KERNELS}/{f}"], cwd=ROOT, text=True) if commit else open(f"{ROOT}/{KERNELS}/{f}").read()
        if without and f == FILES[users][0]:
            at = text.index("void hub_cut(")
            i = text.index(without, at)
            assert i < text.index("command(2, gen);", at), "the barrier has moved: look at this test again"
            text = text[:i] + text[i + len(without) :]
        open(f"{k}/{f}", "w").write(text)
    exe = f"{k}/run"
    subprocess.check_call(["g++", "-std=c++20", "-O2", "-w", "-fpermissive", f"-I{d}/api", f"-I{k[: -len(KERNELS) - 1]}", *(["-DROWS"] if users == "16 users" else []), f"{HERE}/hub_standin.cpp", "-o", exe])
    r = subprocess.run([exe, str(cases)], capture_output=True, text=True, timeout=300)
    return name, r.stdout.strip(), r.returncode


def main(cases=300):
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(5) as pool:
        os.makedirs(f"{d}/api/api/dataflow")
        os.symlink(f"{HERE}/noc_standin.h", f"{d}/api/api/dataflow/dataflow_api.h")
        good = [("one user", {}), ("16 users", {})]
        bad = [("one user", dict(commit="88d229b476c~1")), ("one user", dict(without=BARRIER)), ("16 users", dict(without=BARRIER))]
        jobs = [(pool.submit(variant, d, u + (f", at {o['commit']}" if "commit" in o else ", without the barrier" if o else ""), u, cases=cases, **o), bool(o)) for u, o in good + bad]
        ok = True
        for j, must_fail in jobs:
            name, text, rc = j.result()
            fine = rc == (1 if must_fail else 0)  # 1: reported; anything else (a crash, a wait without end) is no answer
            ok &= fine
            print(f"{'PASS' if fine else 'FAIL'} {name}{' (must be reported)' if must_fail else ''}: {text}")
    return ok


def test_noc_order():
    assert main()


if __name__ == "__main__":
    sys.exit(not main(*map(int, sys.argv[1:])))
