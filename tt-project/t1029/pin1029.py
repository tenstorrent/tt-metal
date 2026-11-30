#!/usr/bin/env python3
"""t1029: give each working thread of a torch reference forward (ref1029.py) its own CPU.

Why (measured 11:16 PST 11-30, run 3833): the 2 x 16 working threads of forwards 2 and 3 were
runnable 95% of the time but sat on only 10-15 of their 32 allowed CPUs (up to 8 on one): every CPU
has a CPU-bound nice-19 bench worker, so a woken thread finds no idle CPU and lands beside its waker.
They waited on each other, not on the bench. One thread per CPU ends that.

A forward has two kinds of working threads:
  - the 15 OpenMP threads beside the main thread (they live as long as the process): pinned once;
  - the attention workers: 16 new Python threads per attention call (ThreadPoolExecutor in ref1029.py,
    made by the main thread), so they are found and pinned as they appear.
The main thread is never pinned: a new thread inherits its maker's CPU set, and a first try that
pinned it (11:17:19-11:18:55 PST) put every attention worker of forward 2 on CPU 16.
Touches only the pids given (ours, checked), only inside cores 16-31 and 48-63.

  pin1029.py daemon <pid>:<first cpu> [...]   pin until the pids end; SIGTERM undoes
  pin1029.py undo <pid> ...                    every thread back to 16-31,48-63
"""
import os
import signal
import sys
import time

ALLOWED = set(range(16, 32)) | set(range(48, 64))
HZ = os.sysconf("SC_CLK_TCK")


def say(msg):
    print(time.strftime("%H:%M:%S", time.gmtime(time.time() - 8 * 3600)), "PST", msg, flush=True)


def threads(pid):
    """tid -> (CPU ticks since it began, start tick)"""
    out = {}
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return None
    for t in tids:
        try:
            s = open(f"/proc/{pid}/task/{t}/stat").read()
        except OSError:
            continue
        f = s[s.rindex(")") + 2 :].split()
        out[int(t)] = (int(f[11]) + int(f[12]), int(f[19]))
    return out


def pin(tid, cpus):
    try:
        os.sched_setaffinity(tid, cpus)
        return True
    except OSError:
        return False


def undo(pids):
    for pid in pids:
        try:
            ours = b"ref1029.py" in open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            ours = False
        if not ours:
            say(f"pid {pid}: not a live reference forward, nothing to undo")
            continue
        for t in threads(pid) or {}:
            pin(t, ALLOWED)
        say(f"pid {pid}: every thread back to 16-31,48-63")


def daemon(jobs):
    st = {}
    for pid, first in jobs:
        cpus = list(range(first, first + 16))
        assert set(cpus) <= ALLOWED, "outside the core map"
        assert os.stat(f"/proc/{pid}").st_uid == os.getuid(), "not ours"
        assert b"ref1029.py" in open(f"/proc/{pid}/cmdline", "rb").read(), "not a reference forward"
        th = threads(pid)
        born = th[pid][1]
        old = sorted(((c, t) for t, (c, b) in th.items() if t != pid and b < born + 120 * HZ), reverse=True)
        assert old[14][0] > 20 * max(1, old[15][0]), f"pid {pid}: no clear set of 15 OpenMP threads: {old[:18]}"
        omp = {t: cpus[1 + i] for i, (_, t) in enumerate(sorted(old[:15], key=lambda x: x[1]))}
        for t, c in omp.items():
            pin(t, {c})
        say(f"pid {pid}: 15 OpenMP threads pinned one each to cpus {cpus[1]}-{cpus[-1]}; main thread left free")
        st[pid] = dict(cpus=cpus, born=born, omp=omp, work={}, calls=0, pinned=0, since=None, busy=0.0)

    def stop(*_):
        undo(list(st))
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last = time.time()
    while st:
        time.sleep(1.0)
        for pid in list(st):
            s = st[pid]
            th = threads(pid)
            if not th or pid not in th:
                say(f"pid {pid} ended: {s['calls']} attention calls seen, {s['pinned']} workers pinned")
                del st[pid]
                continue
            for t in [t for t in s["work"] if t not in th]:
                del s["work"][t]
            if not s["work"] and s["since"]:
                s["busy"] += time.time() - s["since"]
                s["since"] = None
            # attention workers: threads made after start-up that have done work (their idle helpers have none)
            new = sorted(
                ((c, t) for t, (c, b) in th.items() if b >= s["born"] + 120 * HZ and c >= 20 and t not in s["work"]),
                reverse=True,
            )
            for c, t in new:
                free = [x for x in s["cpus"] if x not in s["work"].values()]
                if not free:
                    break
                if pin(t, {free[0]}):
                    if not s["work"]:
                        s["calls"] += 1
                        s["since"] = time.time()
                    s["work"][t] = free[0]
                    s["pinned"] += 1
        if time.time() - last >= 600:
            last = time.time()
            for pid, s in st.items():
                say(f"pid {pid}: {s['calls']} attention calls so far, {s['busy']:.0f} s in them, {s['pinned']} workers pinned, {len(s['work'])} now")
    say("both ended")


if __name__ == "__main__":
    if sys.argv[1] == "undo":
        undo([int(p) for p in sys.argv[2:]])
    elif sys.argv[1] == "daemon":
        daemon([(int(a.split(":")[0]), int(a.split(":")[1])) for a in sys.argv[2:]])
    else:
        sys.exit(__doc__)
