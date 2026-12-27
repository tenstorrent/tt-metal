"""Prefill: what would the boundary beside both of its shuffles give? A model on measured times, host only, about a minute per size.

  python -m models.autoports.tencent_hy4_1_flash.tools.prefill_edge DIR T
DIR: what `tests/test_p_time.py chain T text` leaves: chain.json, .logs/profile_log_device.csv; the last replay counts.

For every shuffle out, boundary, shuffle in: a tile row of tokens is complete when the shuffle's reader kernels (NCRISC) of all its
cores have ended; it is done as long after that as its cores took for the boundary. Fused, the links serve the second exchange after
the first, each row takes its equal share of the second one's time, and rows leave as they are done, or, as the bad case, in an order
that has nothing to do with it. Left out: the boundary's own messages beside the exchange on the NoC and on BRISC."""
import json
import sys

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.prefill.shuffle import groups

COLS = ["three now", "shuffle out", "boundary, gaps", "shuffle in", "fused", "fused, bad order", "first row in", "1/4", "1/2", "3/4", "last row in", "slowest row's boundary"]


def kernels(path):
    """{(chip, replay, program): {(x, y, risc): [start, end]}}, and the clock in MHz"""
    ev, f = {}, open(path)
    mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    for l in f:
        if "KERNEL,ZONE" not in l:
            continue
        v = l.split(",")
        if v[9].strip():
            ev.setdefault((int(v[0]), int(v[9]), int(v[7]) // 1024), {}).setdefault((int(v[1]), int(v[2]), v[3]), [0, 0])[v[11] == "ZONE_END"] = int(v[5])
    return ev, mhz


def send(free, done, share):
    """end of the second exchange: links free at `free`, rows in the order of `done`"""
    for r in done:
        free = max(free, r) + share
    return free


def edge(out, mid, into, rows):
    """one chip's three programs -> COLS, cycles"""
    cx, cy = (sorted({k[i] for k in out}) for i in (0, 1))
    assert (len(cx), len(cy)) == (11, 10), (cx, cy)
    core = lambda i: (cx[i % 11], cy[i // 11])
    start, end = (lambda p: min(z[0] for z in p.values())), (lambda p: max(z[1] for z in p.values()))
    t0, n = start(out), len(rows)
    ready = np.array([max(out[(*core(i), "NCRISC")][1] for i in q) for q in rows]) - t0
    dur = np.array([max(z[1] for k, z in mid.items() if k[:2] in {core(i) for i in q}) for q in rows]) - start(mid)
    first, second, done = end(out) - t0, end(into) - start(into), ready + dur
    bad = done[np.argsort(np.arange(n) * 7 % n)]
    return [end(into) - t0, first, start(into) - end(out), second, send(first, np.sort(done), second / n), send(first, bad, second / n),
            *np.sort(ready)[[0, n // 4, n // 2, 3 * n // 4, n - 1]], dur.max()]  # fmt: skip


def main(d, T):
    lab = [n for _, n in json.load(open(d + "/chain.json"))]
    ev, mhz = kernels(d + "/.logs/profile_log_device.csv")
    last = max(k[1] for k in ev)
    chips, ids = sorted({k[0] for k in ev}), sorted({k[2] for k in ev if k[1] == last})
    assert len(ids) == len(lab), (len(ids), len(lab))
    at = [b for b in range(1, len(lab) - 1) if lab[b - 1 : b + 2] == ["shuffle out", "boundary", "shuffle in"]]
    r = np.array([[edge(*(ev[c, last, ids[b + i]] for i in (-1, 0, 1)), groups(T // 32)[0]) for c in chips] for b in at]) / mhz
    print(f"{T} tokens, {len(at)} edges, {len(chips)} chips; us, mean of all")
    for n, v in zip(COLS, r.mean((0, 1))):
        print(f"  {n:24s} {v:6.1f}")
    now, fused, bad = r.max(1)[:, [0, 4, 5]].T
    print(f"slowest chip of each edge: {now.mean():.1f} -> {fused.mean():.1f} us, bad order {bad.mean():.1f}; 83 edges of a chunk: {(now - fused).mean() * 0.083:.2f} ms, bad order {(now - bad).mean() * 0.083:.2f} ms")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
