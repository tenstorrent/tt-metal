"""Reads the device log of a run with x_snake_hop_probe.patch applied and decomposes the snake's per-hop time.
usage: python3 -I x_snake_hop_probe.py   (from the repo root; generated/profiler/.logs/profile_log_device.csv)
Per core and piece k: A = noticed as arrived here, I = write to the successor issued, K = its ack seen. Chains are
ordered by each core's A of piece 0 (the snake delivers in order)."""
import csv, collections, statistics as st

F = 1350.0
rows = [
    r for r in csv.reader(open("generated/profiler/.logs/profile_log_device.csv")) if len(r) > 12 and r[0].isdigit()
]
z = [r for r in rows if r[10] in ("XF-A", "XF-I", "XF-K") and r[11] == "ZONE_START"]
run = sorted({r[7] for r in z}, key=int)[-1]
ev = collections.defaultdict(lambda: collections.defaultdict(list))
for r in z:
    if r[7] == run:
        ev[(int(r[1]), int(r[2]))][r[10]].append(int(r[5]))
for c in ev:
    for n in ev[c]:
        ev[c][n].sort()


def piece(c, name, k):
    l = ev[c][name]
    idx = k if k < 24 else 24 + (k - 1000)
    return l[idx] if idx < len(l) else None


def chain(group):
    cs = [c for c in ev if group(c) and ev[c]["XF-A"]]
    return sorted(cs, key=lambda c: ev[c]["XF-A"][0])


t0 = min(ev[c]["XF-A"][0] for c in ev if ev[c]["XF-A"])
us = lambda t: (t - t0) / F
for name, group in (("rect A (x<8)", lambda c: c[0] < 8), ("rect B (x>=13)", lambda c: c[0] >= 13)):
    cs = chain(group)
    print("== %s: %d cores" % (name, len(cs)))
    for label, ks in (("fill (pieces 0-23)", range(0, 24)), ("steady (1000-1023)", range(1000, 1024))):
        fwd_wait, ack, bump, hop = [], [], [], []
        for i, c in enumerate(cs[:-1]):
            n = cs[i + 1]
            for k in ks:
                a, ii, kk = piece(c, "XF-A", k), piece(c, "XF-I", k), piece(c, "XF-K", k)
                a2 = piece(n, "XF-A", k)
                if None in (a, ii, kk, a2):
                    continue
                fwd_wait.append((ii - a) / F)
                ack.append((kk - ii) / F)
                bump.append((a2 - kk) / F)
                hop.append((a2 - a) / F)
        if not hop:
            continue
        m = lambda x: st.median(x)
        print(
            "  %-20s per hop (median us): noticed->issue %.2f | issue->ack %.2f | ack->next noticed %.2f | total A->A' %.2f"
            % (label, m(fwd_wait), m(ack), m(bump), m(hop))
        )
    c0, cl = cs[0], cs[-1]
    print(
        "  piece 0: head noticed %.1f us, tail noticed %.1f us" % (us(piece(c0, "XF-A", 0)), us(piece(cl, "XF-A", 0)))
    )
