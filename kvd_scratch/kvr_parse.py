# KVR/KVI/KVQ/KVS (TX chooser) from a KVD_STATS DPRINT dump: per port and run, the state split, the idle and
# credit-blocked timeline (25 us bins) and per class which arrival ended the idle time; runs labelled from the end
import sys, re, collections

F = 1350.0
runs = collections.defaultdict(list)  # core -> [ {kvr, kvi, kvq, kvs} ]
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"(\S+):TR0: (KV[RIQS]) (.*)", line.strip())
    if not m:
        continue
    core, tag, rest = m.group(1), m.group(2), [int(x) for x in m.group(3).split()]
    if tag == "KVR":
        runs[core].append({"kvr": rest, "kvi": [0] * 64, "kvq": [0] * 64, "kvs": {}})
        continue
    if not runs[core]:
        continue
    r = runs[core][-1]
    if tag in ("KVI", "KVQ"):
        b = rest[2]
        r[tag.lower()][b : b + 8] = rest[3:11]
    else:
        r["kvs"][rest[2]] = rest[3:]
labels = sys.argv[2].split(",") if len(sys.argv) > 2 else ["alone", "alone", "corun", "corun"]
us = lambda x: x / F
for core in sorted(runs, key=lambda c: (runs[c][0]["kvr"][0], runs[c][0]["kvr"][1])):
    rs = runs[core][-len(labels) :]
    for lab, r in zip(labels[-len(rs) :], rs):
        d, l, life, snd, cred, room, idle, tail = r["kvr"]
        print(
            f"{core} d{d} l{l} {lab:5s} life {us(life):5.0f} send {us(snd):4.0f} cred {us(cred):4.0f} room {us(room):3.0f} "
            f"idle {us(idle):4.0f} (tail {us(tail):4.0f})"
        )
        n = int(us(life) // 25) + 1
        print("   idle/25us: " + " ".join(f"{us(x):2.0f}" for x in r["kvi"][:n]))
        print("   cred/25us: " + " ".join(f"{us(x):2.0f}" for x in r["kvq"][:n]))
        print(
            "   class: n first last waited  "
            + " | ".join(
                f"c{c} {v[0]} {us(v[1]):.0f}-{us(v[2]):.0f} w{us(v[3]):.0f}"
                for c, v in sorted(r["kvs"].items())
                if v[0]
            )
        )

if len(sys.argv) > 3:  # summary: per port and label, idle in the first / middle / last windows (us)
    head_b, tail_b = 4, 8  # first 100 us, last 200 us
    print("\nport  label  life  idle: ramp(0-100) mid tail(last 200)  cred  | idle ended by class c0..c7 (us)")
    for core in sorted(runs, key=lambda c: (runs[c][0]["kvr"][0], runs[c][0]["kvr"][1])):
        rs = runs[core][-len(labels) :]
        agg = collections.defaultdict(lambda: [0.0] * 14)
        for lab, r in zip(labels[-len(rs) :], rs):
            n = int(us(r["kvr"][2]) // 25) + 1
            ib = [us(x) for x in r["kvi"][:n]]
            a = agg[lab]
            vals = [
                us(r["kvr"][2]),
                sum(ib[:head_b]),
                sum(ib[head_b : n - tail_b]),
                sum(ib[n - tail_b :]),
                us(r["kvr"][4]),
            ]
            vals += [us(r["kvs"].get(c, [0, 0, 0, 0])[3]) for c in range(8)] + [1]
            for i, v in enumerate(vals):
                a[i] += v
        d, l = runs[core][0]["kvr"][:2]
        for lab, a in agg.items():
            k = a[13]
            print(
                f"d{d}l{l} {lab:5s} {a[0]/k:5.0f}  {a[1]/k:4.0f} {a[2]/k:4.0f} {a[3]/k:4.0f}   {a[4]/k:4.0f}  | "
                + " ".join(f"{a[5+c]/k:3.0f}" for c in range(8))
            )
