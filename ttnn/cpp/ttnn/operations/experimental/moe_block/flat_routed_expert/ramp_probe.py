"""Per role (gate/up, down, relay), per RISC: kernel start / end times (us from the earliest kernel start) of the last op in
generated/profiler/.logs/profile_log_device.csv. roles.json from ramp_roles.py.
usage: python3 -I ramp_probe.py roles.json"""
import csv, collections, json, statistics as st, sys

F = 1350.0
roles = json.load(open(sys.argv[1]))
role_of = {tuple(c): r for r, cs in roles.items() for c in cs}
rows = [
    r for r in csv.reader(open("generated/profiler/.logs/profile_log_device.csv")) if len(r) > 12 and r[0].isdigit()
]
k = [r for r in rows if r[10].endswith("-KERNEL")]
run = sorted({r[7] for r in k}, key=int)[-1]
ev = collections.defaultdict(dict)  # (core, risc) -> {start, end}
for r in k:
    if r[7] != run:
        continue
    key = ((int(r[1]), int(r[2])), r[3])
    ev[key]["start" if r[11] == "ZONE_START" else "end"] = int(r[5])
t0 = min(v["start"] for v in ev.values() if "start" in v)
print("kernel start / end, us from the earliest kernel start (min / median / max over the role's cores)")
for role in ("relay_cores", "gate_up_cores", "down_cores", "coordinator_cores"):
    for risc in ("NCRISC", "BRISC", "TRISC_1"):
        s = [
            (v["start"] - t0) / F for (c, rk), v in ev.items() if role_of.get(c) == role and rk == risc and "start" in v
        ]
        e = [(v["end"] - t0) / F for (c, rk), v in ev.items() if role_of.get(c) == role and rk == risc and "end" in v]
        if s and e:
            print(
                "%-18s %-8s n=%-3d start %6.1f / %6.1f / %6.1f   end %7.1f / %7.1f / %7.1f"
                % (role, risc, len(s), min(s), st.median(s), max(s), min(e), st.median(e), max(e))
            )

# ---- with x_ramp_probe.patch applied: the first-event markers (ZONE_START times) -------------------------------------
names = ("GU-X0", "GU-W0", "GU-MM0", "GU-H0", "DN-H0", "DN-W0")
mk = [r for r in rows if r[10] in names and r[11] == "ZONE_START" and r[7] == run]
if mk:
    first = collections.defaultdict(dict)  # name -> core -> earliest time over RISCs
    for r in mk:
        if r[3] in ("TRISC_1", "TRISC_2"):  # (only the unpack thread, TRISC_0, really waits on the CBs)
            continue
        c = (int(r[1]), int(r[2]))
        t = int(r[5])
        d = first[r[10]]
        d[c] = min(d.get(c, t), t)
    print("\nfirst-event markers, us from the earliest kernel start (min / median / max over cores)")
    for n in names:
        v = [(t - t0) / F for t in first[n].values()]
        if v:
            print("%-8s n=%-3d %7.1f / %7.1f / %7.1f" % (n, len(v), min(v), st.median(v), max(v)))

# ---- arrival curves on the gate/up cores (the GU-WK / GU-XK markers): k-th weight block / x pass, median over cores ----
curves = {}
for name in ("GU-WK", "GU-XK"):
    per = collections.defaultdict(list)
    for r in rows:
        if r[10] == name and r[11] == "ZONE_START" and r[7] == run:
            per[(int(r[1]), int(r[2]))].append(int(r[5]))
    curves[name] = [[(t - t0) / F for t in sorted(v)] for v in per.values()]
for name, label, step, unit in (
    ("GU-WK", "weight blocks landed (9.2 KB each; 24 a 320-row expert)", 4, "blocks"),
    ("GU-XK", "x passes arrived (24 x blocks = 209 KB each; 1 row tile)", 1, "passes"),
):
    cs = curves[name]
    if not cs:
        continue
    n = min(len(c) for c in cs)
    print("\n%s: median over %d cores, us" % (label, len(cs)))
    print("  " + "  ".join("%d:%.0f" % ((i + 1) * step, st.median(c[i] for c in cs)) for i in range(min(n, 24))))
