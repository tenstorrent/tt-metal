"""Reads the device log of a run with x_loop_probe.patch applied: where the x forwarder's loop spends its time.
usage: python3 -I x_loop_probe.py   (repo root). Cycles are wall-clock ticks (1350 MHz in the log header)."""
import csv, collections, statistics as st

F = 1350.0
rows = [
    r for r in csv.reader(open("generated/profiler/.logs/profile_log_device.csv")) if len(r) > 12 and r[0].isdigit()
]
z = [r for r in rows if r[10].startswith("XL-")]
run = sorted({r[7] for r in z}, key=int)[-1]
d = collections.defaultdict(dict)
for r in z:
    if r[7] == run:
        d[(int(r[1]), int(r[2]))][r[10]] = int(r[6])


def row(c):
    v = d[c]
    n = v["XL-ITERS"]
    return (
        n,
        v["XL-CYC-ALL"] / n / F * 1e3,
        v["XL-CYC-STEP"] / v["XL-CYC-ALL"],
        v["XL-CYC-FWD"] / v["XL-CYC-ALL"],
        v["XL-CYC-STEP-MAX"] / F,
    )


print("cores", len(d))
print("loop iterations a core (median): %d" % st.median(row(c)[0] for c in d))
print("loop period (median over cores): %.0f ns" % st.median(row(c)[1] for c in d))
print(
    "share of loop time in gr.step() (weight reads): median %.0f%%  (min %.0f%%, max %.0f%%)"
    % tuple(100 * x for x in (st.median(row(c)[2] for c in d), min(row(c)[2] for c in d), max(row(c)[2] for c in d)))
)
print("share in the x-forward section: median %.0f%%" % (100 * st.median(row(c)[3] for c in d)))
print(
    "longest single gr.step() call (median over cores): %.2f us, worst %.2f us"
    % (st.median(row(c)[4] for c in d), max(row(c)[4] for c in d))
)
