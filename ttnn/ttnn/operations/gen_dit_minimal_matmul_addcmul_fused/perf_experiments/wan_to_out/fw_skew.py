"""Host-only: per-core FW start / end skew (BRISC-FW zone) from a profile_log_device.csv, in us relative to the earliest start."""
import csv, sys

st, en = {}, {}
with open(sys.argv[1]) as f:
    next(f)
    rd = csv.reader(f)
    next(rd)
    for r in rd:
        if len(r) < 12:
            continue
        if r[10].strip().endswith("-FW"):
            k = (r[1].strip(), r[2].strip(), r[3].strip())
            t = int(r[5])
            (st if r[11].strip() == "ZONE_START" else en)[k] = t
t0 = min(st.values())
t1 = max(en.values())
s = sorted((v - t0) / 1350 for v in st.values())
e = sorted((v - t0) / 1350 for v in en.values())
print(
    f"start skew: min={s[0]:.1f} p50={s[len(s)//2]:.1f} max={s[-1]:.1f}; end: min={e[0]:.1f} p50={e[len(e)//2]:.1f} max={e[-1]:.1f} us"
)
