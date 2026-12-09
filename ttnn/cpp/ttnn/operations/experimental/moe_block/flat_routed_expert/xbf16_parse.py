"""Scratch: probe_acct.hpp markers of the last run in a profile_log_device.csv -> per role (GU / DN) medians over cores, us.
usage: python3 -I xbf16_parse.py csv [csv ...]"""
import csv, collections, statistics as st, sys

for path in sys.argv[1:]:
    with open(path) as f:
        freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = [r for r in csv.DictReader(f, skipinitialspace=True) if r["zone name"][:3] in ("GU-", "DN-")]
    run = max(int(r["run host ID"]) for r in rows)
    v = collections.defaultdict(dict)  # name -> core -> us
    for r in rows:
        if int(r["run host ID"]) == run:
            v[r["zone name"]][(r["core_x"], r["core_y"])] = int(r["data"]) / freq
    out = []
    for role in ("GU", "DN"):
        names = [f"{role}-U-T", f"{role}-U-IN", f"{role}-U-W", f"{role}-U-MM", f"{role}-P-T", f"{role}-P-OUT"]
        med = {n.split("-", 1)[1]: (st.median(v[n].values()) if v[n] else 0) for n in names}
        mx = {n.split("-", 1)[1]: (max(v[n].values()) if v[n] else 0) for n in names}
        out.append(
            f"{role} cores {len(v[names[0]])}: total {med['U-T']:.0f}  in-wait {med['U-IN']:.0f} (max {mx['U-IN']:.0f})  "
            f"w-wait {med['U-W']:.0f} (max {mx['U-W']:.0f})  mm {med['U-MM']:.0f}  out-wait(pack) {med['P-OUT']:.0f} (max {mx['P-OUT']:.0f})"
        )
    print(f"{path}:\n  " + "\n  ".join(out))
