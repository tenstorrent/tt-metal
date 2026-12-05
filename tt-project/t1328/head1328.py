#!/usr/bin/env python3
"""Task 1328 step B: read task 1324's stream-pair rows (read only) and print its part-4 head row per seed.

  head1328.py [<task 1324 result folder>]

The verdict that decides is task 1324's own (its table and notes, RULE-RATE.txt part 4). This reader only
re-counts that rule from the per-clip row files, so the two can be set side by side: per seed the 3+1 arm is
WORSE when T(arm) - T(served) > 1.0 px (48 px search, export reading), BETTER when < -1.0 px; MISS when
WORSE - BETTER >= 3 or when 3+1 ducks (D >= 3 px) on 3 seeds or more than as served does; fewer than 10
seeds = OPEN; a different verdict on the lossless reading = OPEN (A6).
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/private/head-dip-rate")
ARMS = {"f4-eu": "served, one pass 4 Euler", "f3r1-2e": "3+1 Euler", "f3r1-2p": "3+1 LCM"}


def load():
    rows = {}
    for f in sorted((ROOT / "rows").glob("srv-ex4fl-10-*.json")):
        r = json.loads(f.read_text())
        arm, seed = r["name"][len("srv-ex4fl-10-"):].rsplit("-s", 1)
        rows.setdefault(arm, {})[int(seed)] = r
    return rows


def verdict(rows, arm, reading):
    base = rows.get("f4-eu", {})
    seeds = sorted(set(base) & set(rows.get(arm, {})))
    worse = better = duck_a = duck_s = miss1316 = 0
    diffs = []
    for s in seeds:
        a, b = rows[arm][s][reading]["r48"], base[s][reading]["r48"]
        d = a["T"] - b["T"]
        diffs.append(d)
        worse += d > 1.0
        better += d < -1.0
        duck_a += a["D"] >= 3
        duck_s += b["D"] >= 3
        miss1316 += d > 1.0 or (abs(a["pulse"]) >= 3.0 and abs(a["pulse"]) > abs(b["pulse"]))
    if len(seeds) < 10:
        v = "OPEN (%d of 10 seeds)" % len(seeds)
    elif worse - better >= 3 or duck_a - duck_s >= 3:
        v = "MISS"
    elif worse - better == 2 or duck_a - duck_s == 2:
        v = "PASS (narrow)"
    else:
        v = "PASS"
    return {"seeds": seeds, "worse": worse, "better": better, "ducks_arm": duck_a, "ducks_served": duck_s,
            "median_dT": round(statistics.median(diffs), 2) if diffs else None, "miss_1316_reading": miss1316,
            "verdict": v}


def main():
    rows = load()
    base = rows.get("f4-eu", {})
    for arm in ("f3r1-2e", "f3r1-2p"):
        if arm not in rows:
            continue
        print(f"{ARMS[arm]} against {ARMS['f4-eu']}, same noise (export reading, 48 px search; lossless beside)")
        print("  seed   served T / D / pulse      arm T / D / pulse        T diff   seed reads   arm render s  served render s")
        for s in sorted(rows[arm]):
            a = rows[arm][s]
            ae = a["export"]["r48"]
            if s in base:
                be = base[s]["export"]["r48"]
                d = ae["T"] - be["T"]
                read = "WORSE" if d > 1.0 else "BETTER" if d < -1.0 else "SAME"
                duck = ("  arm ducks" if ae["D"] >= 3 else "") + ("  served ducks" if be["D"] >= 3 else "")
                print(f"  {s}    {be['T']:5.1f} / {be['D']:2.0f} / {be['pulse']:5.1f}       {ae['T']:5.1f} / {ae['D']:2.0f} / "
                      f"{ae['pulse']:5.1f}      {d:+6.1f}   {read:6s}{duck:26s} {a['seconds']['render_s']:6.2f}   "
                      f"{base[s]['seconds']['render_s']:6.2f}")
            else:
                print(f"  {s}    (no served row yet)        {ae['T']:5.1f} / {ae['D']:2.0f} / {ae['pulse']:5.1f}")
        for reading in ("export", "lossless"):
            v = verdict(rows, arm, reading)
            print(f"  {reading}: WORSE {v['worse']}, BETTER {v['better']}, ducks arm {v['ducks_arm']} / served "
                  f"{v['ducks_served']}, median T diff {v['median_dT']}, task 1316's reading misses on "
                  f"{v['miss_1316_reading']} seeds -> {v['verdict']}")
        print()


if __name__ == "__main__":
    main()
