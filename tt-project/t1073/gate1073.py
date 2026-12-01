#!/usr/bin/env python3
"""Task 1073/1074: the width look's gate (RULE.txt, WIDTH LOOK) and the widths per row.  gate1073.py LOOK.json"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SM = "/home/smarton/fasth3/private/fine-noise/size-matched"


def main(lookf):
    look = json.load(open(lookf))
    rows = json.load(open(f"{HERE}/rows.json"))
    ref = json.load(open(f"{SM}/widths.json"))
    w = {r["id"]: (look[r["id"]]["r"] - look[r["id"]]["l"]) if look.get(r["id"]) and None not in (look[r["id"]]["l"], look[r["id"]]["r"]) else None for r in rows}
    ok, got = True, {"ours": [], "chili": []}
    for r in rows:
        name = r["control"] or (r["tag"] if r["klass"] == "gate-chili" else None)
        if not name:
            continue
        v, want = w[r["id"]], ref[name]
        within = v is not None and abs(v / want - 1) <= 0.10
        ok &= within
        got["chili" if r["klass"] == "gate-chili" else "ours"].append(v)
        print(f"gate {name:18s} {r['id']}  read {v}  on record {want}  ratio {v / want:.2f}  {'ok' if within else 'OUT'}")
    ratio = st.median(got["chili"]) / st.median(got["ours"])
    rok = abs(ratio / 1.41 - 1) <= 0.10
    print(f"gate Chili's four / control's four: {ratio:.2f} (on record 1.41) {'ok' if rok else 'OUT'}")
    print("GATE", "PASS" if ok and rok else "FAIL")
    return w, ok and rok


if __name__ == "__main__":
    main(sys.argv[1])
