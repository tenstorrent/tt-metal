"""t1025: apply the key to the blind can marks (can1025.py's pictures), t997/tally20.py's second look alone.

Reads <post>/can-marks-<group>-r<reader>.json (one mark per pair: worse A, B or neither) and can-key.json, writes
can-tally.txt and can-tally.json beside them. Per cell and reader: d (pairs where the default is worse), e (dense
worse); d - e >= 4 fails, <= 1 passes, 2 or 3 fails if a default-worse pair is a label, print, object, face or hand
flaw (PRINT below, or kind object or face) and passes on texture only (NOTES.md, the rule). The stricter reader
stands. Pairs with seams marked are listed: this run opens those itself before the verdict.
Run: python3 -I tt-project/t1025/tally1025.py [post dir]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

POST = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1025/post")
PRINT = re.compile(r"label|print|text|decal|letter|logo", re.I)


def main():
    key = json.loads((POST / "can-key.json").read_text())
    rows = defaultdict(dict)  # (cell, reader) -> pair -> mark
    for f in sorted(POST.glob("can-marks-*-r*.json")):
        reader = re.search(r"-r(\d+)\.json$", f.name).group(1)
        for m in json.loads(f.read_text()):
            cell = m["pair"].rsplit("_s", 1)[0]
            assert m["pair"] in key and m["worse"] in ("A", "B", "neither"), (f.name, m)
            assert m["pair"] not in rows[cell, reader], (f.name, m["pair"])
            rows[cell, reader][m["pair"]] = m
    out, lines = {}, []
    for (cell, reader), marks in sorted(rows.items()):
        worse = {p: key[p][m["worse"]] for p, m in sorted(marks.items()) if m["worse"] != "neither"}
        seams = {p: (m["seams"] if m["seams"] == "both" else key[p][m["seams"]]) for p, m in marks.items() if m.get("seams", "none") != "none"}
        dpairs, epairs = [p for p, a in worse.items() if a == "default"], [p for p, a in worse.items() if a == "dense"]
        gap = len(dpairs) - len(epairs)
        flaw = [p for p in dpairs if marks[p]["kind"] in ("object", "face") or PRINT.search(marks[p]["note"])]
        verdict = "fail" if gap >= 4 or (gap >= 2 and flaw) else "pass"
        why = "d-e >= 4" if gap >= 4 else f"d-e {gap}, by kind: label, print, object, face or hand on {len(flaw)} pair(s)" if gap >= 2 else "d-e <= 1"
        out[f"{cell} r{reader}"] = {"pairs": len(marks), "d": len(dpairs), "e": len(epairs), "default_worse": dpairs, "dense_worse": epairs, "label_print_object": flaw, "seams": seams, "verdict": verdict, "why": why}
        lines.append(f"{cell} reader {reader} ({len(marks)} can pairs): d={len(dpairs)}, e={len(epairs)}, d-e={gap}: {verdict} ({why})")
        for p in dpairs + epairs:
            m = marks[p]
            lines.append(f"  {p}: {worse[p]} worse ({m['kind']}, {'plain' if m.get('plain') else 'side-by-side only'}): {m['note']}")
        for p, arm in seams.items():
            lines.append(f"  {p}: seams marked in {arm}: {marks[p]['note']}")
    for cell in sorted({c for c, _ in rows}):
        v = [out[k]["verdict"] for k in out if k.startswith(cell + " ")]
        lines.append(f"{cell}: {'fail' if 'fail' in v else 'pass'} by the look alone (the stricter reader stands)")
        out[cell] = "fail" if "fail" in v else "pass"
    (POST / "can-tally.json").write_text(json.dumps(out, indent=1))
    (POST / "can-tally.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
