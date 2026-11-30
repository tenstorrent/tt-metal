"""t997: apply the key to the blind marks of the 20-seed extension (blind20.py's pictures).

Reads <data>/m025/post/blind-marks-r<reader>-<cell>-<part>.json (one mark per pair: worse A, B or neither) and
blind-key.json, writes blind-tally.txt and blind-tally.json beside them: per cell and reader d (pairs where the default
is worse), e (dense worse), the marked pairs with their notes, and the pairs with seams marked.
Then the second look (can20.py's pictures; can-marks-r<reader>.json, can-marks-t-r<reader>.json, can-key.json), counted
as NOTES.md "Instrument miss" fixed before its marks: per reader a pair is default-worse if the first mark or the can
mark says so, dense-worse only if a mark says so and none says the default is; d - e >= 4 fails, <= 1 passes, 2 or 3
fails if a default-worse pair is a label, print or object flaw (PRINT below, or kind object) and passes on texture
only. Written to blind-tally2.txt and blind-tally2.json.
Run: python3 -I tt-project/t997/tally20.py [post dir]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

POST = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t979/x20/m025/post")


def main():
    key = json.loads((POST / "blind-key.json").read_text())
    rows = defaultdict(dict)  # (cell, reader) -> pair -> mark
    for f in sorted(POST.glob("blind-marks-r*-*.json")):
        reader = re.match(r"blind-marks-r(\d+)-", f.name).group(1)
        for m in json.loads(f.read_text()):
            cell = m["pair"].rsplit("_s", 1)[0]
            assert m["pair"] in key and m["worse"] in ("A", "B", "neither"), (f.name, m)
            assert m["pair"] not in rows[cell, reader], (f.name, m["pair"])
            rows[cell, reader][m["pair"]] = m
    out, lines = {}, []
    for (cell, reader), marks in sorted(rows.items()):
        worse = {p: key[p][m["worse"]] for p, m in marks.items() if m["worse"] != "neither"}
        seams = {p: (m["seams"] if m["seams"] == "both" else key[p][m["seams"]]) for p, m in marks.items() if m.get("seams", "none") != "none"}
        d, e = sum(v == "default" for v in worse.values()), sum(v == "dense" for v in worse.values())
        out[f"{cell} r{reader}"] = {"pairs": len(marks), "d": d, "e": e, "worse": worse, "seams": seams}
        lines.append(f"{cell} reader {reader}: {len(marks)} pairs, default worse d={d}, dense worse e={e}, d-e={d - e}, seams marked {len(seams)}")
        for p, arm in worse.items():
            m = marks[p]
            lines.append(f"  {p}: {arm} worse ({m['kind']}, {'plain' if m.get('plain') else 'side-by-side only'}): {m['note']}")
        for p, arm in seams.items():
            lines.append(f"  {p}: seams marked in {arm}: {marks[p]['note']}")
    (POST / "blind-tally.json").write_text(json.dumps(out, indent=1))
    (POST / "blind-tally.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    second(rows, key)


PRINT = re.compile(r"label|print|text|decal|letter|logo", re.I)


def second(rows, key):
    ckey = json.loads((POST / "can-key.json").read_text())
    out, lines = {}, []
    for (cell, reader), first in sorted(rows.items()):
        can = {m["pair"]: m for f in sorted(POST.glob(f"can-marks*-r{reader}.json")) for m in json.loads(f.read_text()) if m["pair"].rsplit("_s", 1)[0] == cell}
        assert all(m.get("seams", "none") == "none" for m in can.values()), (cell, reader)
        said = defaultdict(list)  # pair -> [(arm said worse, look, mark)]
        for look, marks, k in (("first", first, key), ("can", can, ckey)):
            for p, m in marks.items():
                if m["worse"] != "neither":
                    said[p].append((k[p][m["worse"]], look, m))
        dpairs = sorted(p for p, v in said.items() if any(a == "default" for a, _, _ in v))
        epairs = sorted(p for p in said if p not in dpairs)
        gap = len(dpairs) - len(epairs)
        flaw = [p for p in dpairs if any(a == "default" and (m["kind"] == "object" or PRINT.search(m["note"])) for a, _, m in said[p])]
        verdict = "fail" if gap >= 4 or (gap >= 2 and flaw) else "pass"
        why = "d-e >= 4" if gap >= 4 else f"d-e {gap}, by kind: label, print or object on {len(flaw)} pair(s)" if gap >= 2 else "d-e <= 1"
        out[f"{cell} r{reader}"] = {"can_pairs": len(can), "d": len(dpairs), "e": len(epairs), "default_worse": dpairs, "dense_worse": epairs, "label_print_object": flaw, "verdict": verdict, "why": why}
        lines.append(f"{cell} reader {reader}, both looks ({len(can)} can pairs): d={len(dpairs)}, e={len(epairs)}, d-e={gap}: {verdict} ({why})")
        for p in dpairs + epairs:
            for a, look, m in said[p]:
                lines.append(f"  {p} [{look}]: {a} worse ({m['kind']}, {'plain' if m.get('plain') else 'side-by-side only'}): {m['note']}")
    for cell in sorted({c for c, _ in rows}):
        v = [out[k]["verdict"] for k in out if k.startswith(cell + " ")]
        lines.append(f"{cell}: {'fail' if 'fail' in v else 'pass'} (the stricter reader stands)")
        out[cell] = "fail" if "fail" in v else "pass"
    (POST / "blind-tally2.json").write_text(json.dumps(out, indent=1))
    (POST / "blind-tally2.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
