"""t997: apply the key to the blind marks of the 20-seed extension (blind20.py's pictures).

Reads <data>/m025/post/blind-marks-r<reader>-<cell>-<part>.json (one mark per pair: worse A, B or neither) and
blind-key.json, writes blind-tally.txt and blind-tally.json beside them: per cell and reader d (pairs where the default
is worse), e (dense worse), the marked pairs with their notes, and the pairs with seams marked.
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


main()
