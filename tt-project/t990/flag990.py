"""t990: list the pairs to score again in the arm's own mask: the pairs sheet990.py found outside dense's spread, and
every pair of the cells named on the command line, where the row has no own-mask numbers yet.
  flag990.py <name> [cell ...]   writes data/t990/own/<name>.pairs (lines: label dense.mp4 arm.mp4)"""
import glob, json, sys
D = "/home/smarton/fasth3/data/t990"
name, cells = sys.argv[1], tuple(c + "." for c in sys.argv[2:])
rows = {}
for d in ("rows.v1", "rows", "own"):
    for f in sorted(glob.glob(f"{D}/{d}/*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows[r["label"]] = r
t = json.load(open(f"{D}/table.json"))
want = {l for c in t["cells"] for l in (c.get("outside") or [])}
want |= {l for l in rows if l.startswith(cells)} if cells else set()
want = {l for l in want if rows.get(l, {}).get("ratio_own") is None}
out = []
for f in sorted(glob.glob(f"{D}/pairs/*.pairs")):
    for line in open(f):
        if line.split(" ", 1)[0] in want:
            out.append(line if line.endswith("\n") else line + "\n")
open(f"{D}/own/{name}.pairs", "w").writelines(out)
print(len(out), "pairs to score again")
