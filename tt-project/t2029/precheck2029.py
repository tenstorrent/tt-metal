"""Task 2029: the check before any N-E4 render, with no device and no model.

It takes the arm table and the edge-set functions out of drive2029.py as they stand (no copy of them here), builds
the planned 6 x 49 table of N-E4 and sets it beside the table task 2011 observed for arm N on seed 52: the two may
differ only at compact blocks 2, 3, 45 and 46 of forwards 3-6 (from 1), where N-E4 is dense and N was sparse.
Arms N and NE must still plan what task 2011 observed. Exit 1 on any other difference.
usage: precheck2029.py <drive2029.py> <task 2011's out dir>
"""
import ast
import json
import sys
import types
from pathlib import Path

src = Path(sys.argv[1]).read_text()
want = {"SPARSE", "ARMS", "EDGE_WIDTH"}
body = [n for n in ast.parse(src).body
        if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want)
        or (isinstance(n, ast.FunctionDef) and n.name in ("_edge_blocks", "_expected"))]
ns = {"d": types.SimpleNamespace(FORWARDS=6)}
exec(compile(ast.Module(body=body, type_ignores=[]), sys.argv[1], "exec"), ns)
old = Path(sys.argv[2])
bad = []
for arm in ("N", "NE"):
    rows = [json.loads(x) for x in (old / arm / "results.jsonl").read_text().splitlines()]
    for r in rows:
        if r.get("kind") == "clip" and r.get("accepted") and r["table"] != ns["_expected"](arm, 49):
            bad.append(f"{arm} seed {r['seed']}: the plan no longer equals task 2011's observed table")
n52 = [json.loads(x) for x in (old / "N" / "results.jsonl").read_text().splitlines()]
n52 = [r for r in n52 if r.get("kind") == "clip" and r.get("seed") == 52 and r.get("accepted")][-1]["table"]
plan = ns["_expected"]("NE4", 49)
diff = sorted((f + 1, i) for f in range(6) for i in range(49) if plan[f][i] != n52[f][i])
wanted = sorted((f, i) for f in (3, 4, 5, 6) for i in (2, 3, 45, 46))
if diff != wanted or any(plan[f - 1][i] != "D" for f, i in diff):
    bad.append(f"N-E4 against N differs at {diff}")
print("edge blocks N-E4:", ns["_edge_blocks"](49, "NE4"), "| N:", ns["_edge_blocks"](49, "N"))
for f, row in enumerate(plan, 1):
    print(f"forward {f}: {row}  dense {row.count('D')} sparse {row.count('S')}")
print("differs from task 2011's observed N seed 52 at (forward, block):", diff)
print("FAIL: " + "; ".join(bad) if bad else "OK: the planned N-E4 table is N with blocks 2, 3, 45, 46 dense on forwards 3-6")
sys.exit(1 if bad else 0)
