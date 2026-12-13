# t1768: checks drive1768.py's reader (no device, no ttnn) against task 1659's rows of the same raw frames.
import ast, json, sys
from pathlib import Path
import numpy as np
src = Path(__file__).with_name("drive1768.py").read_text()
tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_read", "_rgb")]
ns = {"np": np, "W": 1344, "H": 768, "B": 16, "G": 219.0 / 255.0}
exec(compile(ast.Module(body=keep, type_ignores=[]), "drive1768", "exec"), ns)
f = np.memmap(sys.argv[1], dtype=np.uint8, mode="r").reshape(-1, 1152, 1344)
r = ns["_read"](f)
w = r["whole"]
print(json.dumps({"n": len(w), "at": {i: w[i] for i in (0, 1, 2, 4, 8, 24, 120, 242)}, "still_share": r["still_share"],
                  "hi0": r["hi"][0], "lo0": r["lo"][0], "rgb": ns["_rgb"](np.asarray(f[0])).shape}))
want = {0: 125.49, 24: 122.05, 120: 120.54, 242: 124.49}
bad = {i: (w[i], v) for i, v in want.items() if abs(w[i] - v) > 0.011}
print("SELFTEST", "ok" if not bad else f"differs {bad}")
