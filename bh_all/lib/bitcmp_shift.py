# bitcmp_shift.py <main_dir> <branch_dir>: bit-exact diff of bits_shift.py outputs (copied from shift/ab/compare.py).
import sys
from pathlib import Path
import torch
a, b = Path(sys.argv[1]), Path(sys.argv[2])
ok, n_cases, n_words, n_rej = True, 0, 0, 0
for fa in sorted(a.glob("*.pt")):
    fb = b / fa.name
    if not fb.exists():
        print(f"{fa.stem}: missing on branch"); ok = False; continue
    da, db = torch.load(fa), torch.load(fb)
    if da["dtype"] == "rejected" or db["dtype"] == "rejected":
        same = da["dtype"] == db["dtype"] and da.get("error") == db.get("error")
        n_rej += 1
        if not same:
            ok = False
            print(f"{fa.stem}: rejection differs: {da.get('error')} | {db.get('error')}")
        continue
    diff = int((da["bits"] != db["bits"]).sum()) if da["bits"].shape == db["bits"].shape else -1
    n_cases += 1; n_words += da["bits"].numel()
    if diff != 0 or da["dtype"] != db["dtype"]:
        ok = False
        print(f"{fa.stem}: differing={diff} dtype {da['dtype']} vs {db['dtype']}")
missing = [f.name for f in b.glob("*.pt") if not (a / f.name).exists()]
if missing: ok = False; print("missing on main:", missing)
print(f"cases={n_cases} words={n_words} rejected_on_both={n_rej}")
if n_cases == 0: ok = False; print("no outputs")
print("BIT-EXACT" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
