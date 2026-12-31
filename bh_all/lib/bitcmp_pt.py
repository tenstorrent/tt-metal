# bitcmp_pt.py <main_dir> <branch_dir>: bit-exact diff of bits_ln.py / bits_sign.py outputs (one .pt per input set).
# Exit 0 only if every output has the same bits and dtype on both sides.
import sys
from pathlib import Path

import torch

a, b = Path(sys.argv[1]), Path(sys.argv[2])
ok, n = True, 0
for fa in sorted(a.glob("*.pt")):
    fb = b / fa.name
    if not fb.exists():
        print(f"{fa.stem}: missing on branch")
        ok = False
        continue
    da, db = torch.load(fa), torch.load(fb)
    diff = int((da["bits"] != db["bits"]).sum()) if da["bits"].shape == db["bits"].shape else -1
    ok &= diff == 0 and da["dtype_out"] == db["dtype_out"]
    n += da["bits"].numel()
    print(f"{fa.stem:16} {da['dtype_in']:22} words={da['bits'].numel():8} differing={diff} ones={int((da['bits'] != 0).sum())}")
missing = [f.name for f in b.glob("*.pt") if not (a / f.name).exists()]
if missing:
    ok = False
    print("missing on main:", missing)
if not any(a.glob("*.pt")):
    ok = False
    print("no outputs on main")
print(f"words={n}")
print("BIT-EXACT" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
