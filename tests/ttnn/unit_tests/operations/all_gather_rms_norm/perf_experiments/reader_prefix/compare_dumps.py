"""Compare two dump dirs of dump_rp.py bit for bit (no device)."""
import sys
from pathlib import Path

import torch

a, b = Path(sys.argv[1]), Path(sys.argv[2])
names = dict(l.split(" ", 1) for l in (a / "index.txt").read_text().splitlines())
bad = 0
for h, n in sorted(names.items(), key=lambda kv: kv[1]):
    if not (b / f"{h}.pt").exists():
        print("MISSING", n.strip()[:150])
        continue
    ta, tb = torch.load(a / f"{h}.pt"), torch.load(b / f"{h}.pt")
    same = all(
        torch.equal(
            x.view(torch.int16) if x.dtype == torch.bfloat16 else x,
            y.view(torch.int16) if y.dtype == torch.bfloat16 else y,
        )
        for x, y in zip(ta, tb)
    )
    bad += not same
    print("IDENTICAL" if same else "DIFF     ", n.strip()[:150])
print("all identical" if bad == 0 else f"{bad} differ")
