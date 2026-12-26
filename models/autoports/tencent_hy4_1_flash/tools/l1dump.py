# SPDX-License-Identifier: Apache-2.0
"""own state of the 16-user program from L1 while it hangs: python l1dump.py BASE OUT.npz"""
import sys, time, numpy as np
from ttexalens import tt_exalens_init as I, tt_exalens_lib as L
B, out, t0 = int(sys.argv[1]), sys.argv[2], time.time()
ctx = I.init_ttexalens()
R = {"low": (0, 0x2000), "uni": (0x2E000, 0x2E400), "dblk": (0x42000, 0x42800), "lane": (0xA8000, 0xA8800), "vbk": (0xBC000, 0xBD000), "ev": (0x112000, 0x112040), "ucl": (0xB7D00, 0xB8800), "lcnt": (0x95700, 0x95C00), "hub": (0x142400, 0x143800)}
got, bad = {}, []
for d in sorted(ctx.devices):
    for y in range(10):
        for x in range(11):
            for n, (a, b) in R.items():
                try:
                    got[f"{d}_{x}_{y}_{n}"] = np.frombuffer(bytes(L.read_from_device(f"{x},{y}", B + a, d, b - a, ctx)), np.uint32)
                except Exception as e:
                    bad.append((d, x, y, n, repr(e)[:80]))
np.savez(out, base=B, **got)
print(f"DUMP {len(got)} pieces in {time.time() - t0:.1f} s, {len(bad)} failed {bad[:3]}")
