#!/usr/bin/env python3
"""mktf1678.py: the folder of a "same input" continuation for task 1678, made on yyz2-c31u02.

The per-block table (blk1678.txt) compares two free runs: each device block already gets an input that differs from
the reference's, so it cannot tell a block that errs from one that carries an earlier difference on. This script
prepares the check that can: the authors' code (CPU, fp32: ref1678.py) goes on after block K from the DEVICE's own
whole tensor F<K> of arm S instead of its own. Its B<K+1>.. are then what the authors' blocks give for the input the
device's blocks had, and cmptf1678.py reads the device's blocks against them.

  mktf1678.py --ref <ref> --dev <device samples of arm S> --devf <folder with the device's F<K>.npy> --out <tfK> --block K

It writes <out>/F<K>.npy (the device's bf16 rows as fp32, the reference's row order, real rows only), links the
reference's E, B00..B<K>, R and earlier F files (ref1678.py's resume needs them; it replaces files by rename, so a link
is never written through) and a state.json that says "block K is the last kept". Nothing in <ref> is written.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmpblk1678 as c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--devf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--block", type=int, required=True)
a = ap.parse_args()
ref, dev, devf, out, k = Path(a.ref).resolve(), Path(a.dev), Path(a.devf), Path(a.out), a.block
if k not in c.KEPT or k >= c.NBLOCKS - 1:
    raise SystemExit(f"block {k} is not one whose whole tensor is kept before the last block: {c.KEPT}")
name = f"F{k:02d}"
n, pools, _, lay = c.ref_layout(ref)
dev_of, how = c.dev_rows(ref, dev, n)
print(f"mktf1678: reference {lay}; device rows: {how}")
if "WARNING" in how:
    raise SystemExit("the device's rows cannot be paired with the reference's: stopped")
f = np.load(devf / f"{name}.npy", mmap_mode="r", allow_pickle=False)
f = f.reshape(-1, f.shape[-1])
r = np.load(ref / f"{name}.npy", mmap_mode="r", allow_pickle=False)
r = r.reshape(-1, r.shape[-1])
if f.dtype not in (np.int16, np.uint16) or f.shape[1] != r.shape[1] or f.shape[0] < n or r.shape[0] != n:
    raise SystemExit(f"shapes: device {f.dtype} {f.shape}, reference {r.dtype} {r.shape}, {n} rows: not as expected")
x = c.real(np.asarray(f[dev_of]))
if x.dtype != np.float32 or x.shape != r.shape or not np.isfinite(x).all():
    raise SystemExit(f"the device's {name} as fp32 is {x.dtype} {x.shape} or holds a value that is not finite")
# two checks that this is block K's output in the reference's row order: (1) its channel sample is, bit for bit, the
# device's own B<K> sample; (2) against the reference's F<K> it reads what the table read (every 16th row, 12-42)
ch = slice(0, 1344, 4)
b = np.load(dev / f"B{k:02d}.npy", mmap_mode="r", allow_pickle=False)
b = c.real(np.asarray(b.reshape(-1, b.shape[-1])[dev_of]))
same = b.shape == x[:, ch].shape and bool(np.array_equal(b, x[:, ch]))
rows = pools[c.DECIDES]
rows = rows[rows % c.STRIDE == 0]
m = c.measure(np.asarray(r[rows]), x[rows])
whole = c.measure(np.asarray(r[::7]), x[::7])
print(f"mktf1678: device {name} {f.shape} -> fp32 {x.shape}; channel sample equal to the device's B{k:02d}: {same}; "
      f"against the reference's {name}: PCC {m['pcc']:.4f} in frames {c.DECIDES} (every {c.STRIDE}th row, all "
      f"channels), {whole['pcc']:.4f} on every 7th row of the stream, rms {whole['rms_dev']:.4f} / {whole['rms_ref']:.4f}")
if not same:
    raise SystemExit(f"the device's {name} is not the tensor its B{k:02d} sample was cut from: stopped")
if m["pcc"] is None or m["pcc"] < 0.9:
    raise SystemExit(f"the device's {name} reads {m['pcc']} against the reference's: not the same point: stopped")
out.mkdir(parents=True, exist_ok=True)
tmp = out / f".{name}.tmp"
with open(tmp, "wb") as fh:
    np.save(fh, x, allow_pickle=False)
os.replace(tmp, out / f"{name}.npy")
links = (["E"] + [f"B{j:02d}" for j in range(k + 1)] + [f"R{j:02d}" for j in c.KEPT if j <= k]
         + [f"F{j:02d}" for j in c.KEPT if j < k])
for item in links:
    src, dst = ref / f"{item}.npy", out / f"{item}.npy"
    if not src.exists():
        raise SystemExit(f"the reference has no {item}.npy")
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)
state = json.loads((ref / "state.json").read_text())
if "key" not in state:
    raise SystemExit("the reference's state.json has no key")
state["last_block"] = k
state["seconds"] = {j: s for j, s in state.get("seconds", {}).items() if int(j) <= k}
state["note"] = f"task 1678: F{k:02d}.npy here is the DEVICE's (arm S), put by mktf1678.py; B00..B{k:02d} are the reference's"
(out / ".state.tmp").write_text(json.dumps(state))
os.replace(out / ".state.tmp", out / "state.json")
(out / "mktf.json").write_text(json.dumps(dict(block=k, rows=n, mapping=how, sample_equal=same, pcc_12_42=m["pcc"],
                                               pcc_stream=whole["pcc"], rms_dev=whole["rms_dev"],
                                               rms_ref=whole["rms_ref"])))
print(f"mktf1678: {out} is ready: ref1678.py --must-resume {k} goes on after block {k} from the device's tensor")
