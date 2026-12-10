#!/usr/bin/env python3
"""cmptf1678.py: task 1678's "same input" table. For each folder tfK made by mktf1678.py and continued by ref1678.py
(the authors' code on CPU in fp32, going on after block K from the device's own output of block K), per block k > K
and per pool of latent frames, three PCCs on the channel sample (channels 0:1344:4):

  free    device B<k> against the reference's B<k>        (the per-block table: two free runs)
  forced  device B<k> against tfK's B<k>                  (the device's blocks K+1..k against the authors' blocks,
                                                           both fed the device's output of block K)
  carry   tfK's B<k> against the reference's B<k>         (what the authors' own blocks make of the difference that
                                                           was there after block K)

forced near 1 with carry near free: the device's blocks after K do what the authors' do, and the fall is an earlier
difference carried on and grown by the model itself. forced near free: the device's blocks after K err themselves.
The first block after K (k = K+1) is one device block alone on the same input.

  cmptf1678.py --ref <ref> --dev <device samples of arm S> --tf 36=<tf36> [--tf 24=<tf24>] --out <tf1678.json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmpblk1678 as c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--tf", action="append", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()
ref, dev = Path(a.ref), Path(a.dev)
n, pools, _, lay = c.ref_layout(ref)
names = [p[0] for p in c.POOLS]
pools = {p: pools[p] for p in names}
dev_of, how = c.dev_rows(ref, dev, n)
ln = c.read_json(dev / "meta.json").get("logical_n")
limit = int(np.asarray(ln).reshape(-1)[0]) if ln is not None else np.iinfo(np.int64).max
same, big = np.arange(n, dtype=np.int64), np.iinfo(np.int64).max
res = dict(task=1678, ref=str(ref), dev=str(dev), layout=lay, mapping=how, pools=names, stages={})


def row(p):
    return [None if not p or q not in p else p[q].get("pcc") for q in names]


def cells(v):
    return " ".join(c.fmt(x) for x in v)


print(f"task 1678, same-input table. reference {lay}; device rows: {how}")
print(f"PCC on the channel sample, pools of latent frames {' | '.join(names)}")
for item in a.tf:
    k0, folder = item.split("=", 1)
    k0, tf = int(k0), Path(folder)
    st = dict(dir=str(tf), made=c.read_json(tf / "mktf.json"), blocks={})
    start = row(c.point(ref, dev, f"B{k0:02d}", pools, dev_of, limit))
    st["start_free"] = start
    print(f"\nafter block {k0}: the authors' code goes on from the device's output of block {k0} "
          f"(device against reference there: {cells(start)})")
    print(f"{'blk':4} | {'free: device / reference':24} | {'forced: device / authors on same input':38} | "
          f"{'carry: authors on device input / reference':42}")
    for k in range(k0 + 1, c.NBLOCKS):
        f = tf / f"B{k:02d}.npy"
        if not f.is_file() or f.is_symlink():
            continue
        name = f"B{k:02d}"
        free = row(c.point(ref, dev, name, pools, dev_of, limit))
        forced = row(c.point(tf, dev, name, pools, dev_of, limit))
        carry = row(c.point(ref, tf, name, pools, same, big))
        st["blocks"][f"{k:02d}"] = dict(free=free, forced=forced, carry=carry)
        print(f"{name:4} | {cells(free):24} | {cells(forced):38} | {cells(carry):42}")
    if not st["blocks"]:
        print("  no block of this continuation is kept yet")
    res["stages"][str(k0)] = st
Path(a.out).write_text(json.dumps(res, indent=1))
