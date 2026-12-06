# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Token-for-token comparison of two ``gsm_pf`` runs (the traced-decode acceptance, B7 H2): ``python tokens_equal.py --own gsm5_pf_tr --base gsm5_pf [--dir DIR]``.

For every batch dump present in BOTH labels: same lane composition (qidx / plen / p), identical token matrix (prompt + generation, every lane), else the first differing
position per lane.  Exit 0 iff at least one batch was compared and every compared batch is identical.  CPU only."""

import argparse
import sys
from pathlib import Path

import torch

DIR = Path("/home/ttuser/ssinghal/qwen4_program/b6/integ/gsm_pf")


def compare(own: str, base: str, d: Path = DIR) -> dict:
    out = dict(batches={}, compared=0, identical=0)
    for f in sorted(d.glob(f"{own}_b*.pt"), key=lambda p: int(p.stem.rsplit("_b", 1)[1])):
        b = int(f.stem.rsplit("_b", 1)[1])
        g = d / f"{base}_b{b}.pt"
        if not g.exists():
            continue
        x, y = torch.load(f, weights_only=False), torch.load(g, weights_only=False)
        same_comp = x["qidx"] == y["qidx"] and x["plen"].tolist() == y["plen"].tolist()
        tx, ty = x["tokens"], y["tokens"]
        if tx.shape != ty.shape:
            res = dict(
                same_composition=same_comp,
                identical=False,
                shape=(tuple(tx.shape), tuple(ty.shape)),
                lanes_identical=0,
                first_diff={},
            )
        else:
            ne = tx != ty
            lanes = ne.any(dim=1)
            res = dict(
                same_composition=same_comp,
                identical=bool(same_comp and not ne.any()),
                lanes_identical=int((~lanes).sum()),
                lanes=int(tx.shape[0]),
                first_diff={int(u): int(ne[u].nonzero()[0]) for u in lanes.nonzero().flatten().tolist()},
                p=(int(x["p"]), int(y["p"])),
            )
        out["batches"][b] = res
        out["compared"] += 1
        out["identical"] += res["identical"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dir", default=str(DIR))
    a = ap.parse_args(argv)
    r = compare(a.own, a.base, Path(a.dir))
    for b, res in r["batches"].items():
        fd = res["first_diff"]
        print(f"batch {b}: identical={res['identical']} lanes_identical={res['lanes_identical']}/{res.get('lanes', '?')} same_composition={res['same_composition']}"
              + (f" first_diff(lane:pos)={dict(list(fd.items())[:8])}" if fd else ""))  # fmt: skip
    ok = r["compared"] > 0 and r["identical"] == r["compared"]
    print(
        f"TOKENS_EQUAL {a.own} vs {a.base}: {r['identical']}/{r['compared']} batches identical -> {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
