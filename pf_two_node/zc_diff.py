"""Compare two P_ZC record streams of the SAME prompt (e.g. two P trees, or the halo split on / off): field by field, bit-exact first, else how far apart.
    python -m pf_two_node.zc_diff <dirA> <ridA> <dirB> <ridB> [--d-tree T]
pages (fp8): differing bytes + the first differing position (page * page_tokens); keys / halo / ring / taps / head: differing elements, max |diff| as float, per layer."""
import sys

import numpy as np


def _bf16(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def diff(a, b, page_tokens=128):
    out = {}
    pa, pb = np.asarray(a.pages), np.asarray(b.pages)
    k0 = max(int(a.k0), int(b.k0))  # (logical page index: align delta and full states)
    k1 = min(int(a.k0) + pa.shape[0], int(b.k0) + pb.shape[0])
    xa, xb = pa[k0 - int(a.k0) : k1 - int(a.k0)], pb[k0 - int(b.k0) : k1 - int(b.k0)]
    d = (xa != xb).reshape(max(k1 - k0, 0), -1).any(axis=1) if k1 > k0 else np.zeros(0, bool)
    out["pages"] = dict(pages=(k0, k1), differ=int(d.sum()), first_pos=(k0 + int(np.argmax(d))) * page_tokens if d.any() else None)
    for name in ("halo", "halo_m", "taps"):
        da, db = getattr(a, name, {}) or {}, getattr(b, name, {}) or {}
        per = {}
        for L in sorted(set(da) & set(db)):
            x, y = _bf16(da[L]), _bf16(db[L])
            if x.shape != y.shape:
                per[L] = "shape"
                continue
            nd = int((x != y).sum())
            if nd:
                per[L] = (nd, float(np.nanmax(np.abs(x - y))))
        out[name] = dict(layers=len(set(da) & set(db)), differ=per)
    rr = {}
    for L in sorted(set(a.ring) & set(b.ring)):
        nd = int((np.asarray(a.ring[L]) != np.asarray(b.ring[L])).sum())
        if nd:
            rr[L] = nd
    out["ring"] = rr
    kd = {}
    for L in sorted(set(a.keys) & set(b.keys)):
        nd = sum(int((np.asarray(x) != np.asarray(y)).sum()) for x, y in zip(a.keys[L], b.keys[L]) if np.asarray(x).shape == np.asarray(y).shape)
        if nd:
            kd[L] = nd
    out["keys"] = kd
    for name in ("head_x",):
        x, y = getattr(a, name, None), getattr(b, name, None)
        if x is not None and y is not None:
            x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
            c = float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
            out[name] = dict(equal=bool(np.array_equal(x, y)), max_abs=float(np.abs(x - y).max()), cos=c)
    return out


def main():
    from pf_two_node import zc_replay as ZR

    a_ = sys.argv
    dt = a_[a_.index("--d-tree") + 1] if "--d-tree" in a_ else "/mnt/tt-data/ssinghal/wt/two_node_full"
    A = ZR.load(a_[1], int(a_[2]), dt)[0]
    B = ZR.load(a_[3], int(a_[4]), dt)[0]
    import json

    print(json.dumps(diff(A, B), indent=1, default=str))


if __name__ == "__main__":
    main()
