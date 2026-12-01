"""pfdec's D-local state dump (state/pfrate_to_pfdec_dlocal_dump.md) -> a ZcState-like object for zc_diff; per-layer halo comparison against a P record.
    python -m pf_two_node.dlocal_load <dlocal_dir> <p_records_dir> <p_rid>"""
import glob
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np


def load(d):
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    st = SimpleNamespace(n_tokens=int(meta.get("n", 0)), ship_from=0, k0=0, halo={}, ring={}, keys={}, key_row0={}, taps={}, halo_m={}, head_x=None, pages=np.zeros((0, 1, 512), np.uint8))
    for f in glob.glob(os.path.join(d, "halo_L*.npy")):
        st.halo[int(re.findall(r"halo_L(\d+)", f)[0])] = np.load(f)
    for f in glob.glob(os.path.join(d, "ring_L*.npy")):
        st.ring[int(re.findall(r"ring_L(\d+)", f)[0])] = np.load(f)
    for f in sorted(glob.glob(os.path.join(d, "keys_L*_c*.npy"))):
        L, c = map(int, re.findall(r"keys_L(\d+)_c(\d+)", f)[0])
        st.keys.setdefault(L, {})[c] = np.load(f)
    st.keys = {L: [cs[c] for c in sorted(cs)] for L, cs in st.keys.items()}
    if os.path.exists(os.path.join(d, "pages.npy")):
        st.pages = np.load(os.path.join(d, "pages.npy"))
    if os.path.exists(os.path.join(d, "head_x.npy")):
        st.head_x = np.load(os.path.join(d, "head_x.npy"))
    return st, meta


def main():
    from pf_two_node import zc_diff as ZD
    from pf_two_node import zc_replay as ZR

    dl, meta = load(sys.argv[1])
    p = ZR.load(sys.argv[2], int(sys.argv[3]))[0]
    out = ZD.diff(p, dl)
    print(json.dumps({"meta": meta, "p_vs_dlocal": out}, indent=1, default=str))
    # per-layer halo: first layer that differs, and the relative error growth
    for L in sorted(set(p.halo) & set(dl.halo)):
        x, y = ZD._bf16(p.halo[L]), ZD._bf16(dl.halo[L])
        rel = float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30))
        cos = float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        print(f"L{L:2d} halo: rel err {rel:.4f} cos {cos:.5f} max|d| {float(np.abs(x - y).max()):.4g}")


if __name__ == "__main__":
    main()
