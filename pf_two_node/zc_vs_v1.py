"""Device check of a P_ZC state against D's OWN v1 conversion of the same device state.

Inputs: a ZC record set and a v1 record set (fake D FAKE_D_SAVE dirs) of the same prompt, where the v1 request read the state the ZC request computed (P 'same'
kind on the resident slot), or recomputed it the same way (cold, same plan). Both are parsed by D's code (pf2X's tree):
- ZC: zc_replay.load -> ZcAssembler -> ZcState (pages fp8, key slab columns, halo, ring);
- v1: two_node_state.Assembler -> RequestState -> D's conversion as in today's restore: halo = window_to_halo(window, cap), key slab = keys_to_slab_cols(unpack_row192),
  pages = D's fp8 conversion (row_scatter.cpp port) of comp in D's page layout, ring = ring_writes(window, cap, cap, ring_rows).
Layers whose v1 window is not valid (window_valid_layers) have no v1 reference for halo / ring.

    python -m pf_two_node.zc_vs_v1 <zc_dir> <zc_rid> <v1_dir> <v1_rid> [--d-tree /mnt/tt-data/ssinghal/wt/two_node_full]"""
import json
import os
import sys

import numpy as np


def compare(zc_dir, zc_rid, v1_dir, v1_rid, d_tree="/mnt/tt-data/ssinghal/wt/two_node_full"):
    sys.path.insert(0, d_tree)
    import torch

    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_state as TN
    from pf_two_node import zc_emit as Z
    from pf_two_node import zc_replay as ZR

    geom = json.load(open(os.path.join(zc_dir, "geometry.json")))
    cols, ring_rows, pt = int(geom["key_cols"]), int(geom["ring_rows"]), int(geom.get("page_tokens", 128))
    st_z, ids_z, bz, _ez = ZR.load(zc_dir, zc_rid, d_tree)
    ids_v = np.load(os.path.join(v1_dir, f"ids_{v1_rid}.npy")).astype(np.int64)
    A = begin = None
    for t, _r, p in ZR.frames(os.path.join(v1_dir, f"req_{v1_rid}.frames")):
        if t == ZR.T_REQ_BEGIN:
            begin = json.loads(bytes(p))
            A = TN.Assembler(int(begin["cap"]), range(40), tuple(begin["window_valid_layers"]), ship_from=int(begin.get("ship_from") or 0))
        elif t == ZR.T_REC:
            A.add(TN.unpack_rec(p))
    st_v = A.state(ids=torch.as_tensor(ids_v))
    cap = int(st_v.cap)
    out = {"zc_n": int(st_z.n_tokens), "v1_cap": cap, "ids_equal": bool(np.array_equal(np.asarray(ids_z)[:cap], ids_v[:cap])), "ship_from": (int(st_z.ship_from), int(st_v.ship_from))}
    assert int(st_z.n_tokens) == cap and st_z.ship_from == 0 and st_v.ship_from == 0, out

    def bits(t):
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)

    def fdiff(a, b):  # (count of different bf16 values, max abs diff as float)
        a16, b16 = np.asarray(a, np.uint16), np.asarray(b, np.uint16)
        nd = int((a16 != b16).sum())
        if not nd:
            return 0, 0.0
        fa = torch.from_numpy(a16.view(np.int16).copy()).view(torch.bfloat16).float()
        fb = torch.from_numpy(b16.view(np.int16).copy()).view(torch.bfloat16).float()
        return nd, float((fa - fb).abs().max())

    # pages: D's fp8 conversion of v1 comp, laid out in D's pages
    pages_ref = {L: Z.bf16_to_e4m3_np(bits(st_v.comp[L])) for L in Z.ZcExporter.RATIO}
    k0, blocks = Z.page_blocks(pages_ref, cap, 0, page_tokens=pt)
    out["pages"] = dict(k0=(int(st_z.k0), int(k0)), shape=(tuple(np.asarray(st_z.pages).shape), tuple(blocks.shape)), bytes_diff=int((np.asarray(st_z.pages) != blocks).sum()) if np.asarray(st_z.pages).shape == blocks.shape else -1)
    # key slab columns
    kd = {}
    for L, u8 in st_v.keys.items():
        ref = TN.keys_to_slab_cols(TN.unpack_row192(u8).to(torch.bfloat16), cols)
        nd = mx = 0
        for c in range(cols):
            got = np.asarray(st_z.keys[L][c])
            want = bits(ref[c].reshape(-1, 128))[: got.shape[0]]
            d_, m_ = fdiff(got, want) if got.shape == want.shape else (-1, float("nan"))
            nd, mx = nd + d_, max(mx, m_)
        kd[L] = (nd, mx)
    out["keys"] = kd
    # halo + ring of the v1-valid layers
    hd, rd = {}, {}
    for L in st_v.window_valid:
        hd[L] = fdiff(np.asarray(st_z.halo[L]), bits(TN.window_to_halo(st_v.window[L], cap)))
        rid_, data = TN.ring_writes(st_v.window[L], cap, cap, ring_rows, 0, 0)
        want = Z.bf16_to_e4m3_np(bits(data))
        got = np.asarray(st_z.ring[L])[rid_.numpy()]
        rd[L] = int((got != want).sum())
    out["halo"] = hd
    out["ring_bytes_diff"] = rd
    out["layers_without_v1_window"] = sorted(set(st_z.halo) - set(st_v.window_valid))
    ok = out["ids_equal"] and out["pages"]["bytes_diff"] == 0 and out["pages"]["k0"][0] == out["pages"]["k0"][1] and all(v[0] == 0 for v in kd.values()) and all(v[0] == 0 for v in hd.values()) and all(v == 0 for v in rd.values())
    return ok, out


def main():
    a = sys.argv
    dt = a[a.index("--d-tree") + 1] if "--d-tree" in a else "/mnt/tt-data/ssinghal/wt/two_node_full"
    ok, out = compare(a[1], int(a[2]), a[3], int(a[4]), dt)
    print(f"ZC_VS_V1 {'EQUAL' if ok else 'DIFF'} zc {a[1]}:{a[2]} v1 {a[3]}:{a[4]}: {out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
