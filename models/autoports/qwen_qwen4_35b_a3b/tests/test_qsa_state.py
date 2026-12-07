# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA decode on a real decode state: the stage on the caches of a generator state dump vs the torch oracle on the SAME
caches and the same x, per QSA layer and chip (selection set, output row, the new cache rows).

The dump (tests/test_generator_accuracy.py --dump-at P --dump-state PREFIX -> PREFIX_long.pt) holds the state after
tokens 0 .. P - 1, i.e. before the step feeding token P: dump["qsa"][L][key] = per-chip copies of the stage's tensors
(kv, kc, tail, bt, pos, rope, cst, ...). The stage input x of that step is not persistent state: the step's q / k /
v / gate / indexer rows come from --seeds random x rows (the q / k / indexer rows are RMS-normalized, so their scale
does not matter); the caches, positions, block table and constants are the real ones.

  python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_qsa_state --state DUMP.pt [--layers 3 7] [--grid 8 3]
"""
import argparse
import os
import sys

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_qsa import check_sel, metrics
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import (
    BLOCK_TOK,
    PAGES_PER_BLOCK,
    QsaStage,
    const_tiles,
    unpage_selection,
)

CACHE_DIR = "/home/ubuntu/bringup/cache/qwen4_weights_v1"


def layer_weights(L):
    p = os.path.join(CACHE_DIR, f"layer_{L:02d}", "small.pt")
    n = torch.load(p)["qsa"]
    return R.Weights(n["q_norm"], n["k_norm"], n["iq_norm"], n["ik_norm"])


def unpage(kv, kc, tail, bt_row, u, n):
    """device layouts of one chip -> slot u's oracle UserCache with n cached tokens"""
    tok = torch.arange(n)
    page = bt_row[tok // BLOCK_TOK].long() * PAGES_PER_BLOCK + (tok % BLOCK_TOK) // 4
    kvr = kv.float().reshape(-1, 4, 512)[page, tok % 4]
    cg = n // R.GROUP
    g = torch.arange(cg)
    kcr = kc.float()[bt_row[g // 32].long() * 32 + g % 32]
    return R.UserCache(kvr, kcr, tail.float().reshape(32, 4, 128)[u].clone(), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="generator state dump (.pt)")
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--chips", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--seeds", type=int, default=2, help="random x rows per layer and chip")
    ap.add_argument("--grid", type=int, nargs=2, default=[8, 8], help="QSA cores (8 3 ~ the layer's 23)")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--sel-tol", type=float, default=2e-3)
    args = ap.parse_args()
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import KERNEL_CONFIG_KB, worker_l1_size

    d = torch.load(args.state, map_location="cpu", weights_only=False, mmap=True)
    layers = args.layers or sorted(d["qsa"].keys())
    # tokens cached = the last decode step's position + 1 (the dumped pos tensor); this step feeds position n
    n = int(d["qsa"][layers[0]]["pos"][0][0, args.slot]) + 1
    print(f"state {args.state}: slot {args.slot}, {n} tokens cached (step at position {n}; text length "
          f"{d['positions']}), layers {layers}")  # fmt: skip
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=worker_l1_size(KERNEL_CONFIG_KB))
    ok = True
    u = args.slot
    try:
        for L in layers:
            q = d["qsa"][L]
            w = layer_weights(L)
            for c in args.chips:
                kv, kc, tail, bt = q["kv"][c], q["kc"][c], q["tail"][c], q["bt"][c].to(torch.int32)
                if not torch.equal(q["cst"][c].float(), const_tiles(w).float()):
                    print(f"   L{L} chip {c}: the dumped constants differ from small.pt's norms (using the dump's)")
                num_blocks = kv.shape[0] // PAGES_PER_BLOCK
                max_pos = q["rope"][c].shape[0]
                grid = tuple(args.grid)
                st = QsaStage(mesh, num_blocks=num_blocks, max_blocks=bt.shape[1], max_pos=max_pos, grid=grid,
                              B=min(32, grid[0] * grid[1]))  # fmt: skip
                pos = torch.full((1, 32), -1, dtype=torch.int32)
                pos[0, u] = n
                for s in range(args.seeds):
                    x = torch.zeros(32, R.XW)
                    x[u] = R.make_inputs(1, 1000 * L + 10 * c + s)[0]
                    t = st.alloc(w, kv=[kv], kc=[kc], tail=[tail], bt=[bt], pos=[pos], x=[x], debug_sel=True)
                    st.write(t, "cst", [q["cst"][c]])
                    st.run(t)
                    ttnn.synchronize_device(mesh)
                    o_dev = st.read(t, "out")[0].float()[u]
                    seld = st.read(t, "sel")[0].reshape(32, 512).to(torch.int64)[u] & 0xFFFFFFFF
                    kv_d = st.read(t, "kv")[0]
                    uc = unpage(kv, kc, tail, bt[u], u, n)
                    o_ref, ex = R.decode_step(x[u : u + 1], [uc], w)
                    err, pcc, gain, mx = metrics(o_dev, o_ref[0])
                    note = ""
                    e = ex[0]
                    if (e["pos"] + 1) // 4 > R.TOPK_G:
                        m, good, gap = check_sel(seld, bt[u], e, args.sel_tol)
                        note = f" sel mismatches {m} (worst |s-thr| {gap:.3g}){'' if good else ' SEL FAIL'}"
                        if m and good:  # near-ties only: the output against the device's own selection
                            uc2 = unpage(kv, kc, tail, bt[u], u, n)
                            o2, _ = R.decode_step(x[u : u + 1], [uc2], w, sel_override=[unpage_selection(seld, bt[u])])
                            err, pcc, gain, mx = metrics(o_dev, o2[0])
                            note += " (out vs the device selection)"
                        ok &= good
                    # the new KV row (position n)
                    pg = int(bt[u, n // BLOCK_TOK]) * PAGES_PER_BLOCK + (n % BLOCK_TOK) // 4
                    krow = kv_d.float().reshape(-1, 4, 512)[pg, n % 4]
                    kerr = (krow - uc.kv[n]).abs().max().item()
                    good = pcc >= 0.999 and abs(gain - 1) < 0.01 and kerr < 0.02
                    ok &= good
                    print(f"L{L} chip {c} seed {s} pos {n}: out max|err| {err:.3g} (max|ref| {mx:.3g}) pcc {pcc:.6f} "
                          f"gain {gain:.5f}; new kv row max|err| {kerr:.3g}{note} {'ok' if good else 'FAIL'}")  # fmt: skip
                    for k in list(t):
                        ttnn.deallocate(t[k])
    finally:
        ttnn.close_mesh_device(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
