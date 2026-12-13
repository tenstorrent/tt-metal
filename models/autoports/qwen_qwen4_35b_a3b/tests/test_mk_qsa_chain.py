# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA stage chain mode (qsa_common.hpp QSA_CHAIN: speculative verify rows; doc/SPEC_DESIGN.md 3c) vs the plain stage
decoding the same tokens one step at a time. Must be BITWISE equal: outputs, kv pages, compressed keys and the
committed tail slots.

U users (contexts ctx + 37 u), chains of CH rows: row u CH + i = position n_u + i, the user's block-table row. Per
round a random number of valid rows v_u in 1..CH (rows past it: pos -1, as the plugin's num_valid_drafts) and a
random accepted count a_u < v_u; the next round starts at n_u + a_u + 1 (the rejected positions get rewritten).
The reference (chain 1, user u in row u) runs v_u single-row steps from the same caches.

Run only through the board lock (QWEN4_KV_FMT=bfp8 for the candidate's KV format: the hand-off path):
  devjob.sh qsa_chain 1200 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_qsa_chain.py
      [--U 1 2] [--CH 4] [--ctx 100 3000] [--rounds 4]
"""

import argparse
import sys

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import KV_BFP8, TAIL_SLOTS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R

BLOCK = 128


def run_case(ttnn, mesh, U, CH, ctx, rounds, seed, tie_frac=0.0, Bc=32, Br=32):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import QsaStage, paged_caches

    if U * CH > Bc or U > Br:
        print(f"U={U} CH={CH}: skipped (chain B {Bc}, reference B {Br})")
        return True
    gen = torch.Generator().manual_seed(seed)
    w = R.Weights.random(seed=5)
    lens = [ctx + 37 * u for u in range(U)]
    max_pos = max(lens) + rounds * CH + 64
    need = (max_pos + 64 + BLOCK - 1) // BLOCK
    max_blocks = (need + 15) // 16 * 16
    num_blocks = U * need + 16
    caches = []
    for L in lens:
        caches.append(R.prefill_user(torch.randn(L, R.HD, generator=gen), torch.randn(L, R.HD, generator=gen),
                                     torch.randn(L, R.IXD, generator=gen), w))  # fmt: skip
    if tie_frac > 0:  # zero compressed keys: their scores are exactly 0 (relu), a tie at the top-512 threshold
        for uc in caches:
            z = torch.rand(uc.kc.shape[0], generator=gen) < tie_frac
            uc.kc[z] = 0
    perm = torch.randperm(num_blocks, generator=gen)
    ubt = [perm[u * need : (u + 1) * need].int() for u in range(U)]
    bt_c = torch.zeros(32, max_blocks, dtype=torch.int32)  # chain: every row of a chain = the user's table
    bt_r = torch.zeros(32, max_blocks, dtype=torch.int32)  # reference: user u in row u
    for u in range(U):
        bt_r[u, :need] = ubt[u]
        for i in range(CH):
            bt_c[u * CH + i, :need] = ubt[u]
    uc_r = [None] * 32
    for u in range(U):
        uc_r[u] = caches[u]
    # same block ids per user and the user's tail in row u on both sides (chain mode: tail row = row / CH)
    kv_r, kc_r, tl_r = paged_caches(uc_r, bt_r, num_blocks)
    kv_c, kc_c, tl_c = kv_r, kc_r, tl_r
    kw = dict(num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos + 8, grid=(8, 8))
    sc = QsaStage(mesh, chain=CH, B=Bc, **kw)
    sr = QsaStage(mesh, B=Br, **kw)
    nd = sc.ndev
    tc = sc.alloc(w, kv=[kv_c] * nd, kc=[kc_c] * nd, tail=[tl_c] * nd, bt=[bt_c] * nd, debug_sel=False)
    tr = sr.alloc(w, kv=[kv_r] * nd, kc=[kc_r] * nd, tail=[tl_r] * nd, bt=[bt_r] * nd, debug_sel=False)
    n = list(lens)
    ok = True
    for rnd in range(rounds):
        v = [int(torch.randint(1, CH + 1, (1,), generator=gen)) for _ in range(U)]
        a = [int(torch.randint(0, v[u], (1,), generator=gen)) for u in range(U)]
        x = R.make_inputs(U * CH, seed=1000 * rnd + seed)  # row u CH + i: the input of position n_u + i
        # chain step
        xd = torch.zeros(32, R.XW)
        xd[: U * CH] = x
        pos = torch.full((1, 32), -1, dtype=torch.int32)
        for u in range(U):
            for i in range(v[u]):
                pos[0, u * CH + i] = n[u] + i
        sc.write(tc, "pos", [pos] * nd)
        sc.write(tc, "x", [xd] * nd)
        sc.run(tc)
        o_c = sc.read(tc, "out")[0].float()
        # reference: v_u single-row steps per user (all users advance together; users done early sit at -1)
        o_r = torch.zeros(32, o_c.shape[1])
        for i in range(max(v)):
            xr = torch.zeros(32, R.XW)
            pr = torch.full((1, 32), -1, dtype=torch.int32)
            for u in range(U):
                if i < v[u]:
                    xr[u] = x[u * CH + i]
                    pr[0, u] = n[u] + i
            sr.write(tr, "pos", [pr] * nd)
            sr.write(tr, "x", [xr] * nd)
            sr.run(tr)
            o = sr.read(tr, "out")[0].float()
            for u in range(U):
                if i < v[u]:
                    o_r[u * CH + i] = o[u]
        rows = [u * CH + i for u in range(U) for i in range(v[u])]
        d_out = (o_c[rows] - o_r[rows]).abs().max().item()
        same_out = torch.equal(o_c[rows].view(torch.int32), o_r[rows].view(torch.int32))
        # caches: kv pages and compressed keys over every block (both sides wrote the same positions)
        same_kv = all(torch.equal(p, q) for p, q in zip(sc.read(tc, "kv"), sr.read(tr, "kv")))
        same_kc = all(torch.equal(p, q) for p, q in zip(sc.read(tc, "kc"), sr.read(tr, "kc")))
        # committed tail: the slots of the open group up to the last accepted position
        same_tl = True
        for p, q in zip(sc.read(tc, "tail"), sr.read(tr, "tail")):
            p, q = p.float().reshape(32, TAIL_SLOTS, 128), q.float().reshape(32, TAIL_SLOTS, 128)
            for u in range(U):
                last = n[u] + a[u]  # the last committed position after this round
                ks = [(last - last % 4 + j) % TAIL_SLOTS for j in range(last % 4 + 1)]
                same_tl &= torch.equal(p[u, ks], q[u, ks])
        good = same_out and same_kv and same_kc and same_tl
        ok &= good
        print(f"U={U} CH={CH} ctx={ctx} round {rnd}: n {n} valid {v} accepted {a}: out bitwise {same_out} "
              f"(max|d| {d_out:.3g}) kv {same_kv} kc {same_kc} tail {same_tl} -> {'ok' if good else 'MISMATCH'}")  # fmt: skip
        n = [n[u] + a[u] + 1 for u in range(U)]
        # the reference's rejected positions: rewritten next round, as on the chain side; nothing to roll back
    for t in (tc, tr):
        for v_ in t.values():
            ttnn.deallocate(v_)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--U", type=int, nargs="+", default=[1, 2])
    p.add_argument("--CH", type=int, default=4)
    p.add_argument("--ctx", type=int, nargs="+", default=[100, 3000])
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--tie-frac", type=float, default=0.0, help="fraction of compressed keys zeroed (score ties)")
    p.add_argument("--Bc", type=int, default=32, help="chain stage B")
    p.add_argument("--Br", type=int, default=32, help="reference stage B")
    args = p.parse_args()
    import ttnn

    print(f"KV format: {'bfp8' if KV_BFP8 else 'bf16'}, tail slots {TAIL_SLOTS}")
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import KERNEL_CONFIG_KB, worker_l1_size

    # the decode programs' kernel config window (tt/mk/mesh.py), as test_mk_qsa.py
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=worker_l1_size(KERNEL_CONFIG_KB))
    ok = True
    try:
        for U in args.U:
            for ctx in args.ctx:
                ok &= run_case(
                    ttnn,
                    mesh,
                    U,
                    args.CH,
                    ctx,
                    args.rounds,
                    seed=17 * U + ctx,
                    tie_frac=args.tie_frac,
                    Bc=args.Bc,
                    Br=args.Br,
                )
    finally:
        ttnn.close_mesh_device(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
