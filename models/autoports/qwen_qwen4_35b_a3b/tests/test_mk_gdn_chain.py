# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN stage chain mode (gdn.hpp, speculative verify rows; doc/SPEC_DESIGN.md D3) vs (a) the same stage run row by row
without chaining (B = 1 per user, same split): must be BITWISE equal (the verify path is the decode path), and (b) the
fp32 oracle (tt/mk/gdn_ref.py) for the rollback selector bookkeeping.

U users x CH rows (row u CH + i = the user's i-th token of the step). Each step draws a random accepted row a_u; the next
step's chain head reads row sel[u] = u CH + a_u (no copies). Steps carry state on device.

Run only through the board lock:
  devjob.sh gdn_chain 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_gdn_chain.py [--U 1 2 4] [--CH 4]
      [--steps 6] [--split 4] [--perm]
"""

import argparse
import sys

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R


def make_inputs(B, gen):
    x = torch.randn(B, R.WIDTH, generator=gen)
    x[:, : R.CONV_CH] *= 2.0
    x[:, R.A0 :] *= 2.0
    return x.bfloat16().float()


def run(args):
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnStage

    ck = Checkpoint()
    layer = {
        n: ck.text(f"layers.{args.layer}.linear_attn.{n}") for n in ("conv1d.weight", "A_log", "dt_bias", "norm.weight")
    }
    params = R.chip_slice(layer, args.chip)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
    fp32 = args.perm
    ok = True

    def dev_x(x):
        if args.perm:
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm

            x = x[:, in_proj_perm()]
        return ttnn.from_torch(x.reshape(1, 1, x.shape[0], R.WIDTH), dtype=ttnn.float32 if fp32 else ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip

    def sel_t(sel):
        """per user the head's read slot -> the packed per-row table (read slot | write slot << 16; write slot = row)"""
        t = torch.zeros(1, 32, dtype=torch.int32)
        for r in range(32):
            src = sel[r // args.CH] if r // args.CH < len(sel) and r % args.CH == 0 else r
            t[0, r] = src | (r << 16)
        return ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    try:
        stage = GdnStage(mesh, params, in_fp32=fp32, in_perm=args.perm)
        CH = args.CH
        for U in args.U:
            B = U * CH
            gen = torch.Generator().manual_seed(2000 + U)
            conv = torch.randn(B, R.CONV_CH, 3, generator=gen).bfloat16().float() * 2.0
            S = torch.randn(B, R.NV, 128, 128, generator=gen) * 0.02
            rec_t, s_t = stage.make_state(conv, S)
            out = stage.output(B)
            conv_r, S_r = conv.clone(), S.clone()  # oracle rows
            sel = [u * CH + int(torch.randint(CH, (1,), generator=gen)) for u in range(U)]
            worst_pcc, bit_ok = 1.0, True
            for t in range(args.steps):
                x = make_inputs(B, gen)
                # (a) the row-by-row device reference: per user a B = 1 state from the chain's selected row
                conv_d0, S_d0 = stage.read_state(rec_t, s_t, B)
                seq_o, seq_conv, seq_S = [], [], []
                for u in range(U):
                    r1, s1 = stage.make_state(conv_d0[sel[u] : sel[u] + 1], S_d0[sel[u] : sel[u] + 1])
                    o1 = stage.output(1)
                    for i in range(CH):
                        xt1 = dev_x(x[u * CH + i : u * CH + i + 1])
                        stage(xt1, r1, s1, o1, B=1, split=args.split)
                        seq_o.append(ttnn.to_torch(ttnn.get_device_tensors(o1)[0]).float().reshape(1, -1)[0])
                        c1, S1 = stage.read_state(r1, s1, 1)
                        seq_conv.append(c1[0])
                        seq_S.append(S1[0])
                        ttnn.deallocate(xt1)
                    for tt_ in (r1, s1, o1):
                        ttnn.deallocate(tt_)
                # chain step
                st = sel_t(sel)
                xt = dev_x(x)
                stage(xt, rec_t, s_t, out, B=B, split=args.split, chain=CH, sel=st)
                o_dev = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(B, -1)
                conv_d, S_d = stage.read_state(rec_t, s_t, B)
                o_seq = torch.stack(seq_o)
                same_o = torch.equal(o_dev.view(torch.int32), o_seq.view(torch.int32))
                same_s = torch.equal(S_d, torch.stack(seq_S)) and torch.equal(conv_d, torch.stack(seq_conv))
                bit_ok &= same_o and same_s
                # (b) oracle
                o_ref = torch.zeros(B, o_dev.shape[1])
                for u in range(U):
                    c, s_ = conv_r[sel[u]].clone(), S_r[sel[u]].clone()
                    for i in range(CH):
                        r = u * CH + i
                        o, c1, s1, _ = R.gdn_decode_ref(x[r : r + 1], c[None], s_[None], **params)
                        c, s_ = c1[0], s1[0]
                        o_ref[r], conv_r[r], S_r[r] = o[0], c, s_
                pcc = torch.corrcoef(torch.stack([o_dev.double().flatten(), o_ref.double().flatten()]))[0, 1].item()
                worst_pcc = min(worst_pcc, pcc)
                dmax = (o_dev - o_seq).abs().max().item()
                print(f"U={U} CH={CH} step {t}: sel {sel} bitwise out {same_o} state {same_s} (max|d| {dmax:.3g}); "
                      f"oracle pcc {pcc:.6f}")  # fmt: skip
                sel = [u * CH + int(torch.randint(CH, (1,), generator=gen)) for u in range(U)]
                ttnn.deallocate(xt)
                ttnn.deallocate(st)
            spcc = torch.corrcoef(torch.stack([S_d.double().flatten(), S_r.double().flatten()]))[0, 1].item()
            good = bit_ok and worst_pcc > 0.9995 and spcc > 0.99999
            print(f"U={U} CH={CH}: bitwise {bit_ok}, oracle out pcc {worst_pcc:.6f}, state pcc {spcc:.8f} -> "
                  f"{'PASS' if good else 'FAIL'}")  # fmt: skip
            ok &= good
            if args.time:
                us_c = stage.time_us(dev_x(make_inputs(B, gen)), rec_t, s_t, out, B=B, reps=args.reps, split=args.split,
                                     chain=CH, sel=sel_t(sel))  # fmt: skip
                us_p = stage.time_us(dev_x(make_inputs(B, gen)), rec_t, s_t, out, B=B, reps=args.reps, split=args.split)
                print(f"TIME U={U} CH={CH}: chain {us_c:.2f} us vs plain B={B} {us_p:.2f} us")
            for tt_ in (rec_t, s_t, out):
                ttnn.deallocate(tt_)
    finally:
        ttnn.close_mesh_device(mesh)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--U", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--CH", type=int, default=4)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--chip", type=int, default=1)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--split", type=int, default=4)
    p.add_argument("--perm", action="store_true")
    p.add_argument("--time", action="store_true")
    p.add_argument("--reps", type=int, default=50)
    args = p.parse_args()
    ok = run(args)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
