# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A prefix-cache hit is exact: the same prompt with the same chunk boundaries, (IM) one request whose state at the cut
C continues in memory (prefill checkpoint at C: Prefill's carry runs on) vs (HB) request A prefills 0..C and ends
there (state into its window block), request B (other slot, A's attention blocks for 0..C) starts at C from that
block, the vLLM prefix-hit path. Bitwise: the last-token logits, the GDN state at C (IM's checkpoint block vs A's
window block) and at the end (IM's vs B's window block), the PLE state kept at both, and the QSA kv / kc of every
attention block (IM's vs A's for 0..C, vs B's for C..N).
Run: SNAPSHOT=1 tools/devjob.sh pfx_exact 2400 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_prefix_hit_exact
"""

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROUPS, MS, Alloc, Grp, Req, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import QSA_LAYERS, Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

PROMPT = "/home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/long_B1.pt"


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32) if t.element_size() == 4 else t


def same(a, b):
    return a.shape == b.shape and torch.equal(bits(a), bits(b))


def ms_for(B, start_blocks, windows, ckpt_blocks=None, ckpt_pos=None, final=True):
    gs = []
    for g in range(3):
        sb = torch.zeros(B, dtype=torch.int32)
        w = torch.zeros(B, 1, dtype=torch.int32)
        sb[0], w[0, 0] = start_blocks[g], windows[g]
        cb = None
        if ckpt_blocks is not None:
            cb = torch.zeros(B, 1, dtype=torch.int32)
            cb[0, 0] = ckpt_blocks[g]
        gs.append(Grp([f"model.layers.{L}.linear_attn" for L in GROUPS[g]], sb, w, cb))
    cp = None
    if ckpt_pos is not None:
        cp = torch.zeros(B, 1, dtype=torch.int32)
        cp[0, 0] = ckpt_pos
    m = MS(gs, checkpoint_positions=cp)
    m.intermediate_prefill_mask = torch.tensor([not final])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--cases", default="3072:4265,21504:31112", help="cut:end pairs")
    ap.add_argument("--nvb", type=int, default=128)
    a = ap.parse_args()
    ids_all = list(torch.load(PROMPT, map_location="cpu", weights_only=False)["token_ids"])
    B = a.B
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    fails = []
    try:
        t0 = time.time()
        gen = Qwen4Generator(
            mesh, max_batch_size=B, max_seq_len=max(int(c.split(":")[1]) for c in a.cases.split(",")) + 1024
        )
        gen.allocate(specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[pfx_exact] generator ready in {time.time() - t0:.0f} s", flush=True)
        st = gen.state
        gpl = [g for g in range(3) if 1 in GROUPS[g]][0]  # the group whose block keys the PLE state
        scratch = B - 1  # slot the GDN state blocks are read through

        def gdn_block(g, blk):
            """GDN state of group g's layers kept in block blk (read through the scratch slot), per layer and chip"""
            gen._gdn_xfer(GROUPS[g], scratch, blk, to_block=False)
            ttnn.synchronize_device(mesh)
            out = {}
            for L in GROUPS[g]:
                for c in range(st.ndev):
                    conv, S = st.read_gdn(L, c)
                    out[(L, c)] = (conv[scratch].clone(), S[scratch].clone())
            return out

        def cmp_gdn(tag, blocks_x, blocks_y):
            bad = []
            for g in range(3):
                x, y = gdn_block(g, blocks_x[g]), gdn_block(g, blocks_y[g])
                bad += [k for k in x if not (same(x[k][0], y[k][0]) and same(x[k][1], y[k][1]))]
            px, py = gen.ple_store.get(blocks_x[gpl]), gen.ple_store.get(blocks_y[gpl])
            ple_ok = px is not None and py is not None and all(same(u, v) for u, v in zip(px, py))
            ok = not bad and ple_ok
            print(f"[pfx_exact] {tag}: GDN state {'bitwise' if not bad else f'DIFFERS in {len(bad)} (layer, chip): {bad[:6]}'}"
                  f", PLE state {'bitwise' if ple_ok else 'DIFFERS / missing'}", flush=True)  # fmt: skip
            return ok

        def cmp_kv(tag, pairs):
            """pairs [(vblock x, vblock y)]: QSA kv / kc rows of those vLLM blocks, every QSA layer and chip"""
            bad, n = [], 0
            for L in QSA_LAYERS:
                for key in ("kv", "kc"):
                    xs = st.read_qsa(L, key)
                    for c, t in enumerate(xs):
                        if t.shape[0] % a.nvb:
                            raise RuntimeError(f"{key} dim 0 {t.shape[0]} not a multiple of {a.nvb} vLLM blocks")
                        tb = t.reshape(a.nvb, -1)
                        for bx, by in pairs:
                            n += 1
                            if not same(tb[bx], tb[by]):
                                bad.append((L, key, c, bx, by))
            print(f"[pfx_exact] {tag}: QSA kv / kc {'bitwise' if not bad else f'DIFFERS {len(bad)} of {n}: {bad[:6]}'}"
                  f" ({n} block x layer x chip)", flush=True)  # fmt: skip
            return not bad

        for case in a.cases.split(","):
            C, N = (int(x) for x in case.split(":"))
            assert C % GC.VB == 0 and C < N <= len(ids_all)
            ids = ids_all[:N]
            toks = torch.tensor(ids).reshape(1, -1)
            # IM: one request 0..N, prefill checkpoint at C (carry continues in memory)
            alloc = Alloc(a.nvb)
            ri = Req(ids, alloc, B, max_blocks=64)
            wi, ki = alloc.take(3), alloc.take(3)
            lg_im = gen.prefill(toks, [0], [N], ri.pt, [0], ms_for(B, [0, 0, 0], wi, ki, C), None, [False])[0]
            # HB: A 0..C (ends there: state into its window block), B starts at C from it in another slot
            ra = Req(ids[:C], alloc, B, max_blocks=64)
            wa = alloc.take(3)
            gen.prefill(toks[:, :C], [0], [C], ra.pt, [1], ms_for(B, [0, 0, 0], wa, final=False), None, [True])
            rb = Req(ids, alloc, B, max_blocks=64)
            nc = C // GC.VB
            rb.pt[0, :nc] = ra.pt[0, :nc]
            wb = alloc.take(3)
            lg_hb = gen.prefill(toks, [C], [N], rb.pt, [2], ms_for(B, wa, wb), None, [False])[0]
            ok_l = same(lg_im.float(), lg_hb.float())
            print(f"[pfx_exact] cut {C} end {N}: last-token logits {'bitwise' if ok_l else 'DIFFER'} (top-1 "
                  f"{int(lg_im.argmax())} / {int(lg_hb.argmax())}, max |d| {float((lg_im.float() - lg_hb.float()).abs().max()):.3g})",
                  flush=True)  # fmt: skip
            ok_c = cmp_gdn(f"cut {C}: state at C (IM checkpoint block vs A window block)", ki, wa)
            ok_e = cmp_gdn(f"cut {C}: state at N (IM window vs B window)", wi, wb)
            nb = -(-N // GC.VB)
            pairs = [(int(ri.pt[0, j]), int(ra.pt[0, j])) for j in range(nc)] + [
                (int(ri.pt[0, j]), int(rb.pt[0, j])) for j in range(nc, nb)
            ]
            ok_k = cmp_kv(f"cut {C}: attention blocks 0..{nb - 1}", pairs)
            ok = ok_l and ok_c and ok_e and ok_k
            print(f"[pfx_exact] cut {C}: {'PASS' if ok else 'FAIL'}", flush=True)
            if not ok:
                fails.append(f"cut {C}")
    finally:
        close_mesh(mesh)
    print(f"[pfx_exact] {'ALL PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
