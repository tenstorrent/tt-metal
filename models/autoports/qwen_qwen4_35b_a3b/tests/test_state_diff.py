# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode state the generator's prefill hands over vs the golden cache_after_prefill (decode_P3000_T8), per layer:
GDN conv history / recurrent state of the slot (read back in decode layout), QSA kv rows of every prompt token, kc
groups and the tail row (paged by the slot's device block table), the slot's decode row (token / position / n-gram
context). Prints relative error / pcc per layer and field; the first bad one is the hand-off defect.

  tools/devjob.sh sdiff 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_state_diff
"""

import argparse
import json
import os

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, Alloc, Req, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import chip_channels
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import QSA_LAYERS, Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import paged_caches


def rel(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gold", default="decode_P3000_T8", help="golden dir under GROOT (decode_P3000_T8, decode_P200_T8)"
    )
    gd = f"{GROOT}/{ap.parse_args().gold}"
    idx = json.load(open(f"{gd}/index.json"))
    P, ids = int(idx["P"]), idx["token_ids"]
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        r = Req(ids[:P], Alloc(64), 1)
        cuts = list(range(0, P, GC.VB)) + [P]
        for a, b in zip(cuts[:-1], cuts[1:]):
            lg = prefill(gen, 1, r, 0, a, b, final=b == P)
        print(f"[sdiff] prefill top-1 {int(lg.argmax())}")
        st = gen.state
        row = st.decode.get(0)[0]
        print(f"[sdiff] decode row after prefill (before the step-0 reload): tok {int(row[HS.S_TOK])} "
              f"pos {int(row[HS.S_POS])} ctx ({int(row[HS.S_CTX0])}, {int(row[HS.S_CTX1])}); fresh {gen.fresh.get(0)}; "
              f"golden ctx ({ids[P - 2]}, {ids[P - 1]})")  # fmt: skip
        # PLE conv history of the slot (sfpu glue: device ring slot (c + k) % 9 = hist k at counter c)
        dev, c0 = gen._ring_read()
        hist = torch.stack([dev[(c0 + k) % 9, 0] for k in range(9)], 1)  # [8192, 9]
        c1 = torch.load(os.path.join(gd, "cache_after_prefill", "layer_01.pt"))
        gh = c1["ple.conv_state"].float()
        print(f"[sdiff] PLE ring counter {c0}: hist rel {rel(hist, gh):.4f}; per k "
              f"{[round(rel(hist[:, k], gh[:, k]), 4) for k in range(9)]}; golden ngram ctx "
              f"{c1['ple.ngram_ctx'].tolist() if 'ple.ngram_ctx' in c1 else None}")  # fmt: skip
        bt = st.bt.clone()
        print(f"[sdiff] device bt row 0: {bt[0, :26].tolist()}")
        for L in range(40):
            cache = torch.load(os.path.join(gd, "cache_after_prefill", f"layer_{L:02d}.pt"))
            if L in QSA_LAYERS:
                dev = {k: st.read_qsa(L, k) for k in ("kv", "kc", "tail")}
                out = []
                for c in range(st.ndev):
                    kvh = c // 2
                    kv = torch.cat([cache["qsa.k"][kvh], cache["qsa.v"][kvh]], -1).float()
                    kc = cache["qsa.idx_ckeys"].float()
                    tail = torch.zeros(R.GROUP, R.IXD)
                    tr = cache["qsa.idx_tail_raw"]
                    tail[: tr.shape[0]] = tr
                    ucs = [R.UserCache(kv, kc, tail, kv.shape[0])] + [None] * 31
                    gkv, gkc, gtail = paged_caches(ucs, bt, st.num_blocks)
                    n = kv.shape[0]
                    t_ = torch.arange(n)
                    page = bt[0, t_ // 128].long() * 32 + (t_ % 128) // 4
                    dkv = dev["kv"][c].float().reshape(-1, 4, 512)[page, t_ % 4]
                    gk = gkv.reshape(-1, 4, 512)[page, t_ % 4]
                    cg = kc.shape[0]
                    g = torch.arange(cg)
                    kp = bt[0, g // 32].long() * 32 + g % 32
                    dkc, gkc_ = dev["kc"][c].float().reshape(-1, 128)[kp], gkc[kp]
                    dt_, gt_ = dev["tail"][c].float().reshape(32, -1)[0], gtail.reshape(32, -1)[0]
                    worst_tok = int((dkv - gk).abs().amax(-1).argmax())
                    out.append(f"chip{c} kv {rel(dkv, gk):.4f} (worst tok {worst_tok}) kc {rel(dkc, gkc_):.4f} "
                               f"tail {rel(dt_, gt_):.4f}")  # fmt: skip
                print(f"[sdiff] L{L:02d} QSA n={n} groups={cg} | " + " | ".join(out))
            else:
                out = []
                for c in range(st.ndev):
                    conv, S = st.read_gdn(L, c)
                    gconv = cache["gdn.conv_state"][chip_channels(c), 1:4].float()
                    gS = cache["gdn.rec_state"][8 * c : 8 * c + 8].float()
                    out.append(f"chip{c} conv {rel(conv[0].float().reshape(gconv.shape), gconv):.4f} "
                               f"S {rel(S[0].float(), gS):.4f}")  # fmt: skip
                print(f"[sdiff] L{L:02d} GDN | " + " | ".join(out))
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
