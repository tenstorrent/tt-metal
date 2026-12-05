# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator decode on the GOLDEN prefilled state (load_prefilled + its PLE rings), teacher-forced, vs the golden step
logits; the same setup as test_decode_stack's end-to-end gate (KL ~0.006 at P200) but through Qwen4Generator.decode.
Modes, in this order in one process:
  A  no prefill yet: golden state, the generator's input stream (host embed of the token)
  B  no prefill yet: golden state, golden stream_in of layer 0 as the input stream
  -- one generator prefill of the P prompt tokens (slot 0) --
  C  after the prefill: golden state, generator input stream
  D  after the prefill: golden state, golden stream_in
A bad -> the generator's decode setup; A good, C bad -> the prefill corrupts the decode stack (weights / L1 / pools).

  tools/devjob.sh gengold 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_gen_gold --gold decode_P200_T8
"""

import argparse
import json

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, Alloc, Req, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def kl_top1(lg, gold):
    lg, gold = lg.float()[: gold.numel()], gold.float()
    lp, lq = torch.log_softmax(gold, -1), torch.log_softmax(lg, -1)
    return float((lp.exp() * (lp - lq)).sum()), int(lg.argmax()), int(gold.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="decode_P200_T8")
    ap.add_argument("--T", type=int, default=4)
    a = ap.parse_args()
    gd = f"{GROOT}/{a.gold}"
    idx = json.load(open(f"{gd}/index.json"))
    P, ids = int(idx["P"]), idx["token_ids"]
    fin = torch.load(f"{gd}/final.pt")
    gin = torch.load(f"{gd}/layer_00.pt")
    gin = gin.get("decode", gin)["stream_in"].float()
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        st, ds = gen.state, gen.ds
        e0 = gen.embed[ids[P]].float().repeat(4)
        print(f"[gengold] host embed stream vs golden stream_in[0]: rel "
              f"{float((e0 - gin[0]).norm() / gin[0].norm()):.5f}")  # fmt: skip
        orig_set_input = ds.set_input
        r = Req(ids[:P], Alloc(64), 1)
        pt = torch.zeros(1, 64, dtype=torch.int32)
        pt[0] = r.pt[0]

        def run(mode, golden_stream):
            st.load_prefilled(gd, [0])
            ds.reset_ple()
            gen.fresh = {0: (P, (ids[P - 2], ids[P - 1]))}
            out = []
            for t in range(a.T):
                if golden_stream:
                    ds.set_input = lambda tok, emb, t=t: ds.stream.set(gin[t : t + 1])
                else:
                    ds.set_input = orig_set_input
                h = gen.decode(torch.tensor([[ids[P + t]]]), torch.tensor([P + t]), pt, None, reload_inputs=True,
                               reload_page_table=True, reload_sampling_params=False,
                               reset_sampling_state=False)  # fmt: skip
                d = torch.as_tensor(h["logits"]).float().reshape(1, -1)[0]
                kl, t1, g1 = kl_top1(d, fin["logits"][1 + t])
                out.append(f"t{t} KL {kl:.4f} top-1 {t1}/{g1}")
            ds.set_input = orig_set_input
            print(f"[gengold] {mode}: " + " | ".join(out))

        # the golden state's pages: the request's page table (slot 0) as the device block table
        gen._set_bt_rows({0: pt[0]})
        run("A no prefill, embed stream ", False)
        run("B no prefill, golden stream", True)
        cuts = list(range(0, P, GC.VB)) + [P]
        for s, e in zip(cuts[:-1], cuts[1:]):
            lg = prefill(gen, 1, r, 0, s, e, final=e == P)
        kl, t1, g1 = kl_top1(lg.flatten(), fin["logits"][0])
        print(f"[gengold] prefill logits at {P - 1}: KL {kl:.4f} top-1 {t1}/{g1}")
        run("C after prefill, embed stream ", False)
        run("D after prefill, golden stream", True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
