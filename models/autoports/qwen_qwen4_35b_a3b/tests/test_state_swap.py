# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which handed-over state breaks decode step 0 after a generator prefill. Prefill(P) on the generator, read back the
device state D (GDN conv / S, QSA kv / kc / tail, PLE ring); load the golden cache_after_prefill with load_prefilled
and read it back as G. Then per variant: write a D / G mix, restore the PLE ring, run decode step 0 (teacher token
ids[P] at position P, host logits) and score it against the golden step-0 logits (final.pt row 1): KL, top-1.
Variants: D, G, G-GDN + D-QSA, D-GDN + G-QSA, G layers < 20 + D after, D again (restore check).

  tools/devjob.sh sswap 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_state_swap --gold decode_P200_T8
"""

import argparse
import json

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, Alloc, Req, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import QSA_LAYERS, Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

KEYS = ("kv", "kc", "tail")


def kl_top1(lg, gold):
    lg, gold = lg.float()[: gold.numel()], gold.float()
    lp, lq = torch.log_softmax(gold, -1), torch.log_softmax(lg, -1)
    return float((lp.exp() * (lp - lq)).sum()), int(lg.argmax()), int(gold.argmax())


def read_all(st):
    gdn = {L: [st.read_gdn(L, c) for c in range(st.ndev)] for L in st.gdn}
    qsa = {L: {k: st.read_qsa(L, k) for k in KEYS} for L in st.qsa}
    return gdn, qsa


def write_mix(st, src_of):
    """src_of(L) -> (gdn, qsa) snapshot to take layer L from"""
    for L in st.gdn:
        per = src_of(L)[0][L]
        st._write_gdn(L, torch.stack([p[0] for p in per]), torch.stack([p[1] for p in per]))
    for L in st.qsa:
        q = src_of(L)[1][L]
        for k in KEYS:
            st.qsa_stage.write(st.qsa[L], k, q[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="decode_P200_T8")
    gd = f"{GROOT}/{ap.parse_args().gold}"
    idx = json.load(open(f"{gd}/index.json"))
    P, ids = int(idx["P"]), idx["token_ids"]
    fin = torch.load(f"{gd}/final.pt")
    assert int(fin["positions"][1]) == P, fin["positions"]
    gold0 = fin["logits"][1]
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        r = Req(ids[:P], Alloc(64), 1)
        cuts = list(range(0, P, GC.VB)) + [P]
        for a, b in zip(cuts[:-1], cuts[1:]):
            lg = prefill(gen, 1, r, 0, a, b, final=b == P)
        kl, t1, g1 = kl_top1(lg.flatten(), fin["logits"][0])
        print(f"[sswap] prefill logits at {P - 1}: KL {kl:.4f} top-1 {t1} vs golden {g1}")
        st = gen.state
        fresh = dict(gen.fresh)
        ring0, c0 = gen._ring_read()
        D = read_all(st)
        st.load_prefilled(gd, [0])
        G = read_all(st)
        gl = sorted(st.gdn)
        variants = [
            ("D (device prefill)", lambda L: D),
            ("G (golden)", lambda L: G),
            ("G-GDN + D-QSA", lambda L: D if L in QSA_LAYERS else G),
            ("D-GDN + G-QSA", lambda L: G if L in QSA_LAYERS else D),
            ("G L<20 + D L>=20", lambda L: G if L < 20 else D),
            ("G L>=20 + D L<20", lambda L: G if L >= 20 else D),
            ("D again", lambda L: D),
        ]
        tok = torch.tensor([[ids[P]]])
        pos = torch.tensor([P])
        pt = torch.zeros(1, 64, dtype=torch.int32)
        pt[0] = r.pt[0]
        for name, src in variants:
            write_mix(st, src)
            c = PS.read_step(gen.ple)
            ring = torch.stack([ring0[(c0 + ((k - c) % 9)) % 9] for k in range(9)])  # slot (c + j) % 9 = hist j
            gen._ring_write(ring)
            gen.fresh = dict(fresh)
            h = gen.decode(tok, pos, pt, None, reload_inputs=True, reload_page_table=True,
                           reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
            d = torch.as_tensor(h["logits"]).float().reshape(1, -1)[0]
            kl, t1, g1 = kl_top1(d, gold0)
            print(f"[sswap] {name:22s} step 0 at {P}: KL {kl:.4f} top-1 {t1} vs golden {g1}")
        print(f"[sswap] gdn layers {len(gl)}, qsa layers {len(st.qsa)}")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
