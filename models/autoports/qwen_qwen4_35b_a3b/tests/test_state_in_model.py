# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The generator in state-in-model mode (the vLLM plugin without MambaSpec support, e.g. the agentic-models pin): the
allocation names the 10 attention layers only, prefill gets no mamba_state, a continuing chunk resumes from its own
slot's rows (GDN state) and the generator's per-slot PLE carry. Checks, on the golden decode_P3000_T8 prompt:
  solo     : prompt prefilled in 1024-token chunks into slot 0, then greedy decode == the reference token list
             (--ref, e.g. test_generator_e2e's solo line in MambaSpec mode on the same tree); printed either way
  batched  : the same prompt in slots 0 and 2 (rows 1, 3.. inactive) == solo
  remap    : after the batched prefill, slot_remap moves slot 2's request to slot 5 (and 5 -> 2) before decode == solo

  tools/devjob.sh sim 2400 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_state_in_model [--ref 1,2,3]
"""

import argparse
import json
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, SP, Alloc, Req
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import QSA_LAYERS, Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def attn_specs(nvb):
    return [((nvb, 1, GC.VB, 256), torch.bfloat16, j) for j in range(len(QSA_LAYERS))]


def prefill_chunks(gen, req, slot, P):
    cuts = list(range(0, P, GC.VB)) + [P]
    lg = None
    for s0, e in zip(cuts[:-1], cuts[1:]):
        final = e == P
        toks = torch.tensor(req.ids[:e]).reshape(1, -1)
        lg = gen.prefill(toks, [s0], [e], req.pt, [slot], None, None, [not final])[0]
    return lg


def decode(gen, B, rows, steps, remap=None):
    """rows {slot: (req, first token, position)} -> {slot: [tokens]}"""
    tok = torch.zeros(B, 1, dtype=torch.int64)
    pos = torch.full((B,), -1, dtype=torch.int64)
    pt = torch.zeros(B, 64, dtype=torch.int32)
    for s, (req, t, p) in rows.items():
        tok[s, 0], pos[s], pt[s] = t, p, req.pt[0]
    sp = SP([0.0] * B, [1] * B, [1.0] * B, [None] * B)
    out = {s: [] for s in rows}
    t0 = time.time()
    for k in range(steps):
        h = gen.decode(tok, pos, pt, sp, reload_inputs=k == 0, reload_page_table=False, reload_sampling_params=k == 0,
                       reset_sampling_state=k == 0, slot_remap=remap if k == 0 else None)  # fmt: skip
        t = gen.read_tokens(h)
        for s in rows:
            out[s].append(int(t[s]))
    return out, (time.time() - t0) / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=2600)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--nvb", type=int, default=64)
    ap.add_argument("--ref", default="", help="comma-separated reference greedy tokens (first token included)")
    a = ap.parse_args()
    idx = json.load(open(f"{GROOT}/decode_P3000_T8/index.json"))
    ids = idx["token_ids"][: a.prompt_len]
    P, B = len(ids), a.B
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    fails = []
    try:
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=8192)
        gen.allocate(attn_specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        assert gen.state_in_model
        gen.capture()
        alloc = Alloc(a.nvb)
        r0 = Req(ids, alloc, B)
        t0 = time.time()
        lg = prefill_chunks(gen, r0, 0, P)
        first = int(lg.argmax())
        print(f"[sim] prefill {P} tokens in {GC.VB}-token chunks: {time.time() - t0:.2f} s, first token {first}")
        out, step_s = decode(gen, B, {0: (r0, first, P)}, a.steps)
        solo = [first] + out[0]
        print(f"[sim] solo: {solo} ({1e3 * step_s:.1f} ms/step at B={B})")
        if a.ref:
            ref = [int(x) for x in a.ref.split(",")]
            n = min(len(ref), len(solo))
            ok = solo[:n] == ref[:n]
            print(f"[sim] solo == reference (MambaSpec mode), {n} tokens: {'PASS' if ok else 'FAIL'}")
            if not ok:
                fails.append("solo != reference")
        alloc2 = Alloc(a.nvb)
        ra, rb = Req(ids, alloc2, B), Req(ids, alloc2, B)
        la = prefill_chunks(gen, ra, 0, P)
        lb = prefill_chunks(gen, rb, 2, P)
        out, _ = decode(gen, B, {0: (ra, int(la.argmax()), P), 2: (rb, int(lb.argmax()), P)}, a.steps)
        ok = [int(la.argmax())] + out[0] == solo and [int(lb.argmax())] + out[2] == solo
        print(f"[sim] batched == solo: {'PASS' if ok else 'FAIL'} {out}")
        if not ok:
            fails.append("batched != solo")
        alloc3 = Alloc(a.nvb)
        rc, rd = Req(ids, alloc3, B), Req(ids, alloc3, B)
        lc = prefill_chunks(gen, rc, 0, P)
        ld = prefill_chunks(gen, rd, 2, P)
        remap = list(range(B))
        remap[5], remap[2] = 2, 5  # slot 5 takes slot 2's request, slot 2 takes (idle) slot 5's
        out, _ = decode(gen, B, {0: (rc, int(lc.argmax()), P), 5: (rd, int(ld.argmax()), P)}, a.steps, remap=remap)
        ok = [int(lc.argmax())] + out[0] == solo and [int(ld.argmax())] + out[5] == solo
        print(f"[sim] remap 2 -> 5 == solo: {'PASS' if ok else 'FAIL'} {out}")
        if not ok:
            fails.append("remap != solo")
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)
    print(f"[sim] {'ALL PASS' if not fails else 'FAIL: ' + str(fails)}")


if __name__ == "__main__":
    main()
