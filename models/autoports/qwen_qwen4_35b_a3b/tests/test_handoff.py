# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill -> decode hand-off on the generator path: prefill(P) then TEACHER-FORCED traced decode steps j = 0..T-1
(token ids[P + j] at position P + j, host-read logits) vs a fresh prefill of P + j + 1 tokens (its last-token logits).
Step 0 off -> the hand-off (GDN state / QSA pages / S_POS / PLE context) is wrong; drifting later steps -> a decode-side
cache update. Prints pcc / top-1 per step.

  tools/devjob.sh handoff 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_handoff --P 1000 --T 6
"""

import argparse
import json

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, Alloc, Req, pcc, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def cold(gen, B, ids, alloc, slot=0):
    r = Req(ids, alloc, B)
    P = len(ids)
    cuts = list(range(0, P, GC.VB)) + [P]
    lg = None
    for a, b in zip(cuts[:-1], cuts[1:]):
        lg = prefill(gen, B, r, slot, a, b, final=b == P)
    return r, lg.float().flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=1000)
    ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument(
        "--reload",
        choices=("every", "first"),
        default="every",
        help="every: teacher-forced, rows reloaded each step; first: reload at step 0 only, the device's "
        "own greedy tokens feed the next steps (reference prefills use those tokens)",
    )
    a = ap.parse_args()
    ids = json.load(open(f"{GROOT}/decode_P3000_T8/index.json"))["token_ids"]
    B, P, T = a.B, a.P, a.T
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        alloc = Alloc(64)
        r, lgP = cold(gen, B, ids[:P], alloc)
        dec = []
        tok = torch.zeros(B, 1, dtype=torch.int64)
        pos = torch.full((B,), -1, dtype=torch.int64)
        pt = torch.zeros(B, 64, dtype=torch.int32)
        pt[0] = r.pt[0]
        seq = list(ids[:P])
        for j in range(T):
            every = a.reload == "every" or j == 0
            nxt = ids[P + j] if a.reload == "every" else (int(lgP.argmax()) if j == 0 else own)
            seq.append(nxt)
            tok[0, 0], pos[0] = nxt, P + j
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS

            def row():
                r = gen.state.decode.get(0)[0]
                return {k: int(r[getattr(HS, k)]) for k in ("S_TOK", "S_POS", "S_CTX0", "S_CTX1")}

            if j < 3:
                print(f"[handoff] step {j} before (host side done after the call): {row()}")
            h = gen.decode(tok, pos, pt, None, reload_inputs=every, reload_page_table=j == 0,
                           reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
            lg = h["logits"] if isinstance(h, dict) else h
            dec.append(torch.as_tensor(lg).float().reshape(B, -1)[0].clone())
            own = int(gen.read_tokens(h)[0])
            if j < 3:
                print(f"[handoff] step {j} after: {row()}")
                print(f"[handoff] step {j}: device token {own}, host logits argmax {int(dec[-1].argmax())}")
        print(f"[handoff] P={P} reload={a.reload}: prefill top-1 {int(lgP.argmax())} (text next {ids[P]})")
        for j in range(T):
            alloc = Alloc(64)
            _, ref = cold(gen, B, seq[: P + j + 1], alloc)
            d = dec[j][: ref.numel()]
            print(f"[handoff] step {j} pos {P + j}: decode vs prefill({P + j + 1}) pcc {pcc(d, ref):.5f} "
                  f"top-1 {int(d.argmax())} vs {int(ref.argmax())}")  # fmt: skip
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
