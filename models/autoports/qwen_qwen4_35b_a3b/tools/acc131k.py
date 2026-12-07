# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Served-path accuracy at run_spec accuracy_long (131072) vs the fp32 CPU reference (accuracy skill), one device job.

Text `long131` (reference/texts.long131_prompt: 131200 tokens, huggingface_hub download path + hf_api.py, call-flow +
review request) + the port's own greedy response (model-written, every response position >= 131072).

  gen    B 1: prefill the prompt as served (1024-token chunks, each resuming from the previous chunk's GDN state window),
         then --steps greedy decode steps (device sampling, top_k 1); writes --resp (prompt_ids, response_ids cut
         after the first <|im_end|> / <|endoftext|>). The frozen text read by texts.long131_chat.
  score  B 1, same generator:
         (1) the short cases (A's texts reasoning / code / agentic from the first assistant token, A's fp32 refs
             /home/ubuntu/bringup/ref/accuracy) teacher-forced as tests/test_generator_accuracy.py does: the same
             build's short-context accuracy, which sets the long rule's bound;
         (2) long131's prompt prefilled as served, with an extra chunk end right after every sampled prompt position
             (32768 .. 131198; as tools/pf_prompt_score.py) so that chunk's last-token logits are that position's;
         (3) teacher-forced decode over the response (host logits every step), as served decode.
         Device logits go to --out/<case>_B1.pt (scorer TT format); then (device closed) the rows are printed by
         tools/acc131k_rows.py (no ttnn): per bucket n, KL mean [95 % bootstrap], KL p95, top-1 [95 % Wilson], bound.

Run (repo root, board via devjob; ~20-25 min incl. init):
  SNAPSHOT=1 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh acc131k 2700 \
      python -m models.autoports.qwen_qwen4_35b_a3b.tools.acc131k score --out /home/ubuntu/bringup/ref_ab/tt/<tag>
"""

import argparse
import json
import os
import subprocess
import sys
import time
import types

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests import test_generator_accuracy as TGA
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, mstate, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

REF_AB = "/home/ubuntu/bringup/ref_ab/accuracy"
STOP = (248046, 248044)  # <|im_end|>, <|endoftext|>
SHORT = ("reasoning", "code", "agentic")


class LongRow:
    """one B 1 request over the whole text: page table as wide as the text needs (vLLM block ids)"""

    def __init__(self, ids, alloc, want=()):
        self.ids = ids
        self.blocks = alloc.take(-(-(len(ids) + 64) // GC.VB))
        self.pt = torch.zeros(1, len(self.blocks), dtype=torch.int32)
        self.pt[0] = torch.tensor(self.blocks)
        self.wins = [alloc.take(3), alloc.take(3)]  # two GDN state window sets, alternating per chunk (as served)
        self.state = [0, 0, 0]
        self.want = set(want)
        self.pos, self.logits = [], []

    def record(self, p, lg):
        if p in self.want:
            self.pos.append(p)
            self.logits.append(lg.to(torch.float16))


def prefill(gen, row, end, extra_ends=()):
    """served prefill of ids[:end]: 1024-aligned chunks + extra chunk ends; a chunk ending at e in extra_ends or at
    end is final (logits returned = after token e - 1, recorded); returns the last logits"""
    ends = {e for e in extra_ends if 0 < e < end} | {end}
    cuts = sorted(set(range(0, end, GC.VB)) | ends)
    lg, t0 = None, time.time()
    for k, (s0, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        final = e in ends
        win = row.wins[k % 2]
        ms = mstate(1, {0: (row.state if s0 > 0 else [0, 0, 0], win, None)})
        ms.intermediate_prefill_mask = torch.tensor([not final])
        toks = torch.tensor(row.ids[:e]).reshape(1, -1)
        out = gen.prefill(toks, [s0], [e], row.pt, [0], ms, None, [not final])
        row.state = win
        if final:
            lg = out[0].float().reshape(-1)
            row.record(e - 1, lg)
        if (k + 1) % 32 == 0:
            print(f"[acc131k] prefill {e}/{end} ({k + 1}/{len(cuts) - 1} calls) {time.time() - t0:.0f} s", flush=True)
    print(f"[acc131k] prefill {end} tokens: {len(cuts) - 1} calls, {time.time() - t0:.1f} s", flush=True)
    return lg


def check_ctx(gen, p, ids):
    """teacher forcing relies on the head shifting the FED token into the n-gram context (as run_batch)"""
    dev = gen.state.decode.get(0)
    got = (int(dev[0, HS.S_CTX0]), int(dev[0, HS.S_CTX1]), int(dev[0, HS.S_POS]))
    exp = (ids[p - 1], ids[p], p + 1)
    if got != exp:
        raise RuntimeError(f"after the step at {p}: device ctx / pos {got}, expected {exp}")


def open_gen(max_len, extra_blocks):
    nvb = -(-(max_len + 64) // GC.VB) + extra_blocks
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    t0 = time.time()
    gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=-(-(max_len + 64) // GC.VB) * GC.VB)
    gen.allocate(specs(nvb), lambda e: isinstance(e[0][0], (tuple, list)))
    gen.capture()
    print(f"[acc131k] generator ready in {time.time() - t0:.0f} s (max_seq_len {gen_len(max_len)}, pool {nvb})",
          flush=True)  # fmt: skip
    return mesh, gen, nvb


def gen_len(n):
    return -(-(n + 64) // GC.VB) * GC.VB


def do_gen(a):
    ids = json.load(open(a.prompt))["prompt_ids"]
    P = len(ids)
    mesh, gen, nvb = open_gen(P + a.steps, 8)
    try:
        row = LongRow(ids + [0] * (a.steps + 1), Alloc(nvb))
        lg = prefill(gen, row, P)
        first = int(lg.argmax())
        print(f"[acc131k] first token {first}", flush=True)
        sp = types.SimpleNamespace(temperature=[0.0], top_k=[1], top_p=[1.0], seed=[1])
        tok = torch.tensor([[first]])
        pos = torch.tensor([P])
        resp, hs, t1 = [first], [], time.time()
        for k in range(a.steps - 1):
            h = gen.decode(tok, pos, row.pt, sp, reload_inputs=k == 0, reload_page_table=False,
                           reload_sampling_params=k == 0, reset_sampling_state=k == 0)  # fmt: skip
            hs.append(h)
            if len(hs) > 2:
                resp.append(int(gen.read_tokens(hs.pop(0))[0]))
                if resp[-1] in STOP:
                    break
        for h in hs:
            resp.append(int(gen.read_tokens(h)[0]))
        dt = (time.time() - t1) / max(1, len(resp) - 1)
        n_all = len(resp)
        for k, t in enumerate(resp):
            if t in STOP:
                resp = resp[: k + 1]
                break
        print(f"[acc131k] {n_all} tokens generated ({dt * 1e3:.1f} ms/step), kept {len(resp)}, "
              f"stopped: {resp[-1] in STOP}", flush=True)  # fmt: skip
        json.dump(dict(prompt_ids=ids, response_ids=resp, steps=a.steps, ms_per_step=dt * 1e3), open(a.resp, "w"))
        print(f"[acc131k] wrote {a.resp}", flush=True)
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)


def do_score(a):
    os.makedirs(a.out, exist_ok=True)
    ref = torch.load(a.ref, mmap=True)
    ids = ref["token_ids"].tolist()
    cats = ref["categories"]
    pos = ref["positions"].tolist()
    P = int((cats == 2).nonzero()[0])  # first model-written token = the prompt length
    shorts = [c for c in a.short.split(",") if c]
    srefs = {c: TGA.load_ref(c) for c in shorts}
    maxlen = max([len(ids)] + [len(v[0]) for v in srefs.values()] + [max(GC.PREFILL_BUCKETS)])
    need_s = max([-(-(len(v[0]) + 64) // GC.VB) + 6 for v in srefs.values()] + [0])
    mesh, gen, nvb = open_gen(maxlen, max(8, need_s - (-(-(maxlen + 64) // GC.VB)) + 8))
    try:
        for c, (sids, spos, p0) in srefs.items():  # (1) short cases, exactly as test_generator_accuracy --B 1
            t0 = time.time()
            r = TGA.Row(c, sids, spos, p0, Alloc(nvb))
            TGA.run_batch(gen, 1, {0: r})
            torch.save(dict(positions=torch.tensor(r.pos), logits=torch.stack(r.logits),
                            token_ids=torch.tensor(sids)), f"{a.out}/{c}_B1.pt")  # fmt: skip
            print(f"[acc131k] short {c}: {len(r.pos)} positions, {time.time() - t0:.0f} s", flush=True)
        # (2) long prompt, served prefill with extra chunk ends after each sampled prompt position
        row = LongRow(ids, Alloc(nvb), pos)
        t0 = time.time()
        lg = prefill(gen, row, P, extra_ends=[p + 1 for p in pos if p < P - 1])
        assert row.pos[-1] == P - 1
        # (3) teacher-forced decode over the response (host logits each step), as served decode
        t1 = time.time()
        for k, p in enumerate(range(P, len(ids) - 1)):
            h = gen.decode(torch.tensor([[ids[p]]]), torch.tensor([p]), row.pt, None, reload_inputs=True,
                           reload_page_table=k == 0, reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
            row.record(p, h["logits"][0].float())
            if k < 3:
                check_ctx(gen, p, ids)
        nd = len(ids) - 1 - P
        print(f"[acc131k] long131: prefill {t1 - t0:.0f} s, {nd} decode steps {time.time() - t1:.0f} s "
              f"({(time.time() - t1) / max(1, nd) * 1e3:.1f} ms/step incl. logits read)", flush=True)  # fmt: skip
        f = f"{a.out}/long131_B1.pt"
        torch.save(
            dict(positions=torch.tensor(row.pos), logits=torch.stack(row.logits), token_ids=torch.tensor(ids)), f
        )
        print(f"[acc131k] wrote {f}: {len(row.pos)} positions", flush=True)
        print(f"[acc131k] timing {gen.timing}", flush=True)
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)
    # rows (CPU only); a separate process so the scoring never shares the device process' state
    cmd = [
        sys.executable,
        "-m",
        "models.autoports.qwen_qwen4_35b_a3b.tools.acc131k_rows",
        "--tt",
        a.out,
        "--ref",
        a.ref,
    ]
    subprocess.run(cmd, check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "score"])
    ap.add_argument("--prompt", default=f"{REF_AB}/long131_prompt.json")
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--resp", default=f"{REF_AB}/long131_response_gen.json")
    ap.add_argument("--ref", default=f"{REF_AB}/long131.pt")
    ap.add_argument("--short", default=",".join(SHORT), help="short cases scored in the same job ('' = none)")
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref_ab/tt/acc131k")
    a = ap.parse_args()
    do_gen(a) if a.mode == "gen" else do_score(a)


if __name__ == "__main__":
    main()
