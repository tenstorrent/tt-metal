"""Whole model, TT vs TT: MQA decode selection at 24 key bits (NEMO_MQA_EXP=sel24) on vs off at the decode step.

Lead's rule (as prefill's SEL32, no fp32 model reference): teacher-forced decode at long positions, B=1 and B=16;
KL(on || off) mean < ~1e-4 and top-1 agreement > 99.5 % -> sel24 stays opt-in (the 16-bit select precision a recorded
limit), else sel24 becomes the default at its cost.

The decode program's flags are fixed when it is built, so each mode is one process (same inputs, same order):
  MODE=off : writes the decode logits (fp32 [rows, V]) to OUT
  MODE=on  : (NEMO_MQA_EXP has sel24) recomputes them and compares with OUT, prints KL / top-1 and the DECISION
  MODE=ctl : the off configuration again, compared with OUT the same way (run-to-run floor; DECISION not applied)
Phase A (bucket 1): slot 0, a LONG-token prompt of natural text (tt-metal tech_reports, as test_sel32_model), then STEPS
teacher-forced decode steps. Phase B (bucket 16): slot 0 continues (one long user), slots 1..15 short prompts
(2800..7000 tokens, past the 2048 dense limit) from other offsets of the text, STEPS teacher-forced steps for all 16.
Needs NEMOCHONK_MQA_FP8IDX=1 in both runs (the indexer the bound is defined with).
Run (snapjob): MODE=off python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.model_sel24
"""
import os
import sys
import time

import torch

import ttnn  # noqa: F401  (opens the boards: run through snapjob only)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, heartbeat, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.generator import NemoGenerator
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_model import text_ids

CHUNK = 8192
LONG = int(os.environ.get("SEL24_LONG", "32768"))
STEPS = int(os.environ.get("SEL24_STEPS", "200"))
B = 16
SHORT = [2500 + 300 * s for s in range(1, B)]  # slots 1..15
BS = 128


def main():
    mode = os.environ["MODE"]
    out = os.environ["OUT"]
    exp = set(filter(None, os.environ.get("NEMO_MQA_EXP", "").split(",")))
    assert os.environ.get("NEMOCHONK_MQA_FP8IDX", "0") != "0"
    # ctl: the off configuration again, compared with OUT (run-to-run determinism: the floor for the on / off KL)
    assert ("sel24" in exp) == (mode == "on"), (mode, exp)
    need = max(LONG + 2 * STEPS + 2, 2000 * B + max(SHORT) + STEPS + 2)
    ids = text_ids(need)
    seqs = [ids[:, : LONG + 2 * STEPS + 2]] + [ids[:, 2000 * s: 2000 * s + SHORT[s - 1] + STEPS + 2] for s in range(1, B)]
    nblk = [-(-q.shape[1] // BS) + 1 for q in seqs]
    W = max(nblk)
    pt = torch.zeros(B, W, dtype=torch.int32)
    b0 = 0
    for s in range(B):
        pt[s, : nblk[s]] = torch.arange(b0, b0 + nblk[s], dtype=torch.int32)
        b0 += nblk[s]
    print(f"MODE {mode} exp {sorted(exp)} LONG {LONG} STEPS {STEPS} blocks {b0}", flush=True)
    mesh = open_mesh()
    rows = []  # (phase, slot, position, logits fp32 [V])
    try:
        with heartbeat("model_sel24"):
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=65536)
            g.allocate_caches(b0 + 8)
            g.prepare_traces()
            g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)

            def prefill(s, L):
                st = 0
                while st < L:
                    e = min(L, st + CHUNK)
                    g.prefill(seqs[s], [st], [e], [s], pt[s: s + 1], [e == L])
                    st = e

            t0 = time.perf_counter()
            prefill(0, LONG)
            for k in range(STEPS):  # phase A: bucket 1
                p = LONG + k
                g.refresh_inputs(torch.tensor([int(seqs[0][0, p])], dtype=torch.int32),
                                 torch.tensor([p], dtype=torch.int32), pt[:, : g.W])
                g.decode(sample=False)
                rows.append(("A", 0, p, g.read_logits_rows([0])[0].float().clone()))
            print(f"phase A {time.perf_counter() - t0:.1f} s", flush=True)
            t0 = time.perf_counter()
            for s in range(1, B):
                prefill(s, SHORT[s - 1])
            for k in range(STEPS):  # phase B: bucket 16, slot 0 continues
                pos = [LONG + STEPS + k] + [SHORT[s - 1] + k for s in range(1, B)]
                tok = [int(seqs[s][0, pos[s]]) for s in range(B)]
                g.refresh_inputs(torch.tensor(tok, dtype=torch.int32), torch.tensor(pos, dtype=torch.int32),
                                 pt[:, : g.W])
                g.decode(sample=False)
                lg = g.read_logits_rows(list(range(B))).float()
                for s in range(B):
                    rows.append(("B", s, pos[s], lg[s].clone()))
            print(f"phase B {time.perf_counter() - t0:.1f} s", flush=True)
    finally:
        close_mesh(mesh)

    nxt = {}
    for ph, s, p, _ in rows:
        nxt[(ph, s, p)] = int(seqs[s][0, p + 1])
    if mode == "off":
        torch.save({"keys": [(ph, s, p) for ph, s, p, _ in rows], "logits": torch.stack([r[3] for r in rows])}, out)
        acc = sum(int(r[3].argmax()) == nxt[r[:3]] for r in rows) / len(rows)
        print(f"SAVED {len(rows)} rows -> {out}; next-token acc {100 * acc:.2f} %", flush=True)
        sys.exit(0)
    ref = torch.load(out)
    assert ref["keys"] == [(ph, s, p) for ph, s, p, _ in rows], "off / on rows differ"
    res = []  # (phase, slot, kl, top1 equal, off == text, on == text)
    for i, (ph, s, p, ln) in enumerate(rows):
        lo = ref["logits"][i]
        a, b = torch.log_softmax(ln, -1), torch.log_softmax(lo, -1)
        kl = float((a.exp() * (a - b)).sum())
        res.append((ph, s, kl, int(lo.argmax()) == int(ln.argmax()), int(lo.argmax()) == nxt[(ph, s, p)],
                    int(ln.argmax()) == nxt[(ph, s, p)]))

    def summ(sel, name):
        kl = torch.tensor([r[2] for r in sel])
        t1 = sum(r[3] for r in sel) / len(sel)
        print(f"KL {name}: n {len(sel)} mean {kl.mean():.3e} p95 {kl.quantile(0.95):.3e} max {kl.max():.3e} top1 agree "
              f"{100 * t1:.2f} %; next-token acc off {100 * sum(r[4] for r in sel) / len(sel):.2f} % on "
              f"{100 * sum(r[5] for r in sel) / len(sel):.2f} %", flush=True)
        return float(kl.mean()), t1

    summ([r for r in res if r[0] == "A"], f"B=1 long ({LONG}+)")
    summ([r for r in res if r[0] == "B" and r[1] == 0], "B=16 long user")
    summ([r for r in res if r[0] == "B" and r[1] > 0], "B=16 short users (2800..7000)")
    klm, t1 = summ(res, "all")
    # per decode step of phase B: the short users' mean KL (does it start at the first step or grow?)
    byk = {}
    for i, (ph, s, p, _) in enumerate(rows):
        if ph == "B" and s > 0:
            byk.setdefault(p - SHORT[s - 1], []).append(res[i][2])
    print("KL B=16 short users by step: " + " ".join(f"{k}:{sum(byk[k]) / len(byk[k]):.2e}" for k in
                                                       (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 199) if k in byk), flush=True)
    worst = sorted(range(len(res)), key=lambda i: -res[i][2])[:8]
    print("KL worst rows (phase slot pos kl): " + "; ".join(f"{rows[i][0]} {rows[i][1]} {rows[i][2]} {res[i][2]:.2e}"
                                                            for i in worst), flush=True)
    if mode == "ctl":
        print(f"CONTROL: off vs off KL mean {klm:.3e} top1 agree {100 * t1:.2f} %", flush=True)
        sys.exit(0)
    keep = klm < 1e-4 and t1 > 0.995
    print(f"DECISION: KL mean {klm:.3e} top1 agree {100 * t1:.2f} % -> "
          f"{'sel24 stays opt-in (16-bit select a recorded limit)' if keep else 'sel24 default (accuracy fix)'}",
          flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
