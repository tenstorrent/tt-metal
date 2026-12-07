# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Accuracy vs the fp32 reference on the generator path (accuracy skill): tt/generator.py (device prefill + traced
decode, host-sampling mode so the full-vocabulary logits are read back), teacher-forced over the reference texts
(/home/ubuntu/bringup/ref/accuracy/<case>.pt, reference/accuracy/make_reference.py).

Per case and row: the prompt = the text up to its first model-written (assistant) token (--p0 assistant) or its first
N tokens (--p0 N: the system / user text after it is decoded and scored too), or for `long` the 32768-token prompt, prefilled as served (1024-token chunks, each resuming from the GDN state block the previous one wrote; the
final chunk's last-token logits = the first scored position); then every later text token is fed by a traced decode
step (reload_inputs each step: the text token, not the sampled one) and the step's logits recorded. Output per case
<out>/<case>_B<B>.pt in the scorer's TT format (positions, logits fp16, token_ids); score with
  python -m models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score REF.pt TT.pt --json out.json

--build decode (B 1, the long-context discriminator): prefill only --build-p0 tokens, build the rest of the prompt by
teacher-forced decode (device sampling, no logits read, except at the reference positions), then score as above;
--dump-state PREFIX: the device state after tokens 0 .. p0 - 1 (prefill-built: right after the prefill; decode-built:
after the step at p0 - 1), before the scored decode steps (GDN conv / S per layer, QSA tensors, page table);
--dump-only stops there.

--B 1: one row per case, cases one after another (slot 0). --B > 1 (mixed lengths): row i runs case
cases[i % len(cases)] with its prompt extended by 37 * (i // len(cases)) text tokens, all rows decoded together;
rows finish at different steps (idle rows: position -1); rows of the same case are scored together (positions
de-duplicated: the first row's logits are kept, the others (every 16th position + their prefill's last position) go to
<case>_B<B>_rows.pt for the batched == solo check).

Bounds (coordinator, 2026-12-04, fixed before the device numbers): per text and position bucket, against the CPU
emulation of the deployed weights (v1 = tools/precision_study.py variant dense8_exp8_gr16: dense bf8, experts bf8,
GR bf16, LM head bf8; whole text, --save-logits, scored with the same scorer against the same fp32 reference):
  device KL mean <= max(1.25 x v1 KL mean, v1 KL mean + 0.02)  and  device top-1 >= v1 top-1 - 1.5 pt.
Long (32768 prompt, `long` case; no v1 emulation at 32K): the 32768-65536 bucket's top-1 within 2 pt of the short
buckets' (same run) and its KL mean similar (<= 1.25 x the short texts' pooled device KL mean). Out of bounds = a
defect. v1 logits: /home/ubuntu/bringup/ref/accuracy_v1b/<text>_dense8_exp8_gr16.pt (regenerated at bc68aa0131e,
where the emulation first quantizes the GDN in_proj_{qkv,z,a,b} to bf8 as the device does; see doc/PRECISION.md).

Run: SNAPSHOT=1 tools/devjob.sh gen_acc 7200 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_accuracy \
       --B 1 --cases reasoning,code,agentic,long
"""

import argparse
import os
import time
import types

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, mstate, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

REF = "/home/ubuntu/bringup/ref/accuracy"
MAXB = 64  # page-table width (vLLM blocks per request): 65536 tokens


class Row:
    def __init__(self, case, ids, positions, p0, alloc, sub=1):
        self.case, self.ids, self.p0, self.sub = case, ids, p0, sub
        self.want = set(positions)  # reference positions to record
        self.blocks = alloc.take(-(-(len(ids) + 64) // GC.VB))
        self.pt = torch.zeros(1, MAXB, dtype=torch.int32)
        self.pt[0, : len(self.blocks)] = torch.tensor(self.blocks)
        self.wins = [alloc.take(3), alloc.take(3)]  # two GDN state window sets, alternating per chunk
        self.state = [0, 0, 0]
        self.pos, self.logits = [], []

    def record(self, p, lg):
        if p in self.want and (self.sub == 1 or p % self.sub == 0 or p == self.p0 - 1):
            self.pos.append(p)
            self.logits.append(lg.to(torch.float16))


def load_ref(case, p0_mode="assistant"):
    r = torch.load(f"{REF}/{case}.pt", mmap=True)
    ids = r["token_ids"].tolist()
    cats = r["categories"]
    pos = r["positions"].tolist()
    if case in ("long", "long2", "long3"):
        p0 = 32768  # the 32768-token prompt; the response positions (long 300, long2 ~1300) are decoded
    elif p0_mode == "assistant":
        p0 = int((cats == 2).nonzero()[0])  # first model-written token
    else:
        p0 = int(p0_mode)  # system / user tokens after it are decoded (and scored) too
    return ids, pos, p0


def prefill_row(gen, B, row, slot, end):
    cuts = list(range(0, end, GC.VB)) + [end]
    lg = None
    for k, (s0, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        final = e == end
        win = row.wins[k % 2]
        ms = mstate(B, {0: (row.state if s0 > 0 else [0, 0, 0], win, None)})
        ms.intermediate_prefill_mask = torch.tensor([not final])
        toks = torch.tensor(row.ids[:e]).reshape(1, -1)
        out = gen.prefill(toks, [s0], [e], row.pt, [slot], ms, None, [not final])
        row.state = win
        lg = out[0]
    return lg


def run_batch(gen, B, rows, build_p0=None, dump=None, dump_only=False, stop=None):
    """rows: {slot: Row} -> teacher-forced decode until every row reaches its text end.
    build_p0 (--build decode): prefill only the first build_p0 tokens, then build the context up to p0 by teacher-forced
    decode with device sampling (no logits read) except at the reference positions (host logits, recorded); from
    p0 - 1 on as the prefill-built run"""
    t0 = time.time()
    for s, r in rows.items():
        if build_p0:
            lg = prefill_row(gen, B, r, s, build_p0)
            r.record(build_p0 - 1, lg.float().reshape(-1))
        else:
            lg = prefill_row(gen, B, r, s, r.p0)
            r.record(r.p0 - 1, lg.float().reshape(-1))
    if dump and not build_p0:  # prefill-built: the state after tokens 0 .. p0 - 1, before any decode step
        dump_state(gen, rows, dump)
        if dump_only:
            return
    tp = time.time() - t0
    pt = torch.zeros(B, MAXB, dtype=torch.int32)
    for s, r in rows.items():
        pt[s] = r.pt[0]
    sp = None  # host sampling: logits read back every step
    # --build decode: device sampling (greedy; the fed token is reloaded every step, the sampled one unused)
    sp_dev = types.SimpleNamespace(temperature=[0.0] * B, top_k=[1] * B, top_p=[1.0] * B, seed=[1] * B)
    cur = {s: (build_p0 if build_p0 else r.p0) for s, r in rows.items()}  # position of the token fed next
    steps, t1 = 0, time.time()
    while True:
        live = {s: p for s, p in cur.items() if p < len(rows[s].ids) - 1 and (stop is None or p <= stop)}
        if not live:
            break
        tok = torch.zeros(B, 1, dtype=torch.int64)
        pos = torch.full((B,), -1, dtype=torch.int64)
        for s, p in live.items():
            tok[s, 0], pos[s] = rows[s].ids[p], p
        host = not build_p0 or any(p >= rows[s].p0 - 1 or p in rows[s].want for s, p in live.items())
        h = gen.decode(tok, pos, pt, sp if host else sp_dev, reload_inputs=True, reload_page_table=steps == 0,
                       reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
        lg = h["logits"]
        for s, p in live.items():
            if lg is not None:
                rows[s].record(p, lg[s].float())
            cur[s] = p + 1
        if dump and build_p0 and all(cur[s] == rows[s].p0 for s in live):  # decode-built: after tokens 0 .. p0 - 1
            dump_state(gen, rows, dump)
            dump = None
            if dump_only:
                return
        if steps < 3:  # teacher forcing relies on the head shifting the FED token into the n-gram context
            dev = gen.state.decode.get(0)
            for s, p in live.items():
                got = (int(dev[s, HS.S_CTX0]), int(dev[s, HS.S_CTX1]), int(dev[s, HS.S_POS]))
                exp = (rows[s].ids[p - 1], rows[s].ids[p], p + 1)
                if got != exp:
                    raise RuntimeError(f"row {s} after the step at {p}: device ctx / pos {got}, expected {exp}")
        steps += 1
        if steps % 500 == 0:
            print(f"[gen_acc] step {steps}: {(time.time() - t1) / steps * 1e3:.1f} ms/step (incl. logits read)",
                  flush=True)  # fmt: skip
    print(f"[gen_acc] B={B}: prefill {tp:.1f} s, {steps} decode steps {time.time() - t1:.1f} s", flush=True)


def dump_state(gen, rows, path):
    """GDN (conv, S) per layer on chip 0 and every QSA tensor per layer on every chip, + slot 0's page table row"""
    st = gen.state
    ttnn.synchronize_device(gen.mesh)
    out = dict(gdn={L: st.read_gdn(L, 0) for L in st.gdn}, page_table=rows[0].pt.clone(),
               positions={s: len(r.ids) for s, r in rows.items()})  # fmt: skip
    out["qsa"] = {L: {k: st.read_qsa(L, k) for k in st.qsa[L] if isinstance(st.qsa[L][k], ttnn.Tensor)}
                  for L in st.qsa}  # fmt: skip
    torch.save(out, path)
    print(f"[gen_acc] state dumped to {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--cases", default="reasoning,code,agentic,long")
    ap.add_argument("--nvb", type=int, default=0, help="vLLM blocks in the pool (default: from the rows)")
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref/accuracy_tt")
    ap.add_argument(
        "--p0",
        default="assistant",
        help="short cases: prompt = text before the first assistant token "
        "(assistant) or the first N tokens (N: the system / user text after it is decoded and scored)",
    )
    ap.add_argument("--stride", type=int, default=37, help="--B > 1: prompt extension per extra row of a case")
    ap.add_argument("--build", default="prefill", choices=["prefill", "decode"],
                    help="decode: the prompt context is built by teacher-forced decode after a --build-p0 prefill "
                    "(B 1; the long-context discriminator: decode-built vs prefill-built state)")  # fmt: skip
    ap.add_argument("--build-p0", type=int, default=16)
    ap.add_argument("--record-range", type=int, nargs=2, default=None, help="long case: also record every position in "
                    "[A, B) (host logits there; for scoring against a full-position reference)")  # fmt: skip
    ap.add_argument("--dump-only", action="store_true", help="stop each case after its --dump-state (no scoring)")
    ap.add_argument("--dump-at", type=int, default=None, help="long case: prompt p0 = P (state after tokens 0 .. P - 1 "
                    "with --dump-state), and stop after the decode step at P (its logits recorded = position P)")  # fmt: skip
    ap.add_argument("--dump-state", default=None, help="a .pt of the device state after tokens 0 .. p0 - 1 (B 1, slot 0): GDN "
                    "conv / S per layer (chip 0), QSA tensors per layer (every chip) + the page table")  # fmt: skip
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases = a.cases.split(",")
    refs = {c: load_ref(c, a.p0) for c in cases}
    if a.dump_at is not None and "long" in refs:
        refs["long"] = refs["long"][:2] + (a.dump_at,)
    # the generator's prefill warm-up runs a (bucket - 1)-token prompt per GC.PREFILL_BUCKETS entry in slot 0: the
    # context must hold the largest (short cases alone: max_seq_len 4096 < 8191, QSA prefill ran off the block table)
    maxlen = max(max(len(v[0]) for v in refs.values()), max(GC.PREFILL_BUCKETS))
    B = a.B
    if B == 1:
        need = max(-(-(n + 64) // GC.VB) + 6 for n in [len(v[0]) for v in refs.values()] + [maxlen])
    else:
        need = sum(-(-(len(refs[cases[i % len(cases)]][0]) + 64) // GC.VB) + 6 for i in range(B))
    nvb = a.nvb or need + 2
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=-(-(maxlen + 64) // GC.VB) * GC.VB)
        gen.allocate(specs(nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[gen_acc] generator B={B} ready in {time.time() - t0:.0f} s (pool {nvb} blocks)", flush=True)
        if B == 1:
            batches = [[c] for c in cases]
        else:
            batches = [[cases[i % len(cases)] for i in range(B)]]
        for bcases in batches:
            alloc = Alloc(nvb)
            rows = {}
            for i, c in enumerate(bcases):
                ids, pos, p0 = refs[c]
                ext = (i // len(cases)) * a.stride if B > 1 else 0
                # host RAM: the first row of a case records every position, the others every 16th (+ their prefill's)
                rows[i] = Row(c, ids, pos, min(p0 + ext, len(ids) - 2), alloc, sub=1 if i < len(cases) else 16)
            if a.record_range:
                for r in rows.values():
                    if r.case == "long":
                        r.want |= set(range(*a.record_range))
            run_batch(
                gen,
                B,
                rows,
                build_p0=a.build_p0 if a.build == "decode" else None,
                dump=f"{a.dump_state}_{bcases[0]}.pt" if a.dump_state else None,
                dump_only=a.dump_only,
                stop=a.dump_at,
            )
            if a.dump_only:
                continue
            for c in dict.fromkeys(bcases):
                rs = [r for r in rows.values() if r.case == c]
                seen, P, L = set(), [], []
                extra = []
                for k, r in enumerate(rs):
                    for p, lg in zip(r.pos, r.logits):
                        if p in seen:
                            extra.append((k, p, lg))
                            continue
                        seen.add(p)
                        P.append(p)
                        L.append(lg)
                f = f"{a.out}/{c}_B{B}.pt"
                torch.save(dict(positions=torch.tensor(P), logits=torch.stack(L),
                                token_ids=torch.tensor(refs[c][0])), f)  # fmt: skip
                print(f"[gen_acc] wrote {f}: {len(P)} positions", flush=True)
                if extra:
                    torch.save(dict(row=torch.tensor([e[0] for e in extra]), positions=torch.tensor([e[1] for e in extra]),
                                    logits=torch.stack([e[2] for e in extra])), f"{a.out}/{c}_B{B}_rows.pt")  # fmt: skip
        print(f"[gen_acc] timing {gen.timing}", flush=True)
    finally:
        try:
            gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)


if __name__ == "__main__":
    main()
