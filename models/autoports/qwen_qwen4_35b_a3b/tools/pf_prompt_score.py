# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Served-path (prefill-built) logits at the reference's sampled prompt positions of the long texts.

The decode-built runs score the prompt's sampled positions by teacher-forced decode; a served prompt reaches those
positions only through prefill. Here each text's prompt is prefilled as the generator serves it (1024-token chunks
resuming from the previous chunk's GDN state window), with extra chunk ends right after every sampled position p < MAX
(chunk end p + 1): those chunks are final (logits returned = the logits after token_ids[p]), the others intermediate.
A chunk boundary inside a 1024 window is a served case too (vLLM chunked prefill / session continuation).

Output per case <out>/<case>_B1.pt in the scorer's TT format (positions, logits fp16, token_ids).

Run: SNAPSHOT=1 tools/devjob.sh pf_prompt 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tools.pf_prompt_score \
       --cases long2:16384,long3:4096
"""

import argparse
import os
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_accuracy import MAXB, Row, load_ref
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, mstate, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def run_case(gen, row, mx):
    want = sorted(p for p in row.want if p < mx and p + 1 < len(row.ids))
    end = want[-1] + 1
    cuts = sorted(set(range(0, end, GC.VB)) | {p + 1 for p in want} | {end})
    ends = {p + 1 for p in want}
    t0 = time.time()
    for k, (s0, e) in enumerate(zip(cuts[:-1], cuts[1:])):
        final = e in ends
        win = row.wins[k % 2]
        ms = mstate(1, {0: (row.state if s0 > 0 else [0, 0, 0], win, None)})
        ms.intermediate_prefill_mask = torch.tensor([not final])
        toks = torch.tensor(row.ids[:e]).reshape(1, -1)
        out = gen.prefill(toks, [s0], [e], row.pt, [0], ms, None, [not final])
        row.state = win
        if final:
            row.record(e - 1, out[0].float().reshape(-1))
    print(f"[pf_prompt] {row.case}: {len(cuts) - 1} prefill calls to {end}, {len(row.pos)} positions, "
          f"{time.time() - t0:.1f} s", flush=True)  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="long2:16384,long3:4096", help="case:MAX (score sampled prompt positions < MAX)")
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref/accuracy_tt/pf_prompt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cases = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cases.split(",")]
    refs = {c: load_ref(c) for c, _ in cases}
    maxlen = max(max(len(v[0]) for v in refs.values()), max(GC.PREFILL_BUCKETS))
    nvb = -(-(maxlen + 64) // GC.VB) + 8
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    gen = None
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=-(-(maxlen + 64) // GC.VB) * GC.VB)
        gen.allocate(specs(nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[pf_prompt] generator ready in {time.time() - t0:.0f} s (pool {nvb} blocks)", flush=True)
        for c, mx in cases:
            ids, pos, p0 = refs[c]
            row = Row(c, ids, pos, p0, Alloc(nvb))
            assert row.pt.shape[1] == MAXB
            run_case(gen, row, mx)
            f = f"{a.out}/{c}_B1.pt"
            torch.save(dict(positions=torch.tensor(row.pos), logits=torch.stack(row.logits),
                            token_ids=torch.tensor(ids)), f)  # fmt: skip
            print(f"[pf_prompt] wrote {f}: {len(row.pos)} positions", flush=True)
    finally:
        if gen is not None:
            try:
                gen.release()
            except Exception:  # noqa: BLE001
                pass
        close_mesh(mesh)


if __name__ == "__main__":
    main()
