# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Opts.abs_cuts (chunks end on absolute multiples of chunk_at(pos)) on the whole model (40 layers, device QSA): per
case cut:end, a cold prefill of ids[:end] vs a prefill of ids[:cut] resumed with ids[cut:end] (the prefix-cache hit
shape), with abs_cuts off and on. Last-token logits: bitwise / max |d| / KL(cold || resumed) / top-1.

Gates (PASS): (1) cold runs with abs_cuts on == off, bitwise (from 0 the cuts are the same); (2) a cut on a chunk
multiple: resumed == cold, bitwise, both settings (same cuts, so the carry must be exact); (3) with abs_cuts on, the
resumed run's chunks after its first one are exactly the cold run's chunks past the cut. The KL of the other cuts and
the resumed-suffix time (TTFT of the hit, rep 1, compiled) are printed for the flip decision.

  SNAPSHOT=1 tools/devjob.sh pf_abscuts 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_abs_cuts.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

PROMPT = "/home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/long_B1.pt"  # 33068 tokens of real text


def cuts_cold(end, chunk):
    """chunk sizes of a cold run of `end` tokens (host copy of Prefill.run's rule; same with abs_cuts on or off)"""
    out, p = [], 0
    while p < end:
        n = PF.chunk_at(p, chunk)
        s = min(n - p % n, end - p)
        out.append((p, s))
        p += s
    return out


def stats(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    kl = torch.sum(torch.softmax(a, -1) * (torch.log_softmax(a, -1) - torch.log_softmax(b, -1))).item()
    return dict(equal=bool(torch.equal(a, b)), max_d=(a - b).abs().max().item(), kl=kl,
                top1=bool(a.argmax() == b.argmax()))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="16384:31112,3072:4265,3072:12000,21504:31112", help="cut:end pairs")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cases = [tuple(int(x) for x in c.split(":")) for c in a.cases.split(",")]
    ids_all = torch.tensor(list(torch.load(PROMPT, map_location="cpu", weights_only=False)["token_ids"]))
    E = max(e for _, e in cases)
    assert E <= ids_all.numel(), f"prompt has {ids_all.numel()} tokens < {E}"
    mesh = open_mesh()
    ok = True
    res = []
    try:
        from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
        st = DeviceState(mesh, B=1, max_ctx=E + 128, layers=qls)
        qsa = QsaPrefill(mesh, st, layers=qls) if qls else None
        pf = PF.Prefill(mesh, layers=range(a.layers), head=a.layers == 40, qsa=qsa)

        def run(ids, carry=None, logits=True):
            pf.timing = {}
            t0 = time.time()
            c, lg = pf.run(ids, carry=carry, chunk=a.chunk, logits=logits)
            return c, lg, time.time() - t0, [s for s, _ in pf.timing["chunks"]]

        for cut, end in cases:
            ids = ids_all[:end]
            r = dict(cut=cut, end=end)
            cold = {}
            for abs_on in (False, True):
                pf.o.abs_cuts = abs_on
                c, lg, dt, ch = run(ids)
                c.release()
                cold[abs_on] = lg
                print(f"cut {cut} end {end} cold abs_cuts {int(abs_on)}: {dt:.3f} s chunks {ch}", flush=True)
            s = stats(cold[False], cold[True])
            print(f"  cold on vs off: {s}", flush=True)
            ok &= s["equal"]
            r["cold_on_vs_off"] = s
            exp = [n for p, n in cuts_cold(end, a.chunk) if p >= cut]  # cold chunks starting at or after the cut
            for abs_on in (False, True):
                pf.o.abs_cuts = abs_on
                for rep in range(2):  # rep 0 compiles the resumed shapes
                    c, _, _, _ = run(ids[:cut], logits=False)
                    c, lg, dt, ch = run(ids[cut:], carry=c)
                    c.release()
                s = stats(cold[False], lg)
                s.update(ttft_s=dt, chunks=ch)
                print(f"  resumed abs_cuts {int(abs_on)}: {dt:.3f} s chunks {ch}: vs cold {s}", flush=True)
                if cut % a.chunk == 0:
                    ok &= s["equal"]
                    print(f"    cut on a chunk multiple: bitwise {'ok' if s['equal'] else 'FAIL'}")
                if abs_on:
                    good = ch[1:] == exp[-len(ch) + 1 :] if len(ch) > 1 else True
                    print(f"    chunks after the first == cold's past the cut {exp}: {'ok' if good else 'FAIL'}")
                    ok &= good
                r[f"resumed_{int(abs_on)}"] = s
            res.append(r)
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
