# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M2 (speculative decoding, workstream S): the MTP drafter's KV filled by prefill, then MTP decode on top of it.

tt/spec_mtp.MtpPrefill (fusion of the final stream with x[t + 1] + layer 40's prefill into DeviceState.qsa[40]) runs
over the golden target streams h[0 .. P-2] (tools/m1_gold.py), as the target Prefill's after_layers hook would per
chunk (--chunk rows per call). Then the M1b decode stack (layer 40 + MTP head, same DeviceState) drafts positions
P-1 .. end from the golden input rows. The drafts must agree with the CPU reference, which saw the whole context:
without the prefilled KV the drafter would see only the decoded positions.

Run (serving env): devjob.sh m2 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_mtp_prefill \
    --gold /home/mvasiljev/qwen4_spec/data/m1/gold_03.pt --P 384
"""

from __future__ import annotations

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM
from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import MTP_LAYER, DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--P", type=int, default=384, help="prompt length: KV of rows 0..P-2 from prefill")
    ap.add_argument("--chunk", type=int, default=128, help="prefill rows per hook call (chunked prefill)")
    ap.add_argument("--min-agree", type=float, default=0.95)
    ap.add_argument("--no-prefill", action="store_true", help="control: skip the MTP prefill (decode on empty KV)")
    a = ap.parse_args()
    g = torch.load(a.gold)
    ids, h, s_in, gdraft = g["ids"], g["h"], g["s_in"], g["draft"]
    n = s_in.shape[0]
    P = a.P
    assert 2 <= P < n
    cache_dir = default_dir("v1")
    mesh = open_mesh("torus", trace_region_size=64 << 20)
    ok = True
    try:
        t0 = time.time()
        st = DeviceState(mesh, B=1, max_ctx=4096, layers=[MTP_LAYER], cache_dir=cache_dir)
        ds = DecodeStack(mesh, 1, st, cache_dir=cache_dir, layers=[MTP_LAYER], tiny=True, head=True,
                         head_dir=SM.head_dir())  # fmt: skip
        mp = SM.MtpPrefill(mesh, st, ds, PF.Opts(xp="kernel"))
        print(f"[m2] decode stack + MTP prefill ready in {time.time() - t0:.0f} s", flush=True)
        # ---- prefill rows 0 .. P-2 (row t: h[t] with x[t + 1]), chunked like the served prefill
        carry = PF.Carry()
        ds.park_l1()  # the prefill kernels' static CBs overlap the decode stack's L1 tensors (as Generator.prefill)
        t1 = time.time()
        for c0 in range(0, 0 if a.no_prefill else P - 1, a.chunk):
            S = min(a.chunk, P - 1 - c0)
            r = mp.pf.stream_in(h[c0 : c0 + S], mp.pf.padded(S))
            mp(None, r, ids[c0 + 1 : c0 + S + 1], S, c0, carry, 0)
            for t in r:
                ttnn.deallocate(t)
            carry.pos += S
        ttnn.synchronize_device(mesh)
        ds.restore_l1()
        print(f"[m2] MTP prefill of {P - 1} rows in {time.time() - t1:.2f} s ({mp.timing['chunks']} chunks)",
              flush=True)  # fmt: skip
        # ---- decode positions P-1 .. n-1 on the same state
        agree = acc = acc_g = 0
        for t in range(P - 1, n):
            st.decode.set(HS.DecodeState.rows([int(ids[t + 1])] + [0] * 31, [t] + [0] * 31, [(0, 0)] * 32,
                                              list(range(32)), [0.0] * 32, [1] * 32, [1.0] * 32))  # fmt: skip
            ds.stream.set(s_in[t : t + 1])
            ds.run()
            ttnn.synchronize_device(mesh)
            d = int(st.decode.get(0)[0, HS.S_TOK]) & 0xFFFFFFFF
            agree += d == int(gdraft[t])
            if t + 2 < len(ids):
                acc += d == int(ids[t + 2])
                acc_g += int(gdraft[t]) == int(ids[t + 2])
            if t < P + 3 or t % 32 == 0:
                print(f"[m2] t={t}: draft dev {d} cpu {int(gdraft[t])} next {int(ids[t + 2]) if t + 2 < len(ids) else -1}",
                      flush=True)  # fmt: skip
        m = n - (P - 1)
        print(f"[m2] {m} decoded positions after a {P}-token prefill: device draft == cpu draft {agree}/{m} "
              f"({agree / m:.3f}); draft-1 acceptance device {acc / max(m - 1, 1):.3f} vs cpu {acc_g / max(m - 1, 1):.3f}",
              flush=True)  # fmt: skip
        ok = agree / m >= a.min_agree
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
