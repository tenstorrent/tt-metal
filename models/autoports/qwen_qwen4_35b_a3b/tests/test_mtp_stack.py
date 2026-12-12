# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M1 (speculative decoding, workstream S): the MTP drafter's decoder layer 40 on device vs the CPU reference.

A DecodeStack over layers=[40] alone (weights: the checkpoint's mtp.layers.0.* captured as weight-cache layer_40 via
tt/spec_mtp.MtpCheckpoint; its own QSA KV in a DeviceState(layers=[40])), driven one position per step from empty KV
with the golden input rows s_in[t] = MTP stream_in(h[t], x[t+1]) at position t (tools/m1_gold.py, CPU). Per step: the
stream after the layer vs the golden s_out[t] (PCC), and the draft argmax lm_head(mtp mixer(stream)) computed on the
host from the device stream vs the golden draft and vs the realized next token x[t+2].

Pass: PCC >= --min-pcc on every step, draft agreement with the CPU reference >= --min-agree.

Run (serving env): devjob.sh m1 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_mtp_stack \
    --gold /home/mvasiljev/qwen4_spec/data/m1/gold_03.pt
"""

from __future__ import annotations

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import MTP_LAYER, DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import gr_reference
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--steps", type=int, default=0, help="positions to run (0 = all golden rows)")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--min-pcc", type=float, default=0.99)
    ap.add_argument("--min-agree", type=float, default=0.95)
    ap.add_argument("--trace", action="store_true", help="steps >= 1 as the replayed trace")
    ap.add_argument(
        "--head",
        action="store_true",
        help="M1b: the MTP head on device too (MTP mixer + lm_head + top-1 sampler, weight cache "
        "spec_mtp.head_dir()); the draft is the head's token, the stream is not compared",
    )
    a = ap.parse_args()
    g = torch.load(a.gold)
    ids, s_in, s_out, gdraft = g["ids"], g["s_in"], g["s_out"], g["draft"]
    n = s_in.shape[0] if a.steps <= 0 else min(a.steps, s_in.shape[0])

    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.spec_mtp import MtpHeadWeights

    ck = Checkpoint()
    hw = MtpHeadWeights.load(ck)
    lm_head = ck.get("lm_head.weight").float()

    def draft_of(stream):  # host: MTP mixer (no inject) + the target's lm_head
        _, _, x, _ = gr_reference(stream.float(), hw.mixer)
        return (x @ lm_head.T).argmax(-1)

    cache_dir = default_dir("v1")
    mesh = open_mesh("torus", trace_region_size=64 << 20)
    ok = True
    try:
        t0 = time.time()
        st = DeviceState(mesh, B=1, max_ctx=a.max_ctx, layers=[MTP_LAYER], cache_dir=cache_dir)
        from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM

        ds = DecodeStack(mesh, 1, st, cache_dir=cache_dir, layers=[MTP_LAYER], tiny=True, head=a.head,
                         head_dir=SM.head_dir() if a.head else None)  # fmt: skip
        print(f"[m1] state + stack in {time.time() - t0:.0f} s (weights {ds.load_s:.1f} s, build {ds.build_s:.1f} s)",
              flush=True)  # fmt: skip
        worst, agree, agree_tok, gold_tok, traced = 1.0, 0, 0, 0, False
        for t in range(n):
            st.decode.set(HS.DecodeState.rows([int(ids[t + 1])] + [0] * 31, [t] + [0] * 31, [(0, 0)] * 32,
                                              list(range(32)), [0.0] * 32, [1] * 32, [1.0] * 32))  # fmt: skip
            ds.stream.set(s_in[t : t + 1])
            if a.trace and t >= 1:
                if not traced:
                    ds.capture()
                    traced = True
                ds.replay(blocking=True)
            else:
                ds.run()
            ttnn.synchronize_device(mesh)
            if a.head:  # the head's top-1 draw (top_k 1) is the draft; it overwrote the stream (next embedding)
                d = int(st.decode.get(0)[0, HS.S_TOK]) & 0xFFFFFFFF
                p = 1.0
            else:
                out = ds.stream.get(0)[:1].float()
                p = pcc(out, s_out[t : t + 1])
                if not torch.isfinite(out).all():
                    p = float("-inf")
                d = int(draft_of(out)[0])
            worst = min(worst, p)
            agree += d == int(gdraft[t])
            if t + 2 < len(ids):
                agree_tok += d == int(ids[t + 2])
                gold_tok += int(gdraft[t]) == int(ids[t + 2])
            if t < 4 or t % 64 == 0 or p < a.min_pcc:
                print(f"[m1] t={t}: pcc {p:.6f}, draft dev {d} cpu {int(gdraft[t])} next {int(ids[t + 2]) if t + 2 < len(ids) else -1}",
                      flush=True)  # fmt: skip
        m = max(n - 1, 1)
        print(f"[m1] {n} positions: worst pcc {worst:.6f}; device draft == cpu draft {agree}/{n} ({agree / n:.3f}); "
              f"draft-1 acceptance (== next token) device {agree_tok / m:.3f} vs cpu {gold_tok / m:.3f}", flush=True)  # fmt: skip
        ok = worst >= a.min_pcc and agree / n >= a.min_agree
        # timing of the layer alone (traced; the state keeps advancing: numbers only)
        if not traced:
            ds.capture()
        ds.replay(blocking=True)
        t1 = time.perf_counter()
        for _ in range(50):
            ds.replay()
        ttnn.synchronize_device(mesh)
        print(
            f"[m1] layer 40{' + MTP head' if a.head else ' alone'}, B=1: {(time.perf_counter() - t1) / 50 * 1e3:.3f} ms per replay",
            flush=True,
        )
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
