# SPDX-License-Identifier: Apache-2.0
"""Decode step part by part against its DRAM floor, from a chain timestamp file (no ttnn; python -I).

  python -I scripts/roofline.py work/logs/decode/ts_chain_b1_c32768.pt --batch 1 --ctx 32768 [--step-ms 29.8]

Parts: per layer kind, the weight stream (layer matrices at 512 GB/s), the attention KV read, the time the M engine
waits for attention beyond what its ring hides, the layer tail, the gaps between programs, the LM head.
"""
import argparse

import torch

BW = 512e9
W_SLIDING = 238.1e6  # bfp8 bytes of one sliding layer's matrices
W_FULL = 256.9e6
W_LM = 1.0695e9


def kv_bytes(kind, ctx, B, tile_bytes=1088):
    per_el = tile_bytes / 1024
    if kind == "sliding":
        return B * min(ctx, 1024) * 8 * 256 * 2 * per_el
    return B * ctx * 512 * 2 * per_el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ts")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--step-ms", type=float, default=None, help="measured traced step (for the unattributed rest)")
    ap.add_argument("--kv-tile-bytes", type=int, default=2048, help="KV cache tile bytes: bf16 2048, bfp8 1088")
    a = ap.parse_args()
    T = torch.load(a.ts)
    base = T[:, :, 0].min()
    us = lambda v: (((v - base) % (1 << 32)) / 1350)
    start = lambda i: us(T[i, :16, 31]).min().item() if i > 0 else us(T[i, :16, 0]).min().item()
    end = lambda i: us(T[i, :16, 51 if i == 0 else 47]).max().item()
    rows = []
    tot_floor = 0.0
    for kind, sel, wb in (
        ("sliding", [i for i in range(48) if i % 6 != 5], W_SLIDING),
        ("full", [i for i in range(48) if i % 6 == 5], W_FULL),
    ):
        span = sum(end(i) - start(i) for i in sel)
        kvb = kv_bytes(kind, a.ctx, a.batch, a.kv_tile_bytes) * len(sel)
        floor = (wb * len(sel) + kvb) / BW * 1e6
        tot_floor += floor
        drain = sum(us(T[i, :16, 15]).max().item() - start(i) for i in sel)
        rows.append(
            (
                f"{kind} layers ({len(sel)})",
                span,
                floor,
                f"weights {wb * len(sel) / 1e9:.2f} GB + KV "
                f"{kvb / 1e9:.2f} GB; weight stream drained at {drain / len(sel):.0f} us/layer, "
                f"tail {(span - drain) / len(sel):.0f} us/layer",
            )
        )
    gaps = sum(start(i + 1) - end(i) for i in range(47))
    rows.append(("program gaps (47)", gaps, 0.0, "dispatch between layer programs"))
    if T.shape[0] > 48:
        lm0, lm1 = us(T[48, :16, 31]).min().item(), us(T[48, :16, 47]).max().item()
        rows.append(("LM head", lm1 - lm0, W_LM / BW * 1e6, f"gap from layer 47 {lm0 - end(47):.1f} us"))
        tot_floor += W_LM / BW * 1e6
    meas = sum(r[1] for r in rows)
    print(f"{'part':24s} {'measured ms':>12s} {'floor ms':>9s} {'gap ms':>8s}  note")
    for name, m, f, note in rows:
        print(f"{name:24s} {m / 1e3:12.3f} {f / 1e3:9.3f} {(m - f) / 1e3:8.3f}  {note}")
    print(f"{'sum':24s} {meas / 1e3:12.3f} {tot_floor / 1e3:9.3f} {(meas - tot_floor) / 1e3:8.3f}")
    if a.step_ms:
        print(
            f"traced step {a.step_ms:.3f} ms; outside the device stamps (embedding/sampler/host): "
            f"{a.step_ms - meas / 1e3:.3f} ms; DRAM util {tot_floor / 1e3 / a.step_ms:.3f}"
        )


if __name__ == "__main__":
    main()
