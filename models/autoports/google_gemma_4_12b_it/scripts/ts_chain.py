# SPDX-License-Identifier: Apache-2.0
"""Per-layer timeline of the traced decode chain from M-core wall-clock stamps (no ttnn; run with python -I).

Produce stamps: GEMMA4_TS=1 python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_sweep --points 1:4096
then: python -I scripts/ts_chain.py work/logs/decode/ts_chain_b1_c4096.pt
Writer slots (layers >= 1): 31 program start, 32 last QKV tile sent, 33 attention output arrived (SEM_ATTN), 47 end.
"""
import sys

import torch

T = torch.load(sys.argv[1])
base = T[:, :, 0].min()
us = lambda v: (((v - base) % (1 << 32)) / 1350)
end = lambda i: us(T[i, :16, 51 if i == 0 else 47]).max().item()
start = lambda i: us(T[i, :16, 31]).min().item()
gaps = [start(i + 1) - end(i) for i in range(47)]
print(f"program gaps: mean {sum(gaps) / 47:.1f} us, first 12 {[round(g, 1) for g in gaps[:12]]}")
for kind, sel in (("sliding", [i for i in range(1, 48) if i % 6 != 5]), ("full", [i for i in range(48) if i % 6 == 5])):
    a = [(us(T[i, :16, 33]).max() - us(T[i, :16, 32]).max()).item() for i in sel]
    q = [us(T[i, :16, 32]).max().item() - start(i) for i in sel]
    sp = [end(i) - start(i) for i in sel]
    print(
        f"{kind}: last QKV tile at {sum(q) / len(q):.1f} us, attention output +{sum(a) / len(a):.1f} us after "
        f"(min {min(a):.1f} max {max(a):.1f}), layer span {sum(sp) / len(sp):.1f} us"
    )
