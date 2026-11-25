# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe: tie order of the stock merge topk_large_indices (k=512, W=4096, bf16 RM [R,1,1,W] viewed [1,1,R,W]) vs the B36 stamp model (sign-magnitude value, LLK stamp). Prints, per case and chunk size, set/order equality."""
import pytest
import torch

import ttnn

K, W, R = 512, 4096, 4
DEV = [{"l1_small_size": 16384, "trace_region_size": 10_000_000}]


def stamp(p, ch):
    c, o = divmod(p, ch)
    tile = o // 1024
    w = o % 1024
    face, wf = w // 256, w % 256
    r16, c16 = wf // 16, wf % 16
    return ((face // 2) * 16 + r16) | (tile << 5) | (((face % 2) * 16 + c16) << 6) | (c << 11)


def model(v, ch, k=K, skipinf=True):
    ent = []
    for p in range(len(v)):
        vb = int(v[p]) & 0xFFFF
        if vb == 0xFF80 and skipinf:
            continue
        if vb == 0x8000:
            vb = 0  # -0.0 compares as +0.0
        mag = ((vb & 0x7FFF) << 16) | stamp(p, ch)
        ent.append(((0, -mag) if vb >> 15 else (1, mag), p))
    ent.sort(reverse=True)
    return [p for _, p in ent[:k]]


def cases():
    g = torch.Generator().manual_seed(1)
    out = {}
    out["allpos"] = torch.full((R, W), 3.0)
    out["allneg"] = torch.full((R, W), -3.0)
    out["zeros"] = torch.zeros(R, W)
    out["lev3"] = torch.randint(0, 3, (R, W), generator=g).float()
    out["lev3neg"] = -torch.randint(0, 3, (R, W), generator=g).float()
    out["negnz"] = -torch.randint(1, 4, (R, W), generator=g).float()
    out["neg30"] = -torch.randint(1, 30, (R, W), generator=g).float()
    out["pm0"] = torch.where(torch.rand(R, W, generator=g) < 0.5, torch.tensor(0.0), torch.tensor(-0.0))
    out["pm0one"] = torch.randint(0, 3, (R, W), generator=g).float() * torch.where(
        torch.rand(R, W, generator=g) < 0.5, 1.0, -1.0
    )
    out["lev8mix"] = torch.randint(-4, 4, (R, W), generator=g).float()
    out["lev30"] = torch.randint(0, 30, (R, W), generator=g).float()
    t = torch.randint(0, 5, (R, W), generator=g).float()
    t[:, 2500:] = float("-inf")
    out["inftail"] = t
    t = torch.randint(0, 5, (R, W), generator=g).float()
    t[:, 300:] = float("-inf")
    out["fewvalid"] = t
    return {k: v.to(torch.bfloat16) for k, v in out.items()}


@pytest.mark.parametrize("device_params", DEV, indirect=True)
@pytest.mark.timeout(1200)
def test_tie_probe(device):
    for name, x in cases().items():
        t = ttnn.from_torch(
            x.reshape(1, 1, R, W),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pos = ttnn.to_torch(ttnn.experimental.topk_large_indices(t, k=K)).reshape(R, K).long()
        for ch in (512,):
            se = oe = 0
            for r in range(R):
                v = x[r].view(torch.int16)
                m = model(v, ch)
                gp = [p for p in pos[r].tolist() if p < W and int(v[p]) & 0xFFFF != 0xFF80]
                se += set(gp) == set(m)
                oe += gp == m
            fe = fo = nge = 0
            for r in range(R):
                v = x[r].view(torch.int16)
                m = model(v, ch, skipinf=False)
                gp = pos[r].tolist()
                nge += sum(p >= W for p in gp)
                fe += set(gp) == set(m)
                fo += gp == m
            print(f"TIE-FULL {name} set_eq={fe}/{R} order_eq={fo}/{R} n_sentinel_pos={nge}", flush=True)
            print(f"TIE {name} ch={ch} set_eq={se}/{R} order_eq={oe}/{R}", flush=True)
