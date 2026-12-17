# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E R2 (D-749): ``DraftFused.sdpa_decode`` (``ttnn.transformer.scaled_dot_product_attention_decode``: is_causal=False + the additive window mask, parallel over the batch AND the key chunks) against the fp32 torch softmax and the stock
flash SDPA, at the REAL ring geometry (B = 4 lanes, 32 packed q rows (4 heads x 8), hd 128, RS 2080). Cases: STEADY (every lane's window full), EARLY (positions < the window: whole k-chunks fully masked, the trap of a chunked online softmax),
COLD (a lane whose ring holds keys from ``lo`` on). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_wide_g2c && source $CLAUDE_JOB_DIR/tmp/g2c_env.sh && g2c_tree_env
    nice -n 19 taskset -c 4-7 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_dec -t 1500 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/attn_decode_sim.py [--chunks 32] [--cores 16]

PCC of each (k_chunk, cores) variant and case against the fp32 torch reference; PASS when every variant >= 0.999 (the stock kernel's own PCC is reported next to it). One SUMMARY line."""

import argparse
import sys
import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused

ap = argparse.ArgumentParser()
ap.add_argument("--rs", type=int, default=2080)
ap.add_argument("--window", type=int, default=2048)
ap.add_argument("--chunks", default="32")
ap.add_argument("--cores", default="16")
ap.add_argument("--diag", action="store_true", help="also compare against references with the mask of row 0 broadcast")
ap.add_argument("--nostock", action="store_true", help="skip the stock SDPA comparison (the sim is slow)")
a = ap.parse_args()
t0 = time.time()
B, NH, HD, RS = 4, 4, 128, a.rs
dev = open_dev()
g = torch.Generator().manual_seed(3)
up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
    x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
q = (torch.randn(B, 1, NH * 8, HD, generator=g) * 1.0).to(torch.bfloat16)
k = (torch.randn(B, 1, RS, HD, generator=g) * 1.0).to(torch.bfloat16)
v = (torch.randn(B, 1, RS, HD, generator=g) * 1.0).to(torch.bfloat16)
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
CASES = dict(
    steady=([RS + 37 * u for u in range(B)], None),
    early=([5, 100, 2047, 2100], None),
    cold=([3000, 3000, 3000, 3000], [0, 2990, 0, 2000]),
    nomask=(
        [RS + 37 * u for u in range(B)],
        "zeros",
    ),  # diagnostic: the additive mask is all zeros (every key visible): isolates the key-chunk coverage / the cross-core reduction from the mask indexing
)


def make_mask(p_blk, lo):
    m = R.additive_mask(
        p_blk, 8, RS, a.window, heads=NH, dtype=torch.bfloat16, lo=None if isinstance(lo, str) else lo
    ).unsqueeze(
        1
    )  # [B, 1, 32, RS]
    return torch.zeros_like(m) if isinstance(lo, str) else m


def pcc(x, y):
    x, y = x.float().flatten(), y.float().flatten()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


res, rows = {}, []
for kc in [int(c) for c in a.chunks.split(",")]:
    for cores in [int(c) for c in a.cores.split(",")]:
        stub = SimpleNamespace(
            lanes=B,
            cfg=SimpleNamespace(hd=HD, ring_slots=RS),
            ckc_sdpa=ckc,
            sdpa_dpc=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(11, 10),
                q_chunk_size=32,
                k_chunk_size=kc,
                exp_approx_mode=False,
                max_cores_per_head_batch=cores,
            ),
        )
        for case, (p_blk, lo) in CASES.items():
            mask = make_mask(p_blk, lo)
            sc = torch.einsum("bxqd,bxsd->bxqs", q.float() * HD**-0.5, k.float()) + mask.float()
            ref = torch.einsum("bxqs,bxsd->bxqd", torch.softmax(sc, -1), v.float())
            got = ttnn.to_torch(DraftFused.sdpa_decode(stub, up(q), up(k), up(v), up(mask)))
            key = f"kc{kc}_c{cores}_{case}"
            if (
                a.diag
            ):  # which mask does the kernel apply? every row with row 0's / row (h, 0)'s mask, or the true per-row one
                for nm, mk in (
                    ("NOMASK", torch.zeros_like(mask)),
                    ("row0_bcast", mask[:, :, 0:1].expand(-1, -1, 32, -1)),
                    (
                        "headrow0",
                        mask.reshape(B, 1, NH, 8, RS)[:, :, :, 0:1].expand(-1, -1, -1, 8, -1).reshape(B, 1, 32, RS),
                    ),
                ):
                    sc2 = torch.einsum("bxqd,bxsd->bxqs", q.float() * HD**-0.5, k.float()) + mk.float()
                    r2 = torch.einsum("bxqs,bxsd->bxqd", torch.softmax(sc2, -1), v.float())
                    print(f"  diag {key}: PCC vs {nm}-masked reference {pcc(got, r2):.6f}", flush=True)
            res[key] = pcc(got, ref)
            fin = bool(torch.isfinite(got.float()).all())
            print(
                f"decode {key}: PCC {res[key]:.6f} maxerr {float((got.float() - ref).abs().max()):.4f} finite={fin} {time.time() - t0:.0f}s",
                flush=True,
            )
            res[key] = res[key] if fin else 0.0
if not a.nostock:
    kc = max(c for c in range(32, min(RS, 416) + 1, 32) if RS % c == 0)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(11, 10), q_chunk_size=32, k_chunk_size=kc, exp_approx_mode=False
    )
    for case, (p_blk, lo) in CASES.items():
        mask = make_mask(p_blk, lo)
        sc = torch.einsum("bxqd,bxsd->bxqs", q.float() * HD**-0.5, k.float()) + mask.float()
        ref = torch.einsum("bxqs,bxsd->bxqd", torch.softmax(sc, -1), v.float())
        stock = ttnn.to_torch(
            ttnn.transformer.scaled_dot_product_attention(
                up(q),
                up(k),
                up(v),
                attn_mask=up(mask),
                is_causal=False,
                scale=HD**-0.5,
                program_config=pc,
                compute_kernel_config=ckc,
            )
        )
        print(f"stock {case}: PCC {pcc(stock, ref):.6f}", flush=True)
close_dev(dev)
ok = all(x >= 0.999 for x in res.values())
print(
    f"SUMMARY sim=1 attn_decode rs={RS} "
    + " ".join(f"{k_}={v_:.6f}" for k_, v_ in res.items())
    + f" {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(0 if ok else 1)
