# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``verdict_advance`` P2 on the ttsim SIMULATOR (ONE chip, functional, no timing): byte-exact against the HOST builders (``host_feed.LaneTables`` + ``ksplit`` for the 8 QSA tables, ``PleLaneRing._onehot`` for the 7
PLE masks), for both pairs (word 0 of the cfg row), then the audit mutants must be CAUGHT.

  nice -n 19 taskset -c 4-7,12-15 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run va_p2 -t 3000 -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/verdict_advance/p2_sim.py [--trials N] [--configs ...] [--mutants ...]

Configs (B, pool users, K): K = 1 = the plain [32, 2112] keep / fill tables, K > 1 = the K-split virtual-row tables (B = 4 K = 8 is the shipped default).  Every table starts as the host build of OTHER positions (stale values of the
previous round; dead rows of the K = 1 tables hold their constants), the masks start as garbage, pos_dev holds the NEXT round's positions; one P2 run; read everything back and compare BIT-EXACT (cos / sin / cosb32 / sinb32
as raw bf16 tile bytes incl. the face layout, it_pos, mt_row, keep_bits, fill, 7 masks incl. their padding columns).  Directed positions: pos = 0, pos = ctx - 3 (lane P = ctx - 2), every (pos + 1) % 4, cb = 511 / 512 / 513
(top-k saturation, tail columns past the body), block boundaries of the K-split.  The inputs (rope tables, pos_dev, cfg) must be unchanged.
One JSON line per check; the last is ``SUMMARY``.  Exit 0 = every shipped-kernel check exact and every requested mutant caught.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import LaneTables  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import PleLaneRing  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=8)
ap.add_argument("--configs", default="4:2:8,4:2:1,8:4:1,8:8:1,8:4:4,16:8:1,16:8:2")
ap.add_argument("--mutants", default="5,6,21,22,24,25,27,28,29")
ap.add_argument("--context", type=int, default=8192)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--pairs", default="0,1")
args = ap.parse_args()
CONFIGS = [tuple(int(x) for x in c.split(":")) for c in args.configs.split(",") if c]
MUTANTS = [int(m) for m in args.mutants.split(",") if m]
PAIRS = [int(p) for p in args.pairs.split(",")]
CTX = args.context + 128  # the chain's KV capacity (QsaShard ctx = context + 128)
NAMES = set(va.P2_NAMES)


def rec(**k):
    print(json.dumps(k), flush=True)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rep = ttnn.ReplicateTensorToMesh(mesh)
DRAM = ttnn.DRAM_MEMORY_CONFIG
rng = np.random.default_rng(args.seed)


def up(t, dtype, layout):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM, mesh_mapper=rep)


def u32(a):
    return torch.from_numpy((np.asarray(a, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.int32))


# rope tables of the chain: random bf16 (the values do not matter, the gather and the face layout do)
g = torch.Generator().manual_seed(args.seed)
ROPE_ROWS = args.context + 256
COS, SIN = torch.randn(ROPE_ROWS, 64, generator=g).bfloat16(), torch.randn(ROPE_ROWS, 64, generator=g).bfloat16()
cos_dev, sin_dev = va.upload_rope(mesh, COS), va.upload_rope(mesh, SIN)


def positions(B, n):
    """(pos [B], tag) cases: directed + random.  A lane's position P = pos + r (r in {0, 1}) must be <= CTX - 2."""
    out = []
    dv = (
        []
    )  # lengths = P + 1 around the block / top-k edges: cb in {511, 512, 513} x tails 0..3, the K-split block boundaries, the small positions
    for cb in (511, 512, 513):
        dv += [4 * cb + t for t in range(4)]
    dv += [256 * s + t for s in (1, 2, 3, 5, 7) for t in (0, 1)] + [1, 2, 3, 4, 5, 8, 9, 2047, 2048, 2049]
    dv = [v - 1 for v in dv if v >= 1]  # pos = length - 1
    for sh in range(0, len(dv), max(1, len(dv) // 8)):
        out.append((np.array([dv[(u + sh) % len(dv)] for u in range(B)]), f"dir{sh}"))
    out.append((np.zeros(B, dtype=np.int64), "pos0"))
    out.append((np.full(B, CTX - 3), "ctx_minus_3"))  # P = CTX - 2 on row 1: the last position LaneTables accepts
    out.append((np.arange(B) + 4 * 512 - 8, "topk_edge"))
    for i in range(n):
        out.append((rng.integers(0, CTX - 2, B), f"rand{i}"))
    return out


def build(B, users, k):
    """-> dict with the P2 inputs / outputs of one config."""
    h = B // 2
    shape = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 2112)
    si = qs.StepInputs(shape, 0, COS, SIN, h, 2)
    ks = ksp.KSplit(k, h * 2) if k > 1 else None
    names = set(NAMES)
    fast = LaneTables(si, names, ks=ks)
    return dict(B=B, h=h, users=users, k=k, si=si, ks=ks, fast=fast, shape=shape)


def lane_list(B, h, pos, pair):
    return [int(pos[pair * h + i // 2]) + i % 2 for i in range(2 * h)]


def host_tables(c, pos, pair):
    return c["fast"](lane_list(c["B"], c["h"], pos, pair))


def make_tensors(c):
    ref0 = host_tables(c, rng.integers(0, CTX - 2, c["B"]), 0)  # stale values: the previous round's
    inp = {}
    for n in va.P2_NAMES:
        t, dt, lay = ref0[n]
        inp[n] = up(t, dt, lay)
    masks = [up(torch.zeros(9, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(va.P2_MASKS)]
    pos_dev = up(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    cfg = va.upload_cfg(mesh, [0])
    return inp, masks, pos_dev, cfg


def put(host_t, dev):
    ttnn.copy_host_to_device_tensor(host_t, dev)


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else (t.to(torch.int64) & 0xFFFFFFFF)


def check(c, tabs, pos, pair, tag, p2, inp, masks, pos_dev, cfg):
    B = c["B"]
    # garbage masks, stale tables stay; the cfg row names the pair of this "device"
    for m in masks:
        put(
            ttnn.from_torch((torch.rand(9, 1, 32, 32) + 0.5).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            m,
        )
    pd = np.zeros(32, dtype=np.int64)
    pd[:B] = pos
    pd[31] = 0
    put(ttnn.from_torch(u32(pd).reshape(1, 1, 1, 32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), pos_dev)
    cf = torch.zeros(1, 1, 1, va.P2_CFG_WORDS, dtype=torch.int32)
    cf[..., 0] = pair
    put(ttnn.from_torch(cf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), cfg)
    p2.run()
    ref = host_tables(c, pos, pair)
    bad = []
    for n in va.P2_NAMES:
        want = ref[n][0]
        got = ttnn.to_torch(inp[n])
        if tuple(got.shape) != tuple(want.shape):
            got = got.reshape(want.shape)
        if not torch.equal(bits(got), bits(want)):
            bad.append(n)
    ring = PleLaneRing.__new__(PleLaneRing)
    for m, off in enumerate(va.mask_offsets()):
        want = va.mask_tiles([(int(p) + off) % 9 for p in pos])
        ref_logical = ring._onehot([int(p) + off for p in pos])  # the host's [9, 1, 32, 1]
        assert torch.equal(want[:, :, :1].float().reshape(ref_logical.shape), ref_logical)
        got = ttnn.to_torch(masks[m]).reshape(9, 32, 32)
        if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
            bad.append(f"mask{m}")
    if not torch.equal(bits(ttnn.to_torch(pos_dev).reshape(32)), bits(torch.from_numpy(pd))):
        bad.append("pos_dev_modified")
    if not torch.equal(bits(ttnn.to_torch(cos_dev)), bits(COS)) or not torch.equal(
        bits(ttnn.to_torch(sin_dev)), bits(SIN)
    ):
        bad.append("rope_modified")
    return bad


def make_p2(c, tens, mutant=0):
    inp, masks, pos_dev, cfg = tens
    return va.TablesP2(
        mesh, B=c["B"], h=c["h"], rpu=2, pool_lanes=c["users"] * 2, ratio=4, topk=512, ctx=CTX, pos_dev=pos_dev, cfg=cfg, masks=masks, inp=inp,
        rope=(cos_dev, sin_dev), ks=c["ks"], mutant=mutant,
    )  # fmt: skip


t0 = time.time()
rec(ev="open", args=vars(args), l1_bytes=va.p2_l1_bytes())
exact_fail = total = surviving = 0
built = {}
for B, users, k in CONFIGS:
    c = build(B, users, k)
    tens = make_tensors(c)
    p2 = make_p2(c, tens)
    built[(B, users, k)] = (c, tens)
    for pair in PAIRS:
        for pos, tag in positions(B, args.trials):
            bad = check(c, None, pos, pair, tag, p2, *tens)
            total += 1
            exact_fail += bool(bad)
            rec(ev="check", B=B, users=users, K=k, pair=pair, tag=tag, jobs=p2.n_jobs, cores=p2.cores, bad=bad)
for m in MUTANTS:
    caught = n = 0
    for B, users, k in CONFIGS:
        if m == 25 and k == 1:
            continue  # the empty-row dummy key exists in K-split rows only
        if (B, users, k) not in ((4, 2, 8), (8, 4, 1), (16, 8, 1)) and k != 8:
            continue  # the mutants run on the shipped geometries
        c, tens = built[(B, users, k)]
        pm = make_p2(c, tens, mutant=m)
        for pair in PAIRS:
            for pos, tag in positions(B, 2):
                n += 1
                caught += bool(check(c, None, pos, pair, tag, pm, *tens))
    rec(ev="mutant", m=m, caught=bool(caught), mismatching_cases=caught, cases=n)
    if not caught:
        exact_fail += 1000
        surviving += 1
rec(
    ev="SUMMARY",
    sim=1,
    checks=total,
    exact_fail=exact_fail,
    mutants_surviving=surviving,
    secs=round(time.time() - t0, 1),
)
ttnn.close_mesh_device(mesh)
sys.exit(1 if exact_fail else 0)
