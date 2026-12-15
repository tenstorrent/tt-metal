# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import math

TILE = 32
DRAM = 8
L1MAX = 1_572_864
HEAD = 64_000
IN0MAX = 8


def ru(a, b):
    return b * math.ceil(a / b)


def lgd(n, m=8):
    for d in range(m, 0, -1):
        if n % d == 0:
            return d
    return 1


def pnt(n):
    return ru(n, TILE * DRAM) // TILE


def grid(kt, nt, mr=8, mc=8):
    pos = [c for c in range(1, mr * mc + 1) if kt % c == 0 and nt % c == 0]
    pos.sort(reverse=True)
    for c in pos:
        for r in range(1, mr + 1):
            if c % r == 0 and c // r <= mc:
                return r, c // r


def tsb(bf8):
    return 1088 if bf8 else 2048


def est(nt, in0, bf8):
    return math.ceil(nt / DRAM) * in0 * 3 * ru(tsb(bf8), 64) + 200_000


def in0w(k, n, nc, bf8):
    kpc = max(1, (k // TILE) // nc)
    nt = pnt(n)
    b = L1MAX - HEAD
    in0 = lgd(kpc, IN0MAX)
    while in0 > 1 and est(nt, in0, bf8) > b:
        in0 = lgd(kpc, in0 - 1)
    kt = k // TILE
    for bw in range(min(16, kt), in0, -1):
        if kt % bw:
            continue
        if kpc % bw and bw % kpc:
            continue
        if est(nt, bw, bf8) <= b:
            return bw
    return in0


def pc(k, n, bf8):
    r, c = grid(k // TILE, pnt(n))
    nc = r * c
    ok = (k // TILE) % nc == 0 and (k // nc) % TILE == 0 and pnt(n) % nc == 0
    return dict(
        grid=(c, r),
        num_cores=nc,
        in0_block_w=in0w(k, n, nc, bf8),
        per_core_M=1,
        per_core_N=math.ceil(n / (TILE * nc)),
        act_shard=(32, k // nc),
        can=ok,
    )


for name, k, n in [
    ("31B wqkv_s", 5376, 4096),
    ("31B wqkv_g", 5376, 5120),
    ("31B o_s", 2048, 5376),
    ("31B o_g", 4096, 5376),
    ("31B gu", 5376, 10752),
    ("31B down", 5376, 5376),
    ("12B wqkv_s", 3840, 2048),
    ("12B wqkv_g", 3840, 3072),
    ("12B o_s", 1024, 3840),
    ("12B o_g", 2048, 3840),
    ("12B gu", 3840, 7680),
    ("12B down", 3840, 3840),
]:
    print(name, "bfp8", pc(k, n, True), "bf16", pc(k, n, False))
