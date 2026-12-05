# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU check of the page / word index maps of the hc_prefill kernels (no device, plain python): emulates the kernels' address
arithmetic on tile-packed numpy arrays and compares with the torch maths.  python k1_index_check.py"""
import torch

T = 32


def to_pages(m):  # [rows, cols] -> [rt * ct, 32, 32], page = rt * ct_tiles + ct
    r, c = m.shape
    return m.reshape(r // T, T, c // T, T).permute(0, 2, 1, 3).reshape(-1, T, T)


def word(t, r, c):  # bf16 tile element (r, c): 16-bit word index inside the tile (faces 16 x 16)
    return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)


def face_flat(tile):  # tile [32, 32] -> 1024 words in face order
    out = torch.empty(1024)
    for r in range(T):
        for c in range(T):
            out[word(0, r, c)] = tile[r, c]
    return out


def check(M):
    mt = M // T
    torch.manual_seed(0)
    R = torch.randn(4, M, 2048)
    # R [1,4,M,2048] pages: (b * mt + rt) * 64 + ht
    Rp = torch.cat([to_pages(R[b]) for b in range(4)])
    # ---- norm: unit (b, rt) writes the flat [M, 8192] page rt * 256 + b * 64 + ht
    flat_pages = torch.zeros(mt * 256, T, T)
    for b in range(4):
        for rt in range(mt):
            for ht in range(64):
                flat_pages[rt * 256 + b * 64 + ht] = Rp[(b * mt + rt) * 64 + ht]
    flat = flat_pages.reshape(mt, 256, T, T).permute(0, 2, 1, 3).reshape(M, 8192)
    assert torch.equal(flat, R.permute(1, 0, 2).reshape(M, 8192)), "norm flat map"
    # gamma pages [256, 32] -> tile row 0 words
    g = torch.randn(256, 32)
    for b in (0, 3):
        for ht in (0, 17, 63):
            tile = torch.zeros(1024)
            src = g[b * 64 + ht]
            for i in range(16):
                tile[i] = src[i]
                tile[256 + i] = src[16 + i]
            ref = face_flat(torch.cat([src.reshape(1, 32), torch.zeros(31, 32)]))
            assert torch.equal(tile[:1024].reshape(-1)[[word(0, 0, c) for c in range(32)]], src), "gamma row"
            assert torch.equal(tile[[word(0, 0, c) for c in range(32)]], ref[[word(0, 0, c) for c in range(32)]])
    # ---- gate: weights [288, 8192] pages kt * 256 + b * 64 + ht, lr [M, 288] pages rt * 9 + kt
    W = torch.randn(288, 8192)
    Wp = to_pages(W)
    lr = torch.randn(M, 288)
    lp = to_pages(lr)
    cols = 8
    block = torch.zeros(M, 2048)
    bp = torch.zeros(mt * 64, T, T)
    for ht0 in range(0, 64, cols):
        slots = torch.zeros(cols * 4 * 8, T, T)
        for j in range(cols):
            for b in range(4):
                for kt in range(8):
                    slots[(j * 4 + b) * 8 + kt] = Wp[kt * 256 + b * 64 + ht0 + j]
        for rt in range(mt):
            lt = torch.stack([lp[rt * 9 + kt] for kt in range(8)])
            for j in range(cols):
                acc = torch.zeros(4, T, T)
                for b in range(4):
                    for kt in range(8):
                        acc[b] += lt[kt] @ slots[(j * 4 + b) * 8 + kt]
                bp[rt * 64 + ht0 + j] = torch.sigmoid(acc).sum(0)
    got = bp.reshape(mt, 64, T, T).permute(0, 2, 1, 3).reshape(M, 2048)
    ref = sum(torch.sigmoid(lr[:, :256] @ W[:256, b * 2048 : (b + 1) * 2048]) for b in range(4))
    assert torch.allclose(got, ref, atol=1e-3), "gate map"
    # ---- write: injection [M, 4] -> tile (rt, 0); coefficient tile b col 0 from word row_start + b
    inj = torch.randn(M, 4)
    inj_pad = torch.cat([inj, torch.zeros(M, 28)], 1)
    ip = to_pages(inj_pad)
    for rt in (0, mt - 1):
        src = face_flat(ip[rt])
        for b in range(4):
            dst = torch.zeros(1024)
            for r in range(T):
                rs = (r >> 4) * 512 + (r & 15) * 16
                dst[rs] = src[rs + b]
            col0 = torch.stack([dst[word(0, r, 0)] for r in range(T)])
            assert torch.equal(col0, inj[rt * T : (rt + 1) * T, b]), "coef col0"
    # output pages (b * mt + rt) * 64 + first + j covered exactly once
    seen = set()
    chunks = 64 // cols
    for u in range(mt * chunks):
        rt, first = u // chunks, (u % chunks) * cols
        for b in range(4):
            for j in range(cols):
                seen.add((b * mt + rt) * 64 + first + j)
    assert seen == set(range(4 * mt * 64)), "write coverage"
    print(f"M={M}: ok")


for M in (32, 96, 256):
    check(M)
