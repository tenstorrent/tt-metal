# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""bfp8 codec of the PLE n-gram table rows (doc/AB_dtypes.md item 1), numpy only.

The values are those of tools/blockfloat.quantize_rows16(row, 7) (what the precision study measured): every 16
consecutive values of a 128-wide row share the exponent e = floor(log2(max |x|)), each value is q * 2^(e - 6) with
q = round_half_even(x / 2^(e - 6)) clamped to [-127, 127]. Stored per row as
  codes [128] u8: sign << 7 | |q|   (one DRAM page of 128 bytes per row)
  exps  [8]   u8: e + 127 (0 for an all-zero block)   (8 rows per 64-byte page: row r at byte (r % 8) * 8)
= 136 bytes per row instead of 256. Decoding is exact in bf16 (|q| < 2^7): for |q| != 0 with msb p (0..6),
bf16 = sign << 15 | (eb - 6 + p) << 7 | ((|q| << (7 - p)) & 0x7f), where eb = e + 127; the encoder asserts
eb - 6 >= 1, so every decoded value is a normal bf16 (or zero).
"""

import numpy as np

DIM, G = 128, 16


def encode(u16: np.ndarray):
    """u16 [n, 128] bf16 bits -> codes [n, 128] u8, exps [n, 8] u8"""
    n = u16.shape[0]
    x = (u16.astype(np.uint32) << 16).view(np.float32).reshape(n, DIM // G, G)
    ab = u16.reshape(n, DIM // G, G) & 0x7FFF
    amax = ab.max(axis=2)  # bf16 bits of the block max |x| (monotone in the value for non-negative bf16)
    eb = (amax >> 7).astype(np.int32)  # biased exponent of the block max (bf16 normal: floor(log2) + 127)
    nz = amax != 0
    assert not (nz & (eb == 0)).any(), "subnormal block max: not expected in the table"
    assert (eb[nz] - 6 >= 1).all(), "block exponent too small for a normal decode"
    assert (eb < 255).all(), "inf / nan in the table"
    step = np.ldexp(np.float32(1.0), (eb - 127 - 6).astype(np.int32)).astype(np.float32)[..., None]
    q = np.rint(x / np.where(nz[..., None], step, np.float32(1.0)))
    q = np.clip(q, -127, 127).astype(np.int32)
    q[~nz] = 0
    codes = (np.where(q < 0, 0x80, 0) | np.abs(q)).astype(np.uint8).reshape(n, DIM)
    exps = np.where(nz, eb, 0).astype(np.uint8)
    return codes, exps


def decode(codes: np.ndarray, exps: np.ndarray) -> np.ndarray:
    """codes [n, 128] u8, exps [n, 8] u8 -> bf16 bits [n, 128] u16 (the device kernel's arithmetic)"""
    n = codes.shape[0]
    c = codes.reshape(n, DIM // G, G).astype(np.int32)
    s, q = c >> 7, c & 0x7F
    p = np.zeros_like(q)
    for b in range(1, 7):
        p += (q >> b) > 0
    e = exps.astype(np.int32)[..., None] - 6 + p
    out = (s << 15) | (e << 7) | ((q << (7 - p)) & 0x7F)
    out[q == 0] = 0
    return out.astype(np.uint16).reshape(n, DIM)


def lut_bf16():
    """the kernel's 128-entry table: |q| -> p << 7 | mantissa (decode adds (eb - 6) << 7)"""
    q = np.arange(128)
    p = np.zeros_like(q)
    for b in range(1, 7):
        p += (q >> b) > 0
    return np.where(q == 0, 0, (p << 7) | ((q << (7 - p)) & 0x7F)).astype(np.uint16)


def pack_exps(exps: np.ndarray) -> np.ndarray:
    """exps [n, 8] -> [ceil(n / 8), 64] u8 (8 rows per 64-byte page)"""
    n = exps.shape[0]
    pad = (-n) % 8
    e = np.concatenate([exps, np.zeros((pad, 8), np.uint8)]) if pad else exps
    return e.reshape(-1, 64)


def self_check(u16: np.ndarray):
    """codec == tools/blockfloat.quantize_rows16(., 7) bitwise on these rows (the studied values)"""
    import torch

    from models.autoports.qwen_qwen4_35b_a3b.tools.blockfloat import quantize_rows16

    ref = quantize_rows16(torch.from_numpy((u16.astype(np.int32) << 16)).view(torch.float32), 7)
    codes, exps = encode(u16)
    mine = torch.from_numpy(decode(codes, exps).astype(np.int32) << 16).view(torch.float32)
    return torch.equal(ref, mine), int((ref != mine).sum())


# ---- the per-chip table (head-sharded as tools/ple_table_convert.py: chip c slot j = head 4c + j), from the checkpoint
CHIPS, HPC = 4, 4


def table_meta():
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

    ck = Checkpoint()
    pre = "layers.1.ple.ple_embedding."
    sizes = ck.text(pre + "ngram_heads_vocab_sizes", None).tolist()
    offs = ck.text(pre + "ngram_heads_offsets", None).tolist()
    return dict(rmax=max(sizes), dim=DIM, sizes=sizes, offsets=offs, chips=CHIPS, heads_per_chip=HPC, dtype="bfp8r1",
                layout="codes{j}.bin: .npy u8 [chips, rmax, 128]; exps{j}.bin: .npy u8 [chips, ceil(rmax / 8), 64] "
                "(tools/ple_bfp8.py)")  # fmt: skip


def encode_slot(j, tab=None, meta=None, threads=8, codes=None, exps=None, chunk=1 << 20):
    """head slot j of every chip -> codes [4, RMAX, 128] u8, exps [4, ceil(RMAX / 8), 64] u8 (rows past a head's size
    zero, never addressed). codes / exps: preallocated outputs (e.g. .npy memmaps) or None (host RAM)."""
    from concurrent.futures import ThreadPoolExecutor

    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint, NgramTable

    meta = meta or table_meta()
    tab = tab or NgramTable(Checkpoint())
    rmax, sizes, offs = meta["rmax"], meta["sizes"], meta["offsets"]
    re8 = (rmax + 7) // 8
    if codes is None:
        codes = np.zeros((CHIPS, rmax, DIM), np.uint8)
    if exps is None:
        exps = np.zeros((CHIPS, re8, 64), np.uint8)
    rps = tab.rows_per_shard
    jobs = []
    for c in range(CHIPS):
        h = HPC * c + j
        for a in range(0, sizes[h], chunk):  # chunk is a multiple of 8: exponent pages never straddle two jobs
            jobs.append((c, h, a, min(sizes[h], a + chunk)))

    def run(job):
        c, h, a, b = job
        g0, n = offs[h] + a, b - a
        src = np.empty((n, DIM), np.uint16)
        done = 0
        while done < n:
            s, r = (g0 + done) // rps, (g0 + done) % rps
            k = min(n - done, rps - r)
            src[done : done + k] = tab.maps[s][r : r + k]
            done += k
        cd, ex = encode(src)
        codes[c, a:b] = cd
        pe = pack_exps(ex)
        exps[c, a // 8 : a // 8 + len(pe)] = pe

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, jobs))
    return codes, exps


def convert(out_dir, threads=8):
    """the bfp8 cache: <out>/codes{j}.bin, exps{j}.bin (.npy), meta.json last (its presence marks a complete table)"""
    import json
    import os
    import time

    os.makedirs(out_dir, exist_ok=True)
    meta = table_meta()
    re8 = (meta["rmax"] + 7) // 8
    t0 = time.time()
    for j in range(HPC):
        pc, pe = os.path.join(out_dir, f"codes{j}.bin"), os.path.join(out_dir, f"exps{j}.bin")
        c = np.lib.format.open_memmap(pc + ".npy", mode="w+", dtype=np.uint8, shape=(CHIPS, meta["rmax"], DIM))
        e = np.lib.format.open_memmap(pe + ".npy", mode="w+", dtype=np.uint8, shape=(CHIPS, re8, 64))
        encode_slot(j, meta=meta, threads=threads, codes=c, exps=e)
        c.flush(), e.flush()
        del c, e
        os.replace(pc + ".npy", pc)
        os.replace(pe + ".npy", pe)
        print(f"slot {j} done ({time.time() - t0:.0f}s)", flush=True)
    meta["seconds"] = time.time() - t0
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
