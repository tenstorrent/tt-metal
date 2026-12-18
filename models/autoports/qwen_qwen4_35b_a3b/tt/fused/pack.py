# SPDX-License-Identifier: Apache-2.0
"""Bank-packed weight blobs for the fused decode programs.

An interleaved DRAM tensor puts page p in bank p % NB at row p // NB, so pages p0, p0 + NB, p0 + 2 NB, ... are
consecutive addresses in one bank. pack_blobs() lays each core's tile list out that way: the core reads its whole
slice with one noc_async_read of n * tile_bytes starting at page p0 (bank-local, no per-tile issue cost).
"""
import torch

NB = 8  # DRAM banks per Blackhole chip


def tiles_of(w):
    """[K, N] -> [K/32, N/32, 32, 32] tile grid."""
    K, N = w.shape
    return w.reshape(K // 32, 32, N // 32, 32).permute(0, 2, 1, 3)


def pack_blobs(blobs, banks, nb=NB):
    """blobs: list of [n_i, 32, 32] tile stacks (one per reader); banks: bank per blob.
    Returns (tensor [npages * 32, 32] in page order, list of first page per blob)."""
    rows = [0] * nb
    place = []
    for b, bank in zip(blobs, banks):
        place.append((bank, rows[bank]))
        rows[bank] += b.shape[0]
    nrow = max(rows)
    out = torch.zeros(nrow * nb, 32, 32, dtype=blobs[0].dtype)
    p0 = []
    for b, (bank, r0) in zip(blobs, place):
        idx = (torch.arange(b.shape[0]) + r0) * nb + bank
        out[idx] = b
        p0.append(r0 * nb + bank)
    return out.reshape(nrow * nb * 32, 32), p0


def balanced_banks(sizes, nb=NB):
    """Greedy: largest blob first onto the least-loaded bank."""
    load = [0] * nb
    banks = [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        b = min(range(nb), key=lambda b: load[b])
        banks[i] = b
        load[b] += sizes[i]
    return banks


def near_banks(core_xy, bank_xy, nb=NB):
    """Bank-aware reader assignment for equal-size blobs: each reader gets a bank close to it on the NOC, with an equal
    number of readers per bank (ceil(n / nb)). core_xy: logical (x, y) per reader; bank_xy: per bank, the logical
    worker next to the bank (device.get_optimal_dram_bank_to_logical_worker_assignment(noc) of the reading NOC).
    Greedy over (reader, bank) pairs by Manhattan distance; ties -> lower reader index. Returns the bank per reader."""
    cap = -(-len(core_xy) // nb)
    pairs = sorted(
        (abs(cx - bx) + abs(cy - by), i, b) for i, (cx, cy) in enumerate(core_xy) for b, (bx, by) in enumerate(bank_xy)
    )
    banks, load = [None] * len(core_xy), [0] * nb
    for _, i, b in pairs:
        if banks[i] is None and load[b] < cap:
            banks[i], load[b] = b, load[b] + 1
    return banks
