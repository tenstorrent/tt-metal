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
