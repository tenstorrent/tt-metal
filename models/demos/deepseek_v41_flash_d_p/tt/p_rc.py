# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""P's view of decode's expert replicas (DSV41_MOE_RC=R, models/demos/blackhole/deepseek_v41_flash/tt/moe_rc.py): with R extra slots a chip,
P's fused MoE block numbers its expert slots c (12 + R) + s (chip c, slot s; slots 0..11 the chip's own experts in P's block order, slot 12 + j
the j-th of the chip's replicas in decode's order: sorted decode expert ids). A layer's replica table rep [384] (decode expert -> replica chip or
-1, the RC file format) becomes P's routing LUT [384] over P's block ids b (chip b // 12, slot b % 12; P's router rows are permuted so that
block b is the expert decode holds there, moe_place.p_router_perm): lut[b] = home slot | replica slot << 16 (0x7FFF: no replica). The head
routes a token's pick of block b to its home slot, or - a replicated expert, when split_bit(column, b) is 1 (column: the token's column
in its router tile) - to the replica slot: about half the rows of a hot expert run on the copy. Same weight bytes, kernel and K order on both holders, and the combine's sum is order-
independent, so the outputs do not change.
Pure numpy (no device)."""

import numpy as np

EPC, ROWS, COLS = 12, 4, 8
NCHIP = ROWS * COLS
NE = EPC * NCHIP
NO_REPLICA = 0x7FFF  # (< 2^15: the packed word stays a non-negative int32 on its way to a uint32 tensor)


def seq_chip(e):
    """decode's sequential placement: chip (row * 8 + column) of decode expert e (moe_rc.seq_chip)"""
    return ((e % 48) // EPC) * COLS + e // 48


def block_of_expert(perm):
    """P block id of every decode expert: perm[b] = the decode expert at P block b"""
    inv = np.empty(NE, dtype=np.int64)
    inv[np.asarray(perm, dtype=np.int64)] = np.arange(NE)
    return inv


def replica_slots(rep_row, R):
    """{(chip, j): decode expert} of one layer, decode's rule (moe_rc.Plan): a chip's replicas sorted by decode id"""
    per = {}
    for e in np.nonzero(np.asarray(rep_row) >= 0)[0]:
        c = int(rep_row[e])
        assert c % COLS == seq_chip(int(e)) % COLS and c != seq_chip(int(e)), (int(e), c)
        per.setdefault(c, []).append(int(e))
    out = {}
    for c, es in per.items():
        assert len(es) <= R, (c, es)
        for j, e in enumerate(sorted(es)):
            out[(c, j)] = e
    return out


def lut(rep_row, R, perm):
    """P's routing LUT of one layer: uint32 [384] over block ids, home slot | replica slot << 16"""
    slots = EPC + R
    b_of = block_of_expert(perm)
    home = np.array([(b // EPC) * slots + b % EPC for b in range(NE)], dtype=np.uint32)
    rep = np.full(NE, NO_REPLICA, dtype=np.uint32)
    if rep_row is not None:
        for (c, j), e in replica_slots(rep_row, R).items():
            rep[b_of[e]] = c * slots + EPC + j
    return home | (rep << 16)


def slot_blocks(rep_row, R, perm):
    """The P block id whose weights each slot holds: int [32, 12 + R] (-1: an empty replica slot)"""
    slots = EPC + R
    b_of = block_of_expert(perm)
    out = np.full((NCHIP, slots), -1, dtype=np.int64)
    for c in range(NCHIP):
        out[c, :EPC] = np.arange(c * EPC, (c + 1) * EPC)
    if rep_row is not None:
        for (c, j), e in replica_slots(rep_row, R).items():
            out[c, EPC + j] = b_of[e]
    return out


def split_bit(column, block):
    """1: this (token column, block) pick goes to the replica - the top bit of a 32-bit multiplicative mix (the head's kernels
    compute the same in uint32)"""
    c = np.asarray(column, dtype=np.uint64)
    b = np.asarray(block, dtype=np.uint64)
    return (((c * 0x9E3779B1 + b * 0x85EBCA6B) & 0xFFFFFFFF) >> 31).astype(np.int64)


def remap(block_ids, columns, table):
    """the slot ids of top-k picks: block_ids [T, k], columns [T] (the token's column in its router tile)"""
    t = np.asarray(table, dtype=np.uint32)
    home, rep = t & 0xFFFF, t >> 16
    b = np.asarray(block_ids, dtype=np.int64)
    use = (rep[b] != NO_REPLICA) & (split_bit(np.asarray(columns)[:, None], b) == 1)
    return np.where(use, rep[b], home[b]).astype(np.int64)
