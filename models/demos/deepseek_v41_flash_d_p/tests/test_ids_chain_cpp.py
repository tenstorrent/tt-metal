# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): HS.3's C++ chain (tt/engram_host_cpp.start_chain, IDS_READ_ASYNC=on) makes the old path's bytes:
the natural-order ids from column 0's read buffers (uint32 rows, an un-shuffle map, pad), the slots' id history, every
new tail (TtEngramRows.next_tail: valid prefix scan or a given valid) and the first engram layer's TILE rows (a single
chunk: fill_job over the chip shares; a glued chunk: glued_job over tile rows), bit for bit. The read's wait is the
device's (tested on the model); here the chain runs with no wait.

    python_env/bin/python -m pytest --noconftest -q models/demos/deepseek_v41_flash_d_p/tests/test_ids_chain_cpp.py
"""

from __future__ import annotations

import mmap

import numpy as np
import torch

from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import synthetic_hasher
from models.demos.deepseek_v41_flash_d_p.tt import engram_bfp8 as nb
from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp

CHUNK, SP, CHIPS, PAD = 8192, 8, 32, 0xFFFFFFFF
LAYER = 1


def _next_tail(hs, ids, tail, valid=None):
    """TtEngramRows.next_tail."""
    ids = ids.reshape(-1).long()
    if valid is None:
        bad = ((ids < 0) | (ids >= int(hs.token_map.shape[0]))).nonzero()
        valid = int(bad[0]) if bad.numel() else ids.numel()
    if valid == 0:
        return tail.clone()
    last = ids[max(0, valid - hs.tail_len) : valid]
    return torch.cat([tail.long(), hs.token_map[last]])[-hs.tail_len :].clone()


def _setup(seed: int):
    hs = synthetic_hasher(8)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 129_280, (CHUNK,), generator=g)
    n_rows = int((hs.offsets[0] + hs.primes[0].reshape(-1)).max())  # (every hashed row of layer 1 inside)
    buf = mmap.mmap(
        -1, n_rows * 272, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0x4000)
    )
    packed = np.frombuffer(buf, dtype=np.uint8).reshape(n_rows, 272)
    tails = [hs.new_tail(), hs.token_map[ids[:3]].clone()]
    for t in tails:
        h, _ = nb.ngram_hashes(hs, ids, LAYER, t.long(), 8)
        u = torch.unique(h).numpy()
        packed[u] = np.random.default_rng(seed).integers(0, 256, (u.size, 272), dtype=np.uint8)
    return hs, ids, packed, tails, buf  # (buf: the mapping, freed with the process)


def _reads(nat_want: torch.Tensor, w: int, seed: int):
    """Column 0's read buffers (uint32, ``w`` ids + 4 header words a row) holding ``nat_want`` under a random
    un-shuffle map -> (row buffers, their addresses, src)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(SP * w, generator=g)  # natural row d <- flat index perm[d]
    flat = torch.full((SP * w,), PAD, dtype=torch.int64)
    flat[perm[: nat_want.numel()]] = nat_want
    src = perm[: nat_want.numel()].clone()
    src[nat_want == PAD] = -1  # (pad rows are no read's)
    rows = [np.zeros(w + 4, dtype=np.uint32) for _ in range(SP)]
    for r in range(SP):
        rows[r][:w] = flat[r * w : (r + 1) * w].numpy().astype(np.uint32)
        rows[r][w:] = 0xDEADBEEF  # (a glued chunk's header words: never read)
    return rows, np.array([x.ctypes.data for x in rows], dtype=np.uint64), src.contiguous()


def _tile_rows(outs, q):
    per = q // 32
    rows = [o[j * (o.size // per) : (j + 1) * (o.size // per)] for o in outs for j in range(per)]
    return cpp.tile_ptrs(rows)


def test_chain_single_chunk_equals_fill_job():
    hs, ids, packed, tails, buf = _setup(1)
    w, q = CHUNK // SP, CHUNK // CHIPS
    for end, tail in ((CHUNK, tails[1]), (CHUNK - 333, tails[1]), (2, hs.new_tail()), (0, tails[1])):
        nat_want = ids.clone()
        nat_want[end:] = PAD
        rows, addr, src = _reads(nat_want, w, end)
        want = tuple(np.full(q * 6528, 0xAB, dtype=np.uint8) for _ in range(CHIPS))
        want_tail, _ = cpp.fill_job(hs, LAYER, nat_want, tail.long().contiguous(), packed, want, q, 8)
        got = tuple(np.full(q * 6528, 0xCD, dtype=np.uint8) for _ in range(CHIPS))
        nat = torch.empty(CHUNK, dtype=torch.int64)
        hist = torch.full((3 * CHUNK,), 7, dtype=torch.int64)
        old = tail.long().clone().contiguous()
        new = torch.empty(3, dtype=torch.int64)
        job = ([(nat, CHUNK, None, old, None, 0)], _tile_rows(got, q), CHUNK, packed)
        ch = cpp.start_chain(
            (0, 0),
            addr,
            w,
            src,
            nat,
            PAD,
            [(hist, 1000, 0, end)],
            [(0, CHUNK, None, old, new)],
            hs,
            LAYER,
            job,
            24,
            keep=[rows, got],
        )
        t = ch.wait()
        assert torch.equal(nat, nat_want), end
        assert (
            torch.equal(hist[1000 : 1000 + end], nat_want[:end]) and int(hist[999]) == 7 and int(hist[1000 + end]) == 7
        )
        assert np.array_equal(new.numpy(), want_tail), (end, new, want_tail)
        assert torch.equal(new, _next_tail(hs, nat_want, tail)), end
        assert all(np.array_equal(a, b) for a, b in zip(got, want)), end
        assert {"ids_wait", "ids_prep", "hash", "lookup_pack", "chain_t"} <= set(t)
        del ch


def test_chain_glued_chunk_equals_glued_job():
    hs, ids, packed, tails, buf = _setup(2)
    w, q = CHUNK // SP, CHUNK // CHIPS
    # (segments on chip-aligned lanes: model row offset, rows, valid; the rest pad)
    segs = [(0, 2048, 2048), (2048, 1024, 1000), (4096, 256, 256), (6144, 1024, 2)]
    nat_want = torch.full((CHUNK,), PAD, dtype=torch.int64)
    for off, n, v in segs:
        nat_want[off : off + v] = ids[off : off + v]
    rows, addr, src = _reads(nat_want, w, 5)
    old = [tails[k % 2].long().clone().contiguous() for k in range(len(segs))]
    want_rows = tuple(np.full(q * 6528, 0xAB, dtype=np.uint8) for _ in range(CHIPS))
    jobs = [(off, nat_want[off : off + v].contiguous(), old[k], None, v) for k, (off, n, v) in enumerate(segs)]
    cpp.glued_job(hs, LAYER, jobs, CHUNK, packed, _tile_rows(want_rows, q), 8)
    got = tuple(np.full(q * 6528, 0xCD, dtype=np.uint8) for _ in range(CHIPS))
    nat = torch.empty(CHUNK, dtype=torch.int64)
    hists = [torch.zeros(4 * CHUNK, dtype=torch.int64) for _ in segs]
    new = [torch.empty(3, dtype=torch.int64) for _ in segs]
    tails_c = [(off, v, v, old[k], new[k]) for k, (off, n, v) in enumerate(segs)]
    job_segs = [(nat[off : off + v], v, v, old[k], None, off) for k, (off, n, v) in enumerate(segs)]
    ch = cpp.start_chain(
        (0, 0),
        addr,
        w,
        src,
        nat,
        PAD,
        [(hists[k], 100 * k, off, v) for k, (off, n, v) in enumerate(segs)],
        tails_c,
        hs,
        LAYER,
        (job_segs, _tile_rows(got, q), CHUNK, packed),
        24,
        keep=[rows, got],
    )
    ch.wait()
    assert torch.equal(nat, nat_want)
    for k, (off, n, v) in enumerate(segs):
        assert torch.equal(hists[k][100 * k : 100 * k + v], nat_want[off : off + v]), k
        assert torch.equal(new[k], _next_tail(hs, nat_want[off : off + v], old[k], v)), k
    assert all(np.array_equal(a, b) for a, b in zip(got, want_rows))
    # (the later layers' glued_job over the chain's views and tails: the same bytes as over the old path's ids)
    later = tuple(np.full(q * 6528, 0x11, dtype=np.uint8) for _ in range(CHIPS))
    cpp.glued_job(
        hs,
        LAYER,
        [(off, nat[off : off + v], old[k], new[k], v) for k, (off, n, v) in enumerate(segs)],
        CHUNK,
        packed,
        _tile_rows(later, q),
        8,
    )
    assert all(np.array_equal(a, b) for a, b in zip(later, want_rows))
    del ch


def test_chain_ids_only():
    """No hasher, no tails, no job: the ids alone (PendingIds.get on a path that needs only them)."""
    w = CHUNK // SP
    ids = torch.randint(0, 129_280, (CHUNK,), generator=torch.Generator().manual_seed(3))
    rows, addr, src = _reads(ids, w, 9)
    nat = torch.empty(CHUNK, dtype=torch.int64)
    cpp.start_chain((0, 0), addr, w, src, nat, PAD, [], [], None, None, None, 4, keep=[rows]).wait()
    assert torch.equal(nat, ids)


def test_chain_job_without_segments_writes_zero_rows():
    """A layer job with no segment (every request idle): every row zero, as glued_job with no segment."""
    hs, ids, packed, tails, buf = _setup(4)
    w, q = CHUNK // SP, CHUNK // 4
    rows, addr, src = _reads(ids, w, 4)
    want = tuple(np.full(q * 6528, 0xAB, dtype=np.uint8) for _ in range(4))
    cpp.glued_job(hs, LAYER, [], CHUNK, packed, _tile_rows(want, q), 8)
    got = tuple(np.full(q * 6528, 0xCD, dtype=np.uint8) for _ in range(4))
    nat = torch.empty(CHUNK, dtype=torch.int64)
    ch = cpp.start_chain(
        (0, 0), addr, w, src, nat, PAD, [], [], hs, LAYER, ([], _tile_rows(got, q), CHUNK, packed), 8, keep=[rows, got]
    )
    ch.wait()
    assert torch.equal(nat, ids)
    assert all(np.array_equal(a, b) and not a.any() for a, b in zip(got, want))
    del ch
