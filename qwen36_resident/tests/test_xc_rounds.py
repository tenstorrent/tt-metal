# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pp_prefill.xc_rounds (S0-9: the V transcoding through a staging buffer, off the handoff's copy cores): the rewritten
rounds must move every tile exactly as the original jobs would — checked on a toy memory model of kernels/handoff.cpp
(per chip, buffers of pages; kind 0 interleaved pages, kind 1 consecutive pages of a pool, kind 2 back; transcoding a
tagged copy of the page) — with every chip's staging written (pre) and read (the handoff) by that chip alone, and each
job's staged pages inside the buffer. CPU only.

usage: PYTHONPATH=<tt-metal>:<tt-metal>/ttnn python -m pytest --noconftest -c /dev/null qwen36_resident/tests/test_xc_rounds.py
"""
import random

import pytest
import torch

from qwen36_resident.prefill.pp_prefill import XC_TILE_BYTES, xc_rounds

BIG, SMALL = XC_TILE_BYTES
STAGE = 9000  # the staging buffer's address (every chip)
BANKS = 4
N = 4


def run(mem, chip, jobs):
    """kernels/handoff.cpp on one chip: each job copies `count` pages (word 8: 1 -> ('b2', page), 2 -> its inverse)"""
    for row in jobs.tolist():
        dst_chip, src, sp, pb, kind, dst, di, cnt, xc = row[:9]
        for i in range(cnt):
            v = mem[chip][src][sp + i]
            assert v is not None, ("read of an unwritten page", chip, src, sp + i)
            if xc == 1:
                assert pb == BIG and v[0] == "b4", (row, v)
                v = ("b2", v[1])
            elif xc == 2:
                assert pb == SMALL and v[0] == "b2", (row, v)
                v = ("b4", v[1])
            elif v[0] in ("b4", "b2"):  # (a V tile is read at its own format's page size)
                assert pb == (BIG if v[0] == "b4" else SMALL), (row, v)
            mem[dst_chip].setdefault(dst, {})[di + i] = v


class Mem(dict):
    def __missing__(self, key):
        self[key] = {}
        return self[key]


def fresh():
    mem = [Mem() for _ in range(N)]
    for c in range(N):
        mem[c][STAGE] = {}
    return mem


def forward_jobs(rng, tiles, layers=2):
    """per prefill chip p: K (bf8 pages, no transcoding), V (bfp4 scratch -> Bfp2_b pool on chip c) and GDN jobs"""
    jobs, pks, src_pages = [[] for _ in range(N)], [[] for _ in range(N)], {}
    for p in range(N):
        for a in range(layers):
            for kv, (scr, pool, xc, pb) in enumerate(((100 + a, 500, 0, 1088), (200 + a, 600, 1, BIG))):
                for c in range(N):
                    for t in range(tiles):
                        sp = (t * N + c) * 8
                        for i in range(8):
                            src_pages[(p, scr, sp + i)] = ("b4" if xc else "k", (p, a, kv, c, t, i))
                        jobs[p].append([c, scr, sp, pb, 1, pool + p * 10 + a, (t * 8), 8, xc])
                        pks[p].append(rng.randint(0, 2))
        jobs[p].append([p, 300, 0, 4096, 0, 700, p * 16, 16, 0])  # (a GDN state, chip-local)
        pks[p].append(0)
        for i in range(16):
            src_pages[(p, 300, i)] = ("g", (p, i))
    jobs = [torch.tensor(j, dtype=torch.int64) for j in jobs]
    pks = [torch.tensor(k, dtype=torch.int64) for k in pks]
    return jobs, pks, src_pages


def reverse_jobs(tiles, layers=2):
    """per decode chip c: its pool's Bfp2_b V rows -> the prefill chip p's bfp4 scratch, and K rows (no transcoding)"""
    jobs, pks, src_pages = [[] for _ in range(N)], [[] for _ in range(N)], {}
    for c in range(N):
        for p in range(N):
            for a in range(layers):
                for kv, (pool, scr, xc, pb) in enumerate(((500, 100 + a, 0, 1088), (600, 200 + a, 2, SMALL))):
                    for t in range(tiles):
                        sp = ((p * layers + a) * tiles + t) * 8
                        for i in range(8):
                            src_pages[(c, pool, sp + i)] = ("b2" if xc else "k", (c, p, a, kv, t, i))
                        jobs[c].append([p, pool, sp, pb, 2, scr, (t * N + c) * 8, 8, xc])
                        pks[c].append(8 if c != p else 0)
    jobs = [torch.tensor(j, dtype=torch.int64) for j in jobs]
    pks = [torch.tensor(k, dtype=torch.int64) for k in pks]
    return jobs, pks, src_pages


def load(mem, src_pages):
    for (chip, buf, page), v in src_pages.items():
        mem[chip][buf][page] = v


def outcome(jobs_by_round, src_pages):
    mem = fresh()
    load(mem, src_pages)
    for pre, jb, pk in jobs_by_round:
        for stage in (pre, jb):
            if stage is not None:
                for c in range(N):
                    run(mem, c, stage[c])
    for c in range(N):
        mem[c].pop(STAGE)
    return mem


def cap_pages(bank_bytes, page_bytes):
    return (bank_bytes // page_bytes) * BANKS


# staging a bank: forward (320 B pages) 12 / 48 / 920 pages, reverse (576 B) 8 / 28 / 512 (1 / 6 / 115 and 1 / 3 / 64 jobs
# of 8 pages a round: capacities that are not a multiple of a job's pages, and one round for all)
@pytest.mark.parametrize("bank_bytes", [1152, 4032, 73728])
@pytest.mark.parametrize("make", ["forward", "reverse"])
def test_rounds_move_every_tile_as_the_jobs_did(make, bank_bytes):
    rng = random.Random(7)
    tiles = 5
    jobs, pks, src = forward_jobs(rng, tiles) if make == "forward" else reverse_jobs(tiles)
    rounds = xc_rounds(jobs, pks, STAGE, bank_bytes, BANKS)
    # the reference: the original jobs, transcoding on the copy cores
    want = outcome([(None, jobs, pks)], src)
    got = outcome(rounds, src)
    assert got == want
    cap = cap_pages(bank_bytes, SMALL if make == "forward" else BIG)
    n_xc = max(int((j[:, 8] != 0).sum()) for j in jobs)
    assert len(rounds) == -(-n_xc // (cap // 8)), (len(rounds), n_xc, cap)
    seen = []
    for pre, jb, pk in rounds:
        assert all(len(j) == len(k) for j, k in zip(jb, pk))
        for c in range(N):
            assert not len(jb[c]) or bool((jb[c][:, 8] == 0).all()), "the handoff itself no longer transcodes"
            staged = jb[c][jb[c][:, 1] == STAGE]
            assert bool((staged[:, 3] == (SMALL if make == "forward" else BIG)).all()), "the staged tiles' bytes"
            seen.append(len(jb[c]))
            st = pre[c]
            if not len(st):
                continue
            assert bool((st[:, 0] == c).all()), "chip-local: into this chip's own staging"
            assert bool((st[:, 4] == (0 if make == "forward" else 2)).all())
            pages = st[:, 6]
            assert bool((pages >= 0).all()) and bool((pages + st[:, 7] <= cap).all()), "inside the buffer"
            used = sorted((int(a), int(a + b)) for a, b in zip(pages, st[:, 7]))
            assert all(x[1] <= y[0] for x, y in zip(used, used[1:])), "no page staged twice in a round"
            assert len(staged) == len(st), "every staged tile sent by the chip that staged it, in its round"
    assert sum(seen) == sum(len(j) for j in jobs), "every job once"
    # the packets of each job travel with it
    total = lambda ks: sorted(int(x) for k in ks for x in k)  # noqa: E731
    assert total([k for _, _, pk in rounds for k in pk]) == total(pks)


def test_staged_v_is_sent_as_bfp2_pages():
    rng = random.Random(1)
    jobs, pks, _ = forward_jobs(rng, 2, layers=1)
    ((pre, jb, pk),) = xc_rounds(jobs, pks, STAGE, 10_000, BANKS)
    for c in range(N):
        v = jb[c][jb[c][:, 1] == STAGE]
        assert len(v) == 2 * N and bool((v[:, 3] == SMALL).all()) and bool((v[:, 4] == 1).all())
        assert bool((pre[c][:, 3] == BIG).all()) and bool((pre[c][:, 8] == 1).all())


def test_reverse_staged_tiles_are_sent_as_bfp4_pages():
    jobs, pks, _ = reverse_jobs(2, layers=1)
    ((pre, jb, pk),) = xc_rounds(jobs, pks, STAGE, 10_000, BANKS)
    for c in range(N):
        v = jb[c][jb[c][:, 1] == STAGE]
        assert len(v) == 2 * N and bool((v[:, 3] == BIG).all()) and bool((v[:, 4] == 0).all())
        assert (
            bool((pre[c][:, 3] == SMALL).all()) and bool((pre[c][:, 8] == 2).all()) and bool((pre[c][:, 4] == 2).all())
        )


def test_without_transcoding_the_jobs_pass_through():
    jobs = [torch.tensor([[c, 1, 2, 1088, 1, 5, 6, 8, 0]], dtype=torch.int64) for c in range(N)]
    pks = [torch.tensor([1]) for _ in range(N)]
    rounds = xc_rounds(jobs, pks, STAGE, 6400, BANKS)
    assert len(rounds) == 1 and rounds[0][0] is None
    assert all(a is b for a, b in zip(rounds[0][1], jobs))
    empty = [torch.zeros(0, 9, dtype=torch.int64) for _ in range(N)]
    assert xc_rounds(empty, [torch.zeros(0, dtype=torch.int64)] * N, STAGE, 6400, BANKS)[0][1] == empty


def _one(rows):
    jobs = [torch.tensor(rows, dtype=torch.int64)] + [torch.zeros(0, 9, dtype=torch.int64) for _ in range(N - 1)]
    pks = [torch.ones(len(rows), dtype=torch.int64)] + [torch.zeros(0, dtype=torch.int64)] * (N - 1)
    return jobs, pks


@pytest.mark.parametrize(
    "rows, bank_bytes",
    [
        ([[0, 1, 0, BIG, 1, 5, 6, 8, 1]], 320),  # (8 pages, a buffer of 4)
        ([[0, 1, 0, BIG, 1, 5, 6, 8, 1], [1, 1, 0, SMALL, 2, 5, 6, 8, 2]], 6400),  # (both directions in one call)
        ([[0, 1, 0, BIG, 1, 5, 6, 8, 1], [1, 1, 8, BIG, 1, 5, 6, 4, 1]], 6400),  # (jobs of two sizes)
        ([[0, 1, 0, BIG, 1, 5, 6, 64, 1]], 1 << 20),  # (more than one page batch of the copy cores)
    ],
)
def test_jobs_outside_the_scheme_are_refused(rows, bank_bytes):
    with pytest.raises(AssertionError):  # allow-pytest.raises: run with --noconftest
        xc_rounds(*_one(rows), STAGE, bank_bytes, BANKS)
