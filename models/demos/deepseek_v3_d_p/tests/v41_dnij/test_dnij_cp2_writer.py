# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_t0_common installs the CPU stub before the code under test is imported)
"""dnij port T0, the CP2 writer at chunk 5,120 (DS41F-0183, STUDY.md 5(a) item 4 / 5(d) T0): CPU only, stub ttnn.

At 5,120 tokens a ratio-2 chunk's entries / keys are e0 = 2,560 k, n = 2,560: not a multiple of 2 x ic (1,024 with
V41_EXPORT_IDX_SHARD=64), which kv_export's chip-major key write asserted (every ratio-2 chunk, k = 0 too: n % 1024 = 512).
The fix writes such keys one ic-row block at a time; these tests hold every written row against the RING's chip-major map,
and an aligned chunk to the pre-fix two writes.

Run (no conftest: the tree's root conftest imports the real ttnn):
    cd models/demos/deepseek_v3_d_p/tests/v41_dnij
    python -m pytest -p no:cacheprovider -p no:benchmark --noconftest -c /dev/null --rootdir . test_dnij_cp2_writer.py test_dnij_port_t0.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dnij_t0_common import (  # noqa: E402  (installs the stub first)
    CHUNK,
    ENT,
    KEY,
    SOURCES,
    cp2,
    export_for,
    golden,
    ring_entry_home,
    ring_key_home,
    stub,
    tile,
    ttnn,
)

import pytest  # noqa: E402
import torch  # noqa: E402

from models.demos.deepseek_v3_d_p.tt.v41 import kv_export  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.dnij import rm_writer  # noqa: E402

__all__ = ["cp2"]  # (the fixture, used by name)


def test_cp2_modules_come_from_this_tree():
    stub.assert_from_this_tree(kv_export, rm_writer)
    assert getattr(ttnn, "__dnij_stub__", False), "the real ttnn was imported"


def test_idx_block_writes_follow_the_ring_map():
    """Every key of every piece lands at the ring's (chip, local) row; pieces tile [e0, e0 + n) in order, one chip each."""
    g = torch.Generator().manual_seed(0)
    for ic in (512, 1024):
        S2 = 1 << 20
        for _ in range(200):
            e0 = int(torch.randint(0, 4096, (1,), generator=g)) * 32
            n = int(torch.randint(1, 400, (1,), generator=g)) * 32
            pieces = kv_export.idx_block_writes(e0, n, ic, S2)
            assert pieces[0][0] == 0 and pieces[-1][1] == n
            assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
            for lo, hi, row in pieces:
                w = torch.arange(e0 + lo, e0 + hi)
                home = ((w // ic) % 2) * S2 + (w // (2 * ic)) * ic + w % ic  # (the ring map, ring_key_home vectorized)
                assert torch.equal(row + (w - e0 - lo), home), (ic, e0, n, lo, hi)
                chip, local = ring_key_home(int(w[0]), ic)
                assert row == chip * S2 + local, (ic, e0, n, lo)


@pytest.mark.parametrize("layer", [8, 20])
def test_cp2_writer_chunk5120_vs_ring_layout(cp2, layer):
    """_write_entry_rows for the chunks of a 4-chunk prompt at 5,120 tokens: ratio 2 (layer 8) has e0 = 0, 2560, 5120, 7680 and
    n = 2560 -- not 2 x ic (1024) aligned, which asserted before the fix; ratio 1 (layer 20) e0 = 5120 k, n = 5120, aligned.
    Every entry / key must sit at the ring's chip-major home, every untouched row stays zero."""
    ic = cp2
    S, r = 4 * CHUNK, SOURCES[layer]
    exp = export_for(S)
    W = rm_writer.RmWriter(stub.MESH, 0)
    ent, idx = (exp.ent2, exp.idx2) if r == 2 else (exp.ent1, exp.idx1)
    b = exp.ent_batch(0, layer)
    n = CHUNK // r
    rows_all, keys_all = golden(ENT, layer, range(S // r), 512), golden(KEY, layer, range(S // r), 128)
    fills_before = len(stub.STATS["fill"])
    for k in range(4):
        e0 = k * n
        rows, k8 = tile(rows_all[e0 : e0 + n]), tile(keys_all[e0 : e0 + n], ttnn.bfloat8_b)
        kv_export._write_entry_rows(exp, W, b, e0, n, rows, k8, ratio=r, ent=ent, idx=idx)
    S2 = S // r // 2
    # every entry / key at its ring home (export row = chip x S2 + local)
    w = torch.arange(S // r)
    chip_e, loc_e = (w // 8) % 2, (w // 16) * 8 + w % 8
    assert torch.equal(ent.t[b, 0, (chip_e * S2 + loc_e)], rows_all)
    chip_k, loc_k = (w // ic) % 2, (w // (2 * ic)) * ic + w % ic
    assert torch.equal(idx.t[b, 0, (chip_k * S2 + loc_k)], keys_all)
    for wi in (0, 2559, 2560, 3071, 3072, S // r - 1):  # (the scalar maps agree with the vectorized ones)
        assert ring_key_home(wi, ic) == (int(chip_k[wi]), int(loc_k[wi]))
        assert ring_entry_home(wi) == (int(chip_e[wi]), int(loc_e[wi]))
    # no other batch written
    others = [i for i in range(ent.shape[0]) if i != b]
    assert all(float(ent.t[i].abs().sum()) == 0 for i in others) and all(
        float(idx.t[i].abs().sum()) == 0 for i in others
    )
    # the key writes: ratio 1 keeps the old two-half path (2 a chunk); ratio 2 writes ic-row pieces (5 a chunk)
    key_fills = [f for f in stub.STATS["fill"][fills_before:] if f[0] == idx._addr]
    assert len(key_fills) == (4 * 5 if r == 2 else 4 * 2), len(key_fills)


def test_cp2_writer_aligned_chunk_keeps_the_two_writes(cp2):
    """An aligned chunk (4,096 tokens at ratio 2: e0 = 2048 k, n = 2048) takes the pre-fix path: two key writes at
    c x S2 + e0 / 2 (what our deployed export does), and the rows match the ring map."""
    ic, S, r, n = cp2, 4 * 4096, 2, 2048
    exp = export_for(S)
    W = rm_writer.RmWriter(stub.MESH, 0)
    b, S2 = exp.ent_batch(0, 2), S // r // 2
    keys_all = golden(KEY, 2, range(S // r), 128)
    rows_all = golden(ENT, 2, range(S // r), 512)
    for k in range(4):
        before = len(stub.STATS["fill"])
        e0 = k * n
        rows, k8 = tile(rows_all[e0 : e0 + n]), tile(keys_all[e0 : e0 + n], ttnn.bfloat8_b)
        kv_export._write_entry_rows(exp, W, b, e0, n, rows, k8, ratio=r, ent=exp.ent2, idx=exp.idx2)
        fills = [(f[2], f[3]) for f in stub.STATS["fill"][before:] if f[0] == exp.idx2._addr]
        assert fills == [(c * S2 + e0 // 2, n // 2) for c in range(2)], fills
    w = torch.arange(S // r)
    assert torch.equal(exp.idx2.t[b, 0, ((w // ic) % 2) * S2 + (w // (2 * ic)) * ic + w % ic], keys_all)


def test_idx_chip_runs_follow_the_ring_map():
    """DS41F-0178 (12-14, DNIJ_RESTORE_XK): idx_block_writes' blocks grouped by chip -- at most two runs, each contiguous in the
    export, their row order a permutation of [0, n), and every key of a run at the ring's (chip, local) row."""
    g = torch.Generator().manual_seed(1)
    for ic in (512, 1024):
        S2 = 1 << 20
        for _ in range(300):
            e0 = int(torch.randint(0, 4096, (1,), generator=g)) * 32
            n = int(torch.randint(1, 400, (1,), generator=g)) * 32
            runs = kv_export.idx_chip_runs(e0, n, ic, S2)
            assert 1 <= len(runs) <= 2
            order = kv_export.idx_chip_order(e0, n, ic, S2)
            assert sorted(order) == list(range(n))
            for row, blocks in runs:
                w = torch.tensor([e0 + i for lo, hi in blocks for i in range(lo, hi)])
                home = ((w // ic) % 2) * S2 + (w // (2 * ic)) * ic + w % ic
                assert torch.equal(home, row + torch.arange(len(w))), (ic, e0, n, row)


def test_restore_keys_by_chip_equal_block_writes(cp2):
    """DS41F-0178 (12-14): _write_keys_runs (the record's keys reordered on the host, one fill a chip) leaves the export's key
    rows exactly as _write_idx_blocks (one slice + fill a block) does, for the 4 chunks of a 4-chunk prompt at ratio 2 (layer
    8: e0 = 2560 k, n = 2560, the block path), with 2 fills a chunk instead of 5."""
    ic = cp2
    S, layer = 4 * CHUNK, 8
    r = SOURCES[layer]
    n, S2 = CHUNK // r, S // r // 2
    keys_all = golden(KEY, layer, range(S // r), 128)
    got = {}
    for how in ("blocks", "runs"):
        exp = export_for(S)
        b = exp.ent_batch(0, layer)
        fills0 = len(stub.STATS["fill"])
        for k in range(4):
            e0 = k * n
            if how == "blocks":
                kv_export._write_idx_blocks(exp.idx2, tile(keys_all[e0 : e0 + n], ttnn.bfloat8_b), b, e0, n, ic, S2)
            else:
                order = torch.tensor(kv_export.idx_chip_order(e0, n, ic, S2))
                rm = stub.FakeTensor(
                    keys_all[e0 : e0 + n][order][None, None].clone(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
                )
                kv_export._write_keys_runs(exp.idx2, rm, b, e0, n, ic, S2)
        fills = [f for f in stub.STATS["fill"][fills0:] if f[0] == exp.idx2._addr]
        got[how] = (exp.idx2.t.clone(), len(fills))
    assert torch.equal(got["runs"][0], got["blocks"][0])
    assert got["blocks"][1] == 4 * 5 and got["runs"][1] == 4 * 2, (got["blocks"][1], got["runs"][1])
    w = torch.arange(S // r)
    b = export_for(S).ent_batch(0, layer)
    assert torch.equal(got["runs"][0][b, 0, ((w // ic) % 2) * S2 + (w // (2 * ic)) * ic + w % ic], keys_all)
