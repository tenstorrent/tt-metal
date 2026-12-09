# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the PAGED INDEX prefill of ``QsaPrefill`` (IDX slice 3a, ``QWEN4_PAGED_IDX``) on torch-backed fakes of the three ops it adds (``paged_fill_cache``, ``qsa_q4.idx_page_gather``, ``ttnn.zeros`` for the
staging slab) and ``paged_idx.PagedIdx`` over a real host ``PagedKV``:

* ``_write_blocks`` (flag on) lands every chunk's blocks on the lane's own pages (shuffled page maps, one pair per mesh half), one page per 32 blocks, the last page zero padded, no other lane's page, no real page of
  a device of the OTHER pair (it writes the scratch page);
* ``_idx_stage`` returns the dense rows of the lane through its page row (= ``idx_pool.gather_stage`` = the blocks written);
* a prefix-hit lane that resumes at ``resume / 128`` and writes only the suffix scores over the SAME rows as the cold lane, and never writes a shared page (host form of rung ``s_idx_hit_eq``);
* a chunk that does not start on a page boundary is refused (``chunk_pages``) and by ``chunk_violation`` under the flag, which is unchanged with the flag off;
* flag off: ``_write_blocks`` is the static slab path (``update_rows`` at ``user * block_rows + ba``) and none of the paged ops is called.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_qsa_prefill_paged_idx_no_device.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, SCRATCH
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


H, CTX, D = 4, 5248, 128  # 41 pages per lane
PAIRS = [0, 0, 1, 1]  # the DP pair of each of the 4 devices of the mesh


class Mesh:
    """A multi-device tensor of the fakes: one torch tensor per device."""

    def __init__(self, parts):
        self.parts = list(parts)


def part(x, d):
    return x.parts[d] if isinstance(x, Mesh) else x


class FakePD:
    def upload(self, tensors, dtype, layout, memory_config):
        return Mesh([t.clone() for t in tensors])


class Spy:
    def __init__(self):
        self.fills = []  # (device, page ids written)
        self.gathers = []  # (device, table row)
        self.update_rows = []


@pytest.fixture
def spy(monkeypatch):
    s = Spy()
    monkeypatch.setattr(ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(ttnn, "from_torch", lambda t, **kw: t)
    monkeypatch.setattr(
        ttnn, "zeros", lambda shape, **kw: Mesh([torch.zeros(*shape).bfloat16() for _ in PAIRS])
    )  # replicated zeros of the mesh

    def paged_fill_cache(cache, blk, tab, batch_idx=0):
        assert batch_idx == 0
        for d in range(len(cache.parts)):
            t = part(tab, d)
            assert t.dtype == torch.int32 and t.shape[0] == 1
            n = blk.shape[2] // BLOCKS
            assert blk.shape[2] % BLOCKS == 0 and t.shape[1] >= n
            for j in range(n):
                cache.parts[d][int(t[0, j]), 0] = blk[0, 0, j * BLOCKS : (j + 1) * BLOCKS]
                s.fills.append((d, int(t[0, j])))

    monkeypatch.setattr(ttnn.experimental, "paged_fill_cache", paged_fill_cache)

    def idx_page_gather(pool, tab, out):
        for d in range(len(pool.parts)):
            t = part(tab, d)
            assert t.dtype == torch.uint32 and t.shape[:3] == (1, 1, 1) and t.shape[3] % 16 == 0
            assert out.parts[d].shape[2] % BLOCKS == 0
            for j in range(out.parts[d].shape[2] // BLOCKS):
                out.parts[d][0, 0, j * BLOCKS : (j + 1) * BLOCKS] = pool.parts[d][int(t[0, 0, 0, j]), 0]
            s.gathers.append((d, t.flatten().tolist()))

    monkeypatch.setattr(qsa_q4, "idx_page_gather", idx_page_gather)
    monkeypatch.setattr(qpf, "update_rows", lambda cache, slab, start, mask=None: s.update_rows.append(start))
    return s


def mk(pool_cls=None, tokens=None, owner=1):
    kw = {} if pool_cls is None else dict(pool_cls=pool_cls)
    pk = PagedKV(H, H, CTX, shuffle_seeds=(3, 4), **kw)
    for lane in range(2 * H):
        pk.reserve(lane, CTX - 128 if tokens is None else tokens)
    px = pi.PagedIdx(pk)
    px.table = SimpleNamespace(pd=FakePD(), pairs=list(PAIRS))
    pool = Mesh([torch.zeros(pk.n_pages, 1, BLOCKS, D).bfloat16() for _ in PAIRS])
    qp = object.__new__(qpf.QsaPrefill)
    qp.dev = None
    qp.s = SimpleNamespace(ratio=4, idx_dim=D, block_rows=CTX // 4 + 32)
    qp.chain = SimpleNamespace(idx=pool, idx_flat=None, pidx=px)
    qp.rowmaps, qp.rm, qp.write_mask = pk.rowmaps, pk.rowmaps[owner], None
    return pk, px, qp, pool


def chunk_blocks(rng, t):
    """The ``blk`` of a chunk of ``t`` tokens from a page-aligned start: [1,1,nbp,128] bf16 TILE, nb = t // 4 complete blocks, the padding rows zero."""
    nb = t // 4
    nbp = qpf._ceil(max(nb, 1), 32)
    blk = torch.zeros(1, 1, nbp, D)
    blk[0, 0, :nb] = torch.from_numpy(rng.normal(size=(nb, D)).astype(np.float32))
    return blk.bfloat16(), nb


def prefill_lane(qp, user, plan, rng, start=0):
    """Write the chunks of ``plan`` (token counts) from token ``start``; returns the written blocks [nb_total, 128] (float32) of the chunks."""
    p0, out = start, []
    for t in plan:
        blk, nb = chunk_blocks(rng, t)
        qp._write_blocks(blk, user, p0 // 4, nb)
        out.append(blk[0, 0, :nb].float())
        p0 += t
    return torch.cat(out)


PLANS = [[1024], [2048, 1000], [4096, 300], [640, 2048, 2048, 256], [128] * 20]


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("owner,user", [(1, 2), (0, 0), (0, 3)])
def test_chunks_land_on_the_lane_pages_and_nowhere_else(spy, plan, owner, user):
    pk, px, qp, pool = mk(owner=owner)
    rng = np.random.default_rng(len(plan))
    want = prefill_lane(qp, user, plan, rng)
    nb = want.shape[0]
    devs = [d for d, p in enumerate(PAIRS) if p == owner]
    others = [d for d, p in enumerate(PAIRS) if p != owner]
    for d in devs:  # the owner pair's devices hold the lane's blocks through its page row
        got = px.read_keys(pool.parts[d].float(), owner, user, nb)
        assert torch.equal(got, want)
        pages = set(px.lane_pages(owner, user).tolist())
        touched = {p for p in range(pk.n_pages) if pool.parts[d][p].abs().sum() > 0}
        assert touched <= pages  # nothing outside the lane's pages
        if nb % 32:  # the rows past the chunk's last block of a partial page are zero
            assert pool.parts[d][int(px.lane_pages(owner, user)[nb // 32]), 0, nb % 32 :].abs().sum() == 0
    for d in others:  # the other pair's devices wrote the scratch page only
        assert {p for dd, p in spy.fills if dd == d} == {SCRATCH}
        assert all(pool.parts[d][p].abs().sum() == 0 for p in range(1, pk.n_pages))
    assert {p for dd, p in spy.fills if dd in devs} == set(px.lane_pages(owner, user)[: -(-nb // 32)].tolist())


def test_other_lanes_pages_stay_untouched(spy):
    pk, px, qp, pool = mk()
    rng = np.random.default_rng(5)
    prefill_lane(qp, 1, [2048], rng)
    before = pool.parts[2].clone()
    prefill_lane(qp, 2, [1024, 512], rng)
    mine = set(px.lane_pages(1, 2).tolist())
    changed = {p for p in range(pk.n_pages) if not torch.equal(before[p], pool.parts[2][p])}
    assert changed <= mine and changed


@pytest.mark.parametrize("plan", PLANS)
def test_stage_is_the_dense_rows_of_the_lane(spy, plan):
    pk, px, qp, pool = mk()
    rng = np.random.default_rng(7)
    want = prefill_lane(qp, 2, plan, rng)
    nb = want.shape[0]
    for kvl in (qpf._ceil(nb, 32), qpf._ceil(nb, 32) + 32, qpf._ceil(nb, 32) + 96):
        if kvl > CTX // 4:
            continue
        stage = qp._idx_stage(2, kvl)
        owner_dev = PAIRS.index(1)
        got = stage.parts[owner_dev][0, 0].float()
        assert got.shape == (kvl, D)
        assert torch.equal(got[:nb], want) and not got[nb : qpf._ceil(nb, 32)].abs().any()
        host = ip.gather_stage(_host_pool(pool.parts[owner_dev]), px.page_row(1, 2), kvl)
        assert np.array_equal(got.numpy(), host)  # = the fake pool model of the gather
        other = stage.parts[0][0, 0].float()  # a device of the other pair gathered the scratch page: finite
        assert torch.isfinite(other).all()
        assert all(set(row[: -(-kvl // 32)]) == {SCRATCH} for d, row in spy.gathers[-4:] if PAIRS[d] != 1)


def _host_pool(t):
    h = ip.IdxPool(t.shape[0])
    h.k[:] = t[:, 0].float().numpy()
    return h


def test_hit_lane_resume_writes_only_the_suffix_and_scores_the_same_rows(spy):
    pk, px, qp, pool = mk(SharedPairPool, tokens=3000)
    rng = np.random.default_rng(9)
    cold = prefill_lane(qp, 0, [1024, 1024, 700], rng)  # lane 4 = pair 1, user 0: the cold prefill of 2748 tokens
    nb, d, kvl = cold.shape[0], PAIRS.index(1), qpf._ceil(cold.shape[0], 32)
    cold_stage = qp._idx_stage(0, kvl).parts[d][0, 0].clone()
    shared = px.lane_pages(1, 0)[:8].tolist()  # 8 pages = 1024 tokens: the cached prefix
    for p in shared:
        pk.pools[1].hold(p)  # the prefix index keeps them
    pk.release(H)
    pk.release(H + 1)
    pk.reserve_shared(H + 1, shared, 2748)  # lane 5 = pair 1, user 1 resumes from the cached pages (by id)
    assert px.lane_pages(1, 1)[:8].tolist() == shared
    spy.fills.clear()
    p0 = 1024  # resume: the hit prefill writes from resume / 128 on, recomputing the suffix blocks (deterministic: the cold rows)
    for t in (1024, 700):
        blk = torch.zeros(1, 1, qpf._ceil(t // 4, 32), D)
        blk[0, 0, : t // 4] = cold[p0 // 4 : p0 // 4 + t // 4]
        qp._write_blocks(blk.bfloat16(), 1, p0 // 4, t // 4)
        p0 += t
    assert not {p for dd, p in spy.fills if PAIRS[dd] == 1} & set(shared)  # a shared page is never written
    hit_stage = qp._idx_stage(1, kvl).parts[d][0, 0]
    assert torch.equal(
        cold_stage, hit_stage
    )  # the same rows over the shared pages (by id) + the hit lane's own suffix pages


def test_owner_pair_must_be_on_the_mesh(spy):
    pk, px, qp, pool = mk()
    px.table = None  # the one-device view: pair 0
    qp.rm = pk.rowmaps[1]
    blk, nb = chunk_blocks(np.random.default_rng(0), 256)
    with expect(RuntimeError, "not on this mesh"):
        qp._write_blocks(blk, 0, 0, nb)
    qp.rm = SimpleNamespace()
    with expect(RuntimeError, "not one of qp.rowmaps"):
        qp._write_blocks(blk, 0, 0, nb)


def test_unaligned_chunk_start_is_refused(spy):
    pk, px, qp, pool = mk()
    blk, nb = chunk_blocks(np.random.default_rng(0), 256)
    with expect(ValueError, "page boundary"):
        qp._write_blocks(blk, 0, 33, nb)  # block 33 = token 132
    assert spy.fills == []
    bad = torch.zeros(1, 1, 64, D).bfloat16()
    with expect(ValueError, "rows for"):
        qp._write_blocks(bad, 0, 32, 70)  # 70 blocks need 96 rows


def test_flag_off_write_blocks_is_the_static_slab_path(spy, monkeypatch):
    pk, px, qp, pool = mk()
    qp.chain = SimpleNamespace(idx=torch.zeros(4, 1, CTX // 4 + 32, D).bfloat16(), idx_flat="flat", pidx=None)
    qp.write_mask = None
    qp.rm = None
    monkeypatch.setattr(
        ttnn.experimental, "paged_fill_cache", lambda *a, **k: pytest.fail("paged op on the static path")
    )
    monkeypatch.setattr(ttnn, "slice", lambda x, b, e, memory_config=None: x[tuple(slice(i, j) for i, j in zip(b, e))])
    monkeypatch.setattr(ttnn, "to_layout", lambda x, lay, memory_config=None: x)
    blk = torch.zeros(1, 1, 32, D).bfloat16()
    qp._write_blocks(blk, 3, 64, 20)  # b0 = 64: lead 0
    assert spy.update_rows == [3 * qp.s.block_rows + 64]


def test_chunk_violation_page_clause(monkeypatch):
    monkeypatch.delenv(pi.ENV, raising=False)
    assert qpf.chunk_violation(132, 100, CTX) is None and qpf.chunk_violation(4100, 300, CTX) is None
    assert "page" in qpf.chunk_violation(132, 100, CTX, page_aligned=True)
    assert "page" in qpf.chunk_violation(4100, 300, CTX, page_aligned=True)
    assert qpf.chunk_violation(128, 100, CTX, page_aligned=True) is None
    assert qpf.chunk_violation(4096, 300, CTX, page_aligned=True) is None
    monkeypatch.setenv(pi.ENV, "1")  # the flag turns it on without the argument
    assert "page" in qpf.chunk_violation(4100, 300, CTX)
    assert qpf.chunk_violation(4096, 300, CTX) is None
    assert qpf.chunk_violation(4100, 300, CTX, page_aligned=False) is None
    assert "exceed the pool" in qpf.chunk_violation(4100, 300, 4200)  # the pool bound is reported first


def test_flag_off_clause_changes_nothing_over_every_chunk(monkeypatch):
    """The whole (p0, t) space of the existing tests: with the flag off the new keyword never fires; with the flag on, exactly the unaligned starts differ."""
    monkeypatch.delenv(pi.ENV, raising=False)
    for p0 in range(0, 4224, 4):
        for t in (1, 3, 4, 64, 127, 128, 1000, 2048):
            off = qpf.chunk_violation(p0, t, CTX)
            on = qpf.chunk_violation(p0, t, CTX, page_aligned=True)
            if p0 % 128 == 0 or off is not None:
                assert on == off, (p0, t)
            else:
                assert on is not None and "page" in on
