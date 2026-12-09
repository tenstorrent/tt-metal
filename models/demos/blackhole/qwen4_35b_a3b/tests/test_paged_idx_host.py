# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the host half of ``ttnn/paged_idx.py`` (QWEN4_PAGED_IDX wiring, slice 1): sizes, option refusals, page rows, chunk / stage tables for the prefill, the snapshot read through the page row, the S1 table rows
(audit A-2).  No device.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_paged_idx_host.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE, SCRATCH
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


H, CTX = 4, 4224  # 33 pages per lane


def mk(pool_cls=None, seeds=(3, 4)):
    kw = {} if pool_cls is None else dict(pool_cls=pool_cls)
    pk = PagedKV(H, H, CTX, shuffle_seeds=seeds, **kw)
    for lane in range(2 * H):
        pk.reserve(lane, 1000 + 300 * lane)
    return pk, pi.PagedIdx(pk)


def test_sizes_pin_the_budget_constants():
    assert pi.LAYER_PAGE_BYTES == 8192 and pi.LAYERS == 11
    assert pi.page_bytes() == 90_112 and pi.pool_bytes(10) == 901_120
    w = (1_048_576 + 128) // 4 + 32  # the 1M block row: 262,208 = 1024 chunks + 64 columns
    assert pi.s1_width(w) == 262_400 and pi.table_width(w) == 8208
    assert pi.stage_bytes(w) == 262_400 * 256 and pi.table_bytes(w) == 32 * 8208 * 4
    assert pi.s1_width(256) == 256 and pi.s1_width(257) == 512


def test_option_refusals(monkeypatch):
    o = SimpleNamespace(paged=object(), mtp_k=1)
    for k in (pi.ENV, pi.V2_ENV):
        monkeypatch.delenv(k, raising=False)
    pi.check_options(o)  # flag off: nothing to refuse
    monkeypatch.setenv(pi.ENV, "1")
    pi.check_options(o)
    with expect(ValueError, "needs the paged KV"):
        pi.check_options(SimpleNamespace(paged=None, mtp_k=1))
    with expect(ValueError, "MTP k = 1"):
        pi.check_options(SimpleNamespace(paged=object(), mtp_k=2))
    monkeypatch.setenv("QWEN4_QSA_FAST", "0")
    with expect(ValueError, "fast QSA chain"):
        pi.check_options(o)
    monkeypatch.delenv("QWEN4_QSA_FAST")
    monkeypatch.setenv("QWEN4_QSA_TAILFUSE", "1")
    with expect(ValueError, "TAILFUSE"):
        pi.check_options(o)
    monkeypatch.delenv("QWEN4_QSA_TAILFUSE")
    monkeypatch.setenv(pi.V2_ENV, "1")
    with expect(ValueError, "refused until"):
        pi.check_options(o)
    monkeypatch.delenv(pi.ENV)
    with expect(ValueError, "needs QWEN4_PAGED_IDX"):
        pi.check_options(o)


def test_lever_default_tailfuse_is_not_applied_under_the_flag():
    """``apply_lever_defaults`` sets QWEN4_QSA_TAILFUSE=1 (a D-148 lever default) in the demo / server path, and ``check_options`` refuses TAILFUSE with the paged index (the fused tail program has no ``tile_ids``
    writer): under the flag the DEFAULT is skipped (an explicit =1 stays refused).  Flag off: unchanged (the default is applied).
    """
    import os
    from unittest import mock

    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model

    assert model.PAGED_IDX_ENV_NAME == pi.ENV  # the literal in model.py is pinned to the flag name
    base = {n: v for n, v in os.environ.items() if not n.startswith("QWEN4_")}
    with mock.patch.dict(os.environ, base, clear=True):
        model.apply_lever_defaults(8, v2=True, ring=True)
        assert os.environ["QWEN4_QSA_TAILFUSE"] == "1"
        assert os.environ["QWEN4_GDN_SNAPOUT"] == "1"  # the other defaults are applied as before
    with mock.patch.dict(os.environ, base | {pi.ENV: "1"}, clear=True):
        model.apply_lever_defaults(8, v2=True, ring=True)
        assert "QWEN4_QSA_TAILFUSE" not in os.environ and os.environ["QWEN4_GDN_SNAPOUT"] == "1"
    with mock.patch.dict(os.environ, base | {pi.ENV: "1", "QWEN4_QSA_TAILFUSE": "1"}, clear=True):
        model.apply_lever_defaults(8, v2=True, ring=True)
        assert os.environ["QWEN4_QSA_TAILFUSE"] == "1"  # explicit: left alone here, refused by check_options
        with expect(ValueError, "TAILFUSE"):
            pi.check_options(SimpleNamespace(paged=object(), mtp_k=1))


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(pi.ENV, raising=False)
    monkeypatch.delenv(pi.V2_ENV, raising=False)
    assert not pi.enabled() and not pi.v2_enabled()


def test_page_rows_follow_the_kv_pages():
    pk, px = mk()
    for pair in range(2):
        for user in range(H):
            lane = pk.pools[pair]
            pages = px.lane_pages(pair, user)
            assert len(pages) == -(-(min(1000 + 300 * (pair * H + user) + 2, CTX)) // PAGE)
            assert (pages >= lane.reserved).all() and len(set(pages.tolist())) == len(pages)
            row = px.page_row(pair, user)
            assert (
                (row[: len(pages)] == pages).all()
                and (row[len(pages) :] == SCRATCH).all()
                and len(row) == lane.max_pages
            )
    # the pairs hold different permutations (the shuffle seeds): the same lane maps to different page ids
    assert not np.array_equal(px.lane_pages(0, 0)[:5], px.lane_pages(1, 0)[:5])


def test_chunk_pages_owner_and_non_owner():
    pk, px = mk()
    pages = px.lane_pages(1, 2)
    got = px.chunk_pages(1, 2, 2 * PAGE, 3 * BLOCKS + 5)  # 4 pages, the last one partial
    assert got.dtype == np.int32 and got.tolist() == pages[2:6].tolist()
    other = px.chunk_pages(1, 2, 2 * PAGE, 3 * BLOCKS + 5, device_pair=0)
    assert other.tolist() == [SCRATCH] * 4  # a non-owner device writes the scratch page
    with expect(ValueError, "page boundary"):
        px.chunk_pages(1, 2, 96, 32)
    with expect(ValueError, "runs past"):
        px.chunk_pages(1, 2, 0, 40 * BLOCKS)
    tabs = px.chunk_tables(1, 2, 0, 2 * BLOCKS, [0, 0, 1, 1])
    assert (
        [t.shape for t in tabs] == [(1, 2)] * 4
        and tabs[2].tolist() == [pages[:2].tolist()]
        and tabs[0].tolist() == [[0, 0]]
    )


def test_hit_lane_chunk_starts_after_the_shared_pages():
    pk, px = mk(SharedPairPool)
    pool = pk.pools[0]
    shared = px.lane_pages(0, 0)[:3].tolist()
    for p in shared:
        pool.hold(p)  # the prefix index caches the pages
    pk.release(0)
    pk.release(1)
    pk.reserve_shared(1, shared, 1500)  # lane 1 resumes from the cached pages (by id)
    assert px.lane_pages(0, 1)[:3].tolist() == shared  # the index page IS the shared KV page: no copy
    fresh = px.chunk_pages(
        0, 1, 3 * PAGE, 2 * BLOCKS
    )  # the hit prefill writes from resume / 128 on: never a shared page
    assert not set(fresh.tolist()) & set(shared)
    assert all(pool.lane_refs[p] == 1 for p in fresh.tolist()) and all(pool.held[p] for p in shared)
    pool.check()


def test_stage_tables():
    pk, px = mk()
    pages = px.lane_pages(0, 3)
    t = px.stage_tables(0, 3, 5 * BLOCKS + 1, [0, 0, 1, 1])
    assert t[0].dtype == torch.uint32 and t[0].shape == (1, 1, 1, 16) and t[0] is not t[2]
    assert t[0].flatten()[:6].tolist() == pages[:6].tolist() and (t[0].flatten()[6:] == SCRATCH).all()
    assert (t[2].flatten() == SCRATCH).all()  # the other pair's devices gather the scratch page
    assert px.stage_tables(0, 3, 40 * BLOCKS, [0])[0].shape[-1] == 48


def test_snapshot_read_through_the_table():
    pk, px = mk()
    pools = px.host_pools()
    rng = np.random.default_rng(1)
    pair, user, n = 1, 2, 5 * BLOCKS + 7
    pages = px.lane_pages(pair, user)
    keys = ip.bf16(rng.normal(size=(n, pi.DIM)))
    ip.write_prefill(pools[3], pages[: -(-n // BLOCKS)], keys)
    got = px.read_keys(pools[3].k, pair, user, n)
    assert got.shape == (n, pi.DIM) and np.array_equal(got.numpy(), keys)
    assert np.array_equal(px.read_keys(pools[3].k.reshape(-1, 1, 32, 128), pair, user, n).numpy(), keys)
    with expect(ValueError, "maps"):
        px.read_keys(pools[3].k, pair, user, 40 * BLOCKS)


@pytest.mark.parametrize("rpu", [1, 2])
def test_table_rows_are_the_global_iqr_rows(rpu):
    pk, px = mk()
    w = pi.table_width(CTX // 4 + 32)
    t = px.table_rows(1, rpu=rpu, width=w)
    assert t.shape == (32, w)
    for k in range(H * rpu):
        assert (t[k, : len(px.lane_pages(1, k // rpu))] == px.lane_pages(1, k // rpu)).all()
    assert (t[H * rpu :] == SCRATCH).all()
    ip.check_table_rows(t, [px.page_row(1, k // rpu, w) for k in range(H * rpu)], row0=0)
    with expect(ValueError, "exceed"):
        px.table_rows(1, rpu=rpu, width=w, row0=30)


def test_pool_alloc_counts_layers():
    pk, px = mk()
    assert px.n_pages == pk.n_pages and px.max_pages == CTX // PAGE and px.layers == 11
    with expect(RuntimeError, "table must be allocated"):
        px.attach(SimpleNamespace(idx=None))
    with expect(RuntimeError, "freeze needs 11 chains"):
        px.freeze()
    assert px.refresh() is False  # no table yet


def test_model_options_flag_off_and_on(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import ModelOptions

    monkeypatch.delenv(pi.ENV, raising=False)
    monkeypatch.delenv(pi.V2_ENV, raising=False)
    assert ModelOptions().pidx is None  # flag off: no object, no behaviour
    monkeypatch.setenv(pi.ENV, "1")
    with expect(ValueError, "needs the paged KV"):
        ModelOptions()
    monkeypatch.delenv(pi.ENV)
    monkeypatch.setenv(pi.V2_ENV, "1")
    with expect(ValueError, "needs QWEN4_PAGED_IDX"):
        ModelOptions()


def test_topk_seam_forwards_valid_length_only_when_given(monkeypatch):
    import ttnn

    calls = []
    monkeypatch.setattr(ttnn.experimental, "topk_large_indices", lambda sc, **kw: calls.append((sc, kw)) or "ids")
    assert pi.topk("sc", 512) == "ids" and calls[-1] == ("sc", dict(k=512))  # decode: no valid_length argument at all
    assert pi.topk("sc", 512, valid_length=900) == "ids" and calls[-1] == ("sc", dict(k=512, valid_length=900))
    assert pi.topk("sc", 512, tier="stock") == "ids"
    with expect(ValueError, "TK2"):
        pi.topk("sc", 512, tier="tk2")
    assert len(calls) == 3  # the refusal called nothing
