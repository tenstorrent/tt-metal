# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (audit B-1 / A-10): the adapter and the admission gate through the REAL ``PrefillDriver`` (``FakeBackend`` of the driver tests) on a real ``PagedKV`` with the shared pool.

The toy driver of ``test_adapter_prefix_host`` did not reserve pages, so nothing joined the real driver's reservation, the adapter's hold and the pool: the driver grew a hold-sized lane to the whole slot and an admitted
request met ``PoolFull`` inside the driver.  Pinned here: ``prefill_forward(reserve_rows=)`` grows the lane to the rows it is given (no argument: the whole slot, as before), the adapter passes the hold's rows, so every
admitted request binds with exactly the pages it was promised; a padded chunk end past the reserved rows is legal.  ``mutants_p3h_v16.py`` breaks each rule once."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_adapter_prefix_host as t  # noqa: E402
import test_prefill_driver_no_device as tdr  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import (  # noqa: E402
    PoolFull,
    pages_needed,
    reserved_pages,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402


class TailBackend(tdr.FakeBackend):
    """``FakeBackend`` that accepts the resumed prefill's ``tail`` and records it."""

    def begin(self, b, tail=None):
        super().begin(b)
        self.tail = tail


def layer_types():
    return Qwen4Config.from_json(SNAPSHOT / "config.json").layer_types


def real_adapter(monkeypatch, data_pages=None, admission=False, context=None, chunk=128, arena=16):
    """The adapter over a real ``PrefillDriver`` (slot_rows = context + 128, ``pages=`` the model's PagedKV) with a bookkeeping-only prefix cache (``store=None``: the records are slots of the arena, no carries)."""
    monkeypatch.setenv("QWEN4_ADMISSION", "1" if admission else "0")
    ctx = t.CONTEXT if context is None else context
    pg = pk.PagedKV(
        h=t.H,
        pool_users=t.POOL_USERS,
        ctx=ctx + 128,
        pages_per_pair=None if data_pages is None else reserved_pages(t.POOL_USERS) + data_pages,
        pool_cls=SharedPairPool,
    )
    model = t.PMtp(2 * t.H, ctx, pg)
    be = TailBackend(layer_types())
    drv = d.PrefillDriver(be, d.SlotTable(2 * t.H, ctx, 2), layer_types=layer_types(), chunk=chunk, pages=pg)
    prefix = PrefixCache(pg, t.SALT, arena_slots=arena, store=None, grid=chunk, ladder=())
    a = t.ad.Qwen4MTPForCausalLM(model, drv, None, 2 * t.H, ctx, mrope=True, ms_cls=None, prefix=prefix)
    return a, drv, pg, be


def mapped(pg, lane):
    pair, user = pg.where(lane)
    return int(pg.pools[pair].mapped[user])


def test_the_real_driver_grows_the_lane_to_the_rows_it_is_given_and_to_the_whole_slot_without(monkeypatch):
    a, drv, pg, be = real_adapter(monkeypatch)
    rows = 1000 + 64
    pg.reserve(3, rows)  # what the adapter's hold reserves
    assert mapped(pg, 3) == pages_needed(rows + pk.EXTRA)
    drv.prefill_forward(list(range(1, 1001)), "a", user=3, reserve_rows=rows)
    assert mapped(pg, 3) == pages_needed(rows + pk.EXTRA)  # no growth: the lane keeps the hold's pages
    drv.prefill_forward(list(range(1, 1001)), "b", user=5)  # no reserve_rows: the whole slot (the call as it was)
    assert mapped(pg, 5) == pg.pools[1].max_pages


def test_every_admitted_request_binds_through_the_real_driver_with_the_pages_it_was_promised(monkeypatch):
    a, drv, pg, be = real_adapter(monkeypatch, data_pages=40, admission=True)
    ps = [t.prompt(i, 1000) for i in (1, 2, 3, 4)]
    verdicts = [a.admit_request(f"r{i}", p, 64, ()) for i, p in enumerate(ps)]
    need = pages_needed(1000 + 64 + pk.EXTRA)
    assert [v.verdict for v in verdicts] == ["ADMIT"] * 4 and all(h.pages == need for h in a.gate.holds.values())
    for i, p in enumerate(
        ps
    ):  # each prefill runs through the real driver (the whole slot would be 33 pages: 2 lanes of a pair would not fit 40)
        t.call(a, [p], slots=[i], request_ids=[f"r{i}"])
        assert mapped(pg, a.lanes.lane[i]) == need
    assert not a.gate.holds
    t.books(a, pg)


def test_without_the_hold_rows_the_real_driver_would_overrun_the_pool(monkeypatch):
    """The failure B-1 was: the whole slot (33 pages) after a hold-sized reservation (9 pages) on a pool of 50: two holds fit, their prefills do not."""
    a, drv, pg, be = real_adapter(monkeypatch, data_pages=50)
    lanes = [0, 1]  # one pair
    ps = [t.prompt(i, 1000) for i in (1, 2)]
    for lane, p in zip(lanes, ps):
        pg.reserve(lane, 1000 + 64)
    drv.prefill_forward(ps[0], "x", user=0)  # grows lane 0 to 33 pages: 50 - 33 - 9 = 8 left
    with pytest.raises(PoolFull):  # allow-pytest.raises: the point of the test
        drv.prefill_forward(ps[1], "y", user=1)  # + 24 pages needed, 8 free


def test_a_padded_chunk_end_past_the_reserved_rows_is_legal(monkeypatch):
    """CAN, host half (n = 5196: 4096 + 1100 real rows padded to the 2048 bucket, padded end 6144 > the hold's 5260 rows): the driver neither raises nor grows the lane; the device claim (padded rows are not written) is the window's."""
    monkeypatch.setenv("QWEN4_PF_WIDTH_BUCKETS", "128,256,512,1024,2048,3712,4096")
    a, drv, pg, be = real_adapter(monkeypatch, context=8192, chunk=4096)
    n, rows = 5196, 5196 + 64
    pg.reserve(2, rows)
    res = drv.prefill_forward(list(range(1, n + 1)), "c", user=2, reserve_rows=rows)
    assert [(c.start, c.end, c.n_pad) for c in res.chunks] == [(0, 4096, 4096), (4096, 5196, 2048)]
    assert res.chunks[-1].start + res.chunks[-1].n_pad > rows
    assert mapped(pg, 2) == pages_needed(rows + pk.EXTRA)
