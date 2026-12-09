# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU fakes of the A12 e4m3 draft zero (``ttnn/draft_zero_e4m3.py``), shared by its two test files: FOUR simulated devices (one e4m3 pool per device, mesh tensors as lists of per-device arrays), a Python fake of W2
``kv_quant_rows`` that applies its CONTRACT (row ``i`` of the source -> pool row ``ids[i]`` of each device, the bytes of ``kv_quant_ref``: the quantizer table of the oracle, the K-split ones block 0x38 and pad 0 written by the
'kernel'), and a rig of a real ``PagedKV`` (shuffled free lists), the real ``kv_ids`` builders and the real host contract check of the wrapper (``kv_quant_rows.check_tensors`` runs on every fake call).
What it cannot show: that the REAL kernel does the contract (ttsim rungs R1-R5 of ``tests/perf/qsa/sim_kvq_rows_rungs.py`` do), SPMD on real chips (silicon), program-cache behaviour."""

from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft_zero import DraftZero
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, draft_page

CHIPS = (0, 1, 2, 3)  # pair 0 = devices 0, 1; pair 1 = devices 2, 3
H = POOL_USERS = 2  # adapter lanes 0, 1 = pair 0; 2, 3 = pair 1
CTX = 8192 + 128
LUT = kq.quant_codes(kq.BITS)  # THE quantizer table of the oracle: bf16 bit pattern -> e4m3 byte


class MT:
    """A fake mesh tensor: one array per device (a replicated tensor holds the same array on every device)."""

    def __init__(self, per_dev, dtype, layout):
        self.per_dev, self.dtype, self.layout = per_dev, dtype, layout
        self.shape = tuple(per_dev[0].shape)

    def device(self):
        return None


class FakeIO:
    """``MeshIO``'s surface the e4m3 zero uses: ``chips``, ``captured``, ``rep`` (replicated upload), ``shards`` (one array per device); records every upload."""

    mesh = None

    def __init__(self, chips=CHIPS):
        self.chips, self._const, self.captured = tuple(chips), {}, lambda: False
        self.reps, self.shard_uploads, self.freed = [], [], []

    def rep(self, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=None):
        self.reps.append((tuple(t.shape), dtype, layout))
        return MT([t.clone()] * len(self.chips), dtype, layout)

    def shards(self, per_dev, dtype, layout, mc=None):
        assert len(per_dev) == len(self.chips)
        assert dtype == ttnn.uint32 and layout == ttnn.ROW_MAJOR_LAYOUT
        t = MT([x.numpy().astype(np.uint32) for x in per_dev], dtype, layout)
        self.shard_uploads.append(t)
        return t


class Call:
    def __init__(self, tp, t_real, lane, c, ids, source, pool):
        self.tp, self.t_real, self.lane, self.c, self.ids, self.source, self.pool = (
            tp,
            t_real,
            lane,
            c,
            ids,
            source,
            pool,
        )


class W2:
    """The contract of ``kv_quant_rows`` on the four simulated devices.  ``skip_ones`` = a kernel that forgets the K-split ones block (a MUTANT of the fake)."""

    def __init__(self):
        self.calls, self.skip_ones = [], False

    def rows(self, source, c):
        bits = source.per_dev[0].view(torch.int16).numpy().view(np.uint16).reshape(-1, wp.SRC_COLS)
        codes = LUT[bits]
        if c == kq.PLAIN_COLS:
            return codes
        ones = np.full((len(codes), kq.ONES_COLS), 0 if self.skip_ones else kq.ONES_CODE, np.uint8)
        pad = np.zeros((len(codes), kq.PAD_COLS), np.uint8)
        return np.concatenate([codes[:, : kq.V_COLS], ones, codes[:, kq.V_COLS :], pad], axis=1)

    def __call__(self, source, ids, pool, *, t_real, lane=0, flag=None, cores=None, faults=()):
        tp, c = kqr.check_tensors(source, ids, pool, flag)  # the real host contract on the fake tensors
        wp.check_args(tp, t_real, lane)
        assert flag is None and not faults, "the shipping build: no NaN flag, no canary"
        rows = self.rows(source, c)
        seen = []
        for d, p in enumerate(pool.per_dev):
            v = ids.per_dev[d].reshape(-1)[:tp].astype(np.int64)
            p[...] = kq.scatter_rows(p, v, rows)  # also refuses a duplicate id outside the scratch page
            seen.append(v.copy())
        self.calls.append(Call(tp, t_real, lane, c, seen, source, pool))
        return pool


def poison_pool(rows, c, seed):
    """Junk e4m3 rows (another request's rows / idle writes): each row all 0xA5 or all 0x7F."""
    pick = np.random.default_rng(seed).random(rows) < 0.5
    return np.broadcast_to(np.where(pick, 0xA5, 0x7F).astype(np.uint8)[:, None], (rows, c)).copy()


def cold_row(ksplit):
    z = np.zeros(256, np.uint16)  # bf16 +0.0
    return kq.quant_row(z, z, ksplit)  # plain: 512 x 0x00; K-split: ones block 0x38, pad 0


def rows_of_pages(pages):
    return np.concatenate([p * PAGE + np.arange(PAGE) for p in pages]) if len(pages) else np.zeros(0, dtype=np.int64)


class Rig:
    """The real ``DraftZero`` (-> ``DraftZeroE4M3``) over a real ``PagedKV`` and four simulated devices, every pool pre-poisoned."""

    def __init__(self, monkeypatch, ksplit=False, ctx=CTX, seeds=(1, 2), poison=True, build_dz=True):
        monkeypatch.setitem(
            kv_pool.READY, "prefill", True
        )  # the W2 gate of the pool (flipped by the tests that need it)
        self.layout = kl.KvLayout("e4m3", ksplit)
        self.ksplit, self.c = ksplit, self.layout.row_cols
        self.pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=ctx, shuffle_seeds=seeds)
        rows = self.pg.n_pages * PAGE
        pools = [poison_pool(rows, self.c, 10 + d) if poison else np.zeros((rows, self.c), np.uint8) for d in range(4)]
        self.pool = MT(pools, ttnn.DataType.FP8_E4M3, ttnn.ROW_MAJOR_LAYOUT)
        self.pool.shape = (1, 1, rows, self.c)
        s = SimpleNamespace(head_dim=256, ctx=ctx)
        chain = SimpleNamespace(kv=self.pool, kv_cols=self.c, layout=self.layout, s=s)
        trunk = SimpleNamespace(kv=None, kv_cols=self.c, layout=self.layout, s=s)
        layer = lambda ch: SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=ch))  # noqa: E731
        self.model = SimpleNamespace(layers=[layer(trunk)], draft=SimpleNamespace(layer=layer(chain)), paged=self.pg)
        self.io, self.w2 = FakeIO(), W2()
        monkeypatch.setattr(kqr, "kv_quant_rows", self.w2)
        monkeypatch.setattr(ttnn, "deallocate", lambda x: self.io.freed.append(x))
        self.dz = DraftZero(self.model, self.io, lanes_per_pair=H) if build_dz else None

    def snapshot(self):
        return [p.copy() for p in self.pool.per_dev]

    def admit(self, lane, tokens):
        """What the adapter does: reserve, then the zero with reserve's return.  -> the new pages."""
        new = self.pg.reserve(lane, tokens)
        self.dz.zero_lane(lane, new)
        return new

    def zero_rows(self, lane, new):
        """The expected zero set, from the page table alone: the new pages + the lane's draft scratch page."""
        return np.concatenate([rows_of_pages(new), rows_of_pages([draft_page(self.pg.where(lane)[1])])])

    def owner_devices(self, lane):
        pair = self.pg.where(lane)[0]
        return {2 * pair, 2 * pair + 1}


def assert_effect(rig, before, zero_rows, owner_devices):
    """Owner devices: ``zero_rows`` are the cold row, every other row (page 0 excepted) is byte-equal to before.  Non-owner devices: every row but page 0 is byte-equal.  Page 0 (the scratch page, never read as KV: W2's padded
    rows and the non-owner devices write there by contract) holds, per row, either what it held or a cold row."""
    cold = cold_row(rig.ksplit)
    zr = np.zeros(before[0].shape[0], dtype=bool)
    zr[np.asarray(zero_rows, dtype=np.int64)] = True
    p0 = np.zeros_like(zr)
    p0[:PAGE] = True
    for d, (a, b) in enumerate(zip(rig.pool.per_dev, before)):
        want_zero = zr if d in owner_devices else np.zeros_like(zr)
        assert (a[want_zero] == cold).all(), f"device {d}: the zero set is not the cold row"
        rest = ~want_zero & ~p0
        assert np.array_equal(a[rest], b[rest]), f"device {d}: a row outside the zero set (and page 0) changed"
        page0_ok = (a[:PAGE] == b[:PAGE]).all(axis=1) | (a[:PAGE] == cold).all(axis=1)
        assert page0_ok.all(), f"device {d}: page 0 holds something that is neither its old row nor a cold row"
