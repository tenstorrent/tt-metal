# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The out-projection + reduce-scatter P3 phases (ttnn/fused/p3_outrs) without a device: the bank-blocked weight layout
matches what the workers read, the reference is gdn_out's math, the CBs fit the P3 grant and use the family's indices,
and the kernels keep one producer and one consumer RISC per CB."""

import re
from pathlib import Path

import torch

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import p3_outrs as po

KERNELS = Path(po.__file__).parent / "kernels"


def test_blocked_layout_puts_each_readers_kb_block_contiguous():
    w = torch.arange(1536 * 2560, dtype=torch.float32).reshape(1536, 2560)
    blk = po.weight_blocked(w)
    assert tuple(blk.shape) == (po.WORKERS_PER_BANK * 48 * 32, po.BANKS * 2 * 32)
    for b, i, kb in ((0, 0, 0), (3, 2, 4), (7, 4, 5)):
        shard = blk[:, b * 64 : (b + 1) * 64]  # bank b's columns: tile rows (i, k), tile columns c
        for k in (kb * 8, kb * 8 + 7):
            for c in range(2):
                tile = shard[(i * 48 + k) * 32 : (i * 48 + k + 1) * 32, c * 32 : (c + 1) * 32]
                t = b * 10 + i * 2 + c  # gdn_out's output tile of (bank, reader, column)
                assert torch.equal(tile, w[k * 32 : (k + 1) * 32, t * 32 : (t + 1) * 32])


def test_reference_is_the_sum_of_the_devices_partials():
    g = torch.Generator().manual_seed(3)
    rows = torch.randn(4, 1536, generator=g).bfloat16()
    w = torch.randn(4, 1536, 2560, generator=g) * 0.02
    ref = po.reference(rows, w)
    full = sum(rows[d].float() @ w[d] for d in range(4))
    assert tuple(ref.shape) == (4, 640)
    assert torch.allclose(ref.reshape(-1), full, rtol=2e-2, atol=2e-2)


def test_phase_pushes_whole_rings_of_the_reused_cbs():
    # the in-projection reserves its weight and row rings whole: kind 3 must leave the write pointers at the ring start
    assert po.K_TILES * po.NC <= po.W_PAGES and po.K_TILES <= po.IN0_PAGES and po.OUT_PAGES % po.OUT_PUSH == 0
    assert set(po.WORKER_CBS) == {26, 27, 28} and po.cb_bytes(po.SUM_CBS) <= 96 * 1024
    s = po.spec()
    assert s["phases"]["outproj"]["round_bytes"] == 5120 <= po.SLOT_STRIDE
    assert s["phases"]["outproj"]["posts"] == 40
    assert s["weight_bytes_per_bank"] == 5 * 48 * 2 * 1088


def test_one_producer_and_one_consumer_risc_per_cb():
    dm = (KERNELS / "phase_outrs.h").read_text()
    comp = (KERNELS / "phase_outrs_compute.h").read_text()
    reader = dm[dm.index("FORCE_INLINE void worker_reader") : dm.index("FORCE_INLINE void worker_writer")]
    writer = dm[dm.index("FORCE_INLINE void worker_writer") : dm.index("// ---- sum")]
    assert "cb_push_back(W_W" in reader and "cb_push_back(W_W" not in writer  # NCRISC produces the weights
    assert "cb_push_back(W_IN0" in writer and "cb_push_back(W_IN0" not in reader  # BRISC produces the row
    assert "cb_pop_front(W_OUT" in writer and "cb_pop_front(W_OUT" not in reader  # BRISC consumes the outputs
    for cb in ("W_W", "W_IN0", "W_OUT"):
        assert f"cb_push_back({cb}" not in comp
    assert comp.count("out.push_back(") == 2  # W_OUT and the harness's S_OUT: the compute is their only producer


def test_every_peer_write_follows_the_release():
    dm = (KERNELS / "phase_outrs.h").read_text()
    for fn in ("worker_writer", "sum_reader", "sum_writer"):
        body = dm[dm.index(f"FORCE_INLINE void {fn}") if f"FORCE_INLINE void {fn}" in dm else dm.index(fn) :]
        body = body[: body.index("\n}\n")]
        first_wait = body.index("wait_release(")
        for op in ("noc_async_write(", "noc_semaphore_inc(", "noc_async_read(get_noc_addr", "slot_noc("):
            if op in body:
                assert body.index(op) > first_wait, f"{fn}: {op} before the release wait"
    assert re.search(r"worker_writer.*?wait_release\(release, g\);.*?gated\.get_noc_addr", dm, re.S)
