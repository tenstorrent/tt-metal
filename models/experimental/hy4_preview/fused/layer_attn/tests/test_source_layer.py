# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""P2 with the SOURCE form of the selection on one chip and on the 8x4 mesh (spec hy4_specs/dfly2_device_spec.md
3.5, WP4: a DFly2 draft row reads its source row's picks plus its own block; AttnLayer.set_source, sparse_mla
attend_program(source=)).

Per chip, the snapshot of the source pass (fused/dfly2/selection.py chip_table of every source row's picks), the
positions, starts and source pages; then the same rows as host-written tables (the host model's lists of every
chip): F of P2 bit-equal (fixed order), words at rest, the readers' drop counter 0 on every chip (no chip holds
more than 1,024 rows here, so nothing can overflow; the rule itself: sparse_mla/tests/test_attend_source.py).

    pytest <this file>                         (board)
    HY4_MOCK=1 ... pytest <this file>          (mock Galaxy: both P2 forms are built and compiled, nothing runs)
"""

import random

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import selection as S
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import galaxy
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p2 import Case2
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL

CHIPS = 32
# A pass: blocks (first row, width, anchor, source row; None = NONE). Anchors below 32,768 (1,024 stripe rows a chip,
# the case's slot): a block of 6, one of 1 with no source row, one of 1 at the start of a conversation.
BLOCKS = [(0, 6, 30000, 4), (6, 1, 9000, None), (7, 1, 3, 1)]


def _picks(seed):
    """Every source row's picks (positions below the anchor of the block that reads it, best first, at most
    2048); rows no block reads get picks too (they must not be read)."""
    rng = random.Random(seed)
    anchor_of = {src: a for _, _, a, src in BLOCKS if src is not None}
    picks = []
    for s in range(8):
        a = anchor_of.get(s, 20000)
        picks.append(rng.sample(range(a), min(a, 2048)))
    return picks


def _pages():
    srcs, tops, starts = [S.NONE] * 8, [S.NONE] * 8, [0] * 8
    for first, width, anchor, src in BLOCKS:
        for j in range(width):
            srcs[first + j] = S.NONE if src is None else src
            tops[first + j], starts[first + j] = anchor + j, anchor
    return srcs, tops, starts


@galaxy
@pytest.mark.parametrize("rung", ["solo", "galaxy"])
def test_source_form(mesh_device, rung):
    chips = [(0, 0)] if rung == "solo" else None
    case = Case2(mesh_device, chips=chips, keep_out=False, append="truncate", append_keep=False, fixed_order=True)
    a, cfg = case.a, case.cfg
    picks = _picks(seed=11)
    srcs, tops, starts = _pages()
    snapshots = [S.chip_table(picks, c, users=cfg.users, topk=cfg.topk) for c in range(CHIPS)]
    model = [S.source_lists(snapshots[c], srcs, tops, starts, c, cfg.topk) for c in range(CHIPS)]
    assert max((max(l.ids) for per in model for l in per if l.ids), default=0) < cfg.rows_per_slot
    assert not any(l.dropped for per in model for l in per)

    def mesh_tensor(per_chip):
        shards = [ttnn.from_torch(t[None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for t in per_chip]
        return ttnn.to_device(
            ttnn.from_host_shards(shards, mesh_device.shape), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    written = mesh_tensor(
        [SL.selection_table(cfg, [torch.tensor(l.ids, dtype=torch.long) for l in per]) for per in model]
    )
    snapshot = mesh_tensor([t.to(torch.int32) for t in snapshots])

    def run(label):
        case.prefill()
        ttnn.synchronize_device(mesh_device)
        a.run_p2()
        if A.is_mock():
            return None
        ttnn.synchronize_device(mesh_device)
        status = a.status()
        assert not status, f"{label}: words not at rest: {status}"
        return a.read_root()["f"].clone()

    a.set_cache(cfg, case.kv, written, 0, keep_out=False)
    f_table = run("host-written tables")
    a.set_cache(cfg, case.kv, snapshot, 0, keep_out=False)
    a.set_positions(tops)
    # (the pages are held until the test ends: an address of a freed tensor is the next tensor's)
    start_page, source_page = a.page16(starts, starts=True), a.page16(srcs)
    a.set_source(start_page, source_page)
    f_source = run("source form")
    a.set_source(None, None)
    if A.is_mock():
        logger.info(f"HY4_DFLY2 source form {rung}: both P2 forms built and compiled (mock)")
        return
    bits = lambda t: t.to(torch.bfloat16).view(torch.int16)
    differ = int((bits(f_table) != bits(f_source)).sum())
    taking = range(CHIPS) if rung == "galaxy" else [0]
    drops = [a.sm.read_source_drops(c) for c in taking]
    rows = [sum(len(model[c][u].ids) for c in taking) for u in range(cfg.users)]
    logger.info(
        f"HY4_DFLY2 source form {rung}: F of P2 with the source form against host-written tables of the same rows: "
        f"{differ} of {f_table.numel()} elements differ; rows a token row over the chips that take part {rows}; "
        f"drop counters {drops}"
    )
    assert differ == 0, differ
    assert all(d in (None, 0) for d in drops) and drops[0] == 0, drops
