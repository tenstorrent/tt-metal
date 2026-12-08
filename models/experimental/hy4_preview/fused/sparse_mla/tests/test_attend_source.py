# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The SOURCE form of the selection, one chip (spec hy4_specs/dfly2_device_spec.md 3.5, WP4: "source row + own
block" of a DFly2 draft row; op.attend_program(source=), kernels/sm_common.hpp source_list).

The same storage and queries through two forms in one process: the table form with a host-written table that holds,
for every token row, the list the host model makes (fused/dfly2/selection.py source_lists), and the source form
(the snapshot table of the source pass, the positions, starts and source pages): the partials must be equal bit for
bit, every root's status page written, no wait expired; the source form's drop counter equal to the rows the model
cuts. The table form is also checked against the torch partial of its rows.

    pytest <this file>                      (board, one chip)
    HY4_MOCK=1 ... pytest <this file>       (mock Galaxy: both programs are compiled, nothing runs)
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import selection as S
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.sparse_mla import layout as lo
from models.experimental.hy4_preview.fused.sparse_mla.op import STATUS_MAGIC, SparseMla
from models.experimental.hy4_preview.fused.sparse_mla.tests import harness as hs
from models.experimental.hy4_preview.fused.sparse_mla.tests.test_attend import check_partials

pytestmark = pytest.mark.use_module_device

CHIP = 5  # the chip's index in the stripe; chip 5 holds positions 640 .. 767 of every turn of 4,096

# A pass of 8 token rows: (blocks, history counts of the 8 source rows on this chip). A block: (first row, width,
# anchor, source row; None = NONE). Anchors are placed so that the block's positions fall on this chip or across its
# edge; the histories are stripe rows of positions below the anchor.
CASES = {
    # one conversation on 6 rows (the card's N = 5), the other two rows one-wide blocks
    "one_x6": (
        [(0, 6, 4096 * 20 + 700, 3), (6, 1, 4096 * 7 + 650, 0), (7, 1, 4096 * 3 + 100, 6)],
        [64, 0, 0, 300, 0, 0, 17, 0],
    ),
    # two blocks of 4 across the chip's last position (767 -> 768 is chip 6), one with no history on this chip
    "two_x4": ([(0, 4, 4096 * 9 + 765, 1), (4, 4, 4096 * 2 + 640, 5)], [0, 129, 0, 0, 0, 0, 0, 0]),
    # four blocks of 2, one with no source row (NONE) and one with an empty history
    "four_x2": (
        [(0, 2, 4096 * 20 + 700, 7), (2, 2, 4096 * 12 + 760, None), (4, 2, 4096 * 6 + 641, 2), (6, 2, 4096 + 700, 4)],
        [0, 0, 512, 0, 0, 0, 0, 2000],
    ),
    # the overflow rule: a source row with 2,048 picks on this chip and a block of 7 on it: every row's history tail
    # dropped (1 .. 7 entries), the block's rows kept, 7 rows counted
    "overflow": ([(0, 7, 4096 * 24 + 700, 2), (7, 1, 4096 * 4 + 700, 0)], [0, 0, 2048, 0, 0, 0, 0, 0]),
    # a block of 7 at the very start of a conversation (anchor 640: positions 640 .. 646) and an idle row
    "start_idle": ([(0, 7, 640, 0)], [0] * 8),
}


def _rows_below(anchor, chip):
    """Stripe rows of ``chip`` that hold a position below ``anchor``."""
    turns, rest = divmod(anchor, kv_frames.PERIOD)
    return turns * kv_frames.STRIPE_BLOCK + min(max(rest - chip * kv_frames.STRIPE_BLOCK, 0), kv_frames.STRIPE_BLOCK)


def _snapshot(cfg, blocks, counts, seed):
    """The chip's snapshot table: source row s's ids = counts[s] distinct stripe rows of this chip holding positions
    below the anchor of the block that reads it (best first: any order)."""
    gen = torch.Generator().manual_seed(seed)
    anchor_of = {src: a for _, _, a, src in blocks if src is not None}
    table = torch.zeros(1 + cfg.users, cfg.topk, dtype=torch.int64)
    for s, n in enumerate(counts):
        if n == 0:
            continue
        below = _rows_below(anchor_of[s], CHIP) if s in anchor_of else cfg.rows_per_slot
        below = min(below, cfg.rows_per_slot)
        assert below >= n, (s, n, below)
        table[0, s] = n
        table[1 + s, :n] = torch.randperm(below, generator=gen)[:n]
    return table


def _pages(cfg, blocks):
    srcs, tops, starts = [S.NONE] * cfg.users, [S.NONE] * cfg.users, [0] * cfg.users
    for first, width, anchor, src in blocks:
        for j in range(width):
            srcs[first + j] = S.NONE if src is None else src
            tops[first + j], starts[first + j] = anchor + j, anchor
    return srcs, tops, starts


@pytest.mark.parametrize("case", list(CASES))
def test_attend_source(device, case):
    blocks, counts = CASES[case]
    cfg = lo.SparseMlaConfig(rows_per_slot=4096, num_layers=2)
    layer = 1
    slots = cfg.users * cfg.num_layers
    latent, rope = hs.random_latents(slots, cfg.rows_per_slot, cfg, seed=3)
    kv, rows = hs.make_storage(device, cfg, slots, latent, rope)
    table = _snapshot(cfg, blocks, counts, seed=40)
    srcs, tops, starts = _pages(cfg, blocks)
    model = S.source_lists(table, srcs, tops, starts, CHIP, cfg.topk)
    lists = [torch.tensor(l.ids, dtype=torch.long) for l in model]
    cut = sum(l.dropped != 0 for l in model)
    assert max((int(l.max()) for l in lists if l.numel()), default=0) < cfg.rows_per_slot
    gen = torch.Generator().manual_seed(7)
    q_lat = torch.randn(cfg.users, cfg.heads, cfg.width, generator=gen)
    sink = torch.randn(cfg.heads, generator=gen)
    op = SparseMla(cfg, device)
    page = lambda v: hs.to_dev(
        torch.tensor(
            [x - (1 << 32) if x >= 1 << 31 else x for x in list(v) + [0] * (16 - len(v))], dtype=torch.int32
        ).reshape(1, 1, 1, 16),
        device,
        ttnn.uint32,
    )
    # (the pages are held until the test ends: an address of a freed tensor is the next tensor's)
    pos_page, start_page, src_page = page(tops), page([0] * 8 + starts), page(srcs)
    snapshot = hs.to_dev(table.to(torch.int32)[None, None], device, ttnn.uint32)
    written = hs.make_selection(device, cfg, lists)
    source = (pos_page.buffer_address(), start_page.buffer_address(), src_page.buffer_address(), CHIP)
    forms = {"table": (written, {}), "source": (snapshot, dict(source=source))}
    q = hs.to_dev(op.queries_to_pages(q_lat), device, ttnn.bfloat16)
    got = {}
    for name, (sel, kw) in forms.items():
        out = hs.to_dev(torch.zeros(1, 1, cfg.users * cfg.head_groups, op.out_page_values), device, ttnn.bfloat16)
        if hs.MOCK:
            ttnn.experimental.prepare_generic_op(
                [kv, sel, q, out] + op.io_extra(), op.attend_program(kv, sel, q, out, layer, **kw)
            )
            continue
        op.attend(kv, sel, q, out, layer, **kw)
        got[name] = op.pages_to_partials(ttnn.to_torch(out))
    if hs.MOCK:
        logger.info(f"HY4_DFLY2 attend source [{case}]: both forms compiled (mock)")
        return
    check_partials(cfg, got["table"], rows, lists, q_lat, sink, layer, f"source {case} table form", floor=0.99, op=op)
    o, m, s, status = got["source"]
    assert (status[:, :, 0] == STATUS_MAGIC).all(), f"{case}: a root core did not write its status page"
    assert (status[:, :, 1] == 0).all(), f"{case}: a wait expired on a core: {status[:, :, 1].tolist()}"
    differ = [int((a != b).sum()) for a, b in zip(got["table"], got["source"])]
    drops = op.read_source_drops()
    logger.info(
        f"HY4_DFLY2 attend source [{case}]: the source form against the host-written table: elements of (O, m, s, "
        f"status) that differ {differ}; rows a token row {[len(l.ids) for l in model]} (history "
        f"{[l.hist for l in model]}); rows cut {cut}, the readers' counter {drops}"
    )
    assert not any(differ), (case, differ)
    assert drops == cut, (case, drops, cut)
