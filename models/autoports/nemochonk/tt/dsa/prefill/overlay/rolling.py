# SPDX-License-Identifier: Apache-2.0
"""Run neighboring projections on six spare workers during long attention."""

from copy import copy

import ttnn

from ....gdp.mixer import WINDOW, Sync
from ....gdp.prefill_op import core_set
from . import Overlay


def boundary(pair, exchange, res, x, partial, update, out, entry_index, exit_index):
    """Prepare the next X and/or reduce an earlier W2 in disjoint groups."""
    stage = pair.stage
    mesh = pair.mesh
    norm = [ttnn.CoreCoord(*c) for c in stage.norm_cores]
    assert len(norm) == 32 and len(exchange.senders) == 2
    reserved = core_set([*norm, *exchange.senders])
    sync = Sync(mesh, counters=2)
    if entry_index is not None:
        entry = exchange.plan(
            pair.decode.wide,
            res,
            x,
            None,
            None,
            None,
            WINDOW,
            reserved,
            sync,
            first=("qnorm", norm),
        )
        assert len(entry.helpers) == 32
        entry.panels = True
        entry.row_offset = entry_index * WINDOW
        sync.pipeline("entry", entry.helpers, "qnorm")
        # Terminal producer. The existing panel kernel expects a peer
        # count, but no signal recipients follow this normalization.
        sync.peers["qnorm"] = norm[0], []
        normalize = stage.qnorm(x, WINDOW, sync, row_offset=entry.row_offset)
        if exit_index is None:
            return entry.bind([normalize], [])
        # The output senders cannot appear in the excluded helper set.
        excluded = core_set([*norm, *entry.helpers])
        parts = [entry.parts(), normalize]
    else:
        excluded = None
        parts = []
    assert exit_index is not None
    exit_op = exchange.plan(pair.decode.wide, res, None, partial, update, out, WINDOW, excluded, sync)
    assert len(exit_op.helpers) == 32
    exit_op.row_offset = exit_index * WINDOW
    exit_op.rowwise = True
    exit_op.pull_rows = stage.pull_rows
    if entry_index is not None:
        used = [(c.x, c.y) for c in [*norm, *entry.helpers, *exit_op.helpers, *exit_op.senders]]
        assert len(set(used)) == len(used) == 98
    return exit_op.bind(parts, [])


def bind(pair, exchange, res, out, rows, *, metadata, cache, table, tail, edges=None):
    """Bind the long-context layout with its original page table requirement."""
    assert cache[0].shape[-1] == 512 and table.shape[-1] * 32 >= 262144
    return _bind(pair, exchange, res, out, rows, metadata, cache, table, tail, edges)


def bind_extended(pair, exchange, res, out, rows, *, metadata, cache, table, tail, edges=None):
    """Bind only the native 7680-entry refined BF16 layout."""
    from ....million_scan import extended_rolling

    assert extended_rolling(pair.stage, table.shape[-1], cache[-1], cache[0].shape[-1], rows, tail)
    return _bind(pair, exchange, res, out, rows, metadata, cache, table, tail, edges)


def _bind(pair, exchange, res, out, rows, metadata, cache, table, tail, edges):
    """Return one ordered program sequence and full diagnostic tensors."""
    stage = pair.stage
    assert rows in (1024, 2048, 4096) and WINDOW == 512
    assert pair.dsa_mode == 3 and pair.dsa and pair.pages == 1
    assert stage.long_shards == 6 and stage.dual_sender and stage.peer_signals and stage.relay_ring
    assert stage.shared_tiles and stage.ring_pairs == 3 and not (stage.dual_ring or stage.relay_pilot)
    assert stage.overlay is None and not (stage.paired_up or stage.shared_strips or stage.down128)
    assert stage.exit_workers == 32 and stage.publish_rows == 1 and stage.pull_rows in (1, 4, 8)
    assert metadata is not None and cache[-1] == 32 and cache[0].dtype == ttnn.bfloat16
    assert 0 < tail <= 96
    assert edges in (None, "exit", "both")
    if edges:
        assert rows == 4096 and res.dtype == out.dtype == ttnn.bfloat16
        assert not exchange.precise and not exchange.direct_update
        assert exchange.chunk >= 4096 and len(pair.decode.wide.scalars) == 9
    count = rows // WINDOW
    x = exchange.scratch("mixer_input", rows, 3072)
    update = exchange.scratch("mixer_update", rows, 3072)

    def ordinary(i):
        return pair.bind(
            x,
            WINDOW,
            wide=(exchange, res, update, out),
            cache=cache,
            metadata=metadata,
            table=table,
            row_offset=i * WINDOW,
        )

    first, projected0, _, partial = ordinary(0)
    last, _, mixed0, _ = ordinary(count - 1)
    projected = [projected0, exchange.scratch("next_projected", WINDOW, 2304, limit=WINDOW)]
    mixed = [mixed0, exchange.scratch("previous_mixed", WINDOW, 1024, limit=WINDOW)]
    nx = stage.normalized_x
    work = [*projected, *mixed, nx, partial, x, update]
    partials = [partial]
    if edges:
        partials.append(exchange.scratch("odd_partial", WINDOW, 3072, limit=WINDOW))
        work.append(partials[1])
    assert len({t.buffer_address() for t in (*work, res, out)}) == len(work) + 2

    # W1(0) and W2(last) keep their ordinary entry and TP exit. Each
    # remaining projection shares a launch with the neighboring scan.
    ops = [first.parts[0]]
    for i in range(count):
        has_up = i + 1 < count
        # In the trial, scan i drains partial i-2 and writes partial i-1
        # into the opposite slot. Only the current scan needs normalized X.
        entry = i + 1 if has_up and edges != "both" else None
        exit_index = i - 2 if i >= 2 and not edges else None
        if entry is not None or exit_index is not None:
            ops.append(boundary(pair, exchange, res, x, partial, update, out, entry, exit_index))
        # W1(0) and W2(count-1) are both bound to slot zero. Subsequent
        # W1 writes opposite the active scan input, and W2 reads opposite
        # the active scan output. No intra-scan dependency crosses slots.
        wi = i % 2
        wo = (count - 1 - i) % 2
        side = copy(stage)
        side.overlay = Overlay(
            pair,
            [x, nx, projected[1 - wi], mixed[1 - wo], partials[(i - 1) % len(partials)]],
            gate=True,
            tail=tail,
            rolling=(i, count),
        )
        if edges == "both" and has_up:
            side.overlay.entry = res, pair.decode.wide.gamma, stage.params
        if edges and i >= 2:
            side.overlay.exit = i - 2, partials[(i - 2) % 2], res, update, out
        ops.append(side.bind(projected[wi], mixed[wo], WINDOW, metadata=metadata, row_offset=i * WINDOW))
    # The last scan has written mixed[0] and W2(count-2). Flush its TP
    # exit before the ordinary W2(count-1) overwrites slot zero.
    ops.append(boundary(pair, exchange, res, x, partial, update, out, None, count - 2))
    ops.append(last.parts[2])

    def run():
        for op in ops:
            op()

    run.scratch = [*work, out]
    return run, x, update
