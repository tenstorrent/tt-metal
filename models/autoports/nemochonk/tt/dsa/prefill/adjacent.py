# SPDX-License-Identifier: Apache-2.0
"""Overlap one window's output projection with the next window's input projection."""

from copy import copy

import ttnn

from ...dense import stream
from ...gdp.mixer import Sync
from ...gdp.prefill_op import core_set


def sequence(sizes, windows):
    # Preserve all attention calls in order. A lone window and each
    # irregular boundary retain the existing three-program schedule.
    ops = []
    skip_up = False
    for i, window in enumerate(windows):
        up, attention, down = window.parts
        if not skip_up:
            ops.append(up)
        ops.append(attention)
        skip_up = i + 1 < len(sizes) and sizes[i] == sizes[i + 1] and hasattr(window, "overlap")
        ops.append(window.overlap() if skip_up else down)
    return ops


def bind(pair, args, wide, offset):
    """Return one traceable generic_op. No KV or attention data is recomputed."""
    exchange, res, update, out = wide
    x, projected, mixed, partial, rows = args
    stage = pair.stage
    assert pair.dsa_mode == 3 and pair.dsa and pair.pages == 1
    assert pair.decode.readers == 3 and pair.decode.cols == 3 and not pair.decode.bfp8
    assert not stage.paired_up and stage.publish_rows == 1
    assert not stage.shared_strips and not stage.down128 and stage.exit_workers == 32
    assert rows in (384, 512) and offset % 8 == 0 and stage.pull_rows <= 8
    assert offset + 2 * rows <= min(x.shape[-2], res.shape[-2] // 3)
    assert offset + rows <= min(update.shape[-2], out.shape[-2] // 3)
    # mixed from attention n lives through W2, projected is reused only
    # after attention n has read it. Each wide output owns a separate
    # range of rows. Do not combine these addresses in shared arenas.
    buffers = (res, out, x, update, mixed, projected, partial, stage.normalized_x)
    assert len({tensor.buffer_address() for tensor in buffers}) == len(buffers)

    mesh = pair.mesh
    reserved = {(c.x, c.y) for c in pair.workers + exchange.senders}
    down = copy(pair)
    down.layout = stream._BankStreamOp(mesh, 3, exclude=reserved)
    down.workers = [c for c, _, _, _ in down.layout.assignments]
    reserved.update((c.x, c.y) for c in down.workers)
    assert len(reserved) == 48 + len(exchange.senders)
    size = mesh.compute_with_storage_grid_size()
    free = [ttnn.CoreCoord(i, j) for j in range(size.y) for i in range(size.x) if (i, j) not in reserved]
    assert len(free) >= 56
    norm = free[-24:]

    sync = Sync(mesh, counters=2)
    sync.link("qnorm", norm, "up", pair.workers, 0)
    edge = exchange.plan(
        pair.decode.wide,
        res,
        x,
        partial,
        update,
        out,
        rows,
        core_set(pair.workers + down.workers + norm),
        sync,
        first=("qnorm", norm),
        last=("down", down.workers),
    )
    assert len(edge.helpers) == 32
    edge.panels = edge.rowwise = edge.next_entry = True
    edge.row_offset = offset
    edge.local_x = core_set(pair.workers + norm)
    edge.pull_rows, edge.publish_rows = stage.pull_rows, stage.publish_rows
    sync.pipeline("entry", edge.helpers, "qnorm")
    sync.pipeline("qnorm", norm, "up")
    sync.pipeline("down", down.workers, "publish")
    # Register receive buffers before the entry helpers start. While
    # they normalize the next window the senders fill CB4 with rank
    # partials. The helpers then consume CB4 in the original rank order.
    parts = [
        stage.qnorm(x, rows, sync, row_offset=offset + rows, helpers=edge.helpers, workers=norm),
        pair.fragment(*args, 0, 1, sync, helpers=edge.helpers, norm_helpers=norm, row_offset=offset + rows),
        down.fragment(*args, 1, 2, sync),
    ]
    return edge.bind(parts, [mixed, projected])
