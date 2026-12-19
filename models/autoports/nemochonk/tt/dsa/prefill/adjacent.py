# SPDX-License-Identifier: Apache-2.0
"""Overlap one window's output projection with the next window's input projection."""

from copy import copy
from pathlib import Path

import ttnn

from ...dense import BF16, coords, stream
from ...gdp.mixer import Sync
from ...gdp.prefill_op import cb, core_set


def sequence(sizes, windows):
    # Keep all attention calls in order. The 4096-row launch can pair
    # the initial 256/384 boundary as well as the nine equal pairs.
    ops = []
    skip_up = False
    for i, window in enumerate(windows):
        up, attention, down = window.parts
        if not skip_up:
            ops.append(up)
        ops.append(attention)
        if i == 0 and sizes == [256] + [384] * 10 and hasattr(window, "join_first"):
            ops.append(window.join_first())
            skip_up = True
            continue
        skip_up = i + 1 < len(sizes) and sizes[i] == sizes[i + 1] and hasattr(window, "overlap")
        ops.append(window.overlap() if skip_up else down)
    return ops


def bind(pair, args, wide, offset, *, diagnostic=None, first256=False, profile=None):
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
    tiled = rows == 384 and stage.tiled_up
    schedule = stage.adjacent_schedule
    if schedule:
        assert schedule in stage.adjacent_choices and stage.join_first and stage.retain_down
        assert tiled and stage.pull_rows == 8 and len(exchange.senders) == 2
        assert res.dtype == out.dtype == BF16 and not exchange.precise
    previous = 256 if first256 else rows
    if first256:
        assert tiled and stage.join_first and not offset and rows == 384
        assert projected.shape[-2] >= rows and min(partial.shape[-2], mixed.shape[-2]) >= previous
        assert len(exchange.senders) == 2
    if tiled:
        from . import tiled_up

        assert not (stage.long_shards or stage.stash_up or diagnostic)
        raw, iq = tiled_up.split(pair)
    sync.link("qnorm", norm, "up", iq if tiled else pair.workers, 0)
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
    edge.dsa_first256 = first256
    edge.local_x = core_set(pair.workers + norm)
    edge.pull_rows, edge.publish_rows = stage.pull_rows, stage.publish_rows
    if schedule:
        edge.dsa_static_tp = True
        edge.publish_rows = 8
    sync.pipeline("entry", edge.helpers, "qnorm")
    sync.pipeline("qnorm", norm, "up")
    sync.pipeline("down", down.workers, "publish")
    if tiled:
        edge.local_x = core_set(edge.helpers + norm)
        edge.dsa_tiled_up = pair.layout.cores
        sync.link("raw", edge.helpers, "regular", raw, 1, panels=True)
    # Register receive buffers before the entry helpers start. While
    # they normalize the next window the senders fill CB4 with rank
    # partials. The helpers then consume CB4 in the original rank order.
    parts = [
        stage.qnorm(x, rows, sync, row_offset=offset + previous, helpers=edge.helpers, workers=norm),
        (
            tiled_up.fragment(pair, args, edge.helpers, norm, sync)
            if tiled
            else pair.fragment(*args, 0, 1, sync, helpers=edge.helpers, norm_helpers=norm, row_offset=offset + previous)
        ),
        down.fragment(*args[:4], previous, 1, 2, sync),
    ]
    if tiled:
        qreader = parts[0][0][0]
        qreader.defines = [*qreader.defines, ("DSA_TILED_UP", "1")]
    if profile is not None:
        assert tiled and not diagnostic and profile.shape[-1] == 16
        edge.profile, edge.tp_profile = profile, True
        parts[1][1].append(cb(pair.layout.cores, [51], 1, BF16))
        for k in parts[1][0]:
            if Path(k.kernel_source).name == "tile_write.cpp":
                k.defines = [*k.defines, ("NEMO_PROFILE", str(profile.buffer_address()))]
    if schedule and schedule != "publish":
        stage_mixed(down, parts[2])
    if stage.stash_up:
        cache_stripes(pair, norm, rows, parts[1], stage.stash_up)
    if diagnostic is not None:
        diagnostic(parts[1][0], parts[2][0])
    return edge.bind(parts, [mixed, projected])


def stage_mixed(down, part):
    """Share each mixed row from one immutable copy on the W2 grid."""
    kernels, buffers, sems, _ = part
    _, writer, _ = kernels
    assert Path(writer.kernel_source).name == "dsa_io.cpp"
    assert ("DSA_RETAIN_DOWN", "1") in writer.defines
    assert len(buffers) == 4 and buffers[0].format_descriptors[0].buffer_index == 0
    grid = down.layout.cores
    buffers[0] = cb(grid, [0], 128, BF16)
    buffers.append(cb(grid, [32], 16, BF16))
    sems.append(ttnn.SemaphoreDescriptor(id=3, core_ranges=grid, initial_value=0))
    # Runtime argument zero is the logical output stripe. Use that
    # permutation for the physical home of each four-row run as well.
    owners = [None] * 24
    for core, bank, lane, _ in down.layout.assignments:
        owners[down.decode.logical_stripe(3 * bank + lane)] = core
    assert all(c is not None for c in owners)
    writer.kernel_source = str(Path(__file__).with_name("staged_down.cpp"))
    writer.common_runtime_args = coords(down.mesh, owners)


def cache_stripes(pair, helpers, rows, part, tiles):
    """Use each adjacent LayerNorm helper to keep the end of one BF16 stripe."""
    assert tiles in (96, 192, 240) and rows in (384, 512)
    assert len(helpers) == len(pair.workers) == 24 and pair.stage.out_k == 32
    assert len(pair.layout.assignments) == 24
    kernels, cbs, sems, _ = part
    assert Path(kernels[0].kernel_source).name == "read.cpp"
    # The 24 normalizers already own 96 input pages and 26 pages
    # for normalization, leaving at least 240 BF16 pages per worker.
    grid = core_set(helpers)
    cbs.append(cb(grid, [33], tiles, BF16))
    sems.append(ttnn.SemaphoreDescriptor(id=3, core_ranges=grid.merge(pair.layout.cores), initial_value=0))
    fills, reads = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (core, bank, stripe, vc), peer in zip(pair.layout.assignments, helpers, strict=True):
        args = [pair.decode.weights.buffer_address(), bank, stripe * (288 + 128) * 2048, rows, vc]
        fills[peer.x][peer.y] = args + coords(pair.mesh, [core])
        reads[core.x][core.y] = args + coords(pair.mesh, [peer])
    source = str(Path(__file__).with_name("adjacent_read.cpp"))
    kernels[0] = ttnn.KernelDescriptor(
        kernel_source=source,
        core_ranges=pair.layout.cores,
        compile_time_args=[tiles],
        runtime_args=reads,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=source,
            core_ranges=grid,
            compile_time_args=[tiles],
            runtime_args=fills,
            defines=[("DSA_STASH_FILL", "1")],
            config=ttnn.WriterConfigDescriptor(),
        )
    )
