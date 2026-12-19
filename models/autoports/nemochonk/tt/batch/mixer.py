# SPDX-License-Identifier: Apache-2.0
"""B2 to B16 paired projections interleaved with independent GDP or DSA workers."""

import copy
import math
from pathlib import Path

import ttnn

from ..attention import Attention
from ..dense import BF16, coords, flat, stream
from ..gdp import history as history_format
from ..gdp import op as gdp
from ..gdp.prefill_op import cb
from ..mixer import SPARE_COLUMNS, input_columns, mixed_ring
from ..terminal.head import compute
from .mixed import TRIALS, near_values

HERE = Path(__file__).resolve().parent


def bind_mixer(layer, b, site, res, out, batch, *, ahead=None, staged=None):
    mesh = b.mesh_device
    stage = layer.stage
    sparse = isinstance(stage, Attention)
    excluded = stage.excluded_batch if sparse else ()
    tp = not sparse and gdp.tp_decode()
    striped = not sparse and stage.striped
    wide_input = not sparse and history_format.wide_input("decode")
    if wide_input and not striped:
        raise ValueError("Wide GDP input requires striped batched projections")
    x = b.gdp_input if wide_input else b.x
    input_flags = [("NEMO_GDP_INPUT", "1")] if wide_input else []
    wide = striped and gdp.wide_gate("decode")
    wide_flags = [("NEMO_GDP_WIDE_GATE", "1")] if wide else []
    gather = sparse and stage.batch_mode >= 1
    waves = striped and batch == 16 and layer.head_waves and getattr(stage, "batch_waves", True)
    overlap = striped and not waves and getattr(stage, "batch_overlap", False)
    # Mixed W1 stores replicas in the low-precision padding of bank
    # seven. Its BF16 readers are unchanged and still release paced W2.
    replicas = not layer.bfp8 or (batch == 16 and layer.protect_v and layer.shadow_v)
    rebalance = overlap and layer.rebalance and replicas and getattr(stage, "batch_rebalance", False)
    divide = [("NEMO_REBALANCE", "1")] if rebalance else []
    rows = 16 if striped and batch == 16 and getattr(stage, "tile16", False) else min(batch, 8)
    batch_gather = getattr(stage, "batch_gather", 0) if striped else 0
    if batch_gather is None:
        batch_gather = 5 if batch == 16 else 0
    tiled = striped and batch == 16 and not waves and getattr(stage, "tiled_readout", False)
    scatter = tiled and getattr(stage, "scatter_readout", False)
    # A protected bank has one BF16 and three BFP8_B readers. Explicit
    # schedules may pace W2 by the slow reader without replica columns.
    protected = overlap and layer.protect_v and batch == 16
    schedule = getattr(stage, "batch_schedule", 0) if (rebalance or protected) and batch == 16 else 0
    if protected:
        if schedule is None and stage.pair_decode:
            schedule = 97
        schedule = schedule or 0
        assert not schedule & 2
    if schedule is None:
        # Pair the solves and overlap the last state write with W2.
        # Diagnostic layouts may consume the same scratch earlier.
        paired = tiled and rows == 8 and not scatter and not getattr(stage, "local_input", False)
        schedule = 97 if paired and getattr(stage, "both_gates", True) and not stage.round_compact else 1
    probe_vc = overlap and batch == 16
    release = getattr(stage, "direct_release", 0) if overlap and batch == 16 else 0
    assert release in range(6)
    push = release >= 4
    if push:
        assert striped and overlap and not getattr(stage, "local_input", False)
        assert tiled and not scatter and b.links == 2
    # Full BF16 and paired protected projections, B16 only. Pair the six-deep weights with state reads
    # on independent channels. Depth six on inherited channels regresses.
    paired_protected = protected and stage.pair_decode and schedule == 97
    six_deep = (rebalance or paired_protected) and schedule == 97 and batch == 16
    state_vc = getattr(stage, "state_vc", 5 if six_deep else -1) if probe_vc else -1
    reset_vc = [("NEMO_RESET_VC", "1")] if probe_vc and getattr(stage, "reset_vc", False) else []
    defer_w2 = bool(schedule & 1 and rebalance and not protected)
    pace = bool(schedule & 1 and protected)
    grouped = [("NEMO_GROUPED_UNPACK", "1")] if schedule & 2 else []
    prefix = []
    if batch_gather in (37, 45):
        assert rebalance and batch == 16 and rows == 8 and not grouped
        prefix = [("NEMO_PREFIX_TILES", str(int(batch_gather == 45)))]
    if grouped:
        assert rows == 8
    pull_readout = bool(schedule & 16)
    tail_state = bool(schedule & 32)
    paired_conv = tail_state or getattr(stage, "paired_conv", False)
    defer_state = tail_state or (tiled and getattr(stage, "defer_state", False))
    if pull_readout or tail_state:
        assert tiled and rows == 8 and not scatter
    if defer_state:
        assert overlap and paired_conv and not scatter and not getattr(stage, "local_input", False)
    trial = TRIALS[b.mixed_w1] if protected else None
    tall = trial and trial.tall
    ring = [("NEMO_BATCH_RING", "3")] if trial and trial.ring else []
    if tall or ring:
        assert paired_protected and tiled and not pull_readout and not scatter
        assert batch_gather == 5 and not trial.unpack and stage.inflight == 2
    # The paired recurrence still processes two users per worker. W1 and
    # W2 can use one 16-row activation tile and a 16-row collector stride.
    dsa_depth = stage.tall_projection if sparse and batch == 16 else 0
    batch_return = stage.batch_return if sparse and batch == 16 else 0
    gate_w2 = sparse and batch == 16 and stage.batch_index & 1
    if gate_w2:
        assert stage.batch_mode == 2 and stage.out_k == 32 and layer.readers == layer.cols == 3
        assert not (layer.bfp8 or layer.head_waves or staged or layer.protect_v)
    if batch_return:
        assert gather and stage.batch_mode == 2 and not layer.bfp8
        assert layer.readers == layer.cols == 3 and stage.out_k == 32
    if dsa_depth:
        assert dsa_depth in (4, 6, 8) and gather and stage.batch_mode == 2
        assert not layer.bfp8 and layer.readers == 3 and layer.cols == 3 and stage.out_k == 32
    projection_rows = 16 if tall or dsa_depth else rows
    readout = [("NEMO_TILED_READOUT", str(projection_rows))] if tiled else []
    if pull_readout:
        readout.append(("NEMO_PULL_READOUT", "1"))
    if tail_state:
        readout.append(("NEMO_TAIL_STATE", "1"))
    if defer_state:
        readout.append(("NEMO_DEFER_STATE", "1"))
    if scatter:
        readout.append(("NEMO_SCATTER_READOUT", "1"))
    local = striped and batch == 16 and getattr(stage, "local_input", False)
    assert not (local and scatter)
    direct = [("NEMO_LOCAL_INPUT", "1")] if local else []
    flush = (
        [("NEMO_FLUSH_COLS", "1")]
        if local or waves or overlap or striped and getattr(stage, "flush_cols", False)
        else []
    )
    early = None
    profile = (stage.index_timing if sparse else getattr(stage, "batch_profile", None)) if batch == 16 else None
    timing = [("NEMO_PROFILE", str(profile.buffer_address()))] if profile is not None else []
    depth = (dsa_depth or 4) if sparse else getattr(stage, "batch_depth", 6 if six_deep else stage.depth)
    placed = None
    if trial:
        assert layer.shadow_v and paired_protected and layer.readers == 4
        assert rows == 8 and not prefix and not grouped and stage.value_depth == 10
        depth = trial.depth
        if trial.placement == "row":
            layout = stream.row_placement(mesh, layer.readers, exclude=b.exclude)
            placed = [(core, bank, r) for bank in range(8) for r, core in enumerate(layout[bank])]
            cells = {(core.x, core.y) for core, _, _ in placed}
            assert len(cells) == 32 and cells.isdisjoint(b.exclude)
    assert 3 <= depth <= 15
    workers = stream._BankStreamOp(mesh, layer.readers, exclude=(*b.exclude, *excluded), placed=placed)
    if trial and trial.placement != "default":
        workers.assignments = near_values(workers.assignments)
    order = workers.assignments
    if layer.head_waves:
        order = sorted(order, key=lambda item: layer.logical_stripe(item[1] * layer.readers + item[2]))
    peers = coords(mesh, [item[0] for item in order])
    involved = workers.cores.merge(b.cores)
    projected = b.projection
    assert stage.in_width * batch <= 5120 * b.capacity
    if not hasattr(b, "mixed"):
        b.mixed = flat(mesh, b.capacity)
    mixed = b.mixed
    if sparse:
        fragment, mem, signals, state = stage.fragment_batch(involved, projected, mixed, b, peers, batch)
        norm_peers = stage.norm_peers
        ready = stage.ready
        done = stage.done
        involved = involved.merge(stage.grid)
        normalized = b.scratch("index_norm", 3)
    else:
        state = [stage.packed, stage.history, stage.state, *stage.routing]
        both_gates = batch == 16 and overlap and not local and getattr(stage, "both_gates", True)
        fragment, mem, signals = gdp.stage(
            mesh,
            *state[:3],
            projected,
            mixed,
            rows=batch,
            compact=True,
            wide=wide,
            head_waves=waves,
            both_gates=both_gates,
            paired_conv=both_gates and paired_conv,
            reverse_noc=bool(schedule & 128),
            round_sources=stage.round_compact,
            short_rows=stage.short_compact and overlap,
            excluded=involved,
            routing=stage.routing,
            collectors=peers if scatter else peers[:12] if tiled else (),
        )
        gdp_workers = gdp.worker_coords(mesh, batch, involved)
        ready = coords(mesh, [ttnn.CoreCoord(*xy) for xy in gdp_workers])
        done = len(ready)
        readout_mode = getattr(stage, "batch_readout_mode", None)
        if state_vc >= 0 or reset_vc:
            assert state_vc <= 5
            fragment[0].defines = [
                *fragment[0].defines,
                *reset_vc,
                *([("NEMO_STATE_VC", str(state_vc))] if state_vc >= 0 else []),
            ]
        if schedule & 64:
            assert tail_state and both_gates and not stage.round_compact
            for kernel in fragment:
                kernel.defines = [*kernel.defines, ("NEMO_PAIRED_SOLVE", "1")]
        if schedule & 12:
            assert both_gates
            fragment[0].defines = [
                *fragment[0].defines,
                *([("NEMO_ROTATE_STATE", "1")] if schedule & 4 else []),
                *([("NEMO_EARLY_STATE", "1")] if schedule & 8 else []),
            ]
        if readout_mode is None:
            readout_mode = int(batch == 16 and overlap)
        if readout_mode:
            assert overlap
            fragment[1].defines = [*fragment[1].defines, ("NEMO_READOUT_MODE", str(readout_mode))]
        if waves or overlap or timing or local or tiled:
            recurring = ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(*xy), ttnn.CoreCoord(*xy))
                    for xy in gdp.worker_coords(mesh, batch, involved)
                ]
            )
            if local:
                assert len(ready) == 48
                fragment[0].defines = [*fragment[0].defines, *direct]
            if tiled:
                assert len(ready) == 48
                fragment[2].defines = [*fragment[2].defines, *readout]
                if not scatter:
                    signals.append(ttnn.SemaphoreDescriptor(6, ttnn.CoreType.WORKER, recurring.merge(workers.cores), 0))
            if defer_state:
                assert both_gates
            if defer_w2 or pace or defer_state:
                # Distinct semaphore owners on disjoint worker sets.
                combined = recurring.merge(workers.cores) if defer_state else workers.cores
                signals.append(ttnn.SemaphoreDescriptor(7, ttnn.CoreType.WORKER, combined, 0))
            if timing:
                assert striped and len(ready) == 48
                fragment[0].defines = [*fragment[0].defines, *timing, ("NEMO_TIMED_READER", "1")]
                fragment[2].defines = [*fragment[2].defines, *timing]
                mem.extend([cb(recurring, [55], 1, BF16), cb(recurring, [51], 1, BF16)])
            if waves or overlap:
                signals.append(ttnn.SemaphoreDescriptor(5, ttnn.CoreType.WORKER, recurring.merge(workers.cores), 0))
        if waves:
            assert len(ready) == 48
            for kernel in fragment:
                kernel.defines = [*kernel.defines, ("NEMO_HEAD_WAVES", "1"), ("NEMO_PIPELINED", "1")]
        if overlap:
            early = {}
            for h in range(6):
                owner, col = divmod((h * 784 + 704) // 32, layer.cols)
                early[owner] = (col, ready[h::6])
            for kernel in fragment:
                kernel.defines = [*kernel.defines, ("NEMO_EARLY_GATE", "1"), ("NEMO_PIPELINED", "1")]
    groups = batch // projection_rows
    up = layer.cols
    down = 12 // layer.readers
    dk = stage.out_k
    chunk = math.gcd(dk, 96)

    def writer_args(partial):
        wt = ttnn.RuntimeArgs()
        for c, bank, r, vc in workers.assignments:
            idx = layer.logical_stripe(bank * layer.readers + r)
            src = normalized if sparse and 16 <= idx < 22 else x
            gates = []
            if waves:
                # Only notify the users of one or two affected heads.
                first_column = (idx % 16) * 5 + (3 if idx >= 16 else 0)
                last_column = first_column + (1 if idx >= 16 else 2)
                targets = [
                    xy
                    for i, xy in enumerate(ready)
                    if first_column * 32 < (i % 3 + 1) * 784 and (last_column + 1) * 32 > (i % 3) * 784
                ]
                gates = [len(targets), *targets]
            if overlap:
                column, recipients = early.get(idx, (0, ()))
                gates = [column, len(recipients), *recipients]
                if rebalance:
                    gates.append(input_columns(bank, r, False, True))
                    gates.extend(c if c < 147 else SPARE_COLUMNS[c - 147] for c in range(idx * up, (idx + 1) * up))
            wt[c.x][c.y] = [
                idx,
                src.buffer_address(),
                projected.buffer_address(),
                mixed.buffer_address(),
                partial,
                *(stage.xy if sparse else (0, 0)),
                *b.rows[:batch],
                *(peers if striped or gather else []),
                *(ready if local else []),
                *(norm_peers[:batch] if sparse and norm_peers and idx == 0 else []),
                *(norm_peers[batch:] if sparse and norm_peers and idx >= 22 else []),
                *gates,
            ]
        return wt

    wt = None if release else writer_args(b.partial.buffer_address())

    def build(partial=None):
        def activation(index, count):
            return workers._cb(index, BF16, 64 * projection_rows, count * groups, tiny=True, rows=projection_rows)

        reader, wcbs = layer.weight_reader(
            workers, depth, early=early, waves=waves, rebalance=rebalance, defer=defer_w2, pace=pace, staged=staged
        )
        if gate_w2:
            # Use the B1 two-tag reader with all 288 W1 and 128 W2 tiles.
            # Publish the ninth W1 chunk before waiting for W2 release.
            assert list(reader.compile_time_args) == [1, 32, 13, 2048, 16384, depth]
            rt = ttnn.RuntimeArgs()
            for c, bank, slot, vc in workers.assignments:
                base, b_id, channel, offset = reader.runtime_args[c.x][c.y]
                assert (b_id, channel, offset) == (bank, vc, slot * 416 * 2048)
                rt[c.x][c.y] = [base, bank, vc, slot, 0, 0, 0, 0, 288]
            reader.kernel_source = str(gdp.HERE / "projection" / "mixed_read.cpp")
            reader.runtime_args = rt
            reader.compile_time_args = [288, 128, 32, depth, 1]
            reader.defines = [
                ("NEMO_SHARED_WEIGHT_CB", "1"),
                ("NEMO_REBALANCE", "1"),
                ("NEMO_DEFER_W2", "1"),
                ("NEMO_DSA_W2_GATE", "1"),
            ]
        if staged is not None:
            assert staged.layer is layer and staged.buf is projected and tall and not ring
            assert ahead is None or getattr(ahead, "mode", 0) in (1, 2)
            reader.defines = [*reader.defines, ("NEMO_STAGED_PAIR", "1")]
        if ring:
            assert pace and chunk == 12 and down * dk == 36
            wcbs = mixed_ring(workers)
            reader.defines = [*reader.defines, *ring]
        if trial and trial.placement != "default":
            # A different logical BF16 slot changes which physical cores
            # have three peer arguments. Give these layouts distinct program
            # cache keys even when the same workers and depths are used.
            tag = {"near": 1, "row": 2}[trial.placement]
            reader.defines = [*reader.defines, ("NEMO_MIXED_PLACEMENT", str(tag))]
        if reset_vc:
            reader.defines = [*reader.defines, *reset_vc]
        if defer_w2 or pace:
            reader.defines = [*reader.defines, ("NEMO_BANK_SEM", "7")]
        down_input = (
            workers._cb(2, ttnn.float32, 128 * projection_rows, dk * groups, tiny=True, rows=projection_rows)
            if wide
            else activation(2, dk)
        )
        cbs = [
            *([down_input] if scatter else []),
            workers._cb(0, ttnn.float32, 128 * projection_rows, 96 * groups, tiny=True, rows=projection_rows)
            if wide_input
            else activation(0, 96),
            *wcbs,
            *([] if scatter else [down_input]),
            activation(16, up) if sparse else history_format.storage(activation(16, up)),
            activation(17, down),
        ]
        if batch_return & 4:
            # One common mailbox address on the fabric sender and the projection grid.
            assert exchange is not None and exchange.returns[3:] == peers[:16]
            assert [layer.logical_stripe(3 * b + r) for _, b, r, _ in order] == list(range(24))
            cbs.insert(0, cb(workers.cores.merge(exchange.cores), [18], 1, BF16))
        if local:
            # The first allocation has a common address on both grids.
            cbs.insert(0, cb(workers.cores.merge(recurring), [56], 2, BF16))
        if scatter:
            # All 32 projection workers receive into their existing CB2.
            # On the recurrence workers the first CB provides its address.
            cbs.insert(0, cb(recurring, [57], 1, BF16))
        elif tiled:
            # Match the remote write address on recurrent and projection workers.
            cbs.insert(0, cb(workers.cores.merge(recurring), [57], 1, ttnn.float32 if wide else BF16))
        if push:
            assert cbs[0].format_descriptors[0].buffer_index == 57
            assert workers.cores.num_cores() == 32
        if striped:
            cbs.append(workers._cb(18, BF16, 2048, math.ceil(batch * down * (2 if wide_input else 1) / 32)))
        if timing:
            cbs.append(workers._cb(51, BF16, 2048, 1))
        writer = ttnn.KernelDescriptor(
            kernel_source=str(gdp.HERE / "striped.cpp" if striped else HERE / "transport.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[up, down, dk, projection_rows, batch, stage.in_width]
            + (ttnn.TensorAccessorArgs(profile).get_compile_time_args() if timing else []),
            runtime_args=writer_args(partial) if release else wt,
            defines=(
                [("INDEXER", "1")]
                + timing
                + ([("DSA_GATHER", "1")] if gather else [])
                + ([("NEMO_BATCH_RETURN", str(batch_return & 12))] if batch_return & 12 else [])
                + ([("NEMO_DSA_TALL", "1")] if dsa_depth else [])
                + ([("DSA_BATCH_NORM", "1")] if norm_peers else [])
                if sparse
                else flush
                + timing
                + direct
                + divide
                + readout
                + wide_flags
                + input_flags
                + ([("NEMO_GDP_PUSH", str(release))] if push else [])
                + prefix
                + ([("NEMO_ROTATE_STRIPES", "1")] if batch_gather & 1 else [])
                + ([("NEMO_GATHER_FACES", "1")] if batch_gather & 2 else [])
                + (
                    [("NEMO_PAIRED_STRIPES", str(1 << (batch_gather >> 3) if 8 <= batch_gather < 32 else 32))]
                    if batch == 16 and batch_gather & 4
                    else []
                )
                + ([("NEMO_EARLY_GATE", "1")] if overlap else [])
                + ([("NEMO_HEAD_WAVES", "1")] if waves else [])
            ),
            config=ttnn.WriterConfigDescriptor(),
        )
        stripe_unpack = bool(stage.scan_trial & 4) if sparse else trial and trial.unpack
        project = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "project.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[up, down, dk, chunk, groups],
            runtime_args=layer.projection_args(workers, rebalance=rebalance),
            defines=layer.projection_defines
            + ([] if sparse else history_format.flags())
            + input_flags
            + flush
            + divide
            + grouped
            + wide_flags
            + ([("NEMO_GDP_TP_ROWS", str(projection_rows))] if tp else [])
            + ring
            + prefix
            + ([("NEMO_STRIPE_UNPACK", "1")] if stripe_unpack else []),
            config=compute(),
        )
        extra, kernels = b.program(
            layer.wide, site, peers, res, out, batch, ready, done, gdp_tp=tp, gdp_input=wide_input
        )
        if ahead is not None:
            assert not sparse
            readers, bufs = ahead.producer(workers, gdp_workers)
            extra.extend(bufs)
            kernels.extend(readers)
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, involved, 0) for i in (1, 2)]
        if gate_w2:
            sems.append(ttnn.SemaphoreDescriptor(6, ttnn.CoreType.WORKER, workers.cores, 0))
        if batch_return & 4:
            sems.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, workers.cores, 0) for i in (4, 14))
        return ttnn.ProgramDescriptor(
            kernels=[reader, writer, project, *fragment, *kernels], semaphores=sems + signals, cbs=cbs + mem + extra
        )

    exchange = stage.exchange if sparse else None
    boundary = b
    if exchange is not None:
        # Reserve the second link for the index-owner exchange.
        boundary = copy.copy(b)
        boundary.links = 1
    plan = boundary.sending_program(build, site, workers.cores, batch, release=release)
    if exchange is not None:
        plan = exchange.program(existing=plan)
    tensors = [res, *layer.projection_weights, layer.wide.gamma, *b.tensors(site, gdp_input=wide_input), *state, mixed]
    if ahead is not None:
        assert projected is ahead.buf
        tensors.extend(ahead.weights)
    if projected is not res:
        tensors.append(projected)
    tensors.append(out)
    return lambda keepalive=exchange: ttnn.generic_op(tensors, plan), x, b.update
