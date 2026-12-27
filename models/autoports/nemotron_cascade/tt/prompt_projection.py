# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grouped prompt projections with alternating B32 TP exchanges."""

import os
from pathlib import Path

import ttnn

from .attention import key_bits, projection_mode, qk_clip, query_bits
from .collective import _grid
from .mamba_prefill import scan_buffers

KERNELS = Path(__file__).parent / "kernels"


def _workers():
    return _grid(0, 0, 9, 9)


def _cb(index, count, fp=False):
    dtype = ttnn.float32 if fp else ttnn.bfloat16
    size = 4096 if fp else 2048
    desc = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
    return ttnn.CBDescriptor(total_size=count * size, core_ranges=_workers(), format_descriptors=[desc])


def _owner_mode(worker_gates, sender_schedule, *, fp_output=True, fused_scan=False):
    """Keep explicit all-gather probes and unsupported layouts on their own transport."""
    if (mode := os.getenv("CASCADE_TP_OWNER")) is not None:
        return int(mode)
    if not fp_output or fused_scan or not worker_gates or sender_schedule != 2:
        return 0
    controls = ("DUAL", "ORDER", "CYCLES", "BALANCE", "LEAD", "CHUNK", "STORE", "ROTATE")
    if any(int(os.getenv(f"CASCADE_TP_{key}", "0")) for key in controls):
        return 0
    return 2


def _ring(
    collective,
    kernels,
    cbs,
    groups,
    overlap_rows,
    stripe_pairs,
    worker_gates,
    sender_schedule,
    *,
    expert_writers=None,
    sender_timer=None,
):
    if collective.batch != 32:
        raise ValueError("Prompt TP requires the full-tile ring")
    pool = collective.pool
    mesh = collective.mesh
    pairs = pool.prompt_pairs
    dual = int(os.getenv("CASCADE_TP_DUAL", "0"))
    if dual not in (0, 1, 2) or (dual and not (pairs and overlap_rows)):
        raise ValueError("Dual-direction transport requires four row slots and paired helpers")
    lead = int(os.getenv("CASCADE_TP_LEAD", "0"))
    balance = int(os.getenv("CASCADE_TP_BALANCE", "0"))
    if lead not in range(21) or balance not in range(4):
        raise ValueError("Use TP_LEAD=0..20 and TP_BALANCE=0..3")
    sender_flags = []
    chunk = int(os.getenv("CASCADE_TP_CHUNK", "0"))
    if chunk and (chunk not in range(3, 11) or lead):
        raise ValueError("Use TP_CHUNK=3..10 with TP_LEAD=0")
    if lead or balance or chunk:
        if not worker_gates or sender_schedule != 2 or dual:
            raise ValueError("Packet admission requires worker pairs with early sends and one RISC")
        sender_flags = [("TP_LEAD", str(lead)), ("TP_BALANCE", str(balance))]
    if chunk:
        sender_flags.append(("TP_CHUNK", str(chunk)))
    order = int(os.getenv("CASCADE_TP_ORDER", "0"))
    slots = tuple(map(int, os.getenv("CASCADE_TP_HELPERS", "8,9").split(",")))
    if len(slots) != 2 or len(set(slots)) != 2 or not all(0 <= i < 10 for i in slots):
        raise ValueError("Use two distinct sender rows from 0 to 9")
    if order not in range(4) or order and (lead or chunk):
        raise ValueError("Packet ordering requires TP_CHUNK=TP_LEAD=0 and TP_ORDER=0..3")
    cycles = int(os.getenv("CASCADE_TP_CYCLES", "0")) if sender_timer is not None else 0
    if order or cycles or slots != (8, 9):
        if not worker_gates or sender_schedule != 2 or dual:
            raise ValueError("Sender trials require one RISC with paired early sends")
        if cycles not in range(3) or cycles and (groups > 8 or tuple(sender_timer.shape)[-2:] != (100, 32)):
            raise ValueError("Use TP_CYCLES=0..2, at most 8 groups and a [100,32] timer")
        sender_flags.extend([("TP_ORDER", str(order)), ("TP_CYCLES", str(cycles))])
    writer_flags = [("TP_LEAD", str(lead))] if lead else []
    if chunk:
        writer_flags.append(("TP_CHUNK", str(chunk)))
    store = int(os.getenv("CASCADE_TP_STORE", "0"))
    if store not in range(8) or store & 4 and dual:
        raise ValueError("Use TP_STORE=0..7 with TP_DUAL=0 if priming rows")
    if store:
        if not worker_gates or sender_schedule != 2:
            raise ValueError("Store overlap requires worker pairs with early sends")
        if store & 1 and groups > 1:
            if "FP32_OUTPUT" not in dict(kernels[1].defines):
                raise ValueError("Deferred TP stores require a separate FP32 output queue")
            writer_flags.append(("TP_DEFER_STORE", "1"))
        if store & 2 and expert_writers is not None:
            writer_flags.append(("POST_GRANULE", "1"))
        if store & 4 and groups > 1 and "PIPE_POST" in dict(kernels[1].defines):
            writer_flags.append(("TP_PRIME", "1"))
            if lead or chunk:
                writer_flags.append(("TP_ALT_GATE", "1"))
                sender_flags.append(("TP_ALT_GATE", "1"))
    if expert_writers is not None:
        owner = _owner_mode(worker_gates, sender_schedule, fp_output="FP32_OUTPUT" in dict(kernels[1].defines))
        if owner:
            if owner not in (1, 2) or "FP32_OUTPUT" not in dict(kernels[1].defines):
                raise ValueError("Expert owner reduction requires mode 1 or 2 and FP32 output")
            # Split writer descriptors can have different NoCs. Every
            # owner also needs the rank in the compute descriptor.
            for index in {*expert_writers, len(kernels) - 1}:
                kernels[index].defines = [*kernels[index].defines, ("TP_OWNER", str(owner))]
    else:
        owner = int(dict(kernels[1].defines).get("TP_OWNER", "0"))
    if owner:
        if not worker_gates or sender_schedule != 2 or any((dual, order, cycles, balance, lead, chunk, store)):
            raise ValueError("Owner transport requires the default two senders and worker pairs")
        sender_flags.append(("TP_OWNER", str(owner)))
        step = int(os.getenv("CASCADE_TP_OWNER_STEP", "0"))
        early = int(os.getenv("CASCADE_TP_OWNER_EARLY", "0"))
        if step:
            if owner != 2 or step not in range(3, 11):
                raise ValueError("Use owner mode 2 with TP_OWNER_STEP=3..10")
            sender_flags.append(("TP_OWNER_STEP", str(step)))
            writer_flags.append(("TP_OWNER_STEP", str(step)))
        if early:
            if early != 1:
                raise ValueError("Use TP_OWNER_EARLY=1 for row publication")
            writer_flags.append(("TP_OWNER_EARLY", "1"))
    rotate = groups > 1 and groups % 2 == 0 and int(os.getenv("CASCADE_TP_ROTATE", "0"))
    if rotate:
        if rotate != 1 or not worker_gates or sender_schedule != 2 or dual or owner or store & 4:
            raise ValueError("Alternate receivers need ordinary paired sends without priming or owner reduction")
        writer_flags.append(("TP_ROTATE", "1"))
        sender_flags.append(("TP_ROTATE", "1"))
    all_cores = _workers().merge(_grid(10, 8 if worker_gates else 0, 10, 9 if pairs else 3))
    helpers = list(pool.helpers)
    if worker_gates:
        helpers[8:] = [pool.helpers[i] for i in slots]
        if slots != (8, 9):
            all_cores = _workers().merge(_grid(10, min(slots), 10, max(slots)))
    if pool.fp32_partials:
        if not owner or step or early or groups > 8:
            raise ValueError("FP32 partials need owner reduction without early or stepped publication")
        sender_flags.append(("TP_FP32", "1"))
        if groups > 1 and os.getenv("CASCADE_TP_FP32_PRIME", "0") == "1":
            # The reader gathers next group's columns under PIPE_POST.
            # The expert accumulator already holds all output groups.
            # A nonpipelined post gathers on its writer, so cannot prime.
            if expert_writers is not None or "PIPE_POST" in dict(kernels[1].defines):
                writer_flags.append(("TP_FP32_PRIME", str(groups)))
        # In grouped programs CB6 contains only the final projected
        # tiles. Both CB6 and CB34 can use the worker's spare shard.
        views = []
        for cb in cbs:
            fmt = cb.format_descriptors[0]
            if fmt.buffer_index in (6, 34):
                assert fmt.page_size == 2048 and len(cb.format_descriptors) == 1
                assert cb.total_size in (4 * 2048, 8 * 2048)
                cb = collective.partial_buffer(fmt.buffer_index, cb.total_size // 2048)
            views.append(cb)
        # Senders have no worker CBs. Each one stages three unicast
        # inputs and one output, in private storage off the worker grid.
        fmt = ttnn.CBFormatDescriptor(buffer_index=63, data_format=ttnn.float32, page_size=4096)
        targets = _grid(10, min(slots), 10, max(slots))
        cbs = [*views, ttnn.CBDescriptor(total_size=168 * 4096, core_ranges=targets, format_descriptors=[fmt])]
    if cycles:
        fmt = ttnn.CBFormatDescriptor(buffer_index=60, data_format=ttnn.bfloat16, page_size=2048)
        timer_range = _grid(10, min(slots), 10, max(slots))
        cbs = [*cbs, ttnn.CBDescriptor(total_size=2048, core_ranges=timer_range, format_descriptors=[fmt])]
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, all_cores, 0) for i in (0, 1, 2, 3, 4, 6, 7, 8)]
    base = pool.buf.buffer_address()
    gate = ttnn.get_global_semaphore_address(pool.sem)
    if stripe_pairs:
        partner_gate = ttnn.get_global_semaphore_address(pool.partner_sem)
    coords = [c.x + (c.y << 8) for c in pool.targets]
    if worker_gates:
        coords[8:] = [coords[i] for i in slots]
    inboxes = []
    if worker_gates:
        for i in range(0, 84, 2):
            c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i % 10, i // 10))
            inboxes.append(c.x + (c.y << 8))
    if owner or rotate:
        odds = []
        for i in range(1, 84, 2):
            c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i % 10, i // 10))
            odds.append(c.x + (c.y << 8))
    desc = ttnn.MeshProgramDescriptor()
    for rank in range(4):
        program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
        # The expert program partitions BRISC traffic by row. Patch only
        # the runtime arguments of the descriptor that owns each worker.
        writer_ids = expert_writers or [1] * 84
        if writer_flags:
            writers = list(program.kernels)
            for j in set(writer_ids):
                writers[j].defines = [*writers[j].defines, *writer_flags]
            program.kernels = writers
            del writers
        tables = {j: program.kernels[j].runtime_args for j in set(writer_ids)}
        if owner:
            compute_args = program.kernels[len(kernels) - 1].runtime_args
            for i in range(84):
                compute_args[i % 10][i // 10][13] = rank
        alternate = 31 if expert_writers is not None else 15
        for i in range(84):
            row = tables[writer_ids[i]][i % 10][i // 10]
            row[10] = base
            row[11], row[12] = coords[:2]
            row[13] = rank
            row[alternate], row[alternate + 1] = coords[2:4]
            if pairs:
                for index, coord in enumerate(coords[4:]):
                    row[25 + index] = coord
        corners = list(tables[writer_ids[0]][0][0])[6:8]
        # Release borrowed views before appending kernels reallocates
        # the program's descriptor vector.
        del row, tables
        if owner:
            del compute_args
        for helper, core in enumerate(helpers):
            link = helper % 2
            sender = helper >= 8 if pairs else helper < 2
            if worker_gates and not sender:
                continue
            # Keep both endpoints on the same helper. In dual mode the two
            # RISCs issue one direction each, using separate credit state.
            for direction in (1, -1) if dual and sender else (0,):
                args = ttnn.RuntimeArgs()
                args[core.x][core.y] = [
                    base + rank * (4096 if worker_gates else collective.payload),
                    gate,
                    coords[link],
                    coords[link + 2],
                    link,
                    *corners,
                ]
                if pairs:
                    args[core.x][core.y].extend([base, coords[link + 4], coords[link + 6], helper])
                if stripe_pairs:
                    args[core.x][core.y].extend([partner_gate, rank % 2])
                if worker_gates:
                    args[core.x][core.y].extend(inboxes[link * 21 : (link + 1) * 21] + worker_gates)
                if owner or rotate:
                    args[core.x][core.y].extend(odds[link * 21 : (link + 1) * 21])
                if cycles:
                    args[core.x][core.y].extend([sender_timer.buffer_address()])
                transport = dual if sender else 0
                kernel = ttnn.KernelDescriptor(
                    kernel_source=str(KERNELS / "prompt_sender.cpp"),
                    core_ranges=_grid(core.x, core.y, core.x, core.y),
                    compile_time_args=[4096 if worker_gates else collective.chunk],
                    defines=[
                        *sender_flags,
                        ("SENDER", str(int(sender))),
                        ("TP_DUAL", str(int(bool(transport)))),
                        ("TP_STATEFUL", str(int(transport == 2))),
                        ("TP_REVERSE", str(int(direction == -1))),
                        ("GROUPS", str(groups)),
                        ("PAIRED", str(int(pairs))),
                        ("OVERLAP_ROWS", str(int(overlap_rows))),
                        ("STRIPE_PAIRS", str(int(stripe_pairs))),
                        ("WORKER_PAIRS", str(int(bool(worker_gates)))),
                        ("GROUP_WRITES", str(int(sender_schedule > 0))),
                        ("EARLY_ROWS", str(int(sender_schedule >= 2))),
                    ],
                    runtime_args=args,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=(
                            ttnn.DataMovementProcessor.RISCV_1
                            if direction == -1
                            else ttnn.DataMovementProcessor.RISCV_0
                        ),
                        noc=ttnn.NOC.NOC_1 if direction == -1 else ttnn.NOC.NOC_0,
                    ),
                )
                program.kernels = [*program.kernels, kernel]
                if sender:
                    fabric = []
                    for delta in (1, -1):
                        if direction and direction != delta:
                            fabric.append(0)
                            continue
                        fabric.append(1)
                        fabric.extend(
                            ttnn.setup_fabric_connection(
                                mesh_device=mesh,
                                src_fabric_node_id=mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, rank)),
                                dst_fabric_node_id=mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, (rank + delta) % 4)),
                                link_idx=link,
                                program_descriptor=program,
                                worker_core=core,
                            )
                        )
                    program.kernels[len(program.kernels) - 1].runtime_args[core.x][core.y].extend(fabric)
        coord = ttnn.MeshCoordinate(0, rank)
        desc[ttnn.MeshCoordinateRange(coord, coord)] = program
    return desc


def _run(
    mesh,
    x,
    weight,
    extra,
    output,
    width,
    collective,
    ids,
    embeddings,
    timing,
    multicast,
    read_noc0,
    *,
    broadcast_rms=False,
    overlap_rows=False,
    stripe_pairs=None,
    worker_pairs=None,
    sender_schedule=None,
    scan=None,
):
    post = collective is not None
    # NoC1 relays adjacent slices while NoC0 reads projection weights.
    # The 81-column mixer benefits from a multicast down each column.
    if multicast is None and weight is not None:
        multicast = "relay" if width == 81 else "relay_unicast"
    split_qkv = not post and width == 40 and projection_mode() != 0
    wide = (
        split_qkv or (not post and width == 81 and output.dtype == ttnn.float32) or (post and extra.shape[-1] == 2048)
    )
    if wide:
        # Gather interleaved high/low feature columns into a bounded
        # double buffer shared by groups of four token tiles.
        relay = int(os.getenv("CASCADE_WIDE_RELAY", "11"))
        exchange = int(os.getenv("CASCADE_WIDE_RETURN", "3"))
        if relay not in (0, 3, 11) or exchange not in (0, 1, 2, 3, 4, 5):
            raise ValueError("Wide input relay supports 0,3,11 and post exchange supports 0..5")
        multicast = ("striped" if exchange == 2 else False) if post else ("relay" if relay else False)
    if read_noc0 is None:
        read_noc0 = weight is not None
    rows = output.shape[-2]
    if rows <= 0 or rows % 128:
        raise ValueError("Expected full 128-row groups")
    groups = rows // 128
    if width not in (40, 81, 84):
        raise ValueError("Expected TP4 Mamba, attention, or output projection")
    if (ids is None) != (embeddings is None):
        raise ValueError("Token ids and the embedding shards must be supplied together")
    fp_input = embeddings is None and x.dtype == ttnn.float32
    fp_output = post and output.dtype == ttnn.float32
    # Keep partial and residual groups separate. With early projection
    # the next group's BF16 tiles coexist with the previous TP exchange.
    pipeline = (
        post
        and groups > 1
        and fp_output
        and weight is not None
        and scan is None
        and os.getenv("CASCADE_POST_PIPELINE", "1") == "1"
    )
    faces = not post and os.getenv("CASCADE_PROMPT_FACES", "1") == "1"
    span = 21
    dual = 0
    if not post and multicast in ("relay", "relay_unicast"):
        # The larger mixer projection uses whole tiles in opposite
        # directions. Attention has fewer rows and favors half tiles.
        dual = int(os.getenv("CASCADE_PROMPT_DUAL", "15" if width == 81 else "7"))
        if dual not in (0, 1, 2, 3, 6, 7, 11, 15):
            raise ValueError("Unsupported dual projection schedule")
    if wide and not post:
        dual = relay
        span = 14
    elif dual:
        span = int(os.getenv("CASCADE_PROMPT_SPAN", "28"))
        if span not in (14, 21, 28):
            raise ValueError("Expected 14, 21 or 28 K columns per relay round")
    cbs = [_cb(2, 128 if post else 8 * span), _cb(3, 32 if post else 84), _cb(6, 8), _cb(49, 4, fp_input and not post)]
    planes = 1
    if wide:
        planes = 2 if weight.shape[-2] == (2048 if post else 5376) else 1
        # 14 or 16 columns per gather, eight BF16 tiles per column.
        cbs = [
            _cb(2, 256 if post else 224),
            _cb(3, planes * (32 if post else 84)),
            _cb(6, 8, not post and not split_qkv),
            _cb(49, 8 if post else 4, fp_input and not post),
        ]
    if post:
        depth = 8 if pipeline else 4
        cbs.extend([_cb(34, depth), _cb(35, depth, fp_input)])
    else:
        cbs.extend(
            [
                _cb(0, 7, fp_input),
                _cb(1, 1),
                _cb(7, 1 if faces else 12, True),
                _cb(8, 1, True),
                _cb(9, 4, True),
                _cb(33, 1, True),
                _cb(50, 8 if wide else 4),
            ]
        )
    flags = [("WIDTH", str(width)), ("BATCH_SIZE", "32"), ("GROUPS", str(groups))]
    split_query = split_qkv and projection_mode() >= 3
    if split_qkv:
        flags.append(("SPLIT_QKV", "1"))
    if split_query:
        if qk_clip() and output.shape[-1] == 2560:
            flags.append(("GQA_CLIP", "1"))
        if output.shape[-1] not in (2304, 2560):
            raise ValueError("Expected a 2304 or 2560-column projection with split Q")
        if output.shape[-1] == 2560:
            flags.append(("SPLIT_KEY", "1"))
        flags.append(("SPLIT_QUERY", "1"))
        if projection_mode() == 4:
            flags.extend([("FACE_SPLIT_BITS", "3"), ("FACE_SPLIT_K", "8")])
            if qbits := query_bits():
                flags.append(("GQA_QUERY_BITS", str(qbits)))
            if output.shape[-1] == 2560 and (kbits := key_bits()):
                flags.append(("GQA_KEY_BITS", str(kbits)))
    if wide:
        flags.append(("SPLIT_PROMPT", "1"))
        if not post and width == 81:
            from .mamba import face_bits, face_k

            if bits := face_bits():
                flags.extend([("FACE_SPLIT_BITS", str(bits)), ("FACE_SPLIT_K", str(face_k()))])
        if post and exchange:
            flags.append(("WIDE_RETURN", str(exchange)))
    if planes == 2:
        if scan is not None or (not post and int(os.getenv("CASCADE_PROMPT_PHASE", "1")) & 4):
            raise ValueError("Dense planes require the full K column before group zero")
        from .projection_planes import clipped_planes

        clip = clipped_planes()
        bits = 6 if clip else int(os.getenv("CASCADE_PLANE_BITS", "5"))
        if bits not in (3, 4, 5, 6):
            raise ValueError("Use three to six input bits with paired projection weights")
        flags.append(("DENSE_PLANES", "2"))
        if not post:
            assert dict(flags)["FACE_SPLIT_K"] == "8"
            if clip:
                flags.append(("CLIP_DENSE", "1"))
            flags = [(k, str(bits) if k == "FACE_SPLIT_BITS" else v) for k, v in flags]
    if pipeline:
        flags.append(("PIPE_POST", "1"))
        if wide and exchange in (3, 4):
            prefetch = int(os.getenv("CASCADE_WIDE_PREFETCH", "1"))
            if prefetch not in range(4):
                raise ValueError("Use CASCADE_WIDE_PREFETCH=0..3 for grouped wide posts")
            if not fp_input:
                # The embedding reader uses a different sequence of read barriers.
                prefetch &= 1
            if prefetch:
                flags.append(("WIDE_PREFETCH", str(prefetch)))
    if not post:
        if dual:
            flags.append(("PROMPT_DUAL", str(dual)))
            if span != 21:
                flags.append(("PROMPT_SPAN", str(span)))
        # Issue gamma before the residual to hide its latency at group zero.
        phase = int(os.getenv("CASCADE_PROMPT_PHASE", "1"))
        if phase not in range(8):
            raise ValueError("Unsupported prompt weight schedule")
        if phase:
            flags.append(("PROMPT_PHASE", str(phase)))
        norm_mode = int(os.getenv("CASCADE_PROMPT_NORM", "5"))
        if norm_mode not in range(8):
            raise ValueError("Unknown prompt RMS schedule")
        if norm_mode:
            flags.append(("PROMPT_NORM", str(norm_mode)))
        if faces:
            if norm_mode != 5 or broadcast_rms:
                raise ValueError("Packed partials require schedule 5 with inverse pulls")
            flags.append(("PROMPT_FACES", "1"))
        if norm_mode & 3:
            cbs.append(_cb(37, 1))
    if broadcast_rms:
        flags.append(("RMS_MULTICAST", "1"))
    if overlap_rows:
        if post and not collective.pool.prompt_pairs:
            raise ValueError("Overlapping TP requires paired receive sites")
        flags.append(("OVERLAP_ROWS", "1"))
    if stripe_pairs is None:
        stripe_pairs = post and collective.pool.partner_sem is not None
    if stripe_pairs:
        if not post or not collective.pool.prompt_pairs or collective.pool.partner_sem is None:
            raise ValueError("Striping requires a paired TP pool with a partner counter")
        flags.append(("STRIPE_PAIRS", "1"))
    if worker_pairs is None:
        worker_pairs = post and bool(collective.pool.worker_gates)
    worker_gates = []
    if worker_pairs:
        if not post or not overlap_rows or stripe_pairs or len(collective.pool.worker_gates) != 4:
            raise ValueError("Worker receive slots require the four-row paired sender")
        worker_gates = [ttnn.get_global_semaphore_address(s) for s in collective.pool.worker_gates]
        flags.append(("WORKER_PAIRS", "1"))
    if sender_schedule is None:
        sender_schedule = int(os.getenv("CASCADE_TP_SENDER_SCHEDULE", "2")) if worker_pairs else 0
    if sender_schedule not in (0, 1, 2) or (sender_schedule and not worker_pairs):
        raise ValueError("The packet launch schedule requires worker-pair receivers")
    if sender_schedule >= 2:
        flags.append(("EARLY_ROWS", "1"))
        if not wide and groups == 1 and weight is not None and fp_output and scan is None and multicast != "unicast":
            granule = int(os.getenv("CASCADE_POST_GRANULE", "1"))
            if granule not in (1, 2, 4):
                raise ValueError("Unknown T128 post projection granularity")
            if granule < 4:
                flags.append(("POST_GRANULE", str(granule)))
    if post:
        owner = _owner_mode(worker_gates, sender_schedule, fp_output=fp_output, fused_scan=scan is not None)
        if owner:
            if owner not in (1, 2) or not fp_output or scan is not None:
                raise ValueError("Use TP_OWNER=1 or 2 with standalone FP32 output")
            flags.append(("TP_OWNER", str(owner)))
    if fp_input:
        flags.append(("FP32_INPUT", "1"))
    if fp_output:
        flags.append(("FP32_OUTPUT", "1"))
        cbs.append(_cb(52, 4, True))
    if post:
        flags.append(("POST", "1"))
        if weight is None:
            flags.append(("PARTIAL_ONLY", "1"))
    if ids is not None:
        flags.append(("EMBED", "1"))
        cbs.append(_cb(51 if scan is not None else 10, 2))

    def xy(i):
        c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i))
        return c.x + (c.y << 8)

    if timing is not None:
        flags.append(("STAGE_TIMES", "1"))
        cbs.append(_cb(36, 1))
    if multicast:
        flags.append(("MULTICAST_INPUT", "1"))
        if multicast == "unicast":
            flags.append(("UNICAST_INPUT", "1"))
        if multicast in ("relay", "relay_unicast"):
            flags.append(("RELAY", "1"))
            if multicast == "relay_unicast":
                flags.append(("DIRECT_COLUMN", "1"))
        if multicast in ("striped", "relay"):
            flags.append(("STRIPED", "1"))
    args = [x, weight, extra, timing, output, xy(0), xy(9)] + [0] * 6 + [ids, 0, 0] + (embeddings or [])
    if post and collective.pool.prompt_pairs:
        flags.append(("PAIRED", "1"))
        args.extend([0] * (30 - len(args)))
    source = "prompt"
    if scan is not None:
        metadata, aux, split_norm = scan
        if split_norm:
            flags.append(("SPLIT_SCAN_NORM", "1"))
        if len(aux) != 4 or extra.shape[-2] != rows or extra.shape[-1] != 2592:
            raise ValueError("Expected a projected Mamba input and four auxiliary tensors")
        source = "mamba_scan"
        flags.extend([("MAMBA_FUSED_POST", "1"), ("COMPACT_SCAN", "1"), ("PREFIX_BROADCAST", "1")])
        if rows == 128:
            flags.append(("COUNTED_SCAN", "1"))
        fp, bf = scan_buffers(rows, True)
        cbs.extend(_cb(i, n, i in fp) for i, n in (bf | fp).items())
        args[7] = metadata
        args.extend([0] * (30 - len(args)))
        args.extend(aux)
    if worker_gates:
        # Preserve the fused Mamba metadata and auxiliary tensor indices.
        args.extend([0] * (34 - len(args)))
        args.extend(worker_gates)
    address = [a.buffer_address() if isinstance(a, ttnn.Tensor) else a or 0 for a in args]
    rt = ttnn.RuntimeArgs()
    for i in range(100):
        rt[i % 10][i // 10] = [i, *address]
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=split_query,
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    if not post:
        for i in (7, 8, 9, 33):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if fp_input:
        for i in (35,) if post else (0, 49):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if scan is not None:
        for i in fp:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    precise_tp = post and collective.pool.fp32_partials
    if precise_tp:
        if not fp_output or weight is None or scan is not None:
            raise ValueError("FP32 partials require a fused projection with FP32 residual output")
        flags.append(("TP_FP32", "1"))
        modes[34] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = modes
    cfg = {
        "reader": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0 if read_noc0 else ttnn.NOC.NOC_1
        ),
        "writer": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if read_noc0 else ttnn.NOC.NOC_0
        ),
        "compute": compute,
    }
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / f"{source}_{name}.cpp"),
            core_ranges=_workers(),
            defines=flags,
            compile_time_args=(
                [xy(i) for i in range(10)] if name == "writer" or ((pipeline or dual & 2) and name == "reader") else []
            ),
            runtime_args=rt,
            config=config,
        )
        for name, config in cfg.items()
    ]
    if post:
        desc = _ring(
            collective,
            kernels,
            cbs,
            groups,
            overlap_rows,
            stripe_pairs,
            worker_gates,
            sender_schedule,
            sender_timer=timing,
        )
    else:
        sem = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, _workers(), 0)
            for i in ((0, 1, 2, 3, 4, 5) if dual & 2 else (0, 1, 4))
        ]
        if phase & 2:
            sem.append(ttnn.SemaphoreDescriptor(6, ttnn.CoreType.WORKER, _workers(), 0))
        desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
    tensors = [a for a in args if isinstance(a, ttnn.Tensor) and a is not output]
    if precise_tp:
        tensors.append(collective.pool.buf)
    ttnn.generic_op(tensors + [output], desc)
    return output


def project(
    mesh,
    x,
    layer,
    output,
    ids=None,
    embeddings=None,
    *,
    timing=None,
    multicast=None,
    read_noc0=None,
    broadcast_rms=False,
):
    """Normalize and multiply groups of 128 token rows by one input projection."""
    return _run(
        mesh,
        x,
        layer.get("prompt_up", layer["up"]),
        layer["gamma"],
        output,
        layer["width"],
        None,
        ids,
        embeddings,
        timing,
        multicast,
        read_noc0,
        broadcast_rms=broadcast_rms,
    )


def post(
    mesh,
    x,
    mixed,
    layer,
    output,
    collective,
    ids=None,
    embeddings=None,
    *,
    timing=None,
    multicast=None,
    read_noc0=None,
    overlap_rows=None,
    stripe_pairs=None,
    worker_pairs=None,
    sender_schedule=None,
):
    """Multiply, reduce TP partials and add x. A None layer takes direct MoE partials."""
    if overlap_rows is None:
        overlap_rows = collective.pool.prompt_pairs
    return _run(
        mesh,
        x,
        None if layer is None else layer.get("prompt_down", layer["down"]),
        mixed,
        output,
        84,
        collective,
        ids,
        embeddings,
        timing,
        multicast,
        read_noc0,
        overlap_rows=overlap_rows,
        stripe_pairs=stripe_pairs,
        worker_pairs=worker_pairs,
        sender_schedule=sender_schedule,
    )


def mamba_post(mesh, x, projected, layer, metadata, output, collective, ids=None, embeddings=None, *, split_norm=False):
    """Combine SSD, output projection, TP sum and residual in one grouped prompt program."""
    return _run(
        mesh,
        x,
        layer["down"],
        projected,
        output,
        84,
        collective,
        ids,
        embeddings,
        None,
        None,
        True,
        overlap_rows=collective.pool.prompt_pairs,
        scan=(metadata, layer["aux"], split_norm),
    )
