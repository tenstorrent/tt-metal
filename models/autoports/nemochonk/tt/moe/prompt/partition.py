# SPDX-License-Identifier: Apache-2.0
"""Round-robin group assignment with 3 complete W1/W2 pipelines."""

import ttnn

from ... import read_channels
from ...dense import BF16, args, coords, stream
from ...terminal.head import compute
from .. import ranges
from .grouped import Pipeline, kernel, placement, raw
from .pipeline_cases import peer_orders


def preceding_channels(mesh, mode, after_dsa):
    """Reconstruct the dedicated NoC0 read channel on each expert worker.

    Standard prefill starts with pipelined dense projections, then GDP
    and DSA. Each stateful reader overwrites the previous VC on its core.
    Four-reader GDP covers 32 workers. The five-reader path keeps 38.
    """
    from ...dsa.prefill.stage import DSA

    reserved = ((0, 1), (0, 2))
    shape = mesh.compute_with_storage_grid_size()
    free = {(x, y) for x in range(shape.x) for y in range(shape.y)} - set(reserved)
    placed = []
    for bank, preferred in enumerate(stream.bank_workers(mesh)):
        for reader in range(8):
            pos = min(free, key=lambda xy: (2 * abs(xy[1] - preferred.y) + abs(xy[0] - preferred.x), xy))
            free.remove(pos)
            placed.append((ttnn.CoreCoord(*pos), bank, reader))

    def assigned(readers, limit=None, **kwargs):
        layout = stream._BankStreamOp(mesh, readers, **kwargs)
        return {(c.x, c.y): vc for c, _, _, vc in layout.assignments[:limit]}

    dense = assigned(8, placed=placed)
    dsa = assigned(3, exclude=(*DSA.norm_cores, *reserved))
    gdp = assigned(4, exclude=reserved) if mode == "gdp4" else assigned(5, 38, exclude=reserved)
    return dense | (gdp | dsa if after_dsa else dsa | gdp)


def expert_channel(mode, previous, core, bank, lane, k):
    if lane >= 3 or mode == "one":
        return 1
    if mode in read_channels.CHANNELS:
        return read_channels.channel(mode, k, bank, lane)
    if mode in ("gdp4", "gdp5"):
        return previous[(core.x, core.y)]
    shift = {"bank": 0, "split": 2, "rotate": 1}[mode] if k == 32 else 0
    return (bank + lane + shift) % 4


def dual_weights(workers, projection, compact=False, slots=3):
    # Keep the production 208896-byte region. Before routing the BF16
    # projection takes 72 and 24 pages across the two buffers. Afterwards
    # each holds two complete expert payloads (CB1 slots pad to 128 tiles).
    from ....encoding.descriptor import bridge

    high = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat4_b, page_size=576)
    low = bridge().bfp2(2)
    # Three exact 96-tile slots cover the same single-use projection
    # aliases (72 and 30 BF16 pages) with 81 and 45 pages respectively.
    assert slots == 3 or (compact and slots in (4, 5))
    pages = (96 * slots, 96 * slots) if compact else (256, 192)
    for size, descriptor, alias in [(pages[0] * 576, high, 26), (pages[1] * 320, low, 3)]:
        formats = [descriptor]
        if projection:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=alias, data_format=BF16, page_size=2048))
        yield ttnn.CBDescriptor(total_size=size, core_ranges=workers, format_descriptors=formats)


def quad_endpoints(group):
    """Check translated coordinates. Keep multicast corners separate from the bank order."""
    assert len(group) == len(set(group)) == 8
    result = []
    for start in (0, 4):
        line = sorted(group[start : start + 4])
        assert line == list(range(line[0], line[0] + 4)) and line[0] >> 16 == line[-1] >> 16
        result.extend(line)
    return result


def parts(layer, rows, ids, latent, out, m, full=None):
    assert m in (16, 32) and (not Pipeline.packed(m) or m == 32)
    if layer.dual:
        assert m == 32 and Pipeline.phases in (2, 3, 4)
        assert not (Pipeline.read_mode or Pipeline.column_reads or Pipeline.pairs or Pipeline.block)
        assert full is None or full.projection_ahead == 4
    if Pipeline.w1_lag:
        assert not (Pipeline.pairs or Pipeline.assemble_up or Pipeline.stages)
        assert 0 < Pipeline.w1_lag <= 3 and Pipeline.w1_lag < Pipeline.ahead
    if Pipeline.assemble_up:
        assert not Pipeline.pairs
    if Pipeline.pairs:
        assert m == 32 and Pipeline.packed(m) and Pipeline.stages == 0 and Pipeline.ahead == 8
    assert not Pipeline.multicast and not Pipeline.combined_writes
    mesh = layer.mesh
    vc_mode = Pipeline.channel_mode(rows, m, full is not None)
    short_vc = rows == 128 and full is not None and "channel" in (full.short_reads or {})
    if short_vc:
        # Use the same read-buffer save and restore as the long prompt.
        # Other short programs retain the incoming response channel.
        assert layer.dual and m == 32 and Pipeline.fast_dual and Pipeline.phases == 2
        assert full.expert_channel in ("one", "late2") and vc_mode in ("inherit", "one")
        vc_mode = full.expert_channel
    elif full is not None and full.expert_channel is not None:
        assert full.local_plans and (full.medium or rows == 4096) and vc_mode == "one"
        assert full.expert_channel in read_channels.CHANNELS
        vc_mode = full.expert_channel
    readback = getattr(full.b, "vc_readback", None) if full is not None else None
    if readback is not None:
        assert rows >= 512 and m == 32 and not (full.profile_stalls or Pipeline.pairs)
    configure_vc = short_vc or (vc_mode != "inherit" and full is not None and rows >= 512)
    previous = None
    if configure_vc:
        assert m == 32 and vc_mode in Pipeline.vc_modes
        assert not (Pipeline.read_mode or Pipeline.pairs or Pipeline.column_reads)
        if vc_mode in ("gdp4", "gdp5"):
            assert not (Pipeline.networks or Pipeline.lane_networks or Pipeline.asymmetric or Pipeline.bank_networks)
            previous = preceding_channels(mesh, vc_mode, layer.after_dsa)
    up, down, shared, other = placement(mesh)
    cast = full and full.cast_lag
    if full and full.cast_layout:
        up, down, other = full.up, full.down, [full.plan]
    lanes = Pipeline.lanes
    if lanes != 3:
        assert not (full or Pipeline.pairs or Pipeline.assemble_up or Pipeline.balance)
        assert 2 <= lanes <= 6
        # Keep the first three pipelines at their production positions.
        # Lanes four through six borrow the tiler, shared and helper cores.
        left, right = [], []
        for b in range(8):
            more = shared[4 * b : 4 * b + 4]
            left.extend([*up[4 * b : 4 * b + 4], more[1], more[3]][:lanes])
            right.extend([*down[3 * b : 3 * b + 3], more[0], more[2], other[1 + b]][:lanes])
        up, down = left, right
    if full:
        assert full.l1 and full.parallel
    elif lanes == 3:
        up = [c for i, c in enumerate(up) if i % 4 < 3]
    planner = other[0]
    plan = ranges([planner])
    workers = ranges(up + down)
    bonus = full.spares if full and full.fourth_start else []
    all_workers = workers.merge(ranges(bonus)) if bonus else workers
    grid = all_workers.merge(plan)
    capacity = min(10 * rows, (10 * rows + (m - 1) * 512) // m)
    size = (capacity + 1) * 32 * ((m + 17) // 16)
    large = full is not None and (rows > 2048 or full.medium)
    subpanels = large and full.subpanels
    if large:
        # Each record holds an expert ID, a count and up to 32 row IDs.
        # Only the transfer size, not each record, needs NoC alignment.
        size = ((capacity + 1) * 68 + 31) // 32 * 32
    lane_plan = full.lane_plan if large else 0
    if lane_plan:
        if rows == 8192:
            assert m == 32 and layer.dual and full.planner == 4 and lane_plan == 3 and full.route_rows == 448
            assert full.dram_reorder in (2, 3) and full.local_plans and not Pipeline.read_mode
        else:
            assert (full.medium or rows == 4096) and m == 32 and layer.dual and full.planner >= 2
        assert not (
            subpanels or full.slot_reuse or full.feed or full.fourth_start or full.reader_store or full.row_gather
        )
        assert not (Pipeline.stages or Pipeline.defer_scatter or Pipeline.w1_lag or Pipeline.balance)
        expected_groups, expected_bytes = {
            1024: (816, 18624),
            2048: (1136, 25856),
            4096: (1776, 40384),
            8192: (3056, 69440),
        }[rows]
        assert lanes == 3 and capacity == expected_groups and Pipeline.balance == 0 and lane_plan in (1, 2, 3)
        # A header and one lane of records. Keep CB20 the first
        # allocation on all cores so workers can address the planner.
        header = 2 if rows == 8192 else 1
        lane_size = (((capacity + lanes - 1) // lanes + header) * 68 + 63) // 64 * 64
        assert lane_size == expected_bytes
        plan_flags = [("NEMO_LANE_PLAN", str(lane_plan))]
        if full.prefer_lane:
            assert (full.medium or rows == 4096) and lane_plan == 3 and not full.lane_bias
            plan_flags.append(("NEMO_PREFER_LANE", str(full.prefer_lane)))
        if full.lane_bias:
            assert rows == 4096 and full.local_plans and lane_plan == 3
            assert 7 <= full.lane_bias <= 16 and full.planner == 4
            # The last period may be incomplete. Allocate all lanes for
            # the longest (lane 0) so each remote read has one stride.
            blocks, tail = divmod(capacity, 3 * full.lane_bias + 1)
            longest = blocks * (full.lane_bias + 1) + (tail + 2) // 3
            lane_size = ((longest + header) * 68 + 63) // 64 * 64
            assert lane_size <= 44032
            plan_flags.append(("NEMO_LANE_BIAS", str(full.lane_bias)))
    if full and full.short_list:
        # 179 local groups plus a header holding the global count and
        # eight 16-row cutoffs. The rows inside each record stay ordered.
        assert rows == 128 and m == 32 and capacity == 536 and lanes == 3
        assert layer.dual and full.planner == 4 and full.short_tail == 4 and full.short_lag
        assert not (lane_plan or Pipeline.balance or Pipeline.pairs or Pipeline.stages)
        lane_plan = 3
        lane_size = (((capacity + lanes - 1) // lanes + 1) * 68 + 63) // 64 * 64
        assert lane_size == 12288
        plan_flags = [("NEMO_LANE_PLAN", "3"), ("NEMO_SHORT_LIST", str(full.short_list))]
        if full.short_route:
            plan_flags.append(("NEMO_SHORT_ROUTE", str(full.short_route)))
        if full.route_l1:
            plan_flags.append(("NEMO_ROUTE_L1", "1"))
        if full.score_l1:
            plan_flags.append(("NEMO_SCORE_L1", str(full.score_l1)))
    if large and full.slot_reuse:
        assert capacity == 1776
        size += 2 * capacity
    if subpanels:
        size += 128  # 64 halfword readiness marks following the last group
    page = m * 64
    lead = Pipeline.ahead
    if Pipeline.latent_push:
        assert m == 32 and lanes == 3 and not (Pipeline.pairs or Pipeline.assemble_up or Pipeline.w1_lag)
        assert not Pipeline.stages
        if Pipeline.latent_push <= 4:
            assert lead in (2, 3)
    assert 2 <= lead <= 16 and (not full or lead < 65536 // (3 * page))
    common = stream._BankStreamOp.__new__(stream._BankStreamOp)
    common.cores = workers
    cb = common._cb
    # CB16 has the same address on every producer and consumer. W2 uses
    # it as a latent staging area. In the fused layer the ring is sized
    # to the tiler. CB1 overwrites projection weights only after routing.
    cbs = [
        *([raw(plan, 20, lanes * lane_size), raw(workers, 20, lane_size)] if lane_plan else [raw(grid, 20, size)]),
        raw(plan, 22, 128 * (full.route_rows if rows == 8192 else rows) + 2048),
        raw(all_workers, 24, (16 if Pipeline.assemble_up or subpanels or rows == 8192 else 8) * 16),
    ]
    if full and full.selector_schedule and full.selector_schedule[2]:
        # CB20 is the first allocation on the planner and its 56 peers.
        # The planner alone extends it by the previous CB22 scratch size.
        assert len(up) + len(down) == 56 and not bonus and not full.score_l1
        assert rows == 4096 and lane_size == 40384 and lane_plan == 3 and lanes == 3
        cbs[0] = raw(plan, 20, lanes * lane_size + 128 * rows + 2048)
        del cbs[2]
        plan_flags.append(("NEMO_SELECTED_PANEL", "1"))
    if full and full.score_l1:
        # Use a common CB22 base on all 72 selectors and the planner.
        # The planner keeps 128 rows and a table. Each selector needs
        # two private 4224-byte rows. CB20 stays aligned on all peers.
        assert full.route_l1 and rows == 128 and lane_plan == 3 and not bonus
        cbs[2] = raw(grid.merge(ranges(full.spares)), 22, rows * 128 + 2048)
        cbs.insert(0, cbs.pop(2))
    if lane_plan and full.lane_reuse:
        cbs.append(raw(workers, 31, 8192))
    if full:
        if not large and not full.score_l1:
            cbs.append(raw(workers, 22, 4224))
        # Short projection consumers need only two 24-tile stripes.
        # The tilers hold four six-tile rows and W1 has twelve outputs.
        panel_bytes = 98304 if full.short_route >= 4 else (393216 if full.prefetch else 196608)
        for index, other_index, fmt, tile, nbytes, width in [
            (16, 27, BF16, ttnn.TileDescriptor(ttnn.Tile([m, 32])), panel_bytes, page),
            (1, 26, ttnn.bfloat8_b, ttnn.TileDescriptor(ttnn.Tile([32, 32])), 192 * 1088, 1088),
        ]:
            if index == 1 and layer.dual:
                compact = bool(full.short_dma or full.triple_queue)
                cbs.extend(dual_weights(workers, True, compact=compact, slots=max(3, full.short_route)))
                continue
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=nbytes,
                    core_ranges=workers,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=width, tile=tile),
                        ttnn.CBFormatDescriptor(buffer_index=other_index, data_format=BF16, page_size=2048),
                    ],
                )
            )
    else:
        cbs.append(cb(16, BF16, page, 8 * lead, tiny=True, rows=m))
        if layer.dual:
            cbs.extend(dual_weights(workers, False))
        else:
            cbs.append(cb(1, ttnn.bfloat8_b, 1088, 2 * 96))
    if cast:
        # Same CB0 address on all 56 workers. CB4's last K piece has
        # retired at planner release. CB0 holds four W1 or three W2 groups.
        assert rows == 4096 and lane_plan == 3 and full.pair_columns == 3 and not bonus
        assert m == 32 and large and full.l1 and not full.share_tiles
        inputs = ttnn.CBDescriptor(
            total_size=96 * page,
            core_ranges=workers,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=page) for i in (0, 4)
            ],
        )
        cbs.extend([inputs, raw(workers, 22, 4224)])
    elif large:
        # Preserve the same CB16 base on all up and down workers.
        cbs.append(raw(ranges(up), 22, 4224))
    plan_peers = up + down + bonus
    if full and full.route_l1:
        assert len(plan_peers) == 56 and len(full.spares) == 16
        # Extra selectors get only the initial scratch address. The
        # preview and the completed lists still go to the main workers.
        plan_peers += full.spares
    kplan = kernel(
        "plan.cpp",
        plan,
        ttnn.ReaderConfigDescriptor(),
        [rows, 56 if full else 0, *ttnn.TensorAccessorArgs(ids).get_compile_time_args()],
        args(planner, [ids.buffer_address(), *coords(mesh, plan_peers)]),
        group_rows=m,
    )
    kplan.defines = [*kplan.defines, ("NEMO_PLAN_WORKERS", str(len(up) + len(down) + len(bonus)))]
    if lane_plan:
        kplan.defines = [*kplan.defines, *plan_flags]
        if full.short_reuse:
            kplan.defines = [*kplan.defines, ("NEMO_SHORT_REUSE", "1")]
    kernels = [kplan]
    address = coords(mesh, [planner])[0]
    for cores, peers, weights, k in [(up, down, layer.up, 24), (down, up, layer.down, 32)]:
        common.cores = active = ranges(cores)
        if cast:
            if k == 32:
                # CB28 is live only during paired latent projection.
                cbs.append(cb(28, BF16, page, 4))
        elif Pipeline.pairs and k == 24:
            cbs.extend(cb(i, BF16, page, k, tiny=True, rows=m) for i in (0, 17))
        else:
            slots = max(2, Pipeline.w1_lag) if k == 24 else 2
            if k == 24 and full and full.triple_queue:
                slots = 3
            if k == 24 and full and full.feed:
                slots = full.feed
            if k == 24 and 1 <= Pipeline.latent_push <= 4:
                slots = lead
            if large and k == 32:
                # The original full list permits only one W2 input.
                assert not Pipeline.stages
                # On W2 the latent projection uses CB25 for startup only
                # and writes CB28. After the projection and the planner
                # barrier this becomes immutable column storage (CB23).
                # CB22 on the other RISC is live during the projection.
                # Its last route has been published before CB0 is used.
                assert full.l1 and not full.share_tiles
                # The compact lane plan frees room for a second W2
                # activation without increasing peak L1 over the control.
                slots = 2 if lane_plan >= 2 else 1
                column_bytes = 98304 if rows == 8192 else 131072
                if full.push_w1 and full.push_w1[0]:
                    # CB25 and CB28 never need more than 32 pages here.
                    # No immutable column survives on the tilized path.
                    assert rows == 4096 and lane_plan == 3 and full.tilize_latent and not full.front_replica
                    slots, column_bytes = 3, 65536
                columns = [(column_bytes, [23, 25, 28])]
                if full.pair_columns & 2:
                    # CB4 streams two 24-tile K pieces. Its storage
                    # becomes CB25 after projection. Keep CB28 disjoint.
                    assert column_bytes == 131072 and not full.front_replica
                    columns = [(98304, [23, 25, 4]), (32768, [28])]
                if full.front_replica:
                    # No immutable column in the tilized path. Leave
                    # 16 tiles for CB28 then CB25, and reserve 256 rows
                    # of one stripe in each of CB23 and high CB0.
                    assert slots == 2 and full.tilize_latent and full.dram_reorder == 3
                    assert full.medium or rows == 4096
                    columns = [(32768, [25, 28]), (98304, [23])]
                if full.triple_queue:
                    # Three CB0 inputs equal the two 256-row replicas.
                    # Only the router needs concurrent storage (4224 B).
                    # CB28 streams one tile at a time before CB25 uses
                    # this same region two four-page groups at a time.
                    assert full.front_replica and full.lane_plan == 3 and rows == 4096
                    columns = [(16384, [25, 28]), (4224, [22]), (196608, [23, 0])]
                else:
                    columns.append((slots * 65536, [22, 0]))
                if full.gather_window and full.gather_window[1]:
                    # CB4's 24-tile pieces retire before CB0's first
                    # 32-tile group. Keep routing and tilization private.
                    assert full.pair_columns == 3 and slots == 2 and rows == 4096
                    columns = [(196608, [0, 4]), (4224, [22]), (32768, [23, 25]), (32768, [28])]
                for nbytes, indices in columns:
                    cbs.append(
                        ttnn.CBDescriptor(
                            core_ranges=active,
                            total_size=nbytes,
                            format_descriptors=[
                                (
                                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=32)
                                    if i in (22, 23)
                                    else ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=2048)
                                )
                                for i in indices
                            ],
                        )
                    )
            elif full and full.pair_columns & 1 and k == 24:
                # The gate gathers on NCRISC. Independent CB4 cursors
                # let BRISC use the same 48 pages as CB0 after routing.
                assert m == 32 and slots == 2
                if full.gather_window and full.gather_window[0]:
                    slots = 4
                cbs.append(
                    ttnn.CBDescriptor(
                        core_ranges=active,
                        total_size=slots * k * page,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=i, data_format=BF16, page_size=page) for i in (0, 4)
                        ],
                    )
                )
            else:
                cbs.append(cb(0, BF16, page, slots * k, tiny=True, rows=m))
        if k == 24 and Pipeline.assemble_up:
            cbs.append(raw(active, 23, 2 * lead * 3 * page + rows * (64 if full else 192)))
        if k == 32:
            if not full and not Pipeline.assemble_up:
                cbs.append(raw(active, 23, rows * 192))
            cbs.append(cb(17, BF16, page, 3 if large and lane_plan < 2 else 6, tiny=True, rows=m))
        assert not (Pipeline.networks and Pipeline.lane_networks)
        assert not Pipeline.lane_networks or lanes == 3
        if Pipeline.asymmetric:
            assert not (Pipeline.networks or Pipeline.lane_networks or Pipeline.pairs)
            assert lanes == 3 and 0 < Pipeline.asymmetric < 1024
        if Pipeline.bank_networks:
            assert 0 < Pipeline.bank_networks < 1 << 48
            assert lanes == 3 and not (
                Pipeline.networks or Pipeline.lane_networks or Pipeline.asymmetric or Pipeline.pairs
            )
            assert not (full and full.feed)
        movers = {}
        endpoints = coords(mesh, [c for i, c in enumerate(peers) if not full or k == 24 or i % 4 < 3])
        split = None
        if full and full.peer_reads:
            assert lanes == 3 and lane_plan == 3 and layer.dual and configure_vc
            limit = full.peer_reads[0 if k == 24 else 1]
            if limit:
                routed = [c for i, c in enumerate(up) if i % 4 < 3]
                src, dst = (down, routed) if k == 24 else (routed, down)
                split = peer_orders(src, dst, limit, full.peer_guard, full.peer_masks[int(k == 32)])
        assembly = [c for i, c in enumerate(up) if not full or i % 4 < 3] if Pipeline.assemble_up else down
        sources = coords(mesh, assembly)
        cm = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            bank, lane = divmod(i, 96 // k if full else lanes)
            # Each bit moves both corresponding W1 and W2 weight streams.
            # The fourth W1 worker in full mode only participates in projection.
            reverse = bool(Pipeline.networks & (1 if k == 24 else 2) or Pipeline.lane_networks & (1 << lane))
            if Pipeline.asymmetric and lane < 3:
                # Low and high triplets choose W1 and W2 independently.
                # Rotate by bank to spread the alternate port's traffic.
                offset = (bank * (Pipeline.asymmetric >> 6 & 3) + (bank // 4) * (Pipeline.asymmetric >> 8)) % 3
                bit = (lane + offset) % 3 + (3 if k == 32 else 0)
                reverse = bool(Pipeline.asymmetric & (1 << bit))
            # Six bits per bank, W1 lanes first. Preserve the fourth
            # projection worker's NoC while redirecting the entire RISC
            # pair on congested links. No cross-NoC barrier is required.
            if Pipeline.bank_networks and lane < 3:
                bit = 6 * bank + (0 if k == 24 else 3) + lane
                reverse = bool(Pipeline.bank_networks & (1 << bit))
            if full and full.weight_noc1 and lane < 3:
                bit = (0 if k == 24 else 3) + lane
                reverse = bool(full.weight_noc1[bank] & (1 << bit))
            if reverse not in movers:
                movers[reverse] = ([], ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
            group, rd, wr = movers[reverse]
            group.append(c)
            rd[c.x][c.y] = [
                bank,
                lane,
                *[w.buffer_address() for w in weights],
                *(
                    [
                        layer.dense[1 if k == 24 else 2].buffer_address(),
                        i if k == 24 else i + 32,
                        address,
                        layer.router.bias.buffer_address(),
                        full.mem["scores"].buffer_address(),
                        ids.buffer_address(),
                    ]
                    if full
                    else []
                ),
            ]
            if configure_vc:
                channel = expert_channel(vc_mode, previous, c, bank, lane, k)
                rd[c.x][c.y] = [*rd[c.x][c.y], channel]
            if full and full.sum_reader and k == 24 and lane == 3:
                assert configure_vc and len(rd[c.x][c.y]) == 17
                rd[c.x][c.y] = [*rd[c.x][c.y], out.buffer_address()]
            if full and full.reader_store and k == 32:
                assert full.reader_store in (1, 2, 3) and large and layer.dual
                assert full.stream_tail and full.row_gather != 4 and not full.feed
                assert Pipeline.packed(m) and not (Pipeline.stages or Pipeline.defer_scatter)
                assert len(rd[c.x][c.y]) == 16 + int(configure_vc)
                rd[c.x][c.y] = [*rd[c.x][c.y], out.buffer_address()]
            dest = endpoints[lane::lanes] if lane < lanes else [0] * 8
            if cast and k == 24 and lane < lanes:
                # No W1 activation gather in this schedule. The destination
                # is a multicast rectangle, with stripe offset set by bank.
                dest = quad_endpoints(dest)
            if k == 32 and 2 <= Pipeline.latent_push <= 4:
                # This is also W2's source list. Preserve its bank order
                # for both the gather offsets and per-source counters.
                endpoints_y = sorted(dest)
                assert endpoints_y == list(range(endpoints_y[0], endpoints_y[0] + 8))
                assert endpoints_y[0] >> 16 == endpoints_y[-1] >> 16
            own = sources[lane::3] if Pipeline.assemble_up and lane < 3 else []
            wr[c.x][c.y] = [
                i,
                address,
                latent.buffer_address(),
                out.buffer_address(),
                *dest,
                *sources[bank * 3 : bank * 3 + 3],
                *(
                    [ids.buffer_address(), full.mem["partial"].buffer_address()]
                    + own
                    + [0] * (19 - len(own))
                    + full.io_args(i, k)
                    if full
                    else ([0, 0] + own if own else [])
                ),
            ]
            if full and full.short_route >= 2:
                # All 56 writers select a second row after projection.
                values = list(wr[c.x][c.y])
                assert not own and not any(values[17:22])
                values[17:22] = list(rd[c.x][c.y])[11:16]
                if full.short_planes and full.short_planes[int(k == 32)]:
                    # Eight weight chunks, in the unused assembly table.
                    assert not any(values[22:30])
                    values[22:30] = list(rd[c.x][c.y])[2:10]
                wr[c.x][c.y] = values
            if full and full.front_replica and (k == 32 or lane >= 2):
                # Words 17..35 were reserved for the assembly table.
                # Gate writers use 17..21 for the streamed router instead.
                values = list(wr[c.x][c.y])
                assert not own and not any(values[17:36])
                if k == 32:
                    values[17:34] = full.replica_routes[i]
                else:
                    values[17] = full.replica_targets[bank * 2 + lane - 2]
                wr[c.x][c.y] = values
            if full and full.gate_readers and k == 24 and lane < full.gate_readers:
                # The projection phase runs on the other network for these
                # workers. The expert phase keeps its bank-affine placement.
                assert not own and len(rd[c.x][c.y]) == 16 + int(configure_vc)
                writer_args = list(wr[c.x][c.y])
                reader_args = list(rd[c.x][c.y])
                writer_args[17:22] = reader_args[11:16]
                wr[c.x][c.y] = writer_args
                # BRISC still needs its five routing arguments. Replace
                # padding only in NCRISC's private projection argument list.
                if full.front_replica == 2:
                    writer_args = writer_args.copy()
                    writer_args[17:34] = full.gate_routes[bank * 2 + lane]
                rd[c.x][c.y] = reader_args + writer_args
            if split and lane < 3:
                # Last two padding words, beyond the gate/replica lists.
                values = list(wr[c.x][c.y])
                assert not own and values[34:36] == [0, 0]
                values[34:36] = split[3 * bank + lane]
                wr[c.x][c.y] = values
            if full and full.low_plane and full.low_masks[int(k == 32)]:
                # Append the weight bases after projection and replica
                # arguments. The NCRISC keeps its original private copy.
                values = list(wr[c.x][c.y])
                assert split and not reverse and len(values) == 131
                wr[c.x][c.y] = [*values, *list(rd[c.x][c.y])[2:10]]
            cm[c.x][c.y] = [int(k == 32 or lane < 2), int(lane == 3), (rows + 7 - bank) // 8]
        ct = [k, capacity, rows, full.h if full else 0, full.links if full else 0]
        # Keep each barrier and its requests on the same data mover.
        # Bit 0 moves W1 weights to NoC1. Bit 1 moves W2 weights.
        if full and full.weight_noc1:
            assert not (Pipeline.networks or Pipeline.lane_networks or Pipeline.asymmetric or Pipeline.bank_networks)
            assert lanes == 3 and k in (24, 32) and len(cores) == 8 * (96 // k)
            expected = {}
            for i, core in enumerate(cores):
                bank, lane = divmod(i, 96 // k)
                bits = (full.weight_noc1[bank] >> (3 if k == 32 else 0)) & 7
                expected.setdefault(bool(bits & (1 << lane)), []).append(core)
            assert {port: group for port, (group, _, _) in movers.items()} == expected
        activation_movers = []
        for reverse, (group, rd, wr) in movers.items():
            if reverse:
                reader = ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                )
                writer = ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                )
            else:
                reader = ttnn.ReaderConfigDescriptor()
                writer = ttnn.WriterConfigDescriptor()
            kernels.extend(
                [
                    kernel(
                        "partition_weights.cpp",
                        ranges(group),
                        reader,
                        [*ct, *ttnn.TensorAccessorArgs(ids).get_compile_time_args()],
                        rd,
                        moe=full is not None,
                        group_rows=m,
                    ),
                    kernel(
                        "partition_io.cpp",
                        ranges(group),
                        writer,
                        [*ct, *ttnn.TensorAccessorArgs(latent).get_compile_time_args()],
                        wr,
                        moe=full is not None,
                        group_rows=m,
                        stages=3 if full and full.short_lag and not lane_plan else None,
                    ),
                ]
            )
            activation_movers.append(kernels[-1])
            if readback is not None:
                kernels[-2].defines = [*kernels[-2].defines, ("NEMO_EXPERT_VC_LOG", str(readback.buffer_address()))]
            if lane_plan:
                for op in kernels[-2:]:
                    op.defines = [*op.defines, *plan_flags]
                    if full.lane_reuse:
                        op.defines = [*op.defines, ("NEMO_LANE_REUSE", str(full.lane_reuse))]
                    if split:
                        op.defines = [*op.defines, ("NEMO_PEER_READS", str(full.peer_reads[2]))]
                if full.gather_window and (depth := full.gather_window[int(k == 32)]) > 1:
                    assert split and rows == 4096 and len(movers) == 1 and configure_vc
                    for op in kernels[-2:]:
                        op.defines = [*op.defines, ("NEMO_GATHER_WINDOW", str(depth))]
                if full.peer_planes and (mode := full.peer_planes[int(k == 32)]):
                    assert split and rows == 4096 and len(movers) == 1 and configure_vc
                    reader_op = kernels[-2]
                    reader_op.defines = [*reader_op.defines, ("NEMO_PEER_PLANES", str(mode))]
                if full.low_plane and (mask := full.low_masks[int(k == 32)]):
                    assert split and rows == 4096 and len(movers) == 1 and configure_vc
                    for op in kernels[-2:]:
                        op.defines = [*op.defines, ("NEMO_PEER_LOW", str(mask))]
                if full.peer_schedule:
                    assert split and len(movers) == 1 and rows == 4096 and configure_vc
                    stages, shift = full.peer_schedule
                    # Bits 0 and 1 select the W1 and W2 writers. Bit 2
                    # includes the same stages on the tagged weight reader.
                    if stages & (1 if k == 24 else 2):
                        active_movers = kernels[-2:] if stages & 4 else kernels[-1:]
                        for op in active_movers:
                            op.defines = [*op.defines, ("NEMO_READY_FIRST", "1")]
                    if shift:
                        kernels[-2].defines = [*kernels[-2].defines, ("NEMO_PEER_SHIFT", str(shift))]
                if cast:
                    assert not split and len(movers) == 1
                    writer = kernels[-1]
                    writer.defines = [*writer.defines, ("NEMO_GROUP_CAST", str(cast))]
                if full.lane_tilers:
                    assert split and len(movers) == 1
                    for op in kernels[-2:]:
                        op.defines = [*op.defines, ("NEMO_LANE_TILER", str(full.lane_tilers[0]))]
                if full.stream_groups:
                    assert (full.medium or rows == 4096) and split and lane_plan == 3 and len(movers) == 1
                    up_lead, down_lead, scatter = full.stream_groups
                    lead_mode = up_lead if k == 24 else down_lead
                    if lead_mode:
                        reader = kernels[-2]
                        reader.defines = [*reader.defines, ("NEMO_WEIGHT_LEAD", str(lead_mode))]
                    if k == 32 and scatter:
                        writer = kernels[-1]
                        writer.defines = [*writer.defines, ("NEMO_SCATTER_AHEAD", str(scatter))]
                if fanout := full.peer_fanout & (1 if k == 24 else 6):
                    assert rows == 4096 and split and len(movers) == 1 and configure_vc
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_PEER_FANOUT", str(fanout))]
                if k == 24 and full.sum_reader:
                    assert rows == 4096 and split and len(movers) == 1 and configure_vc
                    for op in kernels[-2:]:
                        op.defines = [*op.defines, ("NEMO_SUM_READER", str(full.sum_reader))]
                if k == 32 and full.product_dma:
                    assert rows == 4096 and split and len(movers) == 1 and Pipeline.packed(m)
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_PRODUCT_DMA", str(full.product_dma))]
                if full.gather_ahead and (ahead := full.gather_ahead[int(k == 32)]):
                    assert split and rows == 4096 and len(movers) == 1
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_EARLY_GATHER", str(ahead))]
                if full.lane_drain:
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_LANE_DRAIN", str(full.lane_drain))]
                if full.tilize_latent or full.short_tilize:
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_TILIZE_LATENT", "1")]
                    if k == 32 and full.short_tilize >= 2:
                        kernels[-1].defines = [
                            *kernels[-1].defines,
                            ("NEMO_OVERLAP_SCATTER", str(full.short_tilize - 1)),
                        ]
                if full.push_w1:
                    assert rows == 4096 and not split and len(movers) == 1
                    flight, lag, defer = full.push_w1
                    io = kernels[-1]
                    if flight:
                        io.defines = [*io.defines, ("NEMO_PUSH_W1", str(flight))]
                    if k == 24 and lag == 2:
                        io.defines = [*io.defines, ("NEMO_PUSH_LAG", "2")]
                    if k == 24 and defer:
                        io.defines = [*io.defines, ("NEMO_PUSH_DEFER", "1")]
                if full.short_sparse & (1 if k == 24 else 2):
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_SPARSE_PEERS", "1")]
                if full.short_hold & 2:
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_HOLD_PRODUCTS", "1")]
                if full.live_faces:
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_LIVE_FACES", str(full.live_faces))]
                if k == 32 and full.short_hold & 1:
                    kernels[-1].defines = [
                        *kernels[-1].defines,
                        ("NEMO_HOLD_LATENT", "1"),
                        ("NEMO_SHORT_FACES", "2"),
                    ]
                if k == 32 and full.short_faces:
                    kernels[-1].defines = [*kernels[-1].defines, ("NEMO_SHORT_FACES", str(full.short_faces))]
            if configure_vc:
                kernels[-2].defines = [*kernels[-2].defines, ("NEMO_EXPERT_VC", "1")]
            if layer.dual:
                kernels[-2].defines = [*kernels[-2].defines, ("NEMO_DUAL_EXPERT", "1")]
                if full and full.plane_issue:
                    kernels[-2].defines = [*kernels[-2].defines, ("NEMO_PLANE_ISSUE", str(full.plane_issue))]
                    if full.short_dma:
                        assert rows == 128 and full.plane_issue == 2 and not (full.lane_reuse or full.slot_reuse)
                        kernels[-2].defines = [*kernels[-2].defines, ("NEMO_COMPACT_DMA", str(full.short_dma))]
                        if full.short_planes and full.short_planes[int(k == 32)]:
                            mask = full.short_planes[int(k == 32)]
                            cb_id = 1 if full.high_planes & (1 if k == 24 else 2) else 2
                            for mover in kernels[-2:]:
                                mover.defines = [
                                    *mover.defines,
                                    ("NEMO_HANDOFF_BANKS", str(mask)),
                                    ("NEMO_HANDOFF_AHEAD", str(full.short_planes[2])),
                                    ("NEMO_HANDOFF_CB", str(cb_id)),
                                ]
                            if full.short_reuse:
                                kernels[-1].defines = [*kernels[-1].defines, ("NEMO_SHORT_REUSE", "1")]
                            if full.short_burst and (kib := full.short_burst[int(k == 32)]):
                                kernels[-1].defines = [*kernels[-1].defines, ("NEMO_SHORT_BURST", str(kib))]
                        if full.short_reuse:
                            kernels[-2].defines = [*kernels[-2].defines, ("NEMO_SHORT_REUSE", "1")]
                        if full.short_burst:
                            kib = full.short_burst[int(k == 32)]
                            if kib:
                                kernels[-2].defines = [*kernels[-2].defines, ("NEMO_SHORT_BURST", str(kib))]
            if full and full.reader_store and k == 32:
                for op in kernels[-2:]:
                    op.defines = [
                        *op.defines,
                        ("NEMO_READER_STORE", str(full.reader_store)),
                        ("NEMO_STORE_ADDRESS", str(16 + int(configure_vc))),
                    ]
            if full and (full.projection_lead & (1 if k == 24 else 2)):
                # On gate workers the reader projects. On latent workers the writer
                # projects. The other RISC runs route selection independently.
                # CB27 holds four 24-tile pieces and each is retired independently.
                # CB28 has at least two output slots, so retaining the current
                # output cannot keep the next K piece from retiring.
                op = kernels[-2 if k == 24 else -1]
                op.defines = [*op.defines, ("NEMO_EARLY_PIECES", "1")]
            if full and (full.tagged_input & (1 if k == 24 else 2)):
                assert rows == 4096 and full.gate_readers == 2 and full.projection_ahead == 4
                # Gate projections run on the weight reader. Latent
                # projections run on the writer. Leave all tilers alone.
                op = kernels[-2 if k == 24 else -1]
                op.defines = [*op.defines, ("NEMO_TAGGED_INPUT", "1")]
            if full and full.gate_readers and k == 24:
                assert full.gate_readers in (1, 2) and full.gate_panels and full.stream_plan
                assert full.projection_ahead == 4 and not Pipeline.assemble_up
                for op in kernels[-2:]:
                    op.defines = [*op.defines, ("NEMO_GATE_READERS", str(full.gate_readers))]
                # The BRISC now runs the streamed router, and the NCRISC
                # needs the same gather configuration as the other writers.
                kernels[-1].defines = [*kernels[-1].defines, ("NEMO_STREAM_PLAN", "1")]
                kernels[-2].defines = [
                    *kernels[-2].defines,
                    ("NEMO_PROJECTION_OFFSET", str(16 + int(configure_vc))),
                    *([("NEMO_PAIRED_SHARED", "1")] if full.paired_shared else []),
                    ("NEMO_PROJECTION_PIECES", "4"),
                    ("NEMO_SHORTCUT_PANELS", "1"),
                    ("NEMO_L1_PROJECTION", "1"),
                    ("NEMO_MOE_WINDOW", str(full.window)),
                ]
                if full.short_split_gate:
                    assert rows == 128 and full.paired_shared == (3 if full.short_twin else 2)
                    assert full.short_panel == 64 or (full.short_hold and full.short_panel == 32)
                    kernels[-2].defines = [*kernels[-2].defines, ("NEMO_SHORT_PANEL", str(full.short_panel))]
        kernels.append(
            kernel(
                "partition_compute.cpp",
                active,
                compute(),
                ct,
                cm if full else [],
                moe=full is not None,
                group_rows=m,
            )
        )
        if full and full.triple_queue:
            assert len(movers) == 1 and layer.dual and split and lane_plan == 3
            for op in kernels[-3:]:
                op.defines = [*op.defines, ("NEMO_TRIPLE_QUEUE", str(full.triple_queue))]
        if full and full.pair_columns & (1 if k == 24 else 2):
            assert len(movers) == 1 and full.gate_readers == 2
            for op in kernels[-3:]:
                op.defines = [*op.defines, ("NEMO_PAIR_COLUMNS", str(1 + (full.projection_overlap & 1)))]
        pack_activation = 2 if full and (full.short_pack or full.local_pack) else Pipeline.pack_activation
        if full and full.group_batch:
            batch = full.group_batch[0 if k == 24 else 1]
            if batch > 1:
                # W1 changes only the release of a finished set of columns.
                # W2 also groups the CB25 tilizer work on all three TRISCs.
                for op in kernels[-2 : -1 if k == 24 else None]:
                    op.defines = [*op.defines, ("NEMO_GROUP_BATCH", str(batch))]
        if k == 24 and pack_activation:
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and m == 32
            assert Pipeline.prompt_activation == 1 and not Pipeline.pairs
            kernels[-1].defines = [*kernels[-1].defines, ("NEMO_PACK_ACT", str(pack_activation))]
            if full and full.short_activation:
                assert rows == 128 and pack_activation == 2 and lane_plan == 3
                if full.weight_noc1:
                    assert len(activation_movers) == len(expected) == len(movers)
                else:
                    assert len(movers) == 1
                for op in [*activation_movers, kernels[-1]]:
                    op.defines = [*op.defines, ("NEMO_ACTIVE_ROWS", str(full.short_activation))]
        if full and full.partial_rows & (1 if k == 24 else 2):
            assert split and len(movers) == 1 and rows == 4096 and pack_activation == 2
            for op in kernels[-2:]:
                op.defines = [*op.defines, ("NEMO_PANEL_DOT", "1"), ("NEMO_DOT_ROWS", "2")]
            if full.partial_rows & 4:
                for op in kernels[-3:-1]:
                    op.defines = [*op.defines, ("NEMO_TOP_FACES", "1")]
        if full and (full.short_dot == 4 or full.short_dot & (1 if k == 24 else 2)):
            assert rows == 128 and lane_plan == 3 and full.short_list == 2
            if full.weight_noc1:
                assert len(activation_movers) == len(expected) == len(movers)
            else:
                assert len(movers) == 1
            assert full.short_lag and full.short_pack and not (full.short_tilize or full.tilize_latent)
            # Mode 1 is the MATH-only ablation. Mode 2 also shortens SrcB reads.
            for op in [*activation_movers, kernels[-1]]:
                op.defines = [*op.defines, ("NEMO_DOT_ROWS", "1" if full.short_dot == 4 else "2")]
        # The separate lane tiler leaves the W2 TRISCs entirely on
        # the fast dual-plane matmul and inline pack-untilize path.
        if k == 32 and lane_plan and (full.tilize_latent or full.short_tilize) and not (full.lane_tilers or cast):
            kernels[-1].defines = [*kernels[-1].defines, ("NEMO_TILIZE_LATENT", "1")]
        if Pipeline.dual_rows & (1 if k == 24 else 2):
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and m == 32
            kernels[-1].defines = [*kernels[-1].defines, ("NEMO_DUAL_ROWS", "1")]
        if layer.dual:
            kernels[-1].defines = [*kernels[-1].defines, ("NEMO_DUAL_EXPERT", "1")]
            if full and full.short_dma:
                kernels[-1].defines = [*kernels[-1].defines, ("NEMO_COMPACT_DMA", str(full.short_dma))]
            if Pipeline.fast_dual:
                kernels[-1].defines = [*kernels[-1].defines, ("NEMO_FAST_DUAL", "1")]
    if full and (full.lane_tilers or cast):
        assert lane_plan == 3 and lanes == len(full.latent_workers) == 3 and lane_size == 40384
        assert rows == 4096 and len(down) == 24 and len(up) == 32
        window, burst = (4, 2) if cast else full.lane_tilers
        common.cores = extra = ranges(full.latent_workers)
        # Four full 32 by 768 BF16 input and output groups. Each producer
        # keeps a private copy of its own lane's order and panel marks.
        cbs.extend([raw(extra, 20, lane_size), raw(extra, 31, 8192)])
        cbs.extend(cb(i, BF16, page, 96) for i in (25, 16))
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for lane, c in enumerate(full.latent_workers):
            rd[c.x][c.y] = [lane, address, latent.buffer_address()]
            targets = coords(mesh, up[lane::4])
            if cast:
                targets = quad_endpoints(targets)
            wr[c.x][c.y] = [lane, *coords(mesh, down[lane::3]), *targets]
        ct = [rows, burst, *ttnn.TensorAccessorArgs(latent).get_compile_time_args()]
        reader = kernel("lane_tiler_read.cpp", extra, ttnn.ReaderConfigDescriptor(), ct, rd, group_rows=m)
        reader.defines = [*reader.defines, *plan_flags, ("NEMO_LANE_REUSE", str(full.lane_reuse))]
        if full.triple_queue:
            reader.defines = [*reader.defines, ("NEMO_TRIPLE_QUEUE", str(full.triple_queue))]
        writer = kernel("lane_tiler_write.cpp", extra, ttnn.WriterConfigDescriptor(), [window], wr)
        if cast:
            writer.defines = [*writer.defines, ("NEMO_GROUP_CAST", str(cast))]
        kernels.extend([reader, writer, kernel("lane_tiler_compute.cpp", extra, compute(), [], [])])
    if readback is not None:
        for cores in (up, down):
            cbs.append(raw(ranges(cores), 29, 32))
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in [1, 2, 5]]
    return kernels, cbs, sems, [ids, latent, *layer.up, *layer.down, out]
