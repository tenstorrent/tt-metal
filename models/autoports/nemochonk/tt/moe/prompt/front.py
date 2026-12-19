# SPDX-License-Identifier: Apache-2.0
"""Projection, routing and rank reduction within the grouped prompt program."""

from functools import lru_cache
from math import ceil
from pathlib import Path

import ttnn

from ... import read_channels
from ...dense import BF16, args, coords, routed_rms
from ...gdp.connection import Port
from ...gdp.prefill_op import cb, compute_config
from ...terminal.head import compute
from .. import ranges
from . import pipeline_cases
from .grouped import Pipeline, expert_parts, group_placement, kernel, placement, raw


def buffers(grid, k, partition=False, l1=False, double_output=False):
    return [
        cb(grid, [i], n, ttnn.float32 if i == 28 and k == 24 else BF16)
        for i, n in ((25, 16 if l1 else 32), (26, 96), (27, 192), (28, 4 if k == 0 or double_output else 2))
        if (not k or i != 27) and not (partition and i == 26)
    ]


@lru_cache(maxsize=8)
def projection_replicas(tilers, readers, gates):
    """Choose one distinct W2 replica per stripe, each serving twelve readers."""
    assert len(tilers) == 16 and len(readers) == 24 and len(set(tilers + readers)) == 40

    # The normal W2 input responses travel toward decreasing x and y on
    # NoC1. Virtual coordinates give a distance estimate. Errors affect
    # performance only, since the same tables drive the write and reads.
    def distance(a, b):
        return ((a >> 16) - (b >> 16)) % 17 + ((a & 65535) - (b & 65535)) % 12

    hops = {s: [distance(s, d) for d in readers] for s in tilers + readers}
    options = []
    for i, source in enumerate(tilers):
        for j, replica in enumerate(readers):
            savings = [a - b for a, b in zip(hops[source], hops[replica])]
            best = sorted(range(24), key=lambda k: (savings[k], hops[source][k]), reverse=True)[:12]
            cost = hops[source][j] - sum(savings[k] for k in best)
            options.append((cost, i, j, best))
    targets = [None] * 16
    routes = [list(tilers) + [0] for _ in readers]
    for _, i, j, best in sorted(options):
        if targets[i] is None and readers[j] not in targets:
            targets[i] = readers[j]
            for k in best:
                routes[k][i] = readers[j]
                routes[k][16] |= 1 << i
    assert None not in targets
    # The optional gate readers use the opposite NoC. Reuse the same
    # replicas and redirect just four responses per stripe there.
    assert len(gates) in (0, 16)
    gate_routes = [list(tilers) + [0] for _ in gates]
    if gates:
        for i, (s, t) in enumerate(zip(tilers, targets)):
            savings = [distance(d, s) - distance(d, t) for d in gates]
            for k in sorted(range(16), key=savings.__getitem__, reverse=True)[:4]:
                gate_routes[k][i] = t
                gate_routes[k][16] |= 1 << i
    return tuple(targets), tuple(map(tuple, routes)), tuple(map(tuple, gate_routes))


class Prompt:
    # Preserve the router and shared wide sums through normalization.
    precise_read = True
    precise_stat = True
    fused_mix = 0
    side_shortcut = False
    projection_ahead = 4
    stage_mix = 4  # overlap expanded and residual transfers at readout
    pipeline_input = None
    profile_stalls = False
    profile_sender = False
    pair_tail = False
    normalize_half = False
    first_norm_rows = 64
    half_credit = False
    expand_rows = None
    pull_rows = 8
    publish_rows = 1
    w2_quarters = False
    gate_panels = True
    planner = None
    local_plans = False
    local_reads = None
    short_reads = None
    medium_reads = None
    medium_by_rows = None
    plane_issue = 0
    expert_channel = None
    lane_bias = 0
    lane_plan = 0
    lane_reuse = 0
    lane_drain = 0
    partial_rows = 0
    peer_reads = ()
    peer_paths = ""
    low_plane = ""
    peer_schedule = ()  # Ready-first stages and tagged read VC shift.
    stream_groups = ()
    gather_window = ()  # Two simultaneous activation gathers in retired projection storage.
    peer_planes = ()  # Independent W1/W2 plane credits on the tagged peer reader.
    triple_queue = 0
    lane_tilers = ()
    gather_ahead = ()
    product_dma = 0  # Bit 0 stream W2 writes, bit 1 cache the latent bank addresses.
    cast_layout = 0
    cast_lag = 0
    residual_stream = 0
    peer_guard = False
    group_batch = ()
    push_w1 = ()
    prefer_lane = 0
    tilize_latent = False
    packed_split = False
    compact_split = False
    shared_prefix = 0
    norm_l1 = 0
    hidden_l1 = False
    hidden_reader = False
    expanded_l1 = False
    combine_gains = False
    norm_prefix = 0
    split_expand = 0
    overlap_scatter = 0
    early_odd = 0
    packet_headers = 0
    local_delivery = False
    front_replica = 0
    front_half = False
    front_gate = False
    front_probe = False
    pair_columns = 0
    projection_overlap = 0
    assist_input = False
    tagged_input = 0
    input_mix = 0
    register_rms = (0, 0)  # shortcut and shared worker schedules
    local_pack = False
    feed = 0
    packed_shared = None
    shared_ahead = 0
    tiled_hidden = False
    early_shared = False
    w1_pieces = None
    split_shared = False
    stage_shared = None
    gate_readers = None
    projection_lead = 0
    steady_projection = 0
    routing = 0
    route_team = 0  # Rows per release on the 72-selector T4096 path.
    selector_schedule = ()  # Q25 mode, simultaneous loads, direct planner copy
    diagonals = 0
    route_rows = None
    share_tiles = False
    paired_shared = None
    overlap_sum = True
    sum_ahead = 0
    peer_fanout = 0  # Bits 0/1 W1/W2 group credits. Bit 2 W2 panel watermarks.
    sum_reader = 0  # 1 fetch products on NCRISC. 2 also overlap successive partial writes.
    sum_triplets = False
    subpanels = False
    half_transport = 0  # Bit 0 releases 64 sums early. Bit 1 normalizes the first 64 arrivals.
    fourth_start = 0
    short_fourth = 0
    slot_reuse = 0
    early_column = False
    dram_reorder = 0
    row_gather = 0
    reader_store = 0
    half_sum = None  # choose the panel length from the physical prompt bucket
    stream_tail = True
    stream_plan = True
    window = 128
    parallel = True
    fast_projection = False
    panel_projection = False
    guard_projection = False
    l1_projection = True

    def __init__(self, layer, b, old, res, out, rows):
        if rows == 8192:
            assert self.local_plans and layer.dual and Pipeline.phases == 2 and Pipeline.fast_dual
            assert self.stream_plan and self.gate_panels and self.projection_ahead == 4
            assert not (self.subpanels or self.early_shared or self.early_column or self.half_credit)
            assert not (self.feed or self.split_shared or self.diagonals or self.row_gather)
            self.route_rows = 448
            self.gate_readers = 2
            self.dram_reorder = self.dram_reorder or 2
        else:
            assert 1 <= rows <= 4096
        if self.medium_by_rows and rows in self.medium_by_rows:
            assert self.medium_reads is None and rows in (1024, 2048)
            self.medium_reads = self.medium_by_rows[rows]
        self.medium = rows in (1024, 2048) and self.medium_reads is not None
        reads = self.local_reads if rows == 4096 else None
        if self.medium:
            schedules = read_channels.medium_schedules()
            assert self.local_plans and self.medium_reads in schedules
            assert layer.dual and Pipeline.phases == 2 and Pipeline.fast_dual and Pipeline.group_rows == 32
            assert Pipeline.prompt_activation == 1 and Pipeline.channel_mode(rows, 32, True) == "one"
            assert self.route_rows is None and not (Pipeline.pack_activation or self.profile_sender)
            reads = schedules[self.medium_reads]
            self.route_rows = 280 if reads.get("front_gate") else 112
        if self.local_plans and (rows in (4096, 8192) or self.medium):
            assert layer.dual and Pipeline.balance == 0
            if reads:
                self.dram_reorder = reads.get("dram_reorder", 0)
                self.lane_bias = reads.get("lane_bias", 0)
                self.expert_channel = reads.get("expert_channel")
            self.lane_plan, self.planner, self.shared_ahead = 3, 4, 1
            self.w2_quarters, self.publish_rows = True, 4
        if self.gate_readers is None:
            self.gate_readers = 2 if 512 <= rows <= 4096 and Pipeline.partition and not Pipeline.assemble_up else 0
        if self.planner is None:
            self.planner = 2 if rows >= 512 else 0
        self.mesh = layer.mesh
        self.layer, self.b, self.rows = layer, b, rows
        if self.route_rows is None:
            self.route_rows = 280 if rows > 2048 else (112 if rows >= 512 else 224)
        self.old, self.res, self.out = old, res, out
        assert old.dtype == res.dtype == out.dtype and res.dtype in (BF16, ttnn.float32)
        self.fp32_residual = res.dtype == ttnn.float32
        assert not self.fp32_residual or b.precise
        # Medium buckets select just the validated combinations by name.
        # Neither the 4096-row controls nor their class overrides opt them in.
        for name in (
            "lane_reuse",
            "lane_drain",
            "partial_rows",
            "route_team",
            "selector_schedule",
            "peer_reads",
            "peer_paths",
            "low_plane",
            "peer_schedule",
            "stream_groups",
            "peer_planes",
            "gather_window",
            "triple_queue",
            "lane_tilers",
            "gather_ahead",
            "product_dma",
            "sum_reader",
            "peer_fanout",
            "cast_layout",
            "cast_lag",
            "residual_stream",
            "half_transport",
            "peer_guard",
            "group_batch",
            "push_w1",
            "prefer_lane",
            "tilize_latent",
            "packed_split",
            "compact_split",
            "plane_issue",
            "shared_prefix",
            "norm_l1",
            "hidden_l1",
            "hidden_reader",
            "expanded_l1",
            "combine_gains",
            "norm_prefix",
            "split_expand",
            "overlap_scatter",
            "early_odd",
            "packet_headers",
            "local_delivery",
            "front_replica",
            "front_half",
            "front_gate",
            "front_probe",
            "pair_columns",
            "projection_overlap",
            "assist_input",
            "tagged_input",
            "input_mix",
            "register_rms",
            "local_pack",
        ):
            if self.medium:
                setattr(self, name, reads.get(name, 0))
            else:
                value = (reads or {}).get(name, getattr(self, name))
                setattr(self, name, value if rows == 4096 else 0)
        groups = placement(self.mesh)
        if self.cast_layout:
            assert self.cast_layout in (1, 2) and rows == 4096 and Pipeline.lanes == 3
            assert not (
                Pipeline.shared_network or Pipeline.move_readers or Pipeline.reader_mode or Pipeline.lane_pairing
            )
            groups = group_placement(groups, self.cast_layout)
        self.up, self.down, self.shared, other = groups
        self.plan = other[0]
        if self.projection_lead:
            assert self.projection_lead in (1, 2, 3) and self.gate_readers == 2
            assert self.projection_ahead == 4 and self.l1_projection and Pipeline.partition
            assert self.stream_plan and self.gate_panels and 512 <= rows <= 4096
        # 16 helpers x 16 rows x 32 KiB, with one fabric barrier per
        # window before a sender may reuse another rank's receive slots.
        self.partitioned = Pipeline.partition and (rows > 512 or (rows >= 128 and bool(Pipeline.small_groups)))
        if self.half_sum is None:
            self.half_sum = (
                self.partitioned
                and rows <= 512
                and Pipeline.small_groups == 32
                and self.overlap_sum
                and self.stream_tail
                and not self.pair_tail
            )
            if self.half_sum:
                self.window = 64
        self.fourth_start = self.fourth_start if rows == 4096 else 0
        self.slot_reuse = self.slot_reuse if rows == 4096 else 0
        self.reader_store = self.reader_store if rows == 4096 else 0
        self.subpanels = bool(self.subpanels and rows > 2048)
        self.panels = rows > 256 or self.partitioned
        self.prefetch = self.projection_ahead == 1 and self.partitioned
        self.helpers = other[1:17] if self.panels else other[1 : 1 + rows]
        assert not self.panels or len(self.helpers) == 16
        self.senders = b.senders[:rows]
        self.h = len(self.helpers)
        self.links = len(self.senders)
        self.gate = [c for i, c in enumerate(self.up) if i % 4 < 2]
        self.l1 = self.l1_projection and self.panels
        self.side = self.side_shortcut and self.l1
        if self.side:
            assert self.precise_read and not self.share_tiles and Pipeline.shared_network < 2
        if self.paired_shared is None:
            self.paired_shared = int(
                self.partitioned
                and self.l1
                and not (self.share_tiles or self.side or Pipeline.shared_network or self.guard_projection)
            )
            # At 128 rows another 16 workers cost more than the first wide pass saves.
            if self.paired_shared and rows >= 512:
                self.paired_shared = 2
        self.short_lag = self.short_pack = False
        self.short_panel = 0
        self.short_gate = False
        self.short_tail = self.short_dma = 0
        self.short_list = self.short_tilize = self.short_faces = 0
        self.short_split_gate = False
        self.route_l1 = False
        self.score_l1 = 0
        self.short_hold = self.live_faces = 0
        self.short_twin = False
        self.short_reuse = False
        self.short_burst = ()
        self.short_eight = False
        self.short_planes = ()
        self.weight_noc1 = ()
        self.peer_masks = ((), ())
        self.short_route = self.short_sparse = self.short_activation = self.short_dot = 0
        if rows == 128 and self.short_reads:
            assert not self.short_fourth and self.paired_shared == 1 and self.stage_mix == 4
            assert layer.dual and Pipeline.small_groups == 32 and Pipeline.fast_dual and Pipeline.phases == 2
            assert self.half_sum and self.window == 64 and self.h == 16 and self.links == 2
            assert self.parallel and self.stream_plan and self.gate_panels and self.projection_ahead == 4
            assert not (Pipeline.balance or Pipeline.pairs or self.feed or self.side or self.split_shared)
            assert not (Pipeline.assemble_up or Pipeline.stages or Pipeline.latent_push or Pipeline.w1_lag)
            assert not (Pipeline.pack_activation or Pipeline.defer_scatter or Pipeline.dual_rows)
            assert Pipeline.prompt_activation == 1 and Pipeline.packed(32) and Pipeline.ahead == 8
            assert set(self.short_reads) <= {
                "plane_issue",
                "lag",
                "pack",
                "planner",
                "parallel_input",
                "panel",
                "gate",
                "channel",
                "tail",
                "dma",
                "lists",
                "tilize",
                "faces",
                "split_gate",
                "route",
                "sparse",
                "active_rows",
                "dot_rows",
                "route_l1",
                "score_l1",
                "hold",
                "live_faces",
                "twin",
                "reuse",
                "burst",
                "eight",
                "planes",
                "high_planes",
                "fast_rank",
                "weight_noc1",
            }
            if "channel" in self.short_reads:
                assert self.expert_channel is None and self.short_reads["channel"] in ("one", "late2")
                self.expert_channel = self.short_reads["channel"]
            self.plane_issue = self.short_reads.get("plane_issue", 0)
            self.short_lag = self.short_reads.get("lag", False)
            self.short_pack = self.short_reads.get("pack", False)
            if self.short_reads.get("planner"):
                self.planner = 4
            self.short_panel = self.short_reads.get("panel", 0)
            self.short_gate = self.short_reads.get("gate", False)
            if self.short_panel or self.short_gate:
                assert self.short_panel in (0, 32, 64) and self.planner == 4 and self.route_rows == 224
                assert self.l1 and self.partitioned and not (self.diagonals or self.gate_readers or self.early_shared)
            if self.short_reads.get("parallel_input"):
                self.paired_shared, self.stage_mix = 2, 6
            self.short_hold = self.short_reads.get("hold", 0)
            self.live_faces = self.short_reads.get("live_faces", 0)
            self.short_twin = self.short_reads.get("twin", False)
            self.short_tail = self.short_reads.get("tail", 0)
            self.short_dma = self.short_reads.get("dma", 0)
            if self.short_tail or self.short_dma:
                assert self.short_tail in (0, 1, 2, 3, 4) and self.short_dma in (0, 1, 2)
                assert self.short_lag and self.short_pack and self.short_gate
                assert self.short_panel == 64 or (self.short_hold and self.short_panel == 32)
                assert self.expert_channel == "late2" and self.plane_issue == 2 and self.paired_shared == 2
                assert self.stage_mix == 6 and self.precise_read and self.precise_stat
                assert not (self.stage_shared or self.sum_ahead or self.sum_triplets or self.pair_tail)
                assert self.publish_rows == 1 and self.pull_rows == 8 and not self.expand_rows
                if self.short_tail >= 2:
                    self.window = 32
                if self.short_tail >= 3:
                    self.packed_shared = True
            self.short_list = self.short_reads.get("lists", 0)
            self.short_tilize = self.short_reads.get("tilize", 0)
            self.short_faces = self.short_reads.get("faces", 0)
            self.short_split_gate = self.short_reads.get("split_gate", False)
            self.short_route = self.short_reads.get("route", 0)
            self.short_sparse = self.short_reads.get("sparse", 0)
            self.short_activation = self.short_reads.get("active_rows", 0)
            self.short_dot = self.short_reads.get("dot_rows", 0)
            self.route_l1 = self.short_reads.get("route_l1", False)
            self.weight_noc1 = self.short_reads.get("weight_noc1", ())
            self.score_l1 = self.short_reads.get("score_l1", 0)
            self.short_reuse = self.short_reads.get("reuse", False)
            self.short_burst = self.short_reads.get("burst", ())
            self.short_eight = self.short_reads.get("eight", False)
            self.short_planes = self.short_reads.get("planes", ())
            self.high_planes = self.short_reads.get("high_planes", 0)
            assert not self.high_planes or (self.short_planes and self.high_planes in (1, 2, 3))
            if self.short_planes:
                up, down, ahead = self.short_planes
                assert 0 <= up <= 255 and 0 <= down <= 255 and ahead in (2, 3, 4)
                assert self.short_route == 5 and self.short_dma == 1 and self.short_list == 2
                assert self.short_panel == 32 and self.short_hold == 3 and self.plane_issue == 2
                assert not self.short_eight
                assert not (self.weight_noc1 or self.short_twin or self.front_replica)
            if self.short_eight or self.short_reads.get("fast_rank"):
                assert self.short_route == 5 and self.short_list == 2 and self.short_tail == 4
                assert self.half_sum and self.overlap_sum and self.short_hold == 3
                assert self.pull_rows == 8 and self.publish_rows == 1 and self.links == 2
                if self.short_eight:
                    self.pull_rows = 4
                if self.short_reads.get("fast_rank"):
                    # Same Q25 scan and division as the exact routing trial.
                    self.routing = 9
            if self.short_reuse or self.short_burst:
                assert self.short_route == 5 and self.short_dma == 1 and self.short_tail == 4
                assert self.short_list == 2 and self.planner == 4 and self.plane_issue == 2
                assert not (self.prefetch or self.slot_reuse or self.lane_reuse or Pipeline.balance)
                if self.short_burst:
                    assert len(self.short_burst) == 2 and all(n in (0, 2, 4, 8, 16) for n in self.short_burst)
            if self.short_hold or self.live_faces or self.short_twin:
                # The low bit retains the latent projection on the 24 W2
                # workers. The other bit uses the eight sum workers' CB1.
                assert self.short_hold in (1, 2, 3) and self.live_faces in (0, 4, 8, 16)
                assert self.short_route == 5 and self.route_l1 and self.short_tail == 4
                assert self.short_sparse == 3 and not (self.short_faces or self.short_tilize)
                assert not self.projection_overlap and not self.sum_ahead and not self.stage_shared
                assert self.short_panel in (32, 64) and self.paired_shared == 2
            if self.score_l1:
                assert self.score_l1 in (1, 2) and self.route_l1 and self.l1
            if self.route_l1 or self.weight_noc1:
                assert self.short_route == 5 and self.short_sparse == 3
                assert self.short_activation == 2 and self.short_dot == 3
                assert not (self.short_tilize or self.short_faces)
                if self.weight_noc1:
                    assert len(self.weight_noc1) == 8 and all(0 <= mask < 64 for mask in self.weight_noc1)
            if self.short_route or self.short_sparse or self.short_activation or self.short_dot:
                assert self.short_dot in (0, 1, 2, 3, 4)
                assert not self.short_dot or not self.short_tilize
                assert self.short_activation in (0, 1, 2)
                assert self.short_list == 2 and self.short_route in (0, 1, 2, 3, 4, 5)
                assert self.short_sparse in (0, 1, 2, 3) and self.short_reads.get("channel") == "late2"
                assert not (self.prefetch or self.share_tiles or self.stage_shared or self.early_shared)
                assert not (self.front_replica or self.front_half or self.front_gate)
                assert not self.short_tilize or self.short_route <= 3
            if self.short_list or self.short_tilize or self.short_faces or self.short_split_gate:
                assert self.short_tail == 4 and self.short_dma == 1 and self.short_lag
                assert self.short_list in (0, 1, 2) and self.short_tilize in (0, 1, 2, 3)
                assert self.short_faces in (0, 1, 2) and not (self.short_faces and self.short_tilize)
                assert not (self.short_tilize or self.short_faces) or self.short_list == 2
                assert not (self.early_column or self.feed or self.tilize_latent or self.reader_store)
                assert not (self.lane_plan or self.dram_reorder or self.row_gather or self.projection_lead)
                assert not (
                    Pipeline.networks or Pipeline.lane_networks or Pipeline.bank_networks or Pipeline.asymmetric
                )
                if self.short_split_gate:
                    # Start with the ordinary short placement. Move just
                    # the two gate readers per bank to the weight RISC.
                    assert not self.gate_readers and self.paired_shared == 2
                    assert self.short_panel == 64 or (self.short_hold and self.short_panel == 32)
                    self.gate_readers = 2
            if self.short_twin:
                # Split the original 128 rows across both sets of helpers
                # for each of the two passes. The shared branch can wait.
                self.paired_shared = 3
        if self.plane_issue:
            assert self.plane_issue in (1, 2, 3) and rows in (128, 4096)
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and Pipeline.packet_tiles == 4
            assert not (self.reader_store or self.row_gather or self.fourth_start)
        if self.expand_rows is None:
            early = self.paired_shared and self.overlap_sum and self.stream_tail and self.parallel
            full_windows = self.medium or rows in (2048, 4096, 8192)
            self.expand_rows = 64 if early and full_windows and self.window == 128 and not self.pair_tail else 0
        if rows == 128 and self.short_fourth:
            assert self.short_fourth in (3, 24, 48, 96) and self.paired_shared == 1
            assert layer.dual and Pipeline.small_groups == 32 and Pipeline.fast_dual and Pipeline.phases == 2
            assert self.half_sum and self.window == 64 and self.h == 16 and self.links == 2
            assert self.parallel and self.stream_plan and self.gate_panels and self.projection_ahead == 4
            assert not (Pipeline.balance or Pipeline.pairs or self.feed or self.side or self.split_shared)
            assert not (Pipeline.assemble_up or Pipeline.stages or Pipeline.latent_push or self.profile_stalls)
            self.fourth_start = self.short_fourth
            self.paired_shared = 2
        self.spares = []
        if self.paired_shared:
            assert self.partitioned and self.l1 and not (self.share_tiles or self.side or Pipeline.shared_network)
            if self.paired_shared in (2, 3):
                if self.paired_shared == 3:
                    assert not (self.stage_mix & 1) and self.parallel
                self.spares = self.shared[1::2]
                assert len(self.spares) == self.h
            self.shared = self.shared[::2]
        # Odd-numbered shared workers can tile W1 while their partners
        # consume the previous panel. CB3 already holds two full rows
        # for the residual combine, so overlap reads during normalization too.
        overlap = (
            (self.medium or rows in (512, 2048, 4096, 8192))
            and self.paired_shared == 2
            and self.stage_mix == 4
            and self.l1
            and not (
                self.feed
                or self.split_shared
                or self.side
                or self.share_tiles
                or self.packed_shared
                or Pipeline.shared_network
            )
        )
        if self.stage_shared is None:
            self.stage_shared = overlap
        if self.pipeline_input is None:
            self.pipeline_input = overlap
        # With two staged columns, free the input in 24-tile chunks
        # and feed W2 directly from the three-row packer. Explicit
        # controls keep the reference schedule available independently.
        pieces = (
            overlap
            and self.stage_shared
            and self.pipeline_input
            and (self.medium or rows in (2048, 4096, 8192))
            and Pipeline.prompt_activation
            and self.packed_shared is None
            and self.w1_pieces is None
        )
        if self.packed_shared is None:
            self.packed_shared = pieces
        if self.w1_pieces is None:
            self.w1_pieces = 4 if pieces else 0
        if self.early_shared == 2:
            # A 24-row stride leaves exactly 16 rows in the final round.
            assert rows == 4096 and self.h == 16
        if self.early_shared:
            assert rows in (2048, 4096) and self.stage_shared and self.packed_shared and not self.side
            assert self.paired_shared == 2 and not self.split_shared and self.pipeline_input
            assert self.l1 and self.precise_read and self.precise_stat and not self.fused_mix
        if self.shared_ahead:
            assert self.shared_ahead in (1, 2, 3) and self.packed_shared and self.stage_shared and not self.split_shared
        if self.compact_split:
            assert self.packed_split
        if self.local_pack:
            assert self.compact_split and self.norm_l1 == 24 and not Pipeline.pack_activation
        if self.hidden_l1:
            assert self.compact_split and self.norm_l1 == 24 and not self.shared_prefix
            assert not (self.normalize_half or self.half_credit or self.steady_projection)
        if self.hidden_reader:
            assert self.hidden_l1
        if self.expanded_l1 or self.combine_gains:
            assert self.hidden_l1 and self.lane_reuse and self.parallel and self.precise_read
            assert self.overlap_sum and self.stream_tail and self.expand_rows == 64
        if self.norm_prefix:
            assert self.norm_prefix in (32, 64) and self.expanded_l1 and self.norm_l1 == 24
            assert self.shared_ahead == 1 and not (self.normalize_half or self.pair_tail)
        if self.overlap_scatter:
            assert self.overlap_scatter in (1, 2) and self.tilize_latent and self.lane_reuse
            assert self.lane_plan == 3 and self.expanded_l1 and not (Pipeline.defer_scatter or self.reader_store)
        if self.residual_stream:
            assert self.residual_stream in (1, 2) and rows == 4096 and self.h == 16
            assert self.paired_shared == 2 and self.spares and self.expanded_l1 and self.norm_l1
            assert self.stage_mix == 4 and self.window == 128 and self.pipeline_input
            assert self.precise_read and self.precise_stat and self.overlap_sum
            assert not (self.early_shared or self.assist_input or self.pair_tail or self.feed)
        if self.early_odd:
            assert self.early_odd in (8, 16, 28) and self.expanded_l1 and self.window == 128 and self.publish_rows == 4
            assert self.h == 16 and self.links == 2 and not (self.half_credit or self.pair_tail or self.subpanels)
        if self.half_transport:
            assert self.half_transport in (1, 2, 3) and self.lane_reuse == 96 and self.expanded_l1
            assert self.hidden_reader and self.w2_quarters and self.stream_tail and self.overlap_sum
            assert self.h == 16 and self.links == 2 and self.window == 128 and self.expand_rows == 64
            assert self.publish_rows == 4 and self.pull_rows == 8 and self.norm_prefix in (32, 64)
            assert not (self.half_sum or self.subpanels or self.half_credit or self.pair_tail)
            assert not (self.sum_ahead or self.local_delivery or self.normalize_half or self.assist_input)
            if self.half_transport & 2:
                assert self.norm_prefix == 64
        if self.split_expand:
            assert self.split_expand in (1, 2) and self.expanded_l1 and self.hidden_reader
            assert self.compact_split and self.norm_l1 == 24 and self.norm_prefix in (0, 64)
            assert self.shared_ahead == 1 and self.h == len(self.spares) == 16
            assert not (self.pair_tail or self.normalize_half or self.early_shared or self.guard_projection)
        if self.register_rms and any(self.register_rms):
            assert len(self.register_rms) == 2 and all(x in (0, 1, 2) for x in self.register_rms)
            assert self.hidden_l1 and self.precise_read and self.precise_stat and self.packed_split
            assert not (self.fused_mix or self.input_mix or self.early_shared)
        if self.tagged_input or self.input_mix:
            assert self.tagged_input in (0, 1, 2, 3) and self.input_mix in (0, 2, 3, 4)
            assert self.hidden_l1 and self.lane_reuse and self.gate_readers == 2
            assert self.partitioned and self.l1 and self.precise_read and self.precise_stat
            assert not (self.projection_lead or self.prefetch or self.plane_issue or self.fused_mix)
        if self.assist_input:
            assert self.paired_shared == 2 and self.hidden_l1 and self.hidden_reader and self.stage_shared
            assert self.compact_split and self.norm_l1 == 24 and self.norm_prefix == 32 and self.w1_pieces == 4
            assert self.precise_read and self.precise_stat and self.input_mix in (0, 2) and self.pipeline_input
            assert self.h == 16 and self.links == 2 and self.window == 128 and self.stage_mix == 4
            assert not (self.early_shared or self.side or self.split_expand or any(self.register_rms) or self.fused_mix)
        if self.projection_overlap:
            assert self.projection_overlap in (1, 2, 3) and self.hidden_l1 and self.hidden_reader
            assert self.w1_pieces == 4 and self.lane_reuse and self.compact_split
            if self.projection_overlap & 1:
                assert self.pair_columns == 3
        if self.pair_columns:
            assert self.pair_columns in (1, 2, 3) and layer.dual and self.tilize_latent
            assert self.projection_ahead == 4 and not self.steady_projection
            assert not (self.push_w1 or self.front_replica or Pipeline.assemble_up or self.reader_store)
            assert not (self.row_gather or self.short_tilize or self.slot_reuse or self.share_tiles)
        if (
            self.front_replica
            or self.front_half
            or self.front_gate
            or self.front_probe
            or self.pair_columns
            or self.assist_input
        ):
            assert self.front_replica in (0, 1, 2)
            assert (self.medium or rows == 4096) and self.expanded_l1 and self.hidden_reader and self.tilize_latent
            assert self.packed_split and self.lane_reuse and self.gate_readers == 2
            assert self.l1 and self.gate_panels and self.stream_plan
            assert self.route_rows == (112 if self.medium and not self.front_gate else 280)
            assert not (self.projection_lead or self.prefetch or self.tagged_input or self.short_panel)
            assert not (self.early_column or self.feed or self.diagonals or self.subpanels)
            assert not (Pipeline.networks or Pipeline.lane_networks or Pipeline.bank_networks or Pipeline.asymmetric)
        if self.prefer_lane:
            assert self.prefer_lane in (2, 4, 8) and self.lane_reuse and not self.lane_bias
        if self.shared_prefix or self.norm_l1:
            assert self.compact_split and self.window == 128 and self.stage_mix == 4
            assert self.shared_prefix in (0, 512, 1024, 1536, 2048) and self.norm_l1 in (0, 24, 32)
            assert not (self.steady_projection & 2 or self.diagonals or self.pair_tail or self.share_tiles)
        if self.lane_drain:
            assert self.lane_drain in (4, 5, 6) and self.prefer_lane == 4 and self.lane_reuse == 96
        if self.low_plane:
            assert self.low_plane in pipeline_cases.LOW_PLANES
            assert rows == 4096 and self.peer_reads == (3, 3, 2) and self.expert_channel == "late2"
            assert self.lane_reuse == 96 and self.prefer_lane == 4 and self.half_transport == 3
            assert self.front_gate and self.local_plans and self.packed_split
            assert self.front_replica == 1 or self.pair_columns == 3
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and Pipeline.packet_tiles == 4
            assert not (self.partial_rows or self.lane_tilers or self.cast_layout or self.fourth_start)
            assert not (self.peer_guard or self.peer_schedule or self.peer_paths or self.weight_noc1)
            assert not (self.stream_groups or self.group_batch or self.triple_queue or self.push_w1 or self.short_reads)
            assert not (self.reader_store or self.overlap_scatter or self.assist_input or self.plane_issue)
            ports, up_masks, down_masks = pipeline_cases.LOW_PLANES[self.low_plane]
            assert len(ports) == 8 and all(0 <= mask < 64 for mask in ports)
            self.low_masks = tuple(
                sum(((bits >> shift) & 7) << (3 * bank) for bank, bits in enumerate(ports)) for shift in (0, 3)
            )
            self.peer_masks = up_masks, down_masks
        if self.peer_paths:
            assert self.peer_paths in pipeline_cases.PEER_PATHS
            assert rows == 4096 and self.peer_reads == (3, 3, 2) and self.expert_channel == "late2"
            assert self.lane_reuse == 96 and self.prefer_lane == 4 and self.half_transport == 3
            assert self.front_replica == 1 and self.front_gate and not self.pair_columns
            assert not (self.partial_rows or self.lane_tilers or self.cast_layout)
            assert not (self.peer_guard or self.peer_schedule)
            assert not (self.stream_groups or self.group_batch or self.triple_queue or self.push_w1 or self.short_reads)
            assert not (self.reader_store or self.overlap_scatter or self.assist_input or self.projection_overlap)
            ports, up_masks, down_masks = pipeline_cases.PEER_PATHS[self.peer_paths]
            if ports:
                assert len(ports) == 8 and all(0 <= mask < 64 for mask in ports)
            self.weight_noc1 = ports
            self.peer_masks = up_masks, down_masks
        if self.peer_schedule:
            assert len(self.peer_schedule) == 2
            assert rows == 4096 and self.lane_reuse == 96 and self.peer_reads == (3, 3, 2)
            assert self.half_transport == 3 and self.prefer_lane == 4 and self.expert_channel == "late2"
            assert not (self.partial_rows or self.lane_tilers or self.cast_layout or self.peer_guard)
            assert not (self.stream_groups or self.triple_queue or self.group_batch or self.push_w1)
            stages, shift = self.peer_schedule
            assert stages in (0, 1, 2, 3, 7) and shift in (0, 1, 2, 3) and (stages or shift)
        if self.route_team:
            assert self.route_team in (216, 288) and rows == 4096 and self.local_plans
            assert self.h == 16 and self.packed_split and self.overlap_sum and self.expanded_l1 and self.stream_tail
            assert self.pair_columns == 3 and self.front_gate and self.half_transport == 3 and self.gate_readers == 2
            assert self.peer_reads == (3, 3, 2) and self.prefer_lane == 4 and self.lane_reuse == 96
            assert not (self.cast_layout or self.assist_input or self.residual_stream or self.fourth_start)
            assert not self.selector_schedule or self.selector_schedule in ((9, 1, 0), (13, 1, 0))
        if self.selector_schedule:
            assert rows == 4096 and not self.routing and len(self.selector_schedule) == 3
            mode, loads, direct = self.selector_schedule
            assert mode in (9, 13) and loads in (1, 4) and direct in (0, 1)
            assert loads == 1 or mode == 9
            assert self.front_gate and self.half_transport == 3 and self.peer_reads == (3, 3, 2)
            assert self.lane_plan == 3 and self.prefer_lane == 4 and self.lane_reuse == 96 and self.planner == 4
            assert not (self.cast_layout or self.assist_input or self.score_l1 or self.route_l1)
            self.routing = mode
        if self.partial_rows:
            # Bits 0 and 1 select W1 and W2. Bit 2 narrows peer transfers too.
            assert self.partial_rows in (1, 2, 3, 5, 6, 7) and rows == 4096
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and Pipeline.prompt_activation == 1
            assert self.peer_reads == (3, 3, 2) and self.lane_reuse == 96 and self.prefer_lane == 4
            assert self.local_pack or Pipeline.pack_activation == 2
            assert not (Pipeline.block or Pipeline.dual_rows or self.group_batch or self.triple_queue)
            assert not (self.stream_groups or self.overlap_scatter or self.cast_layout or self.peer_guard)
            # Inline W2 tilization resets the UNPACK and MATH geometry.
            assert not (self.partial_rows & 2) or self.lane_tilers == (16, 1)
        if self.peer_guard:
            assert self.peer_reads
        if self.peer_reads:
            up, down, fence = self.peer_reads
            assert up in (0, 2, 3, 4) and down in (0, 2, 3, 4) and up + down and fence in (1, 2)
        if self.peer_planes or self.gather_window:
            assert rows == 4096 and self.local_plans and self.selector_schedule == (9, 4, 1)
            assert self.peer_reads == (3, 3, 2) and self.expert_channel == "late2" and self.pair_columns == 3
            assert self.tilize_latent and self.dram_reorder == 3 and self.front_half and self.gate_readers == 2
            assert not (self.stream_groups or self.triple_queue or self.group_batch or self.push_w1 or self.plane_issue)
            assert not (self.peer_paths or self.peer_guard or self.peer_schedule or self.low_plane or self.lane_tilers)
            assert not (self.partial_rows or self.fourth_start or self.reader_store or self.overlap_scatter)
            assert not (self.gather_ahead or self.row_gather or self.weight_noc1 or self.short_dma or self.cast_layout)
            assert not (Pipeline.async_notify or Pipeline.read_mode or Pipeline.w1_lag or Pipeline.defer_scatter)
        if self.gather_window:
            # 1 expands CB0 only. 2 overlaps peer reads. 3 also reads
            # the next W2 latent in the matching transaction.
            assert self.gather_window in ((1, 1), (2, 0), (0, 3), (2, 2), (2, 3))
            assert not (self.front_replica or self.prefetch or self.share_tiles or self.fourth_start)
            assert not (self.peer_fanout or self.product_dma or self.sum_reader or self.route_team)
            assert not (self.projection_overlap or self.tagged_input or self.lane_drain)
            assert not self.peer_planes or (self.gather_window == (2, 3) and self.peer_planes == (1, 1))
            assert self.early_odd == 16 and layer.dual and Pipeline.fast_dual and Pipeline.phases == 2
        if self.peer_planes:
            assert self.peer_planes in ((1, 1), (2, 2), (3, 3), (4, 4), (3, 0), (0, 3))
        if self.triple_queue:
            assert self.triple_queue in (1, 2, 3) and self.lane_reuse == 96
            assert self.peer_reads and self.peer_reads[2] == 2 and min(self.peer_reads[:2]) > 0
            assert self.front_replica == 1 and self.front_half and self.expanded_l1 and self.tilize_latent
            assert not (self.stream_groups or self.group_batch or self.push_w1 or self.lane_drain)
            assert not (self.reader_store or self.overlap_scatter or self.short_dma or self.pair_columns)
            assert not (Pipeline.async_notify or Pipeline.read_mode)
        if self.peer_fanout:
            assert self.peer_fanout in (1, 2, 3, 7) and rows == 4096 and self.local_plans
            assert self.half_transport == 3 and self.tilize_latent and self.dram_reorder == 3
            assert self.front_gate and self.front_half and self.lane_reuse == 96 and self.prefer_lane == 4
            assert self.peer_reads == (3, 3, 2) and self.expert_channel == "late2"
            assert not (self.partial_rows or self.lane_tilers or self.fourth_start or self.reader_store)
            assert not (self.stream_groups or self.triple_queue or self.push_w1 or self.overlap_scatter)
            assert not (self.peer_paths or self.group_batch or self.cast_layout or self.row_gather)
            assert not (self.peer_schedule or self.peer_guard or self.weight_noc1)
            assert not (Pipeline.async_notify or Pipeline.read_mode or Pipeline.w1_lag or Pipeline.defer_scatter)
        if self.sum_reader:
            assert self.sum_reader in (1, 2) and rows == 4096 and self.local_plans
            assert self.half_transport == 3 and self.tilize_latent and self.dram_reorder == 3
            assert self.front_gate and self.front_half and self.lane_reuse == 96 and self.prefer_lane == 4
            assert self.peer_reads == (3, 3, 2) and self.expert_channel == "late2"
            assert self.gate_readers == 2 and self.overlap_sum and self.stream_tail
            assert not (self.sum_ahead or self.sum_triplets or self.fourth_start or self.reader_store)
            assert not (self.partial_rows or self.lane_tilers or self.group_batch or self.row_gather)
            assert not (self.stream_groups or self.triple_queue or self.push_w1 or self.overlap_scatter)
            assert not (self.peer_paths or self.peer_schedule or self.peer_guard or self.cast_layout)
        if self.product_dma:
            assert self.product_dma in (1, 2, 3) and rows == 4096 and self.local_plans
            assert self.half_transport == 3 and self.tilize_latent and self.dram_reorder == 3
            assert self.front_gate and self.front_half and self.lane_reuse == 96 and self.prefer_lane == 4
            assert self.peer_reads == (3, 3, 2) and self.expert_channel == "late2"
            assert not (self.partial_rows or self.lane_tilers or self.fourth_start or self.reader_store)
            assert not (self.stream_groups or self.triple_queue or self.push_w1 or self.overlap_scatter)
            assert not (self.peer_paths or self.group_batch or self.cast_layout or self.row_gather)
            assert not (self.peer_schedule or self.peer_guard)
            assert not (Pipeline.async_notify or Pipeline.read_mode or Pipeline.w1_lag or Pipeline.defer_scatter)
        if self.gather_ahead:
            assert rows == 4096 and self.local_plans and self.tilize_latent and self.half_transport == 3
            assert self.prefer_lane == 4 and self.lane_reuse == 96 and self.peer_reads == (3, 3, 2)
            assert self.front_gate and self.front_half and self.expert_channel == "late2"
            assert not (self.peer_paths or self.peer_guard or self.peer_schedule or self.partial_rows)
            assert not (self.fourth_start or self.reader_store or self.lane_tilers or self.overlap_scatter)
            assert not (self.stream_groups or self.group_batch or self.triple_queue or self.push_w1)
            assert not (Pipeline.async_notify or Pipeline.read_mode or Pipeline.w1_lag or Pipeline.defer_scatter)
            up, down = self.gather_ahead
            assert up in (0, 1, 2) and down in (0, 1, 2, 4, 5, 6) and (up or down)
        if self.stream_groups:
            assert self.peer_reads and self.peer_reads[2] == 2 and min(self.peer_reads[:2]) > 0
            assert self.lane_reuse == 96 and not (self.group_batch or self.push_w1 or self.overlap_scatter)
            assert not (self.reader_store or Pipeline.async_notify or Pipeline.read_mode)
            up, down, scatter = self.stream_groups
            assert up in (0, 1, 2) and down in (0, 1, 2) and scatter in (0, 1, 2)
            assert up or down or scatter
        self.latent_workers = []
        if self.cast_layout or self.cast_lag:
            assert self.cast_layout and self.cast_lag in (0, 1, 2)
            assert self.pair_columns == 3 and self.front_half and self.front_gate and self.input_mix == 2
            assert self.lane_reuse == 96 and self.prefer_lane == 4 and self.expanded_l1 and self.gate_readers == 2
            assert self.stream_plan and self.window == 128 and self.hidden_reader and self.tilize_latent
            assert not (self.lane_tilers or self.lane_drain or self.triple_queue or self.group_batch)
            assert not (self.stream_groups or self.overlap_scatter or self.weight_noc1 or self.assist_input)
            assert not (Pipeline.async_notify or Pipeline.read_mode or Pipeline.w1_lag or Pipeline.defer_scatter)
            assert not (self.front_replica or self.push_w1 or self.projection_overlap or self.tagged_input)
            assert self.expert_channel == "late2" and self.peer_reads == (() if self.cast_lag else (3, 3, 2))
            if self.cast_lag:
                self.latent_workers = other[17:20]
                active = self.up + self.down + self.shared + self.helpers + self.spares + self.senders + [self.plan]
                assert len(active) == 107 and len({(c.x, c.y) for c in active + self.latent_workers}) == 110
        if self.lane_tilers:
            window, burst = self.lane_tilers
            assert window in (8, 16, 24) and burst in (1, 2)
            assert self.peer_reads and self.peer_reads[2] == 2 and min(self.peer_reads[:2]) > 0
            assert self.lane_reuse == 96 and not (self.overlap_scatter or self.lane_drain)
            assert not (self.push_w1 or self.reader_store or Pipeline.async_notify or Pipeline.read_mode)
            assert not self.group_batch or self.group_batch[1] == 1
            # Three unassigned workers on the 11 x 10 QB2 grid. Do not
            # change placement of the 56 projection or 32 shared workers.
            self.latent_workers = other[17:20]
            active = self.up + self.down + self.shared + self.helpers + self.spares + self.senders + [self.plan]
            assert len(active) == 107 and len({(c.x, c.y) for c in active + self.latent_workers}) == 110
        if self.group_batch:
            up, down = self.group_batch
            assert up in (1, 2, 4) and down in (1, 2, 4) and max(up, down) > 1
        if self.push_w1:
            flight, lag, defer = self.push_w1
            assert flight in (0, 1, 2) and lag in (1, 2) and defer in (0, 1)
            assert flight or (lag == 2 and not defer)
            assert self.lane_reuse == 96 and not (self.peer_reads or self.group_batch or self.overlap_scatter)
            assert not (self.front_replica or self.front_probe or self.front_gate or self.front_half)
            assert not (self.tagged_input or self.input_mix)
            assert not (self.projection_lead or Pipeline.async_notify)
        if self.peer_reads or self.group_batch or self.push_w1 or self.cast_lag:
            assert (self.medium or rows == 4096) and self.tilize_latent and self.lane_reuse and self.gate_readers == 2
            assert self.partitioned and self.l1 and self.prefer_lane == 4 and self.expanded_l1
            assert not (self.plane_issue or self.row_gather or self.feed or self.prefetch or self.early_column)
            assert not (Pipeline.networks or Pipeline.lane_networks or Pipeline.bank_networks or Pipeline.asymmetric)
            assert not (Pipeline.defer_scatter or Pipeline.w1_lag or Pipeline.stages)
        if self.lane_reuse or self.tilize_latent or self.packed_split:
            assert (self.medium or rows == 4096) and self.local_plans and self.lane_plan == 3 and self.planner == 4
            assert layer.dual and Pipeline.fast_dual and Pipeline.phases == 2 and Pipeline.balance == 0
            assert self.dram_reorder == 3 and self.lane_reuse in (0, 64, 96, 128)
            assert Pipeline.ahead == 8 and Pipeline.packed(32) and Pipeline.prompt_activation == 1
            assert not (Pipeline.pairs or Pipeline.latent_push or Pipeline.assemble_up or Pipeline.dual_rows)
            assert self.stream_tail and self.overlap_sum and self.packed_shared and self.w1_pieces == 4
            assert self.pipeline_input and self.stage_shared and self.paired_shared == 2 and self.shared_ahead == 1
            assert self.w2_quarters and self.expand_rows == 64 and self.h == 16 and self.links == 2
            assert self.precise_read and self.precise_stat and self.projection_ahead == 4
            assert not (self.tiled_hidden or self.early_shared or self.fused_mix or self.guard_projection)
            assert not (self.split_shared or self.slot_reuse or self.fourth_start or self.reader_store)
        if self.packed_shared:
            assert self.l1 and self.paired_shared and not self.share_tiles and not Pipeline.shared_network
        if self.split_shared == 2:
            # At the end of staging, both CB25 and CB27 must be back at
            # offset zero for the second shared projection.
            assert rows in (512, 2048, 4096) and self.stream_tail and self.overlap_sum
            assert self.stage_mix == 4 and not self.packed_shared and not self.pair_tail
            self.stage_shared = True
            self.pipeline_input = True
        if self.split_shared:
            assert 512 <= rows <= 4096 and self.partitioned and self.paired_shared == 2
            assert not (
                self.feed
                or self.share_tiles
                or self.stage_mix & 1
                or (self.stage_shared and self.split_shared != 2)
                or self.side
            )
            assert not Pipeline.shared_network and self.l1 and len(self.spares) == self.h == 16
        if self.stage_shared:
            assert (512 <= rows <= 4096 or rows == 8192) and self.partitioned and self.paired_shared == 2
            assert not (self.feed or self.share_tiles or self.stage_mix & 1)
            assert not Pipeline.shared_network and self.l1 and len(self.spares) == 16
        if self.feed:
            assert 512 <= rows <= 4096 and self.partitioned and self.paired_shared == 2
            assert self.feed in (2, 3, 4) and (self.feed < 4 or rows <= 2048)
            assert Pipeline.lanes == 3 and not (Pipeline.networks or Pipeline.lane_networks)
            assert Pipeline.group_rows == Pipeline.small_groups == 32 and self.overlap_sum
            assert not (Pipeline.assemble_up or Pipeline.pairs or Pipeline.latent_push or Pipeline.w1_lag)
            assert not (Pipeline.stages or self.prefetch or Pipeline.async_notify)
        self.tilers = [c for i, c in enumerate(self.up) if i % 4 >= 2]
        if self.front_replica:
            self.replica_targets, self.replica_routes, self.gate_routes = projection_replicas(
                tuple(coords(self.mesh, self.tilers)),
                tuple(coords(self.mesh, self.down)),
                tuple(coords(self.mesh, self.gate)) if self.front_replica == 2 else (),
            )
        if self.split_expand:
            assert self.l1 and self.stage_shared and len(self.tilers) == 16
        names = (
            "x",
            "shortcut",
            "scores",
            "selected",
            "latent",
            "products",
            "hidden",
            "partial",
            "normed",
            "routed",
            "update",
        )
        widths = (3072, 3072, 1024, 64, 768, 1024, 1024, 4096, 1024, 3072, 3072)
        self.mem = {
            n: b.scratch("moe/" + n, rows, w, pages=10 if n == "products" else 1) for n, w in zip(names, widths)
        }
        self.xy = coords(self.mesh, self.helpers + self.senders + self.shared)

    def io_args(self, slot, k):
        v = self.mem
        buf = (
            [v["x"], v["hidden"], v["partial"], v["normed"], v["routed"]]
            if not k
            else [v["shortcut"], v["scores" if k == 24 else "latent"]]
        )
        rt = [*[t.buffer_address() for t in buf], *[0] * (5 - len(buf)), *self.xy]
        if k and self.l1:
            # The first 56 entries still name the expert workers, in the
            # order used for panel release and tiler acknowledgement.
            rt.extend(coords(self.mesh, self.tilers + self.gate + self.down))
            if self.short_route and k == 24:
                assert len(self.spares) == 16 and len(self.tilers + self.gate + self.down) == 56
                rt.extend(coords(self.mesh, self.spares))
            if self.cast_lag and k == 24:
                # The fourth W1 lane computes sums and ignores the extra argument.
                assert len(rt) == 95
                lane = slot % 4
                rt.extend(coords(self.mesh, [self.latent_workers[lane if lane < 3 else 0]]))
            if self.lane_tilers and k == 32:
                assert len(rt) == 95
                rt.extend(coords(self.mesh, [self.latent_workers[slot % 3]]))
            if self.fourth_start and k == 32:
                rt.extend(coords(self.mesh, self.spares[8:]))
            if self.feed and k == 24:
                rt.extend(coords(self.mesh, self.spares[:12]))
        if not k and (self.stage_shared or self.split_shared):
            rt.extend(coords(self.mesh, self.spares))
        return rt

    def shared_kernels(self, down=False):
        workers = self.spares if down else self.shared
        assist = self.assist_input and not down
        side = self.side or down or self.early_shared or assist
        grid = ranges(workers)
        rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(workers):
            rd[c.x][c.y] = [
                *divmod(i * (2 if self.paired_shared else 1), 4),
                *[0] * 8,
                self.layer.dense[0].buffer_address(),
                *(coords(self.mesh, self.shared) if down and self.hidden_reader else []),
            ]
            wr[c.x][c.y] = [i, *[0] * 35, *self.io_args(i, 0)]
            if side:
                router = self.layer.router
                # Eight of these 16 workers consume the post-mixer readout
                # instead of the shortcut before joining the shared MLP.
                post = (assist or self.early_shared == 2) and i >= 8
                wr[c.x][c.y] = [
                    i,
                    *[0] * 35,
                    *self.io_args(i, 0),
                    (self.res if post else self.old).buffer_address(),
                    (self.layer.wide.gamma if post else router.gamma).buffer_address(),
                    self.mem["x" if post else "shortcut"].buffer_address(),
                    *coords(self.mesh, self.tilers),
                ]
                if self.assist_input:
                    # 4096 = 170 * 24 + 16. W2 supplies the lower
                    # 16 residues, W1 the upper eight for each mix.
                    count = self.rows // 24 + int(down)
                elif self.early_shared == 2:
                    count = self.rows // 24
                else:
                    count = ceil((self.rows - i) / (len(workers) * (2 if self.early_shared else 1)))
                cm[c.x][c.y] = [1, *(self.layer.wide.scalars[:3] if post else router.scalars), count]
            else:
                cm[c.x][c.y] = [1]
        ct = [0, 0, self.rows, self.h, self.links, *ttnn.TensorAccessorArgs(self.res).get_compile_time_args()]
        exact = [7, 8, 11] if self.precise_stat else [7, 11]
        if self.fp32_residual:
            exact.append(3)
        config = compute_config(exact) if side else compute()
        register = self.register_rms[0] if side and self.register_rms else 0
        if register == 2:
            config.dst_full_sync_en = True
        ks = [
            kernel("shared_reader.cpp", grid, ttnn.ReaderConfigDescriptor(), ct, rd),
            kernel("shared_io.cpp", grid, ttnn.WriterConfigDescriptor(), ct, wr),
            kernel(
                "shared_compute.cpp",
                grid,
                config,
                ct,
                cm,
            ),
        ]
        # W1 ends after 2 * ceil(rows / 32) single-tile writes. Its
        # pointer need not be aligned for three-tile W2 transactions.
        triplets = [cb(grid, [30], 6, BF16)] if self.packed_shared else []
        if self.w1_pieces and not down:
            assert self.w1_pieces in (1, 2, 4) and self.stage_shared
            assert Pipeline.prompt_activation and self.paired_shared == 2
            for k in ks:
                k.defines = [*k.defines, ("NEMO_W1_PIECES", str(self.w1_pieces))]
        if self.early_shared or assist:
            for k in ks:
                k.defines = [*k.defines, ("NEMO_SIDE_SHORTCUT", "1")]
        if self.tiled_hidden:
            assert self.packed_shared and self.stage_shared and self.w1_pieces
            assert not (self.split_shared or side or self.share_tiles)
            for k in ks[1:]:
                k.defines = [*k.defines, ("NEMO_TILED_HIDDEN", "1")]
        if self.shared_ahead:
            writer = ks[1]
            writer.defines = [*writer.defines, ("NEMO_SHARED_AHEAD", str(self.shared_ahead))]
        if self.packed_shared:
            for k in ks:
                k.defines = [*k.defines, ("NEMO_PACK_SHARED", "1")]
        if self.split_shared or self.packed_split:
            for k in ks:
                k.defines = [*k.defines, ("NEMO_SPLIT_SHARED", "2" if down else "1")]
                if down:
                    k.defines = [*k.defines, ("NEMO_SIDE_SHORTCUT", "1")]
        if self.hidden_l1:
            for k in ks[1:]:
                k.defines = [*k.defines, ("NEMO_HIDDEN_L1", "1")]
            if down and self.hidden_reader:
                ks[0].defines = [*ks[0].defines, ("NEMO_HIDDEN_L1", "1")]
                for k in ks[:2]:
                    k.defines = [*k.defines, ("NEMO_HIDDEN_READER", "1")]
        if side:
            fp32 = (7, 8, 9, 11)
            if self.fp32_residual:
                fp32 += (3,)
                for k in ks[1:]:
                    k.defines = [*k.defines, ("NEMO_FP32_IN", "1")]
            ks[2].defines = [*ks[2].defines, ("EXACT_MIX", "1")]
            if register:
                assert down
                ks[2].defines = [*ks[2].defines, ("NEMO_REGISTER_RMS", str(register))]
            if self.input_mix in (2, 3):
                # Both shared teams keep the selected scales at 1..3.
                assert down or assist
                ks[2].defines = [*ks[2].defines, ("NEMO_FUSED_MIX", "2")]
            if getattr(self.layer.wide, "scalar_mode", None) in ("prompt", "both"):
                ks[2].defines = [*ks[2].defines, ("NEMO_RMS_SCALE", "1")]
            # CBs 25–28 hold the shared expert projection. CBs 3–11
            # implement the same precise shortcut read as on the helpers.
            staged = self.split_shared == 2 or self.packed_split
            sizes = ((3, 18 if staged else 9), (5, 3), (6, 1), (7, 3), (8, 1), (9, 1), (10, 3), (11, 3))
            if assist:
                # Two 24-page K pieces suffice for W1. The normalized
                # expansion uses the same 24-page stride on this path.
                # Keep all scratch for the extra input mixes disjoint.
                projection = [cb(grid, [i], n, BF16) for i, n in ((25, 32), (26, 192), (27, 48), (28, 24))]
                return ks, [
                    *projection,
                    *triplets,
                    *[cb(grid, [i], n, ttnn.float32 if i in fp32 else BF16) for i, n in sizes],
                ]
            if self.compact_split:
                # The last shortcut read retires CB11 before the tiler starts.
                # Shared W2 writes CB30 only after the shortcut has drained.
                assert down and staged and sizes[-1] == (11, 3)
                sizes = sizes[:-1]
                triplets = [
                    ttnn.CBDescriptor(
                        total_size=12288,
                        core_ranges=grid,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=11, data_format=ttnn.float32, page_size=4096),
                            ttnn.CBFormatDescriptor(buffer_index=30, data_format=BF16, page_size=2048),
                        ],
                    )
                ]
            if self.fp32_residual:
                # As on the GDP helpers, the FP32 square is consumed
                # before packing the reciprocal. Both wrap every row.
                triplets.append(cb(grid, [8, 9], 1, ttnn.float32))
                sizes = [(i, n) for i, n in sizes if i not in (8, 9)]
            if self.hidden_l1:
                # The tiler and W2 run concurrently. CB24 keeps two
                # 128-row input stripes, CB27 two 32-row W2 operands.
                # Their pages must be disjoint. Only the tiler uses CB25.
                # Input staging retires before expansion. Use separate CB
                # cursors because the producer and consumer swap roles.
                staging = [24, 31] if self.split_expand else [24]
                sizes_projection = (([25], 16), ([26], 192), (staging, 48), ([27], 64), ([28], 4))
                projection = [cb(grid, ids, n, BF16) for ids, n in sizes_projection]
            elif down or self.early_shared:
                # BRISC retires CB24, unpack retires CB27 after staging.
                projection = [
                    cb(grid, [25], 32, BF16),
                    cb(grid, [26], 192, BF16),
                    cb(grid, [24, 27] if staged else [27], 96 if staged or self.early_shared else 32, BF16),
                    cb(grid, [28], 4, BF16),
                ]
            else:
                projection = buffers(grid, 0)
            return ks, [
                *projection,
                *triplets,
                *[cb(grid, [i], n, ttnn.float32 if i in fp32 else BF16) for i, n in sizes],
            ]
        if (self.share_tiles or Pipeline.shared_network >= 2) and self.panels:
            assert self.l1 or self.fast_projection
            for k in ks:
                if Path(k.kernel_source).name in {"shared_io.cpp", "shared_compute.cpp"}:
                    k.defines = [*k.defines, ("NEMO_SHARED_TILES", "1")]
                    if Pipeline.shared_network == 3:
                        k.defines = [*k.defines, ("NEMO_SHARED_CAST", "1")]
            return ks, [*buffers(grid, 0, l1=True), cb(grid, [30], 12, BF16)]
        if self.paired_shared:
            # W1 and the expansion own CB27. A distinct W2 cursor on the same
            # bytes avoids realigning the 96-tile ring after one tile per row.
            panels = [27, 31] if self.tiled_hidden else [27]
            # Three hidden panels of 4 blocks × 2 tiles. Expansion uses
            # CB30 and leaves the final hidden panels in place.
            result = 24 if self.hidden_l1 else 4
            data = [cb(grid, ids, n, BF16) for ids, n in (([25], 32), ([26], 192), (panels, 96), ([28], result))]
            if self.shared_prefix:
                # Each W1 worker prepares one 384-byte stripe of a 128-row
                # panel, while the usual tilers produce the shortcut.
                data.append(cb(grid, [31], 24, BF16))
            return ks, data + triplets
        return ks, buffers(grid, 0)

    def wide_kernels(self, shortcut=False):
        workers = self.spares if shortcut else self.helpers
        grid = ranges(workers)
        both = grid.merge(ranges(self.senders))
        n = self.rows
        b = self.b
        l = self.layer
        v = self.mem
        ios = [
            self.old,
            self.res,
            v["shortcut"],
            v["x"],
            l.router.gamma,
            l.wide.gamma,
            l.router.bias,
            v["scores"],
            v["selected"],
            v["products"],
            v["partial"],
            v["normed"],
            v["routed"],
            v["update"],
            self.out,
            l.gamma,
        ]
        peers = coords(self.mesh, [b.core, *self.senders, self.plan, *self.gate, *self.down, *self.shared])
        if self.l1:
            peers.extend(coords(self.mesh, self.tilers))
            if self.stage_shared or self.fourth_start:
                peers.extend(coords(self.mesh, self.spares))
        rd, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        extra = shortcut and self.fourth_start
        for i, c in enumerate(workers):
            rd[c.x][c.y] = [i, *[t.buffer_address() for t in ios], *peers]
            if shortcut and self.feed:
                receivers = self.up[i % 3 :: 4]
                assert len(receivers) == 8
                rd[c.x][c.y] = [*rd[c.x][c.y], *coords(self.mesh, receivers), v["latent"].buffer_address()]
            cm[c.x][c.y] = [*l.wide.scalars, ceil((n - i) / self.h), *l.router.scalars]
            if extra:
                args_wide = list(cm[c.x][c.y])
                assert len(args_wide) <= 16
                cm[c.x][c.y] = args_wide + [0] * (16 - len(args_wide)) + [i]
        ct = [n, self.h, self.links, ceil(8192 / b.chunk), *ttnn.TensorAccessorArgs(self.res).get_compile_time_args()]
        # Keep the shortcut and shared input readout in destination precision
        # independently of the rest of the model's TP update policy.
        read_fp32 = b.precise or self.precise_read
        # CB8 also feeds the latent scalar reduction via SrcA. Direct
        # unpack to DST there breaks the sum of squares on Blackhole.
        exact = [7, 8, 11] if self.precise_stat else [7, 11]
        if self.fp32_residual:
            exact.append(3)
        config = compute_config(exact) if read_fp32 else compute()
        register = self.register_rms[1] if self.register_rms else 0
        if register == 2:
            config.dst_full_sync_en = True
        ks = [
            kernel("wide_io.cpp", grid, ttnn.WriterConfigDescriptor(), ct, rd),
            kernel("wide.cpp", grid, config, ct, cm),
        ]
        if read_fp32:
            ks[1].defines = [*ks[1].defines, ("EXACT_MIX", "1")]
            if getattr(self.layer.wide, "scalar_mode", None) in ("prompt", "both"):
                ks[1].defines = [*ks[1].defines, ("NEMO_RMS_SCALE", "1")]
        if self.fused_mix:
            assert read_fp32 and not self.side
            ks[1].defines = [*ks[1].defines, ("NEMO_FUSED_MIX", str(self.fused_mix))]
        if register:
            assert self.spares and not shortcut
            ks[1].defines = [*ks[1].defines, ("NEMO_REGISTER_RMS", str(register))]
        if self.input_mix in (2, 4):
            # With a separate shortcut this helper only mixes the shared input.
            assert self.spares and not shortcut
            ks[1].defines = [*ks[1].defines, ("NEMO_FUSED_MIX", "2")]
        if not shortcut and routed_rms("prompt"):
            ks[1].defines = [*ks[1].defines, ("NEMO_ROUTED_RMS", "1")]
        if self.precise_stat:
            assert read_fp32
            ks[1].defines = [*ks[1].defines, ("NEMO_DISTINCT_RMS", "1")]
        if b.precise:
            ks[1].defines = [*ks[1].defines, ("NEMO_ACCUM_UPDATE", "1")]
        fp32 = (7, 8, 9, 11) if read_fp32 else (8, 9, 11)
        if self.fp32_residual:
            fp32 += (3, 12)
            for k in ks:
                k.defines = [*k.defines, ("NEMO_FP32_IN", "1")]
        recv = cb(both, [4], min(16, ceil(n / self.h)) * 16, BF16)
        sizes = [
            (3, 18 if self.stage_mix & 6 else 9),
            (5, 3),
            (6, 1),
            (7, 3),
            (8, 1),
            (9, 1),
            (10, 3),
            (11, 3),
            # Leave the two input slots and both diagnostic slots
            # independent. FP32 PACK waits for the previous CB12 row
            # to drain, keeping the original 36 KiB output allocation.
            (12, 18 if self.stage_mix & 4 and not self.fp32_residual else 9),
            (13, 6 if self.stage_mix & 4 else 3),
            (14, 24 if self.expanded_l1 else (6 if self.stage_mix & 4 else 3)),
            (15, 8 if self.norm_l1 else 1),
            (16, 1),
            (17, 1),
            (18, 10),
            (19, 1),
            (21, 3),
        ]
        if self.spares:
            flag = "NEMO_SHORTCUT_ONLY" if shortcut else "NEMO_SIDE_SHORTCUT"
            if self.paired_shared == 3:
                flag = "NEMO_TWIN_SPARE" if shortcut else "NEMO_TWIN_MAIN"
            for k in ks:
                k.defines = [*k.defines, (flag, "1")]
        if shortcut:
            # Only the old residual and gamma pass. No registration as
            # a fabric consumer and no alias of any receive pages.
            space = [cb(grid, [i], count, ttnn.float32 if i in fp32 else BF16) for i, count in sizes if i <= 11]
            if self.short_route:
                assert self.paired_shared == (3 if self.short_twin else 2) and n == 128 and not extra
                ks[0].defines = [*ks[0].defines, ("NEMO_SHORT_ROUTE", str(self.short_route))]
                if self.route_l1:
                    ks[0].defines = [*ks[0].defines, ("NEMO_ROUTE_L1", "1")]
                if self.score_l1:
                    ks[0].defines = [*ks[0].defines, ("NEMO_SCORE_L1", str(self.score_l1))]
                else:
                    space.append(raw(grid, 22, 4224))
            if self.stage_shared:
                space.extend([cb(grid, [25], 12, BF16), cb(grid, [27], 96, BF16)])
            if self.feed:
                capacity = (n * 10 + 31 * 512) // 32
                stride = 68 if n > 2048 else 96
                size = ((capacity + 1) * stride + 31) // 32 * 32
                space.extend([raw(grid, 20, size), cb(grid, [25], 6, BF16), cb(grid, [27], 6, BF16)])
                balance = Pipeline.balance
                if balance is None:
                    balance = 5 if n in (2048, 4096) else (9 if n == 512 else 0)
                for k in ks:
                    k.defines = [
                        *k.defines,
                        ("NEMO_FEED", str(self.feed)),
                        ("MOE_LANES", "3"),
                        ("MOE_PAIRS", "0"),
                        ("MOE_BALANCE", str(balance)),
                    ]
            if extra:
                from ....encoding.descriptor import bridge

                # CB20 and CB24 are placed alongside the original workers
                # by partition.parts. Match the local ring base on W1/W2.
                space.append(cb(grid, [16], 32, BF16))
                readers = ttnn.RuntimeArgs()
                plan = coords(self.mesh, [self.plan])[0]
                for i, c in enumerate(workers):
                    weights = l.up if i < 8 else l.down
                    readers[c.x][c.y] = [i % 8, plan, *[w.buffer_address() for w in weights]]
                high = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat4_b, page_size=576)
                for tile, fmt in [(576, high), (320, bridge().bfp2(2))]:
                    space.append(ttnn.CBDescriptor(total_size=192 * tile, core_ranges=grid, format_descriptors=[fmt]))
                w1, w2 = ranges(workers[:8]), ranges(workers[8:])
                space.extend([cb(w1, [0], 24, BF16), cb(w2, [0], 32, BF16), cb(w2, [17], 3, BF16)])
                ks[1].defines = [*ks[1].defines, ("NEMO_PROMPT_ACTIVATION", "1")]
                ks.append(kernel("fourth_weights.cpp", grid, ttnn.ReaderConfigDescriptor(), [], readers))
                for k in ks:
                    k.defines = [*k.defines, ("NEMO_FOURTH_START", str(extra))]
            return ks, space
        if self.residual_stream:
            ks[0].defines = [*ks[0].defines, ("NEMO_RESIDUAL_STREAM", str(self.residual_stream))]
            if self.residual_stream == 1:
                # A single reader owns CB3 for both passes, including
                # the two slots crossing from the mix to the combine.
                rr = ttnn.RuntimeArgs()
                for i, c in enumerate(workers):
                    rr[c.x][c.y] = [i, self.res.buffer_address()]
                reader = kernel("residual_read.cpp", grid, ttnn.ReaderConfigDescriptor(), ct, rr)
                if self.fp32_residual:
                    reader.defines = [*reader.defines, ("NEMO_FP32_IN", "1")]
                ks.append(reader)
        if self.expanded_l1:
            # Only the separate sum workers use products and partials.
            # Their private CB18 and CB19 remain in place.
            assert self.overlap_sum and self.stream_tail and not shortcut
            sizes = [(i, count) for i, count in sizes if i not in (18, 19)]
        if self.fp32_residual and b.direct_update:
            ks[1].defines = [*ks[1].defines, ("NEMO_DIRECT_UPDATE", "1")]
        if self.combine_gains or self.short_tail >= 3:
            ks[1].defines = [*ks[1].defines, ("NEMO_PROMPT_GAINS", "1")]
        cbs = [recv] + [cb(grid, [i], count, ttnn.float32 if i in fp32 else BF16) for i, count in sizes]
        if self.precise_stat:
            cbs.append(cb(grid, [22], 1, ttnn.float32))
        partial = v["partial"]
        senders = ranges(self.senders)
        pr = ttnn.RuntimeArgs()
        for j, c in enumerate(self.senders):
            pr[c.x][c.y] = [
                partial.buffer_address(),
                n,
                j,
                self.links,
                6,
                len(self.shared) if self.stream_tail and self.panels else len(self.shared) + self.h,
            ]
        ks.append(
            kernel(
                "../../gdp/connection/pull.cpp",
                senders,
                ttnn.ReaderConfigDescriptor(),
                ttnn.TensorAccessorArgs(partial).get_compile_time_args(),
                pr,
                moe=True,
            )
        )
        assert self.pull_rows in (1, 2, 4, 8, 16) and self.links in (1, 2)
        burst = self.pull_rows if self.panels else 1
        if burst > 1:
            ks[-1].defines = [*ks[-1].defines, ("NEMO_PULL_ROWS", str(burst))]
        if self.local_delivery:
            assert self.h == 16 and self.links == 2 and self.panels and self.window == 128 and n == 4096
            assert burst == 8 and self.publish_rows == 4 and self.expanded_l1
            assert not (self.half_credit or self.pair_tail or self.subpanels)
            assert {(c.x, c.y) for c in self.senders}.isdisjoint((c.x, c.y) for c in self.helpers)
            ks[-1].defines = [*ks[-1].defines, ("NEMO_MOE_LOCAL_DELIVERY", "1")]
            # One permission per 32-row fabric burst, issued after
            # the ordinary inter-rank barrier. The receiver is local.
            cbs.append(cb(senders, [30], 1, BF16))
        cbs.append(cb(senders, [15], max(16, burst * 8), BF16))
        return ks, cbs

    def bind(self, timeline=None, *, capture_routed=False):
        if capture_routed:
            assert self.expanded_l1 and timeline is None

        def role(k):
            name = Path(k.kernel_source).name
            return {
                "partition_io.cpp": "exchange.cpp",
                "partition_compute.cpp": "experts.cpp",
                "partition_weights.cpp": "weights.cpp",
            }.get(name, name)

        b = self.b
        v = self.mem
        l = self.layer
        ks, cbs, _, _ = expert_parts(l, self.rows, v["selected"], v["latent"], v["products"], self)
        for grid, k in [(self.up, 24), (self.down, 32)]:
            # Large W2 windows reuse CB23 for both projection buffers.
            if k != 32 or (self.rows <= 2048 and not self.medium):
                # One complete turn of CB28 for W2. The final four
                # packed pages survive until all routed gathers finish.
                keep = k == 32 and self.short_hold & 1
                cbs.extend(buffers(ranges(grid), k, self.partitioned, self.l1, keep or self.projection_overlap & 1))
        for f in (self.shared_kernels, self.wide_kernels):
            extra, buf = f()
            ks.extend(extra)
            cbs.extend(buf)
        if self.spares:
            separate = self.split_shared or self.packed_split
            extra, buf = self.shared_kernels(down=True) if separate else self.wide_kernels(shortcut=True)
            ks.extend(extra)
            cbs.extend(buf)
        grid = ranges(self.up + self.down + self.shared + self.helpers + self.spares + self.senders + [self.plan])
        if self.latent_workers:
            grid = grid.merge(ranges(self.latent_workers))
        # Distinct arrival counters protect overlapping receive slots.
        window = self.window if self.panels else 256
        if self.short_tail >= 2:
            assert window == 32 and self.rows == 128 and self.h == 16 and self.links == 2
        else:
            assert window in (64, 128, 256)
        for k in ks:
            if role(k) in {"shared_io.cpp", "exchange.cpp", "wide_io.cpp", "wide.cpp"}:
                k.defines = [*k.defines, ("NEMO_MOE_WINDOW", str(window))]
            if self.overlap_scatter and role(k) == "exchange.cpp" and k.compile_time_args[0] == 32:
                k.defines = [*k.defines, ("NEMO_OVERLAP_SCATTER", str(self.overlap_scatter))]
        if self.half_transport:
            for k in ks:
                if self.half_transport & 1 and (
                    role(k) == "pull.cpp" or (role(k) == "exchange.cpp" and k.compile_time_args[0] == 24)
                ):
                    k.defines = [*k.defines, ("NEMO_MOE_HALF_PULL", "1")]
                if self.half_transport & 2 and role(k) in {"wide_io.cpp", "wide.cpp"}:
                    k.defines = [*k.defines, ("NEMO_MOE_HALF_RECEIVE", "1")]
        if self.early_shared:
            for k in ks:
                if role(k) in {"shared_io.cpp", "wide_io.cpp", "wide.cpp"}:
                    k.defines = [*k.defines, ("NEMO_EARLY_SHARED", str(int(self.early_shared)))]
                if role(k) == "exchange.cpp":
                    k.defines = [*k.defines, ("NEMO_TWIN_INPUTS", str(int(self.early_shared)))]
        if self.paired_shared == 3:
            for k in ks:
                if role(k) in {"shared_io.cpp", "exchange.cpp"}:
                    k.defines = [*k.defines, ("NEMO_TWIN_INPUTS", "1")]
        if self.paired_shared:
            for k in ks:
                if role(k) in {
                    "shared_reader.cpp",
                    "shared_io.cpp",
                    "shared_compute.cpp",
                    "exchange.cpp",
                    "wide_io.cpp",
                }:
                    k.defines = [*k.defines, ("NEMO_PAIRED_SHARED", "1")]
        if self.fast_projection or self.l1:
            for k in ks:
                k.defines = [*k.defines, ("NEMO_FAST_PROMPT_PROJECTION", "1")]
        if self.side:
            for k in ks:
                if role(k) in {"exchange.cpp", "wide.cpp", "wide_io.cpp", "shared_io.cpp", "shared_compute.cpp"}:
                    k.defines = [*k.defines, ("NEMO_SIDE_SHORTCUT", "1")]
        if self.stage_shared:
            for k in ks:
                if self.split_expand and role(k) in {
                    "shared_reader.cpp",
                    "shared_io.cpp",
                    "shared_compute.cpp",
                    "wide_io.cpp",
                }:
                    # Start splitting the 64-row deliveries immediately or
                    # leave two 128-row panels on W1 while W2 drains.
                    k.defines = [*k.defines, ("NEMO_SPLIT_EXPAND", str(256 * (self.split_expand - 1)))]
                if role(k) in {"shared_io.cpp", "shared_compute.cpp", "wide_io.cpp", "wide.cpp"}:
                    k.defines = [*k.defines, ("NEMO_STAGE_SHARED", str(self.rows))]
                if role(k) in {"shared_io.cpp", "shared_compute.cpp", "wide_io.cpp"}:
                    if self.shared_prefix:
                        k.defines = [*k.defines, ("NEMO_SHARED_PREFIX", str(self.shared_prefix))]
                    if self.norm_l1 and (self.split_expand or dict(k.defines).get("NEMO_SPLIT_SHARED") != "2"):
                        k.defines = [*k.defines, ("NEMO_NORM_L1", str(self.norm_l1))]
                        if self.expanded_l1 and role(k) != "shared_compute.cpp":
                            k.defines = [*k.defines, ("NEMO_EXPANDED_L1", "1")]
                            if self.norm_prefix:
                                k.defines = [*k.defines, ("NEMO_NORM_PREFIX", str(self.norm_prefix))]
                            if capture_routed and role(k) == "wide_io.cpp":
                                k.defines = [*k.defines, ("NEMO_CAPTURE_ROUTED", "1")]
        if self.w2_quarters:
            assert (self.medium or self.rows in (2048, 4096, 8192)) and self.stream_tail and self.panels
            assert self.stage_shared and self.packed_shared and not self.split_shared
            assert self.paired_shared == 2 and self.h == 16
            for k in ks:
                if role(k) == "shared_io.cpp":
                    k.defines = [*k.defines, ("NEMO_W2_QUARTERS", "1")]
                if role(k) == "pull.cpp":
                    k.defines = [*k.defines, ("NEMO_STREAM_SHARED", str(self.rows))]
        if self.split_shared == 2 or self.packed_split:
            for k in ks:
                # The packed path already configures the puller above.
                if role(k) in {"shared_io.cpp", "shared_compute.cpp"} or (
                    role(k) == "pull.cpp" and not self.packed_split
                ):
                    k.defines = [*k.defines, ("NEMO_STREAM_SHARED", str(self.rows))]
        if self.prefetch:
            assert self.l1
            for k in ks:
                if role(k) == "exchange.cpp":
                    k.defines = [*k.defines, ("NEMO_PROJECTION_AHEAD", "1")]
        if self.feed:
            for k in ks:
                if Path(k.kernel_source).name == "partition_io.cpp":
                    k.defines = [*k.defines, ("NEMO_FEED", str(self.feed))]
        if self.route_team:
            # Parallel routing leaves each TP helper's NCRISC and CB21
            # free. Only the original 56 workers receive the lane lists.
            helpers = ttnn.RuntimeArgs()
            planner = coords(self.mesh, [self.plan])[0]
            for i, c in enumerate(self.helpers):
                helpers[c.x][c.y] = [
                    56 + i,
                    planner,
                    l.router.bias.buffer_address(),
                    v["scores"].buffer_address(),
                    v["selected"].buffer_address(),
                ]
            shape = [0, 0, self.rows, self.h, self.links, *ttnn.TensorAccessorArgs(v["scores"]).get_compile_time_args()]
            reader = kernel(
                "helper_route.cpp", ranges(self.helpers), ttnn.ReaderConfigDescriptor(), shape, helpers, moe=True
            )
            reader.defines = [
                *reader.defines,
                ("NEMO_GATE_PANELS", "1"),
                ("NEMO_STREAM_PLAN", "1"),
                ("NEMO_FRONT_GATE", "1"),
                ("NEMO_ROUTE_ROWS", str(self.route_rows)),
            ]
            ks.append(reader)
            for k in ks:
                if role(k) in {"plan.cpp", "exchange.cpp", "weights.cpp", "helper_route.cpp"}:
                    k.defines = [*k.defines, ("NEMO_ROUTE_TEAM", str(self.route_team))]
        if self.routing:
            # The same Q25 probabilities are used in both the parallel
            # projection workers and the short prompt row helper.
            for k in ks:
                if role(k) in {"weights.cpp", "exchange.cpp", "wide_io.cpp", "helper_route.cpp"}:
                    k.defines = [*k.defines, ("NEMO_MOE_SCHEDULE", str(self.routing << 21))]
        if self.selector_schedule and self.selector_schedule[1] == 4:
            for k in ks:
                if role(k) in {"exchange.cpp", "weights.cpp"}:
                    k.defines = [*k.defines, ("NEMO_BATCH_KEYS", "4")]
        if self.diagonals:
            assert self.l1 and self.partitioned and self.projection_ahead == 4 and self.gate_panels
            for k in ks:
                if role(k) == "exchange.cpp" or (self.gate_readers and role(k) == "weights.cpp"):
                    k.defines = [*k.defines, ("NEMO_DIAGONALS", str(self.diagonals))]
        if self.steady_projection:
            assert self.partitioned and self.l1 and self.projection_ahead == 4
            assert self.steady_projection in (1, 2, 3)
            targets = []
            if self.steady_projection & 1:
                targets.append("experts.cpp")
            if self.steady_projection & 2:
                assert self.w1_pieces and not self.tiled_hidden
                targets.append("shared_compute.cpp")
            for k in ks:
                if role(k) in targets:
                    k.defines = [*k.defines, ("NEMO_STEADY_PROJECTION", "1")]
        if self.projection_ahead in (2, 4, 6, 8):
            assert self.l1 and self.partitioned
            for k in ks:
                if role(k) in {"exchange.cpp", "experts.cpp"}:
                    pieces = self.projection_ahead if self.projection_ahead <= 4 else self.projection_ahead - 4
                    k.defines = [*k.defines, ("NEMO_PROJECTION_PIECES", str(pieces))]
                    if self.projection_ahead > 4:
                        k.defines = [*k.defines, ("NEMO_EARLY_PIECES", "1")]
        if self.l1:
            for k in ks:
                if role(k) in {"wide_io.cpp", "exchange.cpp", "experts.cpp"}:
                    k.defines = [*k.defines, ("NEMO_L1_PROJECTION", "1")]
        if self.assist_input:
            for k in ks:
                op = role(k)
                if op in {"wide.cpp", "wide_io.cpp", "shared_compute.cpp", "shared_io.cpp"} or (
                    op == "exchange.cpp" and k.compile_time_args[0] == 24
                ):
                    k.defines = [*k.defines, ("NEMO_ASSIST_INPUT", "1")]
        if self.projection_overlap & 2:
            for k in ks:
                if role(k) == "shared_io.cpp" and dict(k.defines).get("NEMO_SPLIT_SHARED") == "1":
                    k.defines = [*k.defines, ("NEMO_HIDDEN_PANEL", "1")]
        if self.front_replica or self.front_half or self.front_gate:
            for k in ks:
                op = role(k)
                gate_reader = op == "weights.cpp" and k.compile_time_args[0] == 24
                if self.front_replica and (op == "exchange.cpp" or (gate_reader and self.front_replica == 2)):
                    k.defines = [*k.defines, ("NEMO_FRONT_REPLICA", str(int(self.front_replica)))]
                if self.front_half:
                    if op == "exchange.cpp" or gate_reader:
                        k.defines = [*k.defines, ("NEMO_FRONT_HALF", "1")]
                    if op == "shared_io.cpp" and (self.assist_input or dict(k.defines).get("NEMO_SPLIT_SHARED") == "2"):
                        k.defines = [*k.defines, ("NEMO_HALF_SHORTCUT", "1")]
                if self.front_gate and op in {"exchange.cpp", "weights.cpp", "plan.cpp"}:
                    k.defines = [*k.defines, ("NEMO_FRONT_GATE", "1")]
        panels = (self.panel_projection or self.l1) and self.panels
        if panels:
            for k in ks:
                if role(k) in {"wide_io.cpp", "exchange.cpp"}:
                    k.defines = [*k.defines, ("NEMO_SHORTCUT_PANELS", "1")]
                    if self.short_panel:
                        k.defines = [*k.defines, ("NEMO_SHORT_PANEL", str(self.short_panel))]
        if self.stage_mix & 1 and panels:
            for k in ks:
                if role(k) in {"wide_io.cpp", "shared_io.cpp"}:
                    k.defines = [*k.defines, ("NEMO_SHARED_PANELS", "1")]
        if self.stage_mix & 4:
            for k in ks:
                if role(k) == "wide_io.cpp":
                    k.defines = [*k.defines, ("NEMO_COMBINE_PIPELINE", "1")]
        if self.pipeline_input:
            # CB3 uses the same two rows already needed during output
            # combination. Only prefetch when that allocation is present.
            assert self.stage_mix == 4 and self.l1 and not self.side
            assert (512 <= self.rows <= 4096 or self.rows == 8192) and self.paired_shared == 2
        if self.stage_mix & 2 or self.pipeline_input:
            for k in ks:
                if role(k) == "wide_io.cpp":
                    k.defines = [*k.defines, ("NEMO_MIX_PIPELINE", "1")]
        if self.parallel:
            for k in ks:
                if role(k) in {"weights.cpp", "exchange.cpp", "wide_io.cpp"}:
                    k.defines = [*k.defines, ("NEMO_PARALLEL_ROUTE", "1")]
        if self.planner:
            for k in ks:
                if role(k) == "plan.cpp":
                    k.defines = [*k.defines, ("NEMO_PLANNER", str(self.planner))]
        early = self.stream_plan and self.panels
        if early:
            assert self.parallel and panels
            for k in ks:
                if role(k) in {"weights.cpp", "plan.cpp"}:
                    k.defines = [*k.defines, ("NEMO_STREAM_PLAN", "1")]
        if self.gate_panels and (self.rows > 512 or self.partitioned):
            assert Pipeline.partition and early
            if self.short_gate:
                for k in ks:
                    if role(k) in {"exchange.cpp", "weights.cpp", "plan.cpp"}:
                        k.defines = [*k.defines, ("NEMO_SHORT_GATE", "1")]
            if self.route_rows != 224:
                assert self.route_rows in (112, 168, 280) or (self.route_rows == 448 and self.rows == 8192)
                for k in ks:
                    if role(k) in {"exchange.cpp", "weights.cpp", "plan.cpp"}:
                        k.defines = [*k.defines, ("NEMO_ROUTE_ROWS", str(self.route_rows))]
            for k in ks:
                if role(k) in {"exchange.cpp", "weights.cpp"}:
                    k.defines = [*k.defines, ("NEMO_GATE_PANELS", "1")]
        tail = self.stream_tail and self.panels
        if tail:
            if window == 64 or self.short_tail >= 2:
                assert self.half_sum and self.overlap_sum and self.partitioned and not self.pair_tail
            else:
                assert window == 128
            assert panels and self.parallel
            for k in ks:
                if role(k) in {"exchange.cpp", "plan.cpp", "wide_io.cpp", "wide.cpp", "pull.cpp"}:
                    k.defines = [*k.defines, ("NEMO_STREAM_TAIL", "1")]
        if self.overlap_sum and (self.rows > 512 or self.partitioned):
            assert Pipeline.partition and self.l1 and tail
            tilers = ranges(self.tilers[1::2])
            assert self.sum_ahead in range(4)
            products = 20 if self.sum_ahead & 1 or self.sum_reader else 10
            partials = 2 if self.sum_ahead & 2 or self.sum_reader == 2 else 1
            cbs.extend([cb(tilers, [i], size, BF16) for i, size in ((18, products), (19, partials), (21, 1))])
            for k in ks:
                if self.sum_triplets and role(k) == "experts.cpp":
                    k.defines = [*k.defines, ("NEMO_SUM_TRIPLETS", "1")]
                if self.sum_ahead and role(k) == "exchange.cpp":
                    k.defines = [*k.defines, ("NEMO_SUM_AHEAD", str(self.sum_ahead))]
                if role(k) in {"exchange.cpp", "experts.cpp", "wide_io.cpp", "wide.cpp", "pull.cpp"}:
                    k.defines = [*k.defines, ("NEMO_OVERLAP_SUM", "1")]
            if self.half_sum:
                assert (Pipeline.group_rows if self.rows > 512 else Pipeline.small_groups) == 32
                for k in ks:
                    if role(k) in {"plan.cpp", "exchange.cpp", "pull.cpp"}:
                        k.defines = [*k.defines, ("NEMO_HALF_SUM", "1")]
                        if self.short_tail:
                            release = {1: "1", 2: "2", 3: "2", 4: "3"}[self.short_tail]
                            k.defines = [*k.defines, ("NEMO_QUARTER_SUM", release)]
                            if self.short_eight:
                                k.defines = [*k.defines, ("NEMO_SHORT_EIGHT", "1")]
        if self.rows == 128 and self.fourth_start:
            assert self.short_fourth == self.fourth_start and self.paired_shared == 2 and len(self.spares) == 16
            assert not (self.stage_shared or self.early_shared or self.half_credit)
            assert Pipeline.balance == 0 and Pipeline.prompt_activation == 1 and Pipeline.packed(32)
            for k in ks:
                if role(k) in {"exchange.cpp", "weights.cpp"}:
                    k.defines = [*k.defines, ("NEMO_FOURTH_START", str(self.fourth_start))]
                if "NEMO_FOURTH_START" in dict(k.defines):
                    k.defines = [*k.defines, ("NEMO_FOURTH_128", "1")]
        if self.medium:
            for k in ks:
                k.defines = [*k.defines, ("NEMO_MEDIUM_PLAN", str(self.rows))]
        if self.rows > 2048 or self.medium:
            # Compact planner records and eight independent reductions
            # per semaphore. Medium plans retain 128-row input panels.
            assert self.partitioned and self.overlap_sum and self.stream_tail and not self.half_sum
            expected = 448 if self.rows == 8192 else 280
            if self.medium and not self.front_gate:
                expected = 112
            assert self.route_rows == expected and self.gate_panels and self.projection_ahead == 4
            assert window == 128 and not self.pair_tail and self.stage_mix == 4 and self.l1
            assert Pipeline.group_rows == 32 and not (Pipeline.assemble_up or Pipeline.pairs or Pipeline.stages)
            assert Pipeline.lanes == 3 and Pipeline.latent_push == 0
            if self.rows == 8192:
                assert timeline is None and self.stage_shared and self.pipeline_input and self.w1_pieces == 4
                assert self.lane_plan == 3 and self.dram_reorder in (2, 3) and self.w2_quarters
                assert self.links == 2 and self.h == 16 and self.gate_readers == 2
                for k in ks:
                    if role(k) in {"plan.cpp", "exchange.cpp", "weights.cpp", "pull.cpp"}:
                        k.defines = [*k.defines, ("NEMO_WIDE_PLAN", "1")]
            if self.dram_reorder:
                assert self.dram_reorder in (1, 2, 3) and self.local_plans
                assert not (self.early_column or self.feed or self.row_gather or Pipeline.read_mode)
                for k in ks:
                    if role(k) == "exchange.cpp" and k.compile_time_args[0] == 32:
                        k.defines = [*k.defines, ("NEMO_DRAM_REORDER", str(self.dram_reorder))]
            if self.early_column:
                assert self.rows == 4096 and not (self.feed or Pipeline.pairs)
                for k in ks:
                    if role(k) == "exchange.cpp" and k.compile_time_args[0] == 32:
                        k.defines = [*k.defines, ("NEMO_EARLY_COLUMN", "1")]
            if self.row_gather:
                assert self.row_gather in (1, 2, 3, 4) and not (self.feed or Pipeline.read_mode)
                if self.row_gather == 4:
                    assert self.rows == 4096 and not (self.slot_reuse or Pipeline.column_reads)
                for k in ks:
                    if (
                        role(k) == "exchange.cpp" or (self.row_gather == 4 and role(k) == "weights.cpp")
                    ) and k.compile_time_args[0] == 32:
                        k.defines = [*k.defines, ("NEMO_ROW_GATHER", str(self.row_gather))]
            if self.fourth_start:
                assert self.rows == 4096 and 0 < self.fourth_start <= 1152 and self.fourth_start % 3 == 0
                assert l.dual and Pipeline.balance == 0 and Pipeline.fast_dual and Pipeline.phases == 2
                assert self.stage_shared and self.pipeline_input and self.paired_shared == 2 and self.h == 16
                assert Pipeline.packed(32) and Pipeline.prompt_activation == 1
                assert not (
                    Pipeline.latent_push or Pipeline.assemble_up or self.half_sum or self.subpanels or self.slot_reuse
                )
                assert not (
                    self.row_gather
                    or self.feed
                    or self.split_shared
                    or self.early_shared
                    or self.reader_store
                    or self.profile_stalls
                )
                for k in ks:
                    if role(k) in {"exchange.cpp", "weights.cpp"}:
                        k.defines = [*k.defines, ("NEMO_FOURTH_START", str(self.fourth_start))]
            if self.slot_reuse:
                assert self.rows == 4096 and not (self.feed or Pipeline.column_reads or Pipeline.pairs)
                assert self.slot_reuse in (128, 256)
                if l.dual:
                    assert Pipeline.balance == 0 and Pipeline.fast_dual and Pipeline.phases == 2
                else:
                    assert Pipeline.balance in (None, 5)
                slot_balance = 0 if l.dual else 5
                for k in ks:
                    if role(k) in {"plan.cpp", "exchange.cpp", "weights.cpp"}:
                        k.defines = [
                            *k.defines,
                            ("NEMO_SLOT_REUSE", str(self.slot_reuse)),
                            ("NEMO_SLOT_BALANCE", str(slot_balance)),
                        ]
            if self.subpanels:
                assert self.links * self.pull_rows <= 64 and 64 % (self.links * self.pull_rows) == 0
                for k in ks:
                    if role(k) in {"plan.cpp", "exchange.cpp", "pull.cpp", "weights.cpp"}:
                        k.defines = [*k.defines, ("NEMO_SUM_SUBPANELS", "1")]
            for k in ks:
                if role(k) in {"plan.cpp", "exchange.cpp", "weights.cpp", "pull.cpp", "wide_io.cpp"}:
                    k.defines = [*k.defines, ("NEMO_MOE_LARGE", "1")]
        pair_tail = self.pair_tail and self.rows > 512
        if self.normalize_half:
            assert self.rows in (2048, 4096) and window == 128 and self.expand_rows and self.h == 16
            assert self.stage_shared and not (self.split_shared or self.diagonals or pair_tail)
            for k in ks:
                if role(k) in {"shared_io.cpp", "wide_io.cpp"}:
                    assert self.first_norm_rows in (32, 64)
                    k.defines = [*k.defines, ("NEMO_NORMALIZE_HALF", str(self.first_norm_rows))]
        if self.half_credit:
            assert self.rows == 4096 and window == 128 and self.expand_rows == 64
            assert self.links == 2 and self.h == 16 and not (self.half_sum or pair_tail)
            for k in ks:
                if role(k) == "wide_io.cpp":
                    k.defines = [*k.defines, ("NEMO_HALF_CREDIT", "1")]
        if self.expand_rows:
            assert self.expand_rows in (32, 64) and window == 128 and not pair_tail
            assert self.paired_shared and self.overlap_sum and tail and self.parallel
            for k in ks:
                if role(k) in {"shared_io.cpp", "wide_io.cpp"}:
                    k.defines = [*k.defines, ("NEMO_EXPAND_ROWS", str(self.expand_rows))]
        if pair_tail:
            assert self.overlap_sum and tail
            for k in ks:
                if role(k) in {"shared_io.cpp", "wide_io.cpp", "wide.cpp"}:
                    k.defines = [*k.defines, ("NEMO_PAIR_TAIL", "1")]
        if timeline is not None:
            assert timeline.shape[-1] >= 64 * 64
            if self.latent_workers and self.profile_stalls:
                cbs.append(raw(ranges(self.latent_workers), 29, 128))
                for k in ks:
                    if role(k) == "lane_tiler_write.cpp":
                        k.defines = [
                            *k.defines,
                            ("NEMO_PROMPT_EVENTS", str(timeline.buffer_address())),
                            ("NEMO_MOE_STALLS", "1"),
                        ]
            if self.profile_sender:
                assert self.profile_stalls and timeline.shape[-1] >= 128 * 64
                assert self.rows == 4096 and window == 128 and self.publish_rows == 4 and self.links == 2
                cbs.append(raw(ranges(self.senders), 29, 1024))
            # A union across different CB layouts can allocate inside the
            # shared workers' last output CB. Match each producer's range.
            for cores in (self.up, self.down, self.helpers, [self.plan]):
                weight_samples = self.profile_stalls and (cores is self.up or cores is self.down)
                cbs.append(raw(ranges(cores), 29, 256 if weight_samples else 128))
            if self.spares:
                cbs.append(raw(ranges(self.spares), 29, 128))
            cbs.append(raw(ranges(self.shared), 29, 128 + 8192 if self.guard_projection else 128))
            for k in ks:
                if self.profile_stalls and self.front_probe:
                    op = role(k)
                    if op == "exchange.cpp" or (op == "weights.cpp" and k.compile_time_args[0] == 24):
                        k.defines = [*k.defines, ("NEMO_FRONT_CLOCK", "1")]
                    if op == "shared_io.cpp" and dict(k.defines).get("NEMO_SPLIT_SHARED") == "2":
                        k.defines = [*k.defines, ("NEMO_SHORTCUT_CLOCK", "1")]
                if self.profile_stalls and Path(k.kernel_source).name == "partition_weights.cpp":
                    assert not Pipeline.pairs and timeline.shape[-1] >= 112 * 64
                    k.defines = [
                        *k.defines,
                        ("NEMO_MOE_STALLS", "1"),
                        ("NEMO_WEIGHT_STALLS", str(timeline.buffer_address())),
                    ]
                if role(k) in {"plan.cpp", "exchange.cpp", "wide_io.cpp", "shared_io.cpp"}:
                    k.defines = [*k.defines, ("NEMO_PROMPT_EVENTS", str(timeline.buffer_address()))]
                    if self.profile_stalls and Path(k.kernel_source).name in {"partition_io.cpp", "plan.cpp"}:
                        assert not Pipeline.pairs and timeline.shape[-1] >= 4096
                        k.defines = [*k.defines, ("NEMO_MOE_STALLS", "1")]
                    if self.guard_projection and role(k) == "shared_io.cpp":
                        k.defines = [*k.defines, ("NEMO_GUARD_PROJECTION", "1")]
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in range(8)]
        if panels:
            participants = ranges(
                self.up
                + self.down
                + self.helpers
                + self.spares
                + self.latent_workers
                + ([self.plan] if early else [])
                + (self.shared if self.stage_mix & 1 or self.stage_shared else [])
            )
            sems.extend(
                # Sender slots 12..15 belong to the two fabric connections.
                ttnn.SemaphoreDescriptor(
                    i,
                    ttnn.CoreType.WORKER,
                    participants.merge(ranges(self.senders))
                    if (self.subpanels or self.rows == 8192 or self.half_transport & 1) and i < 12
                    else participants,
                    0,
                )
                for i in range(8, 16 if self.l1 else 12)
            )
        program = ttnn.MeshProgramDescriptor()
        for rank in range(4):
            pos = ttnn.MeshCoordinate(0, rank)
            desc = ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=sems)
            for link, core in enumerate(self.senders):
                xy = self.mesh.worker_core_from_logical_core(core)
                rt = args(
                    core,
                    [
                        rank,
                        self.rows,
                        ttnn.get_global_semaphore_address(b.barrier),
                        xy.x,
                        xy.y,
                        *coords(self.mesh, self.helpers),
                    ],
                )
                sender = kernel(
                    "../../gdp/connection/publish.cpp",
                    ranges([core]),
                    ttnn.WriterConfigDescriptor(),
                    [self.h, b.chunk, link, self.links],
                    rt,
                    moe=True,
                )
                sender.defines = [*sender.defines, ("NEMO_MOE_WINDOW", str(window))]
                if self.half_transport & 2:
                    sender.defines = [*sender.defines, ("NEMO_MOE_HALF_RECEIVE", "1")]
                if self.local_delivery:
                    sender.defines = [*sender.defines, ("NEMO_MOE_LOCAL_DELIVERY", "1")]
                if self.packet_headers:
                    assert self.packet_headers in (1, 2) and self.rows == 4096 and window == 128
                    assert self.h == 16 and self.links == 2 and self.publish_rows == 4
                    assert {(c.x, c.y) for c in self.senders}.isdisjoint((c.x, c.y) for c in self.helpers)
                    sender.defines = [*sender.defines, ("NEMO_MOE_HEADERS", str(self.packet_headers))]
                if self.early_odd:
                    sender.defines = [*sender.defines, ("NEMO_MOE_EARLY_ODD", str(self.early_odd))]
                if timeline is not None and self.profile_sender:
                    sender.defines = [*sender.defines, ("NEMO_MOE_SENDER_STALLS", str(timeline.buffer_address()))]
                if self.half_credit:
                    sender.defines = [*sender.defines, ("NEMO_HALF_CREDIT", "1")]
                if self.publish_rows > 1:
                    assert (self.medium or self.rows in (2048, 4096, 8192)) and self.links == 2 and window == 128
                    assert self.publish_rows in (2, 4, 8) and self.pull_rows % self.publish_rows == 0
                    sender.defines = [*sender.defines, ("NEMO_MOE_PUBLISH", str(self.publish_rows))]
                if pair_tail:
                    sender.defines = [*sender.defines, ("NEMO_PAIR_TAIL", "1")]
                Port(self.mesh, core)._add_sender(pos, desc, sender, link)
            program[ttnn.MeshCoordinateRange(pos, pos)] = desc
        tensors = [
            self.old,
            self.res,
            l.wide.gamma,
            l.router.gamma,
            l.router.bias,
            l.gamma,
            *l.dense,
            *l.up,
            *l.down,
            *v.values(),
            self.out,
        ]

        if timeline is not None:
            tensors.append(timeline)

        def run():
            if b.barrier is not None:
                ttnn.generic_op(tensors, program)

        return run, dict(
            shortcut=v["shortcut"],
            ffn_input=v["x"],
            routed_output=v["routed"],
            ffn_output=v["update"],
            output=self.out,
            selected=v["selected"],
            scores=v["scores"],
            latent=v["latent"],
            shared=v["partial"],
        )


def bind_prompt(layer, exchange, old, res, out, rows, timeline=None):
    return Prompt(layer, exchange, old, res, out, rows).bind(timeline)
