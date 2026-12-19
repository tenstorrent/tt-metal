# SPDX-License-Identifier: Apache-2.0
"""Alternative Blackhole response channels for split expert reads in the prompt."""

# Each triple gives the channel for ordinary, slow up and slow down
# streams respectively. Leave the gate-only readers out of the trial.
CHANNELS = {
    "late0": (1, 0, 0),
    "late2": (1, 2, 2),
    "late3": (1, 3, 3),
    "late02": (1, 0, 2),
    "late20": (1, 2, 0),
    "up2": (1, 2, 1),
    "down2": (1, 1, 2),
    **{f"all{i}": (i, i, i) for i in (0, 2, 3)},
}


def channel(mode, k, bank, lane):
    normal, up, down = CHANNELS[mode]
    if k == 24 and (bank, lane) == (3, 2):
        return up
    if k == 32 and lane == 1 and bank in (1, 3, 6):
        return down
    return normal


def local_schedules():
    """Vary the two 2048-row latent-column halves and the W2 lane counts."""
    return {
        "first_half": dict(dram_reorder=1),
        "second_half": dict(dram_reorder=2),
        "all": dict(dram_reorder=3),
        "all_bias7": dict(dram_reorder=3, lane_bias=7),
        "all_bias12": dict(dram_reorder=3, lane_bias=12),
        "bias7": dict(lane_bias=7),
    }


def channel_schedules():
    """Select the response channel and T4096 placement independently."""
    return {
        "late2": dict(expert_channel="late2"),
        "late20": dict(expert_channel="late20"),
        "all_late2": dict(expert_channel="late2", dram_reorder=3),
        "all_late20": dict(expert_channel="late20", dram_reorder=3),
        "all_late02": dict(expert_channel="late02", dram_reorder=3),
        "all_bias7_late20": dict(expert_channel="late20", dram_reorder=3, lane_bias=7),
        "all_bias12_late20": dict(expert_channel="late20", dram_reorder=3, lane_bias=12),
        "all": local_schedules()["all"],
    }


def pipeline_schedules():
    control = channel_schedules()["all_late2"]
    both = dict(control, packed_split=True, tilize_latent=True, compact_split=True)
    local = dict(both, lane_reuse=96, norm_l1=24)
    return {
        "all_late2": control,
        "split_tilize": both,
        **{f"reuse{n}": dict(both, lane_reuse=n) for n in (64, 96)},
        "norm24": local,
        **{f"prefer{n}": dict(local, prefer_lane=n) for n in (2, 4, 8)},
    }


def short_panels():
    """Share one T128 variant table between isolated and full-model checks."""
    late = dict(
        planner=True, parallel_input=True, lag=True, plane_issue=2, pack=True, panel=64, gate=True, channel="late2"
    )
    return {
        "sum32": dict(late, tail=1),
        "quarter": dict(late, tail=2),
        "quarter-pack": dict(late, tail=3),
        "tail16": dict(late, tail=4),
        **{
            f"{prefix}{name}": dict(late, tail=tail, dma=dma)
            for prefix, tail in (("", 0), ("quarter-", 2), ("packed-", 3), ("tail16-", 4))
            for name, dma in (("third", 1), ("deep", 2))
        },
    }


def short_active():
    """The same T128 work assignment for isolated and integrated replays."""
    panels = short_panels()
    return {
        **{
            name: dict(panels["tail16-third"], lists=2, **opts)
            for name, opts in (
                ("route-tail", dict(route=1)),
                ("route-dual", dict(route=2)),
                ("route-three", dict(route=3)),
                ("route-four", dict(route=4)),
                ("route-five", dict(route=5)),
                ("sparse-up", dict(sparse=1)),
                ("sparse-down", dict(sparse=2)),
                ("sparse-both", dict(sparse=3)),
                ("act16", dict(active_rows=1)),
                ("act4", dict(active_rows=2)),
                ("act16-sparse", dict(active_rows=1, sparse=3)),
                ("act4-sparse", dict(active_rows=2, sparse=3)),
                ("route-three-act4", dict(route=3, active_rows=2)),
                ("route-five-act4", dict(route=5, active_rows=2)),
                ("route-three-both", dict(route=3, active_rows=2, sparse=3)),
                ("route-five-both", dict(route=5, active_rows=2, sparse=3)),
                ("route-three-sparse", dict(route=3, sparse=3)),
                ("route-five-sparse", dict(route=5, sparse=3)),
                ("route-three-split", dict(route=3, split_gate=True)),
                ("route-five-split", dict(route=5, split_gate=True)),
                ("route-three-faces", dict(route=3, faces=2)),
                ("route-five-faces", dict(route=5, faces=2)),
                ("route-three-overlap", dict(route=3, tilize=2)),
                ("dot-math", dict(dot_rows=4)),
                ("dot-up", dict(dot_rows=1)),
                ("dot-down", dict(dot_rows=2)),
                ("dot-both", dict(dot_rows=3)),
                ("dot-act4", dict(dot_rows=3, active_rows=2)),
                ("dot-sparse", dict(dot_rows=3, active_rows=2, sparse=3)),
                ("dot-three", dict(dot_rows=3, active_rows=2, route=3)),
                ("dot-five", dict(dot_rows=3, active_rows=2, route=5)),
                ("dot-five-all", dict(dot_rows=3, active_rows=2, route=5, sparse=3)),
            )
        },
        **{
            name: dict(panels["tail16-third"], lists=2, faces=mode, split_gate=split)
            for name, mode, split in (("active-early", 1, False), ("active-faces", 2, False), ("split-faces", 2, True))
        },
        **{
            name: dict(panels["tail16-third"], lists=lists, tilize=tilize, split_gate=split)
            for name, lists, tilize, split in (
                ("gate-split", 0, 0, True),
                ("lane-list", 1, 0, False),
                ("active-list", 2, 0, False),
                ("active-split", 2, 0, True),
                ("active-tilize", 2, 1, False),
                ("active-overlap", 2, 2, False),
                ("active-defer", 2, 3, False),
                ("split-tilize", 2, 1, True),
                ("split-overlap", 2, 2, True),
            )
        },
    }


def short_delivery():
    """T128 only. Bit 0..2 moves the W1 lane to NoC1, 3..5 the W2 lane.

    The paired activation mover always takes the other network. W1
    lanes 0 and 1 gather the gate input. W2 gathers the latent input.
    """
    base = short_active()["dot-five-all"]
    direct = dict(base, route_l1=True)
    return {
        "local-routes": direct,
        "local-split": dict(direct, split_gate=True),
        "gate-port": dict(base, weight_noc1=(3,) * 8),
        "local-gate": dict(direct, weight_noc1=(3,) * 8),
        "local-up": dict(direct, weight_noc1=(7,) * 8),
        "local-pair": dict(direct, weight_noc1=(1 | 8,) * 8),
        "local-edge": dict(direct, weight_noc1=(7, 3, 3, 3) * 2),
        "local-banks": dict(direct, weight_noc1=(3, 0, 0, 0) * 2),
        "local-ends": dict(direct, weight_noc1=(7, 0, 0, 0) * 2, split_gate=True),
    }


def short_scores():
    """Gate score delivery with 56/56/16 or four 32-row planner batches."""
    controls = short_delivery()
    return {
        f"{name}-{when}": dict(controls[key], score_l1=mode)
        for name, key in (
            ("scores", "local-routes"),
            ("split", "local-split"),
            ("gate", "local-gate"),
            ("edge", "local-edge"),
        )
        for when, mode in (("rows56", 1), ("rows32", 2))
    }


def short_hold():
    """T128 trials with retained latent projections and direct expert outputs."""
    base = short_scores()["split-rows32"]
    early = dict(base, hold=3, panel=32)
    return {
        "hold-latent": dict(base, hold=1),
        "hold-products": dict(base, hold=2),
        "hold-both": dict(base, hold=3),
        "hold-early": early,
        "hold-twin": dict(early, twin=True),
        "hold-trim": dict(early, live_faces=16),
        "hold-faces": dict(early, live_faces=8),
        "hold-lanes": dict(early, live_faces=8, split_gate=False, weight_noc1=(3,) * 8),
        "hold-banks": dict(early, live_faces=8, weight_noc1=(7, 0, 0, 0) * 2),
    }


def short_flow():
    """Five-slot reuse and packet sizes for the existing high and low planes."""
    base = short_hold()["hold-early"]
    four = dict(base, burst=(4, 4))
    return {
        "flow-reuse": dict(base, reuse=True),
        "flow-2": dict(base, burst=(2, 2)),
        "flow-4": four,
        "flow-8": dict(base, burst=(8, 8)),
        "flow-16": dict(base, burst=(16, 16)),
        "flow-mixed": dict(base, burst=(4, 8)),
        "flow-both": dict(four, reuse=True),
        "flow-up": dict(four, weight_noc1=(39,) * 8),
        "flow-down": dict(four, weight_noc1=(57,) * 8),
    }


def short_pulse():
    """Keep every gate projection in place while moving a few weight streams."""
    base = short_hold()["hold-early"]
    cross = (32, 0, 0, 0, 16, 0, 0, 0)
    joined = dict(base, eight=True, fast_rank=True)
    return {
        "pulse-zero": dict(base, weight_noc1=(16, 0, 0, 0, 0, 0, 0, 0)),
        "pulse-up": dict(base, weight_noc1=(4, 0, 0, 0) * 2),
        "pulse-down": dict(base, weight_noc1=(8, 0, 0, 0) * 2),
        "pulse-cross": dict(base, weight_noc1=cross),
        "pulse-third": dict(base, weight_noc1=(8, 0, 0, 0, 16, 0, 4, 0)),
        "pulse-rank": dict(base, fast_rank=True),
        "pulse-eight": dict(base, eight=True),
        "pulse-join": joined,
        "pulse-all": dict(joined, reuse=True, burst=(4, 4), weight_noc1=cross),
    }


def short_planes():
    """Split selected banks' high and low planes across the two networks."""
    base = short_hold()["hold-early"]
    return {
        "planes-first": dict(base, planes=(1, 0, 3)),
        "planes-up": dict(base, planes=(17, 0, 3)),
        "planes-down": dict(base, planes=(0, 17, 3)),
        "planes-dual": dict(base, planes=(17, 17, 3)),
        "planes-edge": dict(base, planes=(81, 17, 3)),
        "planes-all": dict(base, planes=(255, 255, 3)),
        "planes-early": dict(base, planes=(17, 17, 4)),
        "planes-late": dict(base, planes=(17, 17, 2)),
        "planes-trim": dict(short_hold()["hold-trim"], planes=(17, 17, 3)),
    }


def short_carry():
    """Test either plane on the activation RISC and retain five-slot hits."""
    high = dict(short_hold()["hold-early"], high_planes=3)
    both = dict(high, planes=(255, 255, 3))
    joint = dict(both, reuse=True, fast_rank=True)
    return {
        "carry-up": dict(high, planes=(17, 0, 3)),
        "carry-down": dict(high, planes=(0, 17, 3)),
        "carry-dual": dict(high, planes=(17, 17, 3)),
        "carry-all": both,
        "carry-mix": dict(both, high_planes=1),
        "carry-reverse": dict(both, high_planes=2),
        "carry-first": dict(joint, planes=(17, 17, 3)),
        "carry-full": joint,
        "carry-low": dict(joint, high_planes=0),
        "carry-four": dict(joint, burst=(4, 4)),
        "carry-trim": dict(joint, live_faces=16),
    }


def short_packets():
    """Size contiguous plane reads with either one or two issuing RISCs."""
    paired = short_carry()
    bases = {
        "joint": dict(short_hold()["hold-early"], fast_rank=True, reuse=True),
        "low": paired["carry-low"],
        "high": paired["carry-full"],
    }
    return {
        f"packet-{name}-{size}": dict(config, burst=(size, size)) for name, config in bases.items() for size in (8, 16)
    }


def active_schedules():
    active = short_active()
    return {
        key: active[key]
        for key in ("route-five-both", "dot-five", "dot-five-all", "gate-split", "split-faces", "split-overlap")
    }


def short_schedules():
    pack = dict(lag=True, planner=True, pack=True)
    queue = dict(pack, plane_issue=2)
    gate = dict(lag=True, planner=True, panel=64, gate=True)
    return {
        "lag": dict(lag=True),
        "pack": pack,
        "queue": queue,
        "full": dict(queue, parallel_input=True),
        "lag_one": dict(lag=True, channel="one"),
        "lag_late2": dict(lag=True, channel="late2"),
        "lag_gate64": gate,
        "lag_gate64_one": dict(gate, channel="one"),
        "lag_gate64_late2": dict(gate, channel="late2"),
        "gate64_one": dict(gate, channel="one", pack=True),
        "gate64_late2": dict(gate, channel="late2", pack=True),
        "full64_late2": dict(gate, channel="late2", pack=True, plane_issue=2, parallel_input=True),
        **short_panels(),
        **active_schedules(),
        "split-rows32": short_scores()["split-rows32"],
        "hold-early": short_hold()["hold-early"],
        "planes-all": short_planes()["planes-all"],
        "carry-low": short_carry()["carry-low"],
        "flow-16": short_flow()["flow-16"],
        **short_packets(),
        "full64_one": dict(gate, channel="one", pack=True, plane_issue=2, parallel_input=True),
    }


def hidden_schedules():
    base = pipeline_schedules()["prefer4"]
    return {
        "prefer4": base,
        "hidden_pack": dict(pipeline_schedules()["norm24"], hidden_l1=True, local_pack=True),
        "prefer4_pack": dict(base, local_pack=True),
        "hidden4": dict(base, hidden_l1=True),
        "hidden4_pack": dict(base, hidden_l1=True, local_pack=True),
        "hidden4_reader_pack": dict(base, hidden_l1=True, local_pack=True, hidden_reader=True),
        **{
            f"hidden4{reader}_{mode}_pack": dict(
                base,
                hidden_l1=True,
                local_pack=True,
                hidden_reader=bool(reader),
                expanded_l1=mode != "gains",
                combine_gains=mode != "direct",
            )
            for reader in ("", "_reader")
            for mode in ("direct", "gains", "both")
        },
    }


def prefix_schedules():
    name = "hidden4_reader_both_pack"
    base = hidden_schedules()[name]
    return {name: base, **{f"prefix{rows}": dict(base, norm_prefix=rows) for rows in (32, 64)}}


def medium_schedules():
    """T1024 and T2048 use native 128-row projection panels and shorter lane lists."""
    plan = prefix_schedules()["prefix32"]
    peer = dict(plan, peer_reads=(3, 3, 2))
    mix = dict(peer, input_mix=2)
    replica = dict(mix, front_replica=1)
    return {
        "medium_plan": plan,
        "medium_peer": peer,
        "medium_mix": mix,
        "medium_replica": replica,
        "medium_gate": dict(replica, front_gate=True),
        "medium_lead": dict(replica, early_odd=16),
        "medium_stream": dict(replica, stream_groups=(2, 2, 0)),
        "medium_after": dict(replica, stream_groups=(0, 0, 1)),
        "medium_full": dict(replica, stream_groups=(2, 2, 1)),
    }


def replica_schedules():
    base = prefix_schedules()["prefix32"]
    shared = dict(base, front_half=True, front_gate=True, front_replica=1)
    mixed = dict(shared, input_mix=2)
    return {
        "prefix32": base,
        "front_pair": dict(shared, front_replica=2),
        "front_mix": mixed,
        "front_pair_mix": dict(mixed, front_replica=2),
        "front_mix16": dict(mixed, early_odd=16),
        "front_pair_mix16": dict(mixed, front_replica=2, early_odd=16),
        "prefix_repeat": base.copy(),
    }


def column_schedules():
    base = prefix_schedules()["prefix32"]
    plain = dict(base, front_half=True, front_gate=True, input_mix=2)
    paired = dict(plain, pair_columns=3)
    lead = dict(paired, early_odd=16)
    return {
        "prefix32": base,
        "front_mix16": replica_schedules()["front_mix16"],
        "plain_mix16": dict(plain, early_odd=16),
        "columns_mix": paired,
        "columns_mix16": lead,
        "columns_peer16": dict(lead, peer_reads=(3, 3, 2)),
        "prefix_repeat": base.copy(),
    }


def cast_schedules():
    """Two four-worker multicast rectangles on each routed stage."""
    base = column_schedules()["columns_peer16"]
    return {
        "cast_control": base,
        **{
            f"cast{layout}_{name}": dict(
                base, cast_layout=layout, cast_lag=lag, peer_reads=() if lag else base["peer_reads"], **opts
            )
            for layout in (1, 2)
            for name, lag, opts in (
                ("place", 0, {}),
                ("one", 1, {}),
                ("two", 2, {}),
                ("pull", 1, dict(half_transport=1)),
                ("join", 1, dict(half_transport=3, norm_prefix=64, split_expand=2)),
                ("both", 2, dict(half_transport=3, norm_prefix=64, split_expand=2)),
            )
        },
        "cast_repeat": base.copy(),
    }


def peer_schedules():
    base = prefix_schedules()["prefix32"]
    mixed = replica_schedules()["front_mix"]
    return {
        "prefix32": base,
        "prefix_peer": dict(base, peer_reads=(3, 3, 2)),
        "prefix_guard": dict(base, peer_reads=(4, 4, 2), peer_guard=True),
        "front_mix": mixed,
        "front_peer": dict(mixed, peer_reads=(3, 3, 2)),
        "front_guard": dict(mixed, peer_reads=(4, 4, 2), peer_guard=True),
        "prefix_repeat": base.copy(),
    }


def half_schedules():
    base = peer_schedules()["front_peer"]
    lead = dict(base, early_odd=16)
    both = dict(lead, half_transport=3, norm_prefix=64)
    join = dict(both, split_expand=2)
    pulse = dict(join, packet_headers=2, early_odd=28)
    return {
        "front_mix16": replica_schedules()["front_mix16"],
        "front_peer": base,
        "front_peer16": lead,
        "half_pull": dict(lead, half_transport=1),
        "half_receive": dict(lead, half_transport=2, norm_prefix=64),
        "half_both": both,
        "half_join": join,
        "half_pulse": pulse,
        "half_pair_join": dict(join, lane_tilers=(16, 2)),
        "half_pair_pulse": dict(pulse, lane_tilers=(16, 2)),
        "front_peer_repeat": base.copy(),
    }


def path_schedules():
    """Balance T4096 weight traffic and activation reads across both dedicated NoCs."""
    half = half_schedules()["half_both"]
    rank = rank_schedules()["rank_peer"]
    names = ("hops", "only", "up", "down", "any", "light", "mixed")
    return {
        "half_both": half,
        **{f"paths_{name}": dict(half, peer_paths=name) for name in names},
        "rank_peer": rank,
        "paths_rank_light": dict(rank, peer_paths="light"),
        "paths_rank_mixed": dict(rank, peer_paths="mixed"),
        "paths_repeat": half.copy(),
    }


def ready_schedules():
    """Probe skew between the eight activation sources on each T4096 lane."""
    half = half_schedules()["half_both"]
    rank = rank_schedules()["rank_sort"]
    return {
        "half_both": half,
        "ready_up": dict(half, peer_schedule=(1, 0)),
        "ready_down": dict(half, peer_schedule=(2, 0)),
        "ready_both": dict(half, peer_schedule=(3, 0)),
        "ready_all": dict(half, peer_schedule=(7, 0)),
        **{f"ready_vc{i}": dict(half, peer_schedule=(0, i)) for i in (1, 2, 3)},
        "ready_mix": dict(half, peer_schedule=(3, 2)),
        "rank_sort": rank,
        "ready_rank": dict(rank, peer_schedule=(3, 0)),
        "ready_rank_mix": dict(rank, peer_schedule=(3, 2)),
        "ready_repeat": half.copy(),
    }


def low_schedules():
    """Overlap the low plane with activation exchange on selected T4096 workers."""
    base = team_schedules()
    half = base["half_both"]
    return {
        "half_both": half,
        **{f"low_{name}": dict(half, low_plane=name) for name in ("up", "down", "both", "fixed", "balanced")},
        "team_three": base["team_three"],
        "low_team": dict(base["team_three"], low_plane="balanced"),
        "low_repeat": half.copy(),
    }


def team_schedules():
    """Use the sixteen TP helper readers for concurrent T4096 expert selection."""
    cases = rank_schedules()
    pair, fast = cases["rank_pair"], cases["rank_sort"]
    return {
        "half_both": cases["half_both"],
        "rank_pair": pair,
        "rank_sort": fast,
        "team_three": dict(pair, route_team=216),
        "team_four": dict(pair, route_team=288),
        "team_sort": dict(fast, route_team=216),
        "team_overlap": dict(fast, route_team=216, projection_overlap=3),
        "team_unroll": dict(cases["rank_unroll"], route_team=216),
        "team_repeat": cases["half_both"].copy(),
    }


def window_schedules():
    """Overlap two gathers on each 4096-row routed projection."""
    base = rank_schedules()["rank_block_push"]
    return {
        "rank_block_push": base,
        "window_size": dict(base, gather_window=(1, 1)),
        "window_up": dict(base, gather_window=(2, 0)),
        "window_down": dict(base, gather_window=(0, 3)),
        "window_peer": dict(base, gather_window=(2, 2)),
        "window_latent": dict(base, gather_window=(2, 3)),
        "window_split": dict(base, gather_window=(2, 3), peer_planes=(1, 1)),
        "window_repeat": base.copy(),
    }


def plane_schedules():
    """Separate expert plane credits while serving tagged activation reads."""
    base = rank_schedules()["rank_block_push"]
    return {
        "rank_block_push": base,
        "planes_split": dict(base, peer_planes=(1, 1)),
        "planes_defer": dict(base, peer_planes=(2, 2)),
        "planes_lead": dict(base, peer_planes=(3, 3)),
        "planes_burst": dict(base, peer_planes=(4, 4)),
        "planes_up": dict(base, peer_planes=(3, 0)),
        "planes_down": dict(base, peer_planes=(0, 3)),
        "planes_repeat": base.copy(),
    }


def rank_schedules():
    """T4096 selector and planner handoff with the half-panel TP schedule."""
    half = half_schedules()["half_both"]
    pair = dict(column_schedules()["columns_peer16"], half_transport=3, norm_prefix=64)
    return {
        "half_both": half,
        "rank_peer": dict(half, selector_schedule=(9, 1, 0)),
        "rank_pair": pair,
        "rank_sort": dict(pair, selector_schedule=(9, 1, 0)),
        "rank_unroll": dict(pair, selector_schedule=(13, 1, 0)),
        "rank_block": dict(pair, selector_schedule=(9, 4, 0)),
        "rank_push": dict(pair, selector_schedule=(9, 1, 1)),
        "rank_block_push": dict(pair, selector_schedule=(9, 4, 1)),
        "rank_repeat": half.copy(),
    }


def partial_schedules():
    """Keep the lane permutation and full tile stride for 1–16 live rows."""
    base = peer_schedules()["front_peer"]
    single = dict(base, lane_tilers=(16, 1))
    half = half_schedules()["half_both"]
    return {
        "front_peer": base,
        "partial_up": dict(base, partial_rows=1),
        "partial_up_faces": dict(base, partial_rows=5),
        "tiler_single": single,
        "partial_down": dict(single, partial_rows=2),
        "partial_dots": dict(single, partial_rows=3),
        "partial_faces": dict(single, partial_rows=7),
        "half_both": half,
        "partial_half_up": dict(half, partial_rows=5),
        "partial_half_dots": dict(half, lane_tilers=(16, 1), partial_rows=3),
        "partial_half_faces": dict(half, lane_tilers=(16, 1), partial_rows=7),
        "front_peer_repeat": base.copy(),
    }


def triple_schedules():
    controls = half_schedules()
    base = controls["front_peer"]
    join = controls["half_join"]
    return {
        "front_mix16": controls["front_mix16"],
        "front_peer": base,
        "triple_same": dict(base, triple_queue=1),
        "triple_ahead": dict(base, triple_queue=2),
        "triple_high": dict(base, triple_queue=3),
        "triple_lead": dict(controls["front_peer16"], triple_queue=2),
        "triple_pair": dict(base, lane_tilers=(16, 2), triple_queue=2),
        "half_join": join,
        "triple_join": dict(join, triple_queue=2),
        "triple_join_high": dict(join, triple_queue=3),
        "front_peer_repeat": base.copy(),
    }


def residual_schedules():
    fast = replica_schedules()["front_mix16"]
    pair = dict(peer_schedules()["front_peer"], lane_tilers=(16, 2), early_odd=16)
    pulse = dict(early_odd=28, packet_headers=2)
    return {
        "front_mix16": fast,
        "res_read": dict(fast, residual_stream=1),
        "res_ahead": dict(fast, residual_stream=2),
        "res_read28": dict(fast, residual_stream=1, **pulse),
        "res_ahead28": dict(fast, residual_stream=2, **pulse),
        "res_pair": pair,
        "res_pair_read": dict(pair, residual_stream=1),
        "res_pair_ahead": dict(pair, residual_stream=2),
        "res_pair_read28": dict(pair, residual_stream=1, **pulse),
        "res_pair_ahead28": dict(pair, residual_stream=2, **pulse),
        "front_mix16_repeat": fast.copy(),
    }


def tiler_schedules():
    base = peer_schedules()["front_peer"]
    pair = dict(base, lane_tilers=(16, 2))
    return {
        "front_peer": base,
        "tiler_single": dict(base, lane_tilers=(16, 1)),
        "tiler_pair": pair,
        "tiler_far": dict(base, lane_tilers=(24, 2)),
        "tiler_up2": dict(pair, group_batch=(2, 1)),
        "tiler_ahead": dict(pair, stream_groups=(0, 0, 1)),
        "tiler_full": dict(pair, stream_groups=(2, 2, 1)),
        "front_peer_repeat": base.copy(),
    }


def fanout_schedules():
    """Reuse the atomic command for eight unicast arrivals at the same local address."""
    base = sum_schedules()
    half = base["half_both"]
    return {
        "half_both": half,
        "fanout_up": dict(half, peer_fanout=1),
        "fanout_down": dict(half, peer_fanout=2),
        "fanout_both": dict(half, peer_fanout=3),
        "fanout_all": dict(half, peer_fanout=7),
        "product_both": base["product_both"],
        "fanout_product": dict(base["product_both"], peer_fanout=7),
        "sum_overlap": base["sum_overlap"],
        "fanout_sum": dict(base["sum_overlap"], peer_fanout=7),
        "gather_mixed": base["gather_mixed"],
        "fanout_gather": dict(base["gather_mixed"], peer_fanout=7),
        "low_balanced": base["low_balanced"],
        "fanout_low": dict(base["low_balanced"], peer_fanout=7),
        "team_three": base["team_three"],
        "fanout_team": dict(base["team_three"], peer_fanout=7),
        "fanout_repeat": half.copy(),
    }


def sum_schedules():
    """Overlap the ten product reads with weighted accumulation on the fourth worker."""
    base = product_schedules()
    half = base["half_both"]
    return {
        "half_both": half,
        "sum_split": dict(half, sum_reader=1),
        "sum_overlap": dict(half, sum_reader=2),
        "product_both": base["product_both"],
        "sum_product": dict(base["product_both"], sum_reader=2),
        "gather_mixed": base["gather_mixed"],
        "sum_gather": dict(base["gather_mixed"], sum_reader=2),
        "low_balanced": base["low_balanced"],
        "sum_low": dict(base["low_balanced"], sum_reader=2),
        "team_three": base["team_three"],
        "sum_team": dict(base["team_three"], sum_reader=2),
        "sum_repeat": half.copy(),
    }


def product_schedules():
    """Reuse DRAM bank addresses across 192-byte W2 inputs and outputs."""
    base = gather_schedules()
    half = base["half_both"]
    return {
        "half_both": half,
        "product_write": dict(half, product_dma=1),
        "product_read": dict(half, product_dma=2),
        "product_both": dict(half, product_dma=3),
        "gather_mixed": base["gather_mixed"],
        "product_ahead": dict(base["gather_mixed"], product_dma=3),
        "low_balanced": base["low_balanced"],
        "product_low": dict(base["low_balanced"], product_dma=3),
        "team_three": base["team_three"],
        "product_team": dict(base["team_three"], product_dma=3),
        "product_repeat": half.copy(),
    }


def gather_schedules():
    """Issue ready T4096 activation stripes before the preceding output finishes."""
    base = team_schedules()
    half = base["half_both"]
    return {
        "half_both": half,
        "gather_up": dict(half, gather_ahead=(1, 0)),
        "gather_poll": dict(half, gather_ahead=(2, 0)),
        "gather_latent": dict(half, gather_ahead=(0, 4)),
        "gather_down": dict(half, gather_ahead=(0, 5)),
        "gather_mixed": dict(half, gather_ahead=(1, 5)),
        "gather_early": dict(half, gather_ahead=(2, 6)),
        "low_balanced": dict(half, low_plane="balanced"),
        "gather_low": dict(half, low_plane="balanced", gather_ahead=(1, 5)),
        "team_three": base["team_three"],
        "gather_team": dict(base["team_three"], gather_ahead=(1, 5)),
        "gather_repeat": half.copy(),
    }


def stream_schedules():
    base = peer_schedules()["front_peer"]
    return {
        "front_peer": base,
        "stream_both": dict(base, stream_groups=(2, 2, 0)),
        "stream_high": dict(base, stream_groups=(1, 1, 0)),
        "stream_after": dict(base, stream_groups=(0, 0, 1)),
        "stream_before": dict(base, stream_groups=(0, 0, 2)),
        "stream_full": dict(base, stream_groups=(2, 2, 1)),
        "stream_early": dict(base, stream_groups=(2, 2, 2)),
        "front_peer_repeat": base.copy(),
    }


def odd_schedules():
    base = prefix_schedules()["prefix32"]
    return {
        "prefix32": base,
        "lead8": dict(base, early_odd=8),
        "lead16": dict(base, early_odd=16),
        "shortcut20": dict(base, register_rms=(2, 0)),
        "lead16_shortcut20": dict(base, early_odd=16, register_rms=(2, 0)),
        "prefix_repeat": base.copy(),
    }


def drain_schedules():
    base = prefix_schedules()["prefix32"]
    return {
        "prefix32": base,
        **{f"drain{d}": dict(base, lane_drain=d) for d in (4, 5, 6)},
        "prefix_repeat": base.copy(),
    }


def split_expansion_schedules():
    ref = "hidden4_reader_both_pack"
    base = hidden_schedules()[ref]
    return {
        ref: base,
        **{
            f"join{prefix or ''}{'_late' if join==2 else ''}": dict(base, norm_prefix=prefix, split_expand=join)
            for join in (1, 2)
            for prefix in (0, 64)
        },
    }


def tagged_schedules():
    name = "hidden4_reader_both_pack"
    base = hidden_schedules()[name]
    return {
        name: base,
        **{
            f"tag{tag}{suffix}": dict(base, tagged_input=tag, input_mix=mix)
            for tag in range(4)
            for suffix, mix in (("", 0), ("_mix", 2), ("_shortcut", 3), ("_shared", 4))
            if tag and not mix or tag in (0, 3) and mix
        },
    }


def available():
    return {
        **local_schedules(),
        **channel_schedules(),
        **pipeline_schedules(),
        **hidden_schedules(),
        **tagged_schedules(),
        **prefix_schedules(),
        **drain_schedules(),
        **odd_schedules(),
        **replica_schedules(),
        **peer_schedules(),
        "front_peer16": dict(peer_schedules()["front_peer"], early_odd=16),
        **column_schedules(),
        **cast_schedules(),
        **stream_schedules(),
        **gather_schedules(),
        **product_schedules(),
        **sum_schedules(),
        **fanout_schedules(),
        **tiler_schedules(),
        **residual_schedules(),
        **half_schedules(),
        **partial_schedules(),
        **rank_schedules(),
        **plane_schedules(),
        **window_schedules(),
        **team_schedules(),
        **low_schedules(),
        **ready_schedules(),
        **path_schedules(),
        **triple_schedules(),
        **split_expansion_schedules(),
    }
