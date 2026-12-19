# SPDX-License-Identifier: Apache-2.0
"""Prompt trials and independent host checks of local slot reuse."""


def short_schedules():
    from ...read_channels import (
        short_active,
        short_carry,
        short_delivery,
        short_flow,
        short_hold,
        short_panels,
        short_planes,
        short_pulse,
        short_scores,
    )

    front = dict(planner=True, parallel_input=True)
    both = dict(front, lag=True)
    packed = dict(planner=True, lag=True, pack=True)
    panels = short_panels()
    return {
        "planner": dict(planner=True),
        "front": front,
        "lag": dict(lag=True),
        "front-lag": both,
        "packet": dict(plane_issue=1),
        "queue": dict(plane_issue=2),
        "queue-large": dict(plane_issue=3),
        "lag-queue": dict(lag=True, plane_issue=2),
        "front-queue": dict(front, plane_issue=2),
        "full": dict(both, plane_issue=2),
        "full-pack": dict(both, plane_issue=2, pack=True),
        "full-large": dict(both, plane_issue=3),
        "lag-pack": packed,
        "lag-gate32": dict(planner=True, lag=True, panel=32, gate=True),
        "lag-gate64": dict(planner=True, lag=True, panel=64, gate=True),
        "panel32": dict(packed, panel=32),
        "panel64": dict(packed, panel=64),
        "gate": dict(packed, gate=True),
        "gate32": dict(packed, gate=True, panel=32),
        "gate64": dict(packed, gate=True, panel=64),
        "full64": dict(both, plane_issue=2, pack=True, panel=64, gate=True),
        **panels,
        **short_active(),
        **short_delivery(),
        **short_scores(),
        **short_hold(),
        **short_flow(),
        **short_pulse(),
        **short_planes(),
        **short_carry(),
        **{
            f"{name}-{channel}": dict(options, channel=channel)
            for channel in ("one", "late2")
            for name, options in (
                ("lag", dict(lag=True)),
                ("lag-gate32", dict(planner=True, lag=True, panel=32, gate=True)),
                ("lag-gate64", dict(planner=True, lag=True, panel=64, gate=True)),
                ("gate64", dict(packed, gate=True, panel=64)),
                ("full64", dict(both, plane_issue=2, pack=True, panel=64, gate=True)),
            )
        },
    }


# The low-plane mask uses W1 bits 0..2 and W2 bits 3..5 per bank.
# The final two masks optionally assign the eight activation sources
# per destination. The balanced case partitions both sets of flows.
_LOW_BANKS = (11, 26, 38, 7, 42, 42, 26, 42)
LOW_PLANES = {
    "up": ((7,) * 8, (), ()),
    "down": ((56,) * 8, (), ()),
    "both": ((63,) * 8, (), ()),
    "fixed": (_LOW_BANKS, (), ()),
    "balanced": (
        _LOW_BANKS,
        (16, 64, 80, 32, 0, 100, 0, 128, 68, 0, 32, 32, 25, 13, 19, 35, 7, 19, 200, 13, 19, 138, 7, 19),
        (68, 13, 13, 7, 7, 11, 192, 13, 136, 35, 8, 42, 76, 14, 14, 20, 2, 208, 136, 12, 176, 42, 14, 11),
    ),
}


# Each six-bit bank mask moves complete weight readers to NoC1.
# The low three bits select W1 lanes 0–2 and the high three select
# W2. A worker's writer uses the opposite port. The other two rows
# assign the eight source banks to each W1 and W2 reader, indexed by
# 3 * bank + lane. Empty tuples retain the usual peer placement.
#
# Fixed alternatives from a directed traffic model over candidate
# Blackhole worker maps and both DRAM endpoint families. "hops" keeps
# the weight readers on NoC0. "only" tests the same port changes as
# "any" with the normal peer lists. "up" and "down" move readers on
# one stage. "light" gives the mean load more weight than peak load.
# "mixed" moves two readers per bank.
PEER_PATHS = {
    "hops": (
        (),
        (81, 80, 84, 48, 80, 69, 192, 200, 100, 168, 32, 40, 21, 13, 25, 35, 7, 19, 200, 11, 14, 138, 11, 26),
        (76, 13, 13, 7, 7, 7, 138, 14, 168, 35, 8, 35, 196, 196, 14, 16, 50, 208, 136, 196, 176, 42, 42, 11),
    ),
    "only": (
        (2, 32, 4, 4, 32, 2, 8, 8),
        (),
        (),
    ),
    "up": (
        (2, 4, 4, 1, 2, 2, 2, 2),
        (80, 35, 64, 32, 0, 138, 0, 0, 19, 69, 32, 0, 17, 48, 19, 34, 112, 19, 200, 80, 26, 136, 208, 26),
        (4, 13, 13, 7, 7, 14, 64, 13, 136, 34, 0, 35, 4, 14, 7, 2, 0, 208, 136, 4, 176, 8, 14, 138),
    ),
    "down": (
        (8, 32, 32, 16, 32, 8, 32, 8),
        (16, 0, 64, 32, 0, 100, 0, 0, 64, 0, 32, 0, 25, 13, 19, 35, 5, 19, 200, 13, 22, 138, 7, 26),
        (49, 13, 13, 7, 7, 16, 64, 13, 84, 35, 208, 42, 196, 14, 144, 161, 2, 208, 136, 8, 13, 193, 14, 11),
    ),
    "any": (
        (2, 32, 4, 4, 32, 2, 8, 8),
        (16, 35, 64, 0, 0, 100, 0, 0, 145, 0, 32, 21, 25, 7, 19, 35, 208, 19, 200, 13, 26, 138, 7, 26),
        (4, 13, 13, 7, 11, 16, 64, 13, 136, 34, 0, 42, 196, 14, 176, 20, 2, 208, 69, 12, 176, 193, 14, 42),
    ),
    "light": (
        (8, 32, 4, 8, 32, 8, 8, 32),
        (80, 208, 80, 48, 80, 100, 192, 200, 19, 168, 32, 40, 21, 13, 19, 35, 7, 19, 74, 11, 28, 138, 7, 26),
        (48, 13, 13, 7, 7, 0, 138, 14, 168, 200, 8, 35, 196, 196, 176, 168, 50, 208, 69, 200, 176, 42, 42, 80),
    ),
    "mixed": (
        (6, 48, 40, 12, 34, 10, 18, 40),
        (80, 11, 138, 112, 16, 100, 64, 224, 64, 160, 32, 133, 25, 16, 21, 11, 80, 19, 74, 80, 21, 138, 35, 19),
        (76, 13, 13, 7, 208, 0, 20, 14, 69, 200, 8, 35, 76, 196, 16, 168, 50, 208, 136, 49, 176, 193, 26, 0),
    ),
}


def schedules():
    both = dict(packed_split=True, tilize_latent=True)
    all_three = dict(both, lane_reuse=96)
    compact = dict(all_three, compact_split=True)
    local = dict(compact, norm_l1=24)
    handoff = dict(local, prefer_lane=4, hidden_l1=True, hidden_reader=True, expanded_l1=True, combine_gains=True)
    mixed = dict(handoff, norm_prefix=32, front_half=True, front_gate=True, input_mix=2, peer_reads=(3, 3, 2))
    replica = dict(mixed, front_replica=1)
    columns = dict(mixed, pair_columns=3, early_odd=16)
    assist = dict(mixed, pair_columns=3, projection_overlap=3, assist_input=True)
    # The last two columns select the W1 activation and first normalized panel.
    return {
        "all_late2": ({}, 0, 128),
        "split": (dict(packed_split=True), 0, 128),
        "tilize": (dict(tilize_latent=True), 0, 128),
        "reuse": (dict(lane_reuse=96), 0, 128),
        "split-reuse": (dict(packed_split=True, lane_reuse=96), 0, 128),
        "both": (both, 0, 128),
        "both-pack": (both, 2, 128),
        "all-three": (all_three, 0, 128),
        "all-three-pack": (all_three, 2, 128),
        "all-three-half": (all_three, 0, 64),
        "compact": (compact, 0, 128),
        "compact-pack": (compact, 2, 128),
        "norm32": (dict(compact, norm_l1=32), 0, 128),
        "norm24": (local, 0, 128),
        "norm24-pack": (local, 2, 128),
        "prefix32": (dict(handoff, norm_prefix=32), 2, 128),
        **{
            f"partial-{name}": (dict(replica, **opts), 2, 128)
            for name, opts in (
                ("base", {}),
                ("up", dict(partial_rows=1)),
                ("up-faces", dict(partial_rows=5)),
                ("single", dict(lane_tilers=(16, 1))),
                ("down", dict(lane_tilers=(16, 1), partial_rows=2)),
                ("dots", dict(lane_tilers=(16, 1), partial_rows=3)),
                ("faces", dict(lane_tilers=(16, 1), partial_rows=7)),
            )
        },
        **{
            f"partial-half-{name}": (
                dict(replica, early_odd=16, half_transport=3, norm_prefix=64, **opts),
                2,
                128,
            )
            for name, opts in (
                ("base", {}),
                ("up", dict(partial_rows=5)),
                ("dots", dict(lane_tilers=(16, 1), partial_rows=3)),
                ("faces", dict(lane_tilers=(16, 1), partial_rows=7)),
            )
        },
        **{
            f"low-{name}": (dict(replica, early_odd=16, half_transport=3, norm_prefix=64, low_plane=name), 2, 128)
            for name in LOW_PLANES
        },
        "low-team": (dict(columns, half_transport=3, norm_prefix=64, route_team=216, low_plane="balanced"), 2, 128),
        **{
            f"team-{name}": (dict(columns, half_transport=3, norm_prefix=64, route_team=rows, **opts), 2, 128)
            for name, rows, opts in (
                ("three", 216, {}),
                ("four", 288, {}),
                ("sort", 216, dict(selector_schedule=(9, 1, 0))),
                ("overlap", 216, dict(selector_schedule=(9, 1, 0), projection_overlap=3)),
                ("unroll", 216, dict(selector_schedule=(13, 1, 0))),
            )
        },
        **{
            f"window-{name}": (
                dict(columns, half_transport=3, norm_prefix=64, selector_schedule=(9, 4, 1), **options),
                2,
                128,
            )
            for name, options in (
                ("size", dict(gather_window=(1, 1))),
                ("up", dict(gather_window=(2, 0))),
                ("down", dict(gather_window=(0, 3))),
                ("peer", dict(gather_window=(2, 2))),
                ("latent", dict(gather_window=(2, 3))),
                ("split", dict(gather_window=(2, 3), peer_planes=(1, 1))),
            )
        },
        **{
            f"planes-{name}": (
                dict(columns, half_transport=3, norm_prefix=64, selector_schedule=(9, 4, 1), peer_planes=modes),
                2,
                128,
            )
            for name, modes in (
                ("split", (1, 1)),
                ("defer", (2, 2)),
                ("lead", (3, 3)),
                ("burst", (4, 4)),
                ("up", (3, 0)),
                ("down", (0, 3)),
            )
        },
        **{
            f"rank-{name}": (dict(settings, early_odd=16, half_transport=3, norm_prefix=64, **opts), 2, 128)
            for name, settings, opts in (
                ("base", replica, {}),
                ("peer", replica, dict(selector_schedule=(9, 1, 0))),
                ("pair", columns, {}),
                ("sort", columns, dict(selector_schedule=(9, 1, 0))),
                ("unroll", columns, dict(selector_schedule=(13, 1, 0))),
                ("block", columns, dict(selector_schedule=(9, 4, 0))),
                ("push", columns, dict(selector_schedule=(9, 1, 1))),
                ("block-push", columns, dict(selector_schedule=(9, 4, 1))),
            )
        },
        **{
            f"ready-{name}": (dict(replica, early_odd=16, half_transport=3, norm_prefix=64, **opts), 2, 128)
            for name, opts in (
                ("base", {}),
                ("up", dict(peer_schedule=(1, 0))),
                ("down", dict(peer_schedule=(2, 0))),
                ("both", dict(peer_schedule=(3, 0))),
                ("all", dict(peer_schedule=(7, 0))),
                ("vc1", dict(peer_schedule=(0, 1))),
                ("vc2", dict(peer_schedule=(0, 2))),
                ("vc3", dict(peer_schedule=(0, 3))),
                ("mix", dict(peer_schedule=(3, 2))),
            )
        },
        **{
            f"ready-rank{suffix}": (
                dict(columns, half_transport=3, norm_prefix=64, selector_schedule=(9, 1, 0), peer_schedule=(3, shift)),
                2,
                128,
            )
            for suffix, shift in (("", 0), ("-mix", 2))
        },
        **{
            f"paths-{name}": (
                dict(
                    replica,
                    early_odd=16,
                    half_transport=3,
                    norm_prefix=64,
                    peer_paths=name if name != "base" else "",
                ),
                2,
                128,
            )
            for name in ("base", *PEER_PATHS)
        },
        **{
            f"paths-rank-{name}": (
                dict(
                    replica,
                    early_odd=16,
                    half_transport=3,
                    norm_prefix=64,
                    peer_paths=name,
                    selector_schedule=(9, 1, 0),
                ),
                2,
                128,
            )
            for name in ("light", "mixed")
        },
        "cast-control": (columns, 2, 128),
        **{
            f"cast{layout}-{name}": (
                dict(columns, cast_layout=layout, cast_lag=lag, peer_reads=() if lag else mixed["peer_reads"], **opts),
                2,
                128,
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
        **{
            f"triple-{base}-{name}": (dict(settings, triple_queue=mode), 2, 128)
            for base, settings in (
                ("peer", replica),
                ("lead", dict(replica, early_odd=16)),
                ("join", dict(replica, early_odd=16, half_transport=3, norm_prefix=64, split_expand=2)),
                ("pair", dict(replica, lane_tilers=(16, 2))),
            )
            for name, mode in (("base", 0), ("same", 1), ("ahead", 2), ("high", 3))
        },
        **{
            f"half-{base}-{name}": (dict(settings, **opts), 2, 128)
            for base, settings in (
                ("peer", replica),
                ("pair", dict(replica, lane_tilers=(16, 2))),
                ("single", dict(replica, lane_tilers=(16, 1))),
            )
            for name, opts in (
                ("base", {}),
                ("lead", dict(early_odd=16)),
                ("pull", dict(early_odd=16, half_transport=1)),
                ("receive", dict(early_odd=16, half_transport=2, norm_prefix=64)),
                ("both", dict(early_odd=16, half_transport=3, norm_prefix=64)),
                ("join", dict(early_odd=16, half_transport=3, norm_prefix=64, split_expand=2)),
                ("pulse", dict(early_odd=28, half_transport=3, norm_prefix=64, split_expand=2, packet_headers=2)),
                ("read", dict(early_odd=16, half_transport=3, norm_prefix=64, split_expand=2, residual_stream=1)),
            )
        },
        **{
            f"res-{base}-{name}": (dict(settings, residual_stream=reader, **opts), 2, 128)
            for base, settings in (
                ("mix", replica),
                ("pair", dict(replica, lane_tilers=(16, 2))),
                ("single", dict(replica, lane_tilers=(16, 1))),
                ("plain", dict(replica, peer_reads=())),
                ("fast", dict(replica, peer_reads=(), early_odd=16)),
                ("pair16", dict(replica, lane_tilers=(16, 2), early_odd=16)),
            )
            for name, reader, opts in (
                ("base", 0, {}),
                ("read", 1, {}),
                ("ahead", 2, {}),
                ("lead", 0, dict(early_odd=28)),
                ("pulse", 0, dict(early_odd=28, packet_headers=2)),
                ("read16", 1, dict(early_odd=16, packet_headers=2)),
                ("read28", 1, dict(early_odd=28, packet_headers=2)),
                ("ahead28", 2, dict(early_odd=28, packet_headers=2)),
            )
        },
        **{
            f"tiler-{base}-{name}": (dict(settings, lane_tilers=tilers, **opts), 2, 128)
            for base, settings in (
                ("mix", replica),
                ("assist", assist),
                ("guard", dict(replica, peer_reads=(4, 4, 2), peer_guard=True)),
                ("join", dict(handoff, split_expand=2, norm_prefix=64, peer_reads=(3, 3, 2))),
            )
            for name, tilers, opts in (
                ("base", (), {}),
                ("single", (16, 1), {}),
                ("pair", (16, 2), {}),
                ("near", (8, 2), {}),
                ("far", (24, 2), {}),
                ("up2", (16, 2), dict(group_batch=(2, 1))),
                ("ahead", (16, 2), dict(stream_groups=(0, 0, 1))),
                ("full", (16, 2), dict(stream_groups=(2, 2, 1))),
            )
        },
        **{
            f"fanout-{name}": (
                dict(replica, early_odd=16, half_transport=3, norm_prefix=64, peer_fanout=mode, **opts),
                2,
                128,
            )
            for name, mode, opts in (
                ("up", 1, {}),
                ("down", 2, {}),
                ("both", 3, {}),
                ("all", 7, {}),
                ("product", 7, dict(product_dma=3)),
                ("sum", 7, dict(sum_reader=2)),
                ("gather", 7, dict(gather_ahead=(1, 5))),
                ("low", 7, dict(low_plane="balanced")),
            )
        },
        "fanout-team": (
            dict(columns, half_transport=3, norm_prefix=64, route_team=216, peer_fanout=7),
            2,
            128,
        ),
        **{
            f"sum-{name}": (
                dict(replica, early_odd=16, half_transport=3, norm_prefix=64, sum_reader=mode, **opts),
                2,
                128,
            )
            for name, mode, opts in (
                ("split", 1, {}),
                ("overlap", 2, {}),
                ("product", 2, dict(product_dma=3)),
                ("gather", 2, dict(gather_ahead=(1, 5))),
                ("low", 2, dict(low_plane="balanced")),
            )
        },
        "sum-team": (
            dict(columns, half_transport=3, norm_prefix=64, route_team=216, sum_reader=2),
            2,
            128,
        ),
        **{
            f"product-{name}": (
                dict(replica, early_odd=16, half_transport=3, norm_prefix=64, product_dma=mode, **opts),
                2,
                128,
            )
            for name, mode, opts in (
                ("write", 1, {}),
                ("read", 2, {}),
                ("both", 3, {}),
                ("ahead", 3, dict(gather_ahead=(1, 5))),
                ("low", 3, dict(low_plane="balanced")),
            )
        },
        "product-team": (
            dict(columns, half_transport=3, norm_prefix=64, route_team=216, product_dma=3),
            2,
            128,
        ),
        **{
            f"gather-{name}": (
                dict(replica, early_odd=16, half_transport=3, norm_prefix=64, gather_ahead=mode),
                2,
                128,
            )
            for name, mode in (
                ("up", (1, 0)),
                ("poll", (2, 0)),
                ("latent", (0, 4)),
                ("down", (0, 5)),
                ("mixed", (1, 5)),
                ("early", (2, 6)),
            )
        },
        "gather-low": (
            dict(replica, early_odd=16, half_transport=3, norm_prefix=64, low_plane="balanced", gather_ahead=(1, 5)),
            2,
            128,
        ),
        "gather-team": (
            dict(columns, half_transport=3, norm_prefix=64, route_team=216, gather_ahead=(1, 5)),
            2,
            128,
        ),
        **{
            f"stream-{base}-{name}": (dict(settings, stream_groups=opts), 2, 128)
            for base, settings in (
                ("mix", replica),
                ("assist", assist),
                ("guard", dict(replica, peer_reads=(4, 4, 2), peer_guard=True)),
            )
            # W1 lead, W2 lead (one or both planes), W2 scatter point.
            for name, opts in (
                ("base", ()),
                ("up", (2, 0, 0)),
                ("down", (0, 2, 0)),
                ("both", (2, 2, 0)),
                ("high", (1, 1, 0)),
                ("before", (0, 0, 2)),
                ("after", (0, 0, 1)),
                ("full", (2, 2, 1)),
                ("full-early", (2, 2, 2)),
                ("high-after", (1, 1, 1)),
            )
        },
        **{
            f"assist-{name}": (
                dict(
                    handoff,
                    norm_prefix=32,
                    front_probe=True,
                    front_half=True,
                    front_gate=True,
                    assist_input=True,
                    pair_columns=mode,
                    projection_overlap=depth,
                    input_mix=mix,
                    front_replica=copy,
                ),
                2,
                128,
            )
            for name, mode, depth, mix, copy in (
                ("replica", 0, 0, 2, 1),
                ("early", 3, 0, 2, 0),
                ("shared", 3, 2, 2, 0),
                ("overlap", 3, 1, 2, 0),
                ("full", 3, 3, 2, 0),
                ("plain", 3, 3, 0, 0),
            )
        },
        **{
            f"columns-{name}": (dict(handoff, norm_prefix=32, front_probe=True, pair_columns=mode, **opts), 2, 128)
            for name, mode, opts in (
                ("gate", 1, {}),
                ("latent", 2, {}),
                ("both", 3, {}),
                ("half", 3, dict(front_half=True, front_gate=True)),
                ("mix", 3, dict(input_mix=2)),
                ("early", 3, dict(input_mix=2, front_half=True, front_gate=True)),
                ("shared", 0, dict(projection_overlap=2)),
                ("replica", 0, dict(projection_overlap=2, front_half=True, front_gate=True, front_replica=2)),
                (
                    "replica-mix",
                    0,
                    dict(projection_overlap=2, front_half=True, front_gate=True, front_replica=1, input_mix=2),
                ),
                ("plain", 3, dict(projection_overlap=3)),
                ("plain-early", 3, dict(projection_overlap=3, front_half=True, front_gate=True)),
                ("shared-mix", 3, dict(input_mix=2, projection_overlap=2)),
                ("overlap", 3, dict(input_mix=2, projection_overlap=1)),
                ("full", 3, dict(input_mix=2, projection_overlap=3)),
                ("full-early", 3, dict(input_mix=2, projection_overlap=3, front_half=True, front_gate=True)),
            )
        },
        **{
            f"front-{name}": (dict(handoff, norm_prefix=32, front_probe=True, **opts), 2, 128)
            for name, opts in (
                ("control", {}),
                ("half", dict(front_half=True)),
                ("gate", dict(front_gate=True)),
                ("replica", dict(front_replica=1)),
                ("early", dict(front_half=True, front_gate=True)),
                ("both", dict(front_half=True, front_replica=1)),
                ("all", dict(front_half=True, front_gate=True, front_replica=1)),
                ("paired", dict(front_half=True, front_gate=True, front_replica=2)),
                ("mix", dict(input_mix=2)),
                ("all-mix", dict(front_half=True, front_gate=True, front_replica=1, input_mix=2)),
            )
        },
        **{
            f"rms-{shortcut}{shared}": (dict(handoff, norm_prefix=32, register_rms=(shortcut, shared)), 2, 128)
            for shortcut in range(3)
            for shared in range(3)
            if shortcut or shared
        },
        "prefix64": (dict(handoff, norm_prefix=64), 2, 128),
        "join": (dict(handoff, split_expand=1), 2, 128),
        "join64": (dict(handoff, split_expand=1, norm_prefix=64), 2, 128),
        "join-late": (dict(handoff, split_expand=2), 2, 128),
        "join64-late": (dict(handoff, split_expand=2, norm_prefix=64), 2, 128),
        **{
            f"{base}-delivery": (dict(handoff, **settings, local_delivery=True), 2, 128)
            for base, settings in (
                ("prefix32", dict(norm_prefix=32)),
                ("join64-late", dict(split_expand=2, norm_prefix=64)),
                ("prefix32-headers2", dict(norm_prefix=32, packet_headers=2)),
                ("prefix32-fence8", dict(norm_prefix=32, overlap_scatter=2, early_odd=8)),
            )
        },
        **{
            f"{base}-headers{mode}": (dict(handoff, **settings, packet_headers=mode), 2, 128)
            for base, settings in (
                ("prefix32", dict(norm_prefix=32)),
                ("join64-late", dict(split_expand=2, norm_prefix=64)),
                ("prefix32-fence8", dict(norm_prefix=32, overlap_scatter=2, early_odd=8)),
            )
            for mode in (1, 2)
        },
        **{
            f"prefix32-{suffix}": (dict(handoff, norm_prefix=32, push_w1=options), 2, 128)
            # W2 input slots credited ahead, W1 gather lag, deferred write fence.
            for suffix, options in (
                ("lag2", (0, 2, 0)),
                ("push7", (1, 1, 0)),
                ("push6", (2, 1, 0)),
                ("push7-lag2", (1, 2, 0)),
                ("push6-lag2", (2, 2, 0)),
                ("push7-overlap", (1, 1, 1)),
                ("push6-overlap", (2, 1, 1)),
                ("push7-lag2-overlap", (1, 2, 1)),
                ("push6-lag2-overlap", (2, 2, 1)),
            )
        },
        **{
            f"{base}-peer{suffix}": (dict(handoff, **settings, peer_reads=split, **options), 2, 128)
            for base, settings in (
                ("prefix32", dict(norm_prefix=32)),
                ("join64-late", dict(split_expand=2, norm_prefix=64)),
            )
            for suffix, split, options in (
                ("2", (2, 2, 2), {}),
                ("3", (3, 3, 2), {}),
                ("4", (4, 4, 2), {}),
                ("-guard", (4, 4, 2), dict(peer_guard=True)),
                ("-up", (3, 0, 2), {}),
                ("-down", (0, 3, 2), {}),
                ("-joint", (3, 3, 1), {}),
                ("3-fence8", (3, 3, 2), dict(overlap_scatter=2, early_odd=8)),
                ("3-fence16", (3, 3, 2), dict(overlap_scatter=2, early_odd=16)),
            )
        },
        **{
            f"{base}-{suffix}": (dict(handoff, **settings, group_batch=depths, **options), 2, 128)
            for base, settings in (
                ("prefix32", dict(norm_prefix=32)),
                ("join64-late", dict(split_expand=2, norm_prefix=64)),
            )
            for suffix, depths, options in (
                ("batch12", (1, 2), {}),
                ("batch14", (1, 4), {}),
                ("batch41", (4, 1), {}),
                ("batch22", (2, 2), {}),
                ("batch44", (4, 4), {}),
                ("peer3-batch14", (1, 4), dict(peer_reads=(3, 3, 2))),
                ("peer3-batch22", (2, 2), dict(peer_reads=(3, 3, 2))),
                ("peer3-batch44", (4, 4), dict(peer_reads=(3, 3, 2))),
                ("peer3-batch44-fence8", (4, 4), dict(peer_reads=(3, 3, 2), overlap_scatter=2, early_odd=8)),
            )
        },
        **{
            f"{base}-{mode}": (dict(handoff, **settings, overlap_scatter=scatter, early_odd=lead), 2, 128)
            for base, settings in (
                ("prefix32", dict(norm_prefix=32)),
                ("join64-late", dict(split_expand=2, norm_prefix=64)),
            )
            for mode, scatter, lead in (
                ("scatter", 1, 0),
                ("fence", 2, 0),
                ("lead8", 0, 8),
                ("lead16", 0, 16),
                ("scatter8", 1, 8),
                ("scatter16", 1, 16),
                ("fence8", 2, 8),
                ("fence16", 2, 16),
            )
        },
        "packet": (dict(local, plane_issue=1), 0, 128),
        "queue": (dict(local, plane_issue=2), 0, 128),
        "queue-large": (dict(local, plane_issue=3), 0, 128),
        **{
            f"tag{tag}{suffix}": (dict(handoff, tagged_input=tag, input_mix=mix), 2, 128)
            for tag in (0, 1, 2, 3)
            for suffix, mix in (("", 0), ("-mix", 2), ("-shortcut", 3), ("-shared", 4))
            if tag or mix
        },
        **{
            f"hidden{skew or ''}{suffix}": (dict(local, prefer_lane=skew, hidden_l1=True), pack, 128)
            for skew in (0, 4, 8)
            for suffix, pack in (("", 0), ("-pack", 2))
        },
        **{
            f"reader{skew or ''}{suffix}": (
                dict(local, prefer_lane=skew, hidden_l1=True, hidden_reader=True),
                pack,
                128,
            )
            for skew in (0, 4, 8)
            for suffix, pack in (("", 0), ("-pack", 2))
        },
        **{
            f"{base}{skew or ''}-{mode}": (
                dict(
                    local,
                    hidden_l1=True,
                    hidden_reader=base == "reader",
                    prefer_lane=skew,
                    expanded_l1=mode != "gains",
                    combine_gains=mode != "direct",
                ),
                2,
                128,
            )
            for base in ("hidden", "reader")
            for skew in (0, 4)
            for mode in ("direct", "gains", "both")
        },
        **{
            f"prefer{skew}{suffix}": (dict(local, prefer_lane=skew), pack, 128)
            for skew in (2, 4, 8)
            for suffix, pack in (("", 0), ("-pack", 2))
        },
        **{
            f"p{rows}{suffix}": (dict(compact, shared_prefix=rows, norm_l1=width), pack, first)
            for rows in (512, 1024, 1536, 2048)
            for suffix, width, pack, first in (
                ("", 0, 0, 128),
                ("-local", 24, 0, 128),
                ("-pack", 24, 2, 128),
                ("-half", 24, 2, 64),
            )
        },
    }


def peer_orders(producers, consumers, limit, guard=False, masks=()):
    """Divide the eight peer responses between the reader and writer on each worker."""
    assert len(producers) == len(consumers) == 24 and limit in (2, 3, 4)
    # Logical worker coordinates estimate directed hops on the 17 x 12
    # torus. Harvesting can change the estimate. The packets still use
    # the original translated endpoints and the original CB0 offsets.
    edges = []
    for i, dst in enumerate(consumers):
        for j in range(i % 3, 24, 3):
            src = producers[j]
            dx, dy = dst.x - src.x, dst.y - src.y
            extra = dx % 17 + dy % 12 - (-dx) % 17 - (-dy) % 12
            if guard:
                # Leave room for DRAM responses. Penalize an x wrap,
                # a turn in either of the first two worker columns and
                # half-torus crossings. The final half-height penalty
                # covers the busy DRAM injection rows (worker y + 2).
                extra += 17 * (dx < 0) + 12 * (dy != 0 and dst.x < 2)
                extra += 6 * (src.x < 5 <= dst.x) + 6 * (dx != 0 and src.y in (0, 1, 4, 6, 9))
            if extra < 0:
                edges.append((extra, j, i))
    # Keep both the producers' return paths and the weight readers'
    # receive paths bounded. NoC0 still has to move the DRAM operands.
    offload = [set() for _ in consumers]
    degree = [0] * 24
    for _, j, i in sorted(edges):
        if len(offload[i]) < limit and degree[j] < limit + 1:
            offload[i].add(j // 3)
            degree[j] += 1

    if masks:
        assert not guard and limit == 3 and len(masks) == len(consumers)
        assert all(0 <= mask < 256 and mask.bit_count() <= limit for mask in masks)
        offload = [{bank for bank in range(8) if mask & (1 << bank)} for mask in masks]

    def encode(order):
        # Bank IDs in low-to-high three-bit fields with a stop bit.
        return (1 << (3 * len(order))) | sum(bank << (3 * p) for p, bank in enumerate(order))

    result = []
    for i, selected in enumerate(offload):
        order = [(i // 3 + t) % 8 for t in range(8)]
        result.append([encode([c for c in order if c in selected]), encode([c for c in order if c not in selected])])
    return result


def lane_order(experts, lookahead, drain=0, slots=2):
    """Search unconsumed records directly, without the firmware's link table."""
    pending = list(range(len(experts)))
    assert slots in (2, 3)
    previous = [None] * slots
    order = []
    hits = 0
    while pending:
        i = len(order)
        slot = i % slots
        first = pending[0]
        remaining = max(0, len(experts) - (8 if drain else 64) - first)
        window = min(lookahead, remaining)
        limit = min(40 if drain == 6 else 32, remaining // min(drain, 5)) if drain else window // 2
        pick = first
        if i - first <= limit:
            for j in pending:
                if j > first + window:
                    break
                if experts[j] == previous[slot]:
                    pick = j
                    break
        pending.remove(pick)
        hits += previous[slot] == experts[pick]
        previous[slot] = experts[pick]
        order.append(pick)
    return order, hits


def preferred_lanes(groups, skew, slots=592):
    """Keep an expert on its previous lane within the prefix imbalance budget."""
    lanes = [[], [], []]
    previous = {}
    assert slots in (272, 379, 592) and len(groups) <= 3 * slots
    for i, e in enumerate(groups):
        lane = min(range(3), key=lambda j: len(lanes[j]))
        prior = previous.get(e, lane)
        if len(lanes[prior]) < min(slots, len(lanes[lane]) + skew):
            lane = prior
        previous[e] = lane
        lanes[lane].append(i)
    return lanes


def reuse_hits(ids, lookahead, bias, skew=0, drain=0, slots=2):
    """Rebuild the three lists from the actual router choices in creation order."""
    lanes = [[], [], []]
    counts = [0] * 512
    groups = []
    for e in ids:
        if counts[e] % 32 == 0:
            groups.append(e)
        counts[e] += 1
    if skew:
        capacity = {10240: 272, 20480: 379}.get(len(ids), 592)
        lanes = [[groups[j] for j in lane] for lane in preferred_lanes(groups, skew, capacity)]
    else:
        for i, e in enumerate(groups):
            phase = i % (3 * bias + 1) if bias else i
            lanes[phase % 3].append(e)
    return [lane_order(lane, lookahead, drain, slots)[1] for lane in lanes]
