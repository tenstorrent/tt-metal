# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grouped prefill MoE. One generic_op per TP rank, producing FP32 partials."""

import ttnn

from ...fabric import fp32_compute_config
from ...layer import buffer, kernel, workers
from ..program import FP32_COPIES


def resident_buffers(
    cores,
    times,
    team=False,
    transfer=False,
    router_pair=False,
    dual_route=False,
    fold_publish=False,
    fold_coop=False,
    fold_assist=False,
    w13_rows=False,
    fold_bursts=False,
):
    """Reuse dead CB storage across router, resident W13 and ordered W2 phases."""

    def shared(kib, *, bf=(), fp=()):
        descriptions = [
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
            for ids, dtype, size in ((bf, ttnn.bfloat16, 2048), (fp, ttnn.float32, 4096))
            for i in ids
        ]
        return ttnn.CBDescriptor(total_size=kib * 1024, core_ranges=cores, format_descriptors=descriptions)

    return [
        # On the burst diagnostic CB56 occupies both halves of retired CB1.
        # W13 consumes the last CB1 stripe before the global activation fence.
        shared(144, bf=(0, 59) if fold_bursts else (0, 56, 59) if fold_coop else (0, 56)),
        shared(288, bf=(1, 56) if fold_bursts else (1,), fp=(50, 17)),
        shared(176 if team else 264, bf=(6,), fp=(16,)),  # interleaved input cache, high accumulator
        # Paired W13 consumes one raw input slab at a time. The second
        # slab holds tilized low rows. W2 reuses the first for four
        # 18-page weight slots, with the matching modulo in dispatch.
        *(
            [shared(144, bf=(7, 48)), shared(144, bf=(57,))]
            if w13_rows
            else [shared(288 if team else 144, bf=(7, 48, 57) if router_pair or fold_publish or fold_coop else (7, 48))]
        ),
        # Paired assist uses the old selection page for one activation
        # and reserves the full score storage for expanded inputs.
        (
            shared(4, bf=(46,), fp=(42,))
            if fold_assist
            else shared(4, fp=(42, 58, 59))
            if dual_route
            else buffer(cores, 42, ttnn.float32, 1)
        ),
        # In the 108-worker path the partial overwrites the prior in exactly
        # the same slot after it has been loaded into the destination.
        shared(4, fp=(43, 45, 55) if transfer else (43, 45)) if team else shared(16, fp=(43, 45, 49)),
        shared(
            32, bf=(58,) if fold_assist else (46,), fp=(51, 49) if router_pair else (44, 51, 49) if team else (44, 51)
        ),
        buffer(cores, 47, ttnn.bfloat16, 116 if team else 144),
        buffer(cores, 52, ttnn.float32, 1),
        *([buffer(cores, 53, ttnn.uint32, 1)] if times else []),
        # Paired router scores retire before the compact schedule arrives.
        shared(64, fp=(44, 54)) if router_pair else buffer(cores, 54, ttnn.float32, 15 if team else 12),
    ]


def program(
    x,
    weights,
    out,
    rows,
    *,
    records=None,
    fold_clocks=False,
    exact=False,
    low_x=None,
    low_a=False,
    share=False,
    reuse="",
    dual=False,
    spread=False,
    exchange="full",
    parallel=False,
    precise_situ=False,
    precise_norm=False,
    resident=False,
    experiment="",
    team_mesh=None,
    planes=1,
    fine_a=False,
    route_sum=False,
    route_signs=False,
    expert_sum=0,
    mask_low=False,
    half_mlp=False,
    weight_mask=False,
    separate_low=False,
    first_low=False,
    direct_low=False,
    w2_partials=False,
    w13_rows=False,
    mask_batch=False,
    wide_load=False,
    signed_w13=False,
    fold=False,
    fold_width=3,
    sparse_rows=False,
    fold_grid=False,
    fold_local=False,
    fold_issue=False,
    fold_teams=False,
    fold_stream=False,
    fold_publish="",
    fold_coop=0,
    fold_order=0,
    fold_columns=0,
    fold_assist=0,
    fold_work=False,
    fold_overlap=False,
    fold_w2=0,
    fold_pack=0,
    router_copies=0,
    router_short=False,
    router_block=False,
):
    """x is replicated row-major BF16 [padded rows,2304]. out is TILE FP32 with the same shape."""
    blocks = (rows + 31) // 32
    if not 1 <= rows <= 2048 or tuple(x.shape) != (32 * blocks, 2304) or tuple(out.shape) != tuple(x.shape):
        raise ValueError((rows, x.shape, out.shape))
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("Expected row-major BF16 input")
    if out.dtype != ttnn.float32 or out.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Expected tiled FP32 rank output")
    if len(weights) not in (4, 5):
        raise ValueError("Expected router, bias, gate/up, down, and optional factors")
    scaled = len(weights) == 5
    if scaled:
        factor = weights[4]
        if tuple(factor.shape) != (32, 32) or factor.dtype != ttnn.float32 or factor.layout != ttnn.TILE_LAYOUT:
            raise ValueError("Expected packed [32,32] FP32 tiled outer factors")
    if planes not in (1, 8):
        raise ValueError("Expected 1 or 8 expert planes")
    if resident and set("89").intersection(experiment) and planes != 8:
        raise ValueError("Mask reuse and pipelining require eight product planes")
    modes = {"TMXACD" + x + y for x in ("", "O") for y in ("", "8", "9", "89")}
    if planes == 8 and not (resident and experiment in modes and precise_norm and precise_situ):
        raise ValueError("Eight expert planes require resident TMXACD with corrected SiTU and normalization")
    if (fold_issue and not (fold_grid or fold_local)) or (fold_teams and not fold_local):
        raise ValueError("Grouped issue requires DM expansion, shared W2 requires local down tiles")
    if fold_pack and not (
        fold_pack in (1, 2, 3, 4, 7, 8, 11, 15)
        and 512 < rows <= 2048
        and fold
        and fold_columns == 20
        and fold_assist == 85
        and fold_work
        and fold_overlap
        and fold_teams
        and not fold_w2
        and router_copies == 1
        and router_block
        and not route_signs
        and tuple(weights[0].shape) == (32, 2304, 32)
    ):
        raise ValueError("Long folded probe needs columns20-four-work-lag, one router bank and blocked router")
    if fold_w2 and (fold_w2 not in (1, 2) or not (fold_teams and fold_issue) or (fold_w2 == 2 and not fold_stream)):
        raise ValueError("Adjacent lanes require down teams and grouped copies, paired W2 requires pipelined capture")
    if fold_overlap and (not fold_teams or fold_stream or fold_w2 or fold_coop not in (1, 2)):
        raise ValueError("Delayed W2 reductions need ordinary down teams with private W13 inputs")
    if fold_work and (fold_coop not in (1, 2) or not fold_teams):
        raise ValueError("Balanced folded projections require independent W13 inputs and shared W2")
    if fold_assist and (not fold_columns or fold_assist not in (7, 73, 85, 341)):
        raise ValueError("Assisted expansion needs paired columns and a supported chunk mask")
    if fold_columns and (
        fold_columns not in (16, 20, 24)
        or rows <= 32
        or fold_coop != 1
        or fold_stream
        or fold_w2
        or not fold_teams
        or experiment != "TMXACDO"
    ):
        raise ValueError("Dual projections need >32 live rows, supported worker counts and ordinary TMXACDO triples")
    if fold_order and (fold_coop != 2 or fold_order not in (3, 7, 15, 21, 56)):
        raise ValueError("Chunked W13 order requires two local processors and a supported mask")
    if fold_coop and (fold_coop not in (1, 2, 3) or fold_publish or not (fold_grid and fold_local and fold_issue)):
        raise ValueError("Private K intervals require the folded grid, local down projection and grouped scalar copies")
    if fold_publish and (not fold_grid or fold_publish not in ("write", "cast")):
        raise ValueError("Expanded stripe transfer requires the folded grid and a supported write mode")
    if fold_stream and (not fold or fold_width != 3):
        raise ValueError("Pipelined products require folded triples")
    if (fold_grid or fold_local) and (not fold or fold_width != 3 or sparse_rows):
        raise ValueError("DM expansion requires folded triples with ordinary dense storage")
    if fold_width not in (3, 4) or ((fold_width == 4 or sparse_rows) and not fold):
        raise ValueError("Three or four token rows require folded experts")
    if fold and (planes != 8 or experiment != "TMXACDO" or fine_a or expert_sum or mask_low or weight_mask):
        raise ValueError("Folded prefill needs ordinary high-only planes and TMXACDO")
    if wide_load and not weight_mask:
        raise ValueError("Wide loads require weight masks")
    if mask_batch and not weight_mask:
        raise ValueError("Batched masks require weight masks")
    if signed_w13 and expert_sum not in (2, 3):
        raise ValueError("Signed W13 requires quarter sums")
    if w13_rows and not (direct_low and wide_load and not (fold or mask_batch or half_mlp)):
        raise ValueError("Paired W13 rows need ordered direct low products and wide weight loads")
    if w2_partials and not direct_low:
        raise ValueError("Separate W2 dots require direct low products")
    if direct_low and (not weight_mask or mask_low or separate_low or expert_sum):
        raise ValueError("Direct low products need high masks and all four matrix destinations")
    if first_low and not separate_low:
        raise ValueError("The first high lane requires separate low products")
    if separate_low and (not weight_mask or mask_low):
        raise ValueError("A separate low product requires high-only weight masks")
    if weight_mask and (
        planes != 8 or fine_a or not (mask_low or separate_low or direct_low) or experiment != "TMXACDO89"
    ):
        raise ValueError("Weight masks require TMXACDO89, eight planes and ordinary masked or separate BF16 low terms")
    team = "T" in experiment
    router_pair = "E" in experiment
    dual_route = "Y" in experiment
    if "O" in experiment and (not team or "M" not in experiment):
        raise ValueError("O requires TM for the paired row MOP")
    if "W" in experiment and "O" not in experiment:
        raise ValueError("W requires O")
    if dual_route and not router_pair:
        raise ValueError("Y requires paired router E")
    if (router_pair and not team) or ("H" in experiment and not router_pair):
        raise ValueError("E requires a 108-worker team and H requires E")
    transfer = bool(set("JK").intersection(experiment))
    if transfer and (not team or "V" not in experiment or {"J", "K"}.issubset(experiment)):
        raise ValueError("Choose one of J or K with the TV prefill experiment")
    if "S" in experiment and (not team or "M" not in experiment or transfer):
        raise ValueError("S requires TM and local PACK copies")
    routes = []
    if team:
        from .grid import extended_grid

        if team_mesh is None:
            raise ValueError("Provide a mesh with a validated 108-worker grid for T")
        coords, cores, routes = extended_grid(team_mesh)
        experiment += "P"
    else:
        if set("UDCVGRBI").intersection(experiment):
            raise ValueError("U, D, C, V, G, R, B and I require T")
        coords, cores = workers(72)
    flags = [("INK_MOE_OUTER", "1")] if scaled else []
    if tuple(weights[0].shape) in ((8, 2304, 32), (16, 2304, 32), (32, 2304, 32)):
        flags.append(("INK_ROUTE_PLANES", str(weights[0].shape[0] // 4)))
    if router_block:
        if not (team and scaled and route_sum and "D" in experiment and low_x is not None) or half_mlp:
            raise ValueError("Grouped K issue requires the shared-W2 team with BF16 lane pairs")
        flags.append(("INK_MOE_ROUTER_BLOCK", "1"))
    if router_short:
        if not (team and scaled and route_sum and "D" in experiment and low_x is not None):
            raise ValueError("Parallel router columns require masked routes and shared W2")
        if rows <= 512:
            flags.append(("INK_MOE_SHORT_COLUMNS", "4" if rows <= 256 else "2"))
    if router_copies:
        if router_copies not in (1, 2, 4) or not (team and scaled and route_sum and "D" in experiment):
            raise ValueError("Router banks require one, two or four replicas on the shared-W2 team")
        flags.append(("INK_MOE_ROUTER_BANK", str(router_copies)))
    if route_signs:
        if not route_sum or half_mlp:
            raise ValueError("Router signs require four BF16 lane pairs")
        flags.append(("INK_ROUTE_SIGNS", "1"))
    if route_sum:
        if tuple(weights[0].shape) != (32, 2304, 32) or router_pair:
            raise ValueError("Four router partials require eight planes with one input slab")
        flags.append(("INK_ROUTE_SUM", "1"))
    if fold:
        flags.append(("INK_MOE_FOLD", "1"))
        if fold_width == 4:
            flags.append(("INK_MOE_QUADS", "1"))
        if fold_grid:
            flags.append(("INK_MOE_FOLD_GRID", "1"))
        if fold_issue:
            flags.append(("INK_MOE_FOLD_ISSUE", "1"))
        if fold_w2:
            flags.append(("INK_MOE_FOLD_W2", str(int(fold_w2))))
        if fold_overlap:
            flags.append(("INK_MOE_FOLD_OVERLAP", "1"))
        for bit, name in ((1, "PACK15"), (2, "BURSTS"), (4, "STAGGER"), (8, "LEAD")):
            if fold_pack & bit:
                flags.append(("INK_MOE_FOLD_" + name, "1"))
        if fold_work:
            flags.append(("INK_MOE_FOLD_WORK", "1"))
        if fold_columns:
            flags.append(("INK_MOE_FOLD_COLUMNS", str(int(fold_columns))))
            if fold_assist:
                flags.append(("INK_MOE_FOLD_ASSIST", str(int(fold_assist))))
        if fold_coop:
            flags.append(("INK_MOE_FOLD_COOP", str(int(fold_coop))))
            if fold_order:
                flags.append(("INK_MOE_FOLD_ORDER", str(int(fold_order))))
        if fold_publish:
            flags.append(("INK_MOE_FOLD_PUBLISH", "1"))
            if fold_publish == "cast":
                flags.append(("INK_MOE_FOLD_CAST", "1"))
        if fold_stream:
            flags.append(("INK_MOE_FOLD_STREAM", "1"))
        if fold_teams:
            flags.append(("INK_MOE_FOLD_TEAMS", "1"))
        if fold_local:
            flags.append(("INK_MOE_FOLD_LOCAL", "1"))
        if sparse_rows:
            flags.append(("INK_MOE_FOLD_SPARSE", "1"))
    if w2_partials:
        flags.append(("INK_MOE_W2_PARTIALS", "1"))
    if direct_low:
        flags.append(("INK_MOE_DIRECT_LOW", "1"))
    if w13_rows:
        flags.append(("INK_MOE_W13_ROWS", "1"))
    if first_low:
        flags.append(("INK_MOE_FIRST_LOW", "1"))
    if separate_low:
        flags.append(("INK_MOE_SEPARATE_LOW", "1"))
    if weight_mask:
        flags.append(("INK_MOE_WEIGHT_MASK", "1"))
    if wide_load:
        flags.append(("INK_MOE_WIDE_LOAD", "1"))
    if mask_batch:
        flags.append(("INK_MOE_MASK_BATCH", "1"))
    if signed_w13:
        flags.append(("INK_MOE_SIGNED_W13", "1"))
    if half_mlp:
        if planes != 8 or not route_sum or fold or not scaled:
            raise ValueError("Half inputs require masked router and W13 projections")
        flags.append(("INK_HALF_MLP", "1"))
    if mask_low:
        if planes != 8:
            raise ValueError("Masking low terms requires eight projection planes")
        flags.append(("INK_MOE_MASK_LOW", "1"))
    if expert_sum:
        if planes != 8 or expert_sum not in (1, 2, 3):
            raise ValueError("Expert sums require eight projection planes and mode 1, 2 or 3")
        flags.append(("INK_MOE_SUM", str(expert_sum)))
    if fine_a:
        if planes != 8:
            raise ValueError("Packed activation tails require eight planes")
        flags.append(("INK_MOE_FINE_A", "1"))
    test_flags = {
        "P": "PACKED",
        "M": "ROW_MOP",
        "X": "SPLIT_X",
        "A": "PRIOR",
        "T": "TEAM",
        "U": "UNICAST",
        "D": "SHARE_W2",
        "C": "CONTIGUOUS",
        "V": "PLAN_ADDR",
        "G": "COALESCE",
        "R": "ROTATE",
        "B": "BALANCE",
        "I": "PHASES",
        "J": "SCATTER_DM",
        "K": "RESTORE_DM",
        "E": "ROUTER_PAIR",
        "H": "SCATTER_INPUT",
        "N": "ROUTE",
        "Y": "DUAL_ROUTE",
        "O": "W13_COLUMNS",
        "W": "W13_STREAM",
        "S": "DISJOINT",
        "8": "CACHE",
        "9": "AHEAD",
    }
    short_flags = {"F": "COUNT8", "L": "LOOKAHEAD", "Z": "PAD_LAST", "Q": "ROUTE_QUARTERS"}
    quarters = "Q" in experiment
    if resident and set(experiment) - test_flags.keys():
        raise ValueError("Expected resident XA diagnostics P M X A T U C D V G R B I J K E H N Y O W S 8 9")
    if experiment and not resident:
        if set(experiment) - short_flags.keys():
            raise ValueError("Expected short XA diagnostics F, L, Z or Q")
        if not (
            rows <= 256
            and scaled
            and exact
            and low_x is not None
            and low_a
            and dual
            and spread
            and share
            and reuse == "both"
            and exchange == "columns"
        ):
            raise ValueError("Short diagnostics require XA with mode 3 settings and at most 256 rows")
        flags.extend(("INK_MOE_" + name, "1") for key, name in short_flags.items() if key in experiment)
    if resident:
        if not (low_x is not None and low_a and exact and scaled):
            raise ValueError("The resident expert diagnostic requires exact XA")
        if dual or share or spread or reuse or exchange != "full":
            raise ValueError("The resident expert diagnostic has its own exchange protocol")
        flags.append(("INK_MOE_RESIDENT", "1"))
        flags.extend(("INK_MOE_" + name, "1") for key, name in test_flags.items() if key in experiment)
        parallel = True
    if planes == 8:
        flags.append(("INK_MOE_PLANES", "8"))
    if precise_situ:
        flags.append(("INK_MOE_SITU", "1"))
    if precise_norm:
        flags.append(("INK_MOE_NORM", "1"))
    split = low_x is not None or low_a
    if split and not (scaled and exact):
        raise ValueError("Low terms require scaled expert weights and exact accumulation")
    if low_x is not None:
        if tuple(low_x.shape) != tuple(x.shape) or low_x.layout != x.layout or low_x.dtype != x.dtype:
            raise ValueError("Expected matching row-major low input")
        flags.append(("INK_MOE_LOW_X", "1"))
    if low_a:
        flags.append(("INK_MOE_LOW_A", "1"))
    if exchange not in ("full", "columns", "compact"):
        raise ValueError("Unrecognized activation exchange")
    if exchange != "full":
        flags.append(("INK_MOE_" + exchange.upper(), "1"))
    if parallel and (not spread or rows > 1024):
        flags.append(("INK_MOE_PARALLEL", "1"))
    if spread and rows <= 1024:
        flags.append(("INK_MOE_ROUTE_GROUP", str(2 if rows <= 128 else 4 if rows <= 256 else 8 if rows <= 512 else 16)))
    if share:
        flags.append(("INK_MOE_SHARE_INPUT", "1"))
    if reuse and (not scaled or not exact or reuse not in ("down", "pair", "both")):
        raise ValueError("Weight reuse is tested with exact, scaled prefill")
    pair = reuse in ("pair", "both")
    if pair:
        flags.append(("INK_MOE_REUSE_PAIR", "1"))
    if reuse in ("down", "both"):
        flags.append(("INK_MOE_REUSE_DOWN", "1"))
    sem_ids = [6, 7]
    if "D" in experiment:
        sem_ids.extend((0, 1, 2, 5))
    if "X" in experiment:
        sem_ids.extend((3, 4))
    if share:
        sem_ids.append(5)
    if pair:
        sem_ids.extend((3, 4))
    times = records is not None and tuple(records.shape) == (blocks + len(coords), 32, 32)
    if "I" in experiment and not times:
        raise ValueError("The PACK timing option requires a record tile for each worker")
    if fold_clocks:
        if not (times and fold and team):
            raise ValueError("Folded stage clocks require per-worker records on folded teams")
        flags.append(("INK_MOE_PHASES", "1"))
    if times:
        flags.append(("INK_MOE_TIMES", "1"))
    compute = fp32_compute_config(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        unpack_to_dest_fp32=FP32_COPIES + ((51,) if exact else ()) + ((62,) if fold else ()),
        math_approx_mode=False,
    )
    compute.enable_trisc2_rvv = True
    addresses = [w.buffer_address() for w in weights]
    debug = [] if records is None else [records]
    extra = [r.buffer_address() for r in debug]
    if low_x is not None:
        extra.append(low_x.buffer_address())
    gate_pages, down_pages = (32 if pair else 16), 18
    if dual:
        if not exact or (split and not share):
            raise ValueError("Dual reads require exact accumulation and shared inputs for low terms")
        if low_a and blocks > 32:
            raise ValueError("Two FP32 accumulators leave too little space for dual reads beyond 1024 positions")
        flags.append(("INK_MOE_DUAL_WEIGHT", "1"))
        debug.append(weights[3])
        extra.append(addresses[3])
        if share:
            # Reuse space from the persistent X stripes for longer weight prefetch.
            gate_pages, down_pages = (144, 108) if blocks * (2 if low_a else 1) <= 16 else (96, 72)
        else:
            gate_pages, down_pages = (96, 90) if blocks <= 16 else (32, 72)
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../moe/prefill/reader.cpp",
                cores,
                weights[:4],
                ttnn.ReaderConfigDescriptor(),
                [(c, [*addresses[:4], i, rows, *addresses[4:], *routes]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(
                "../moe/prefill/writer.cpp",
                cores,
                [x, out, *debug],
                ttnn.WriterConfigDescriptor(),
                [
                    (c, [x.buffer_address(), out.buffer_address(), i, rows, *extra, *routes])
                    for i, c in enumerate(coords)
                ],
                flags + ([("INK_MOE_RECORDS", "1")] if records is not None else []),
            ),
            kernel(
                "../moe/prefill/compute.cpp",
                cores,
                [],
                compute,
                [(c, [i, rows]) for i, c in enumerate(coords)],
                flags + ([("INK_MOE_EXACT", "1")] if exact else []),
            ),
        ],
        cbs=(
            resident_buffers(
                cores,
                times,
                team,
                transfer,
                router_pair,
                dual_route,
                bool(fold_publish),
                bool(fold_coop),
                bool(fold_assist),
                w13_rows,
                bool(fold_pack & 2),
            )
            + (
                [
                    buffer(
                        cores,
                        60,
                        ttnn.bfloat16,
                        (
                            40
                            if separate_low and not first_low
                            else 32
                            if weight_mask
                            else 24
                            if fold and not fold_columns
                            else 16
                        ),
                    )
                ]
                if planes == 8
                else []
            )
            + ([buffer(cores, i, ttnn.float32, 4 if fold_columns else 2) for i in (61, 62)] if fold else [])
            + ([buffer(cores, 4, ttnn.float32, 2)] if expert_sum >= 2 else [])
            if resident
            else [
                buffer(cores, 0, ttnn.bfloat16, 72),
                buffer(cores, 1, ttnn.bfloat16, gate_pages),
                *([buffer(cores, 6, ttnn.bfloat16, 48)] if quarters else []),
                *(
                    [] if split or share else [buffer(cores, 6, ttnn.bfloat16, 72)]
                ),  # persistent 32-token row-major X stripe
                buffer(cores, 7, ttnn.bfloat16, 72),  # gathered 32 expert inputs
                buffer(cores, 16, ttnn.float32, blocks * (2 if low_a else 1)),
                buffer(cores, 42, ttnn.float32, 1),
                buffer(cores, 43, ttnn.float32, 1),
                buffer(cores, 44, ttnn.float32, 8),
                buffer(cores, 45, ttnn.float32, 1),
                buffer(cores, 46, ttnn.bfloat16, 2),
                buffer(cores, 47, ttnn.bfloat16, 72),  # router records then activation tiles
                buffer(cores, 48, ttnn.bfloat16, down_pages),
                buffer(cores, 49, ttnn.float32, 1 if exact else 8),
                *([buffer(cores, 51, ttnn.float32, 1)] if exact else []),
                *([buffer(cores, 52, ttnn.float32, 1)] if scaled else []),
                *([buffer(cores, 53, ttnn.uint32, 1)] if times else []),
                buffer(cores, 50, ttnn.float32, 9 if quarters else 42),  # expert assignments and valid counts
            ]
        ),
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in sem_ids],
    )


def launch(
    x,
    weights,
    out,
    rows,
    *,
    records=None,
    fold_clocks=False,
    exact=False,
    low_x=None,
    low_a=False,
    fast=False,
    team_mesh=None,
    precise_situ=False,
    precise_norm=False,
    planes=1,
    fine_a=False,
    route_sum=False,
    route_signs=False,
    expert_sum=0,
    mask_low=False,
    half_mlp=False,
    weight_mask=False,
    separate_low=False,
    first_low=False,
    direct_low=False,
    w2_partials=False,
    w13_rows=False,
    mask_batch=False,
    wide_load=False,
    signed_w13=False,
    fold=False,
    fold_width=3,
    sparse_rows=False,
    fold_grid=False,
    fold_local=False,
    fold_issue=False,
    fold_teams=False,
    fold_stream=False,
    fold_publish="",
    fold_coop=0,
    fold_order=0,
    fold_columns=0,
    fold_assist=0,
    fold_work=False,
    fold_overlap=False,
    fold_w2=0,
    fold_pack=0,
    router_copies=0,
    router_short=False,
    router_block=False,
    mask_cache=False,
    mask_ahead=False,
    paired_gate=False,
):
    """All fast modes preserve ordered FP32 sums.

    Mode 2 adds column relays and parallel assignments. Mode 3 also
    distributes low-term routing and uses both NoCs through 1024 rows.
    Mode 4 keeps W13 and W2 resident for exact XA beyond 1024 rows
    and follows mode 3 on other shapes.
    Mode 5 uses TMXACD for XA at 512 rows and above.
    Supply team_mesh for its 108-worker grid. Other shapes follow mode 4.
    Set precise_situ and precise_norm to match decoder flags INK_MOE_SITU and INK_MOE_NORM.
    """
    options = {}
    if fast == 5:
        if rows >= 512 and len(weights) == 5 and low_x is not None and low_a:
            options = dict(resident=True, experiment="TMXACD", team_mesh=team_mesh)
        else:
            fast = 4
    if fast == 4:
        if rows > 1024 and len(weights) == 5 and low_x is not None and low_a:
            options = dict(resident=True)
        else:
            fast = 3
    if fast and fast not in (4, 5) and len(weights) == 5:
        if low_x is not None:
            options = dict(share=True, reuse="both")
        elif not low_a:
            options = dict(dual=True, spread=True, reuse="both", exchange="columns")
        if fast in (2, 3) and options:
            options.update(exchange="columns", parallel=True, share=low_x is not None or rows >= 512)
        if fast == 3 and low_x is not None and rows <= 1024:
            options.update(dual=True, spread=True)
    if fold:
        paired_gate = True
    if weight_mask:
        mask_cache = mask_ahead = paired_gate = True
    if planes != 8 and (mask_cache or mask_ahead or paired_gate):
        raise ValueError("Mask scheduling options require eight projection planes")
    if planes == 8:
        # Keep one exact accumulation order at every length, including tail chunks.
        mode = "TMXACD" + ("O" if paired_gate else "") + ("8" if mask_cache else "") + ("9" if mask_ahead else "")
        options = dict(resident=True, experiment=mode, team_mesh=team_mesh)
    desc = program(
        x,
        weights,
        out,
        rows,
        records=records,
        fold_clocks=fold_clocks,
        exact=exact or bool(fast) or planes == 8,
        planes=planes,
        fine_a=fine_a,
        route_sum=route_sum,
        route_signs=route_signs,
        expert_sum=expert_sum,
        mask_low=mask_low,
        half_mlp=half_mlp,
        weight_mask=weight_mask,
        separate_low=separate_low,
        first_low=first_low,
        direct_low=direct_low,
        w2_partials=w2_partials,
        w13_rows=w13_rows,
        mask_batch=mask_batch,
        wide_load=wide_load,
        signed_w13=signed_w13,
        fold=fold,
        fold_width=fold_width,
        sparse_rows=sparse_rows,
        fold_grid=fold_grid,
        fold_local=fold_local,
        fold_issue=fold_issue,
        fold_teams=fold_teams,
        fold_stream=fold_stream,
        fold_publish=fold_publish,
        fold_coop=fold_coop,
        fold_order=fold_order,
        fold_columns=fold_columns,
        fold_assist=fold_assist,
        fold_work=fold_work,
        fold_overlap=fold_overlap,
        fold_w2=fold_w2,
        fold_pack=fold_pack,
        router_copies=router_copies,
        router_short=router_short,
        router_block=router_block,
        low_x=low_x,
        low_a=low_a,
        precise_situ=precise_situ,
        precise_norm=precise_norm,
        **options,
    )
    extra = [] if low_x is None else [low_x]
    if records is not None:
        extra.append(records)
    ttnn.generic_op([x, *weights, *extra, out], desc)
    return out
