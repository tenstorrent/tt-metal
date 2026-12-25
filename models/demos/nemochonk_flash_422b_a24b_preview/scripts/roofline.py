# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SC1 per-stage resource floors. CLI rates are assumptions, not measurements."""

import argparse
import json
from collections import Counter
from math import ceil, isfinite, prod
from statistics import median

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

MIB = 1 << 20
CHUNK = 2560
DEPTH = 1 << 20
# Six 256-input W1 blocks on Flash. Quarter fractions are also useful for cost studies.
W1_FRACTIONS = (1 / 6, 0.25, 2 / 6, 0.5, 4 / 6, 0.75, 5 / 6, 1.0)
# One padded BF16 final_decay tile column per chunk. Other terms are in L1.
KDA_SPILL_MIB = (CHUNK // 4 * 3 // 32) * 12 * 128 * 32 * 2 / MIB
MODES = ("F1", "AAAA", "AAAB", "AABB", "AABC", "ABCD")


def combine_roofline(duration_us, *, live_tokens=CHUNK, active_experts=512, dram_gbs=512, routed_bf8=False):
    """Useful routed work and a one-read routed weight floor for the 16-chip stage.

    A uniform distribution is optimistic. Count each selected expert once for the
    weight floor. No padding, rereads, routing, headers or local activation traffic.
    """
    if duration_us <= 0 or dram_gbs <= 0 or not 10 <= active_experts <= 512 or not 1 <= live_tokens <= 4 * CHUNK:
        raise ValueError("Invalid routed workload")
    matrices = 2 * 1536 * 7168
    weight_bytes = matrices * active_experts * (1088 if routed_bf8 else 576) // 1024
    flops = matrices * live_tokens * 10 * 2
    floor_us = weight_bytes / (16 * dram_gbs * 1000)
    return dict(
        weight_bytes=weight_bytes,
        weight_floor_us=floor_us,
        equivalent_weight_gbs=weight_bytes / (16 * duration_us * 1000),
        useful_tflops=flops / (16 * duration_us * 1e6),
        flops_per_weight_byte=flops / weight_bytes,
        weight_floor_fraction=floor_us / duration_us,
    )


def peak_weight_rate(active, samples, *, owner_chips=None, corrected_active=None, correction_blocks=6, down_blocks=0):
    """One BFP4_B weight read divided by the slowest full combine among the busiest weight owners.

    With k tied owners and no owner map, their maximum cannot be faster than
    the kth fastest chip or slower than the slowest chip. Apply that bound
    on each replay before taking medians. These are useful GB/s over the
    whole kernel, not DRAM counter samples or measured read intervals.
    """
    if (
        not isinstance(active, list)
        or len(active) != 16
        or any(type(n) is not int or not 0 <= n <= 32 for n in active)
        or sum(active) < 10
    ):
        raise ValueError("Expected 16 active expert counts")
    chips = set(samples[0]) if samples else set()
    if (
        len(chips) != 16
        or any(type(chip) is not int for chip in chips)
        or len(samples) != 5
        or any(set(row) != chips or not all(isfinite(t) and t > 0 for t in row.values()) for row in samples)
    ):
        raise ValueError("Expected five complete combine samples on the same sixteen chips")
    if corrected_active is None:
        corrected_active = [0] * 16
    if len(corrected_active) != 16 or any(
        type(k) is not int or not 0 <= k <= a for k, a in zip(corrected_active, active)
    ):
        raise ValueError("Invalid active W1 correction counts")
    if type(correction_blocks) is not int or not 1 <= correction_blocks <= 6:
        raise ValueError("Invalid W1 correction K blocks")
    if type(down_blocks) is not int or not 0 <= down_blocks <= 14:
        raise ValueError("Invalid W2 correction K blocks")
    # Count 1/42 of a projection at a time, the common denominator of the
    # six W1 blocks and the fourteen W2 blocks per split-down worker.
    blocks = [
        (84 + down_blocks * 3) * a + correction_blocks * 7 * k for a, k in zip(active, corrected_active, strict=True)
    ]
    owners = [i for i, n in enumerate(blocks) if n == max(blocks)]
    size = combine_roofline(1, active_experts=sum(active))["weight_bytes"] // (84 * sum(active)) * max(blocks)
    peak_chips = None
    if owner_chips is None:
        first = median(sorted(row.values())[len(owners) - 1] for row in samples)
        last = median(max(row.values()) for row in samples)
    else:
        if len(owner_chips) != 16 or any(type(c) is not int for c in owner_chips) or set(owner_chips) != chips:
            raise ValueError("Owner map does not match combine samples")
        peak_chips = [owner_chips[i] for i in owners]
        first = last = median(max(row[chip] for chip in peak_chips) for row in samples)
    return dict(
        experts=max(active),
        peak_matrices=max(blocks) / 6,
        owners=owners,
        chips=peak_chips,
        weight_bytes=size,
        kernel_us=[first, last],
        useful_gbs=[size / (last * 1000), size / (first * 1000)],
    )


def _split_projections(up_tiles, down_tiles, chip_tflops):
    # Counts are the heaviest owner's padded 32-row tiles, scaled by any
    # extra K blocks. Each projection uses its own fixed pool of workers.
    flops = 2 * 1536 * 7168 * 32
    lofi_per_core = chip_tflops * 4 * 1e6 / 120
    return flops * up_tiles / (56 * lofi_per_core), flops * down_tiles / (48 * lofi_per_core)


def routed_owner_cost(max_active, max_load, max_tiles, *, chip_tflops=148.5, dram_gbs=512):
    """One Flash BFP4_B K-split combine. The two floors may come from different chips.

    With a 12x10 grid, 56 workers project up and 48 project down. A down worker
    processes one eighth of K for eight columns. The LoFi matmuls can overlap,
    so the smaller down group supplies the compute floor. Charge a tile for
    each expert's final partial row. Skip experts with no assignments.
    """
    if not (
        1 <= max_active <= 32
        and 1600 <= max_load <= 10 * CHUNK
        and ceil(max_load / 32) <= max_tiles <= ceil(max_load / 32) + max_active - 1
        and 0 < chip_tflops < float("inf")
        and 0 < dram_gbs < float("inf")
    ):
        raise ValueError("Invalid routed owner counts or rates")
    matrix = 1536 * 7168
    weight_bytes = max_active * 2 * matrix * 9 // 16
    dram_us = weight_bytes / (dram_gbs * 1e3)
    up_us, down_us = _split_projections(max_tiles, max_tiles, chip_tflops)
    return dict(
        weight_bytes=weight_bytes,
        weight_us=dram_us,
        up_us=up_us,
        down_us=down_us,
        floor_us=max(dram_us, up_us, down_us),
    )


def corrected_owner_work(row, *, chip_tflops=148.5, dram_gbs=512):
    """Account for extra reads and W1/W2 work on their actual owners.

    Each active corrected slot reads the specified leading K blocks of a
    second W1 matrix and repeats that fraction of work on 56 up workers. The 48 down
    workers may also repeat a prefix on every active slot. Dispatch stays unchanged.
    """
    k = row.get("up_residual_experts", 0)
    blocks = row.get("up_residual_k_blocks", 6)
    down = row.get("down_residual_k_blocks", 0)
    matrix = 1536 * 7168
    size = matrix * 576 // 1024
    active = row.get("active_per_chip", [])
    tiles = row.get("tiles_per_chip", [])
    used = row.get("corrected_active_per_chip", [])
    extra = row.get("corrected_tiles_per_chip", [])
    if not (
        type(k) is int
        and 0 < k <= 32
        and type(blocks) is int
        and 1 <= blocks <= 6
        and type(down) is int
        and 0 <= down <= 14
        and (not down or k == 32)
        and row.get("extra_weight_bytes_per_chip") == k * blocks * (size // 6) + 32 * down * (size // 14)
        and row.get("down_ksplit") == 8
        and row.get("down_workers") == 48
        and row.get("routed_weight_format") == "bfloat4_b"
        and all(
            isinstance(v, list) and len(v) == 16 and all(type(n) is int for n in v)
            for v in (active, tiles, used, extra)
        )
        and 0 < chip_tflops < float("inf")
        and 0 < dram_gbs < float("inf")
    ):
        raise ValueError("Invalid corrected W1 owner geometry")
    for a, t, b, p in zip(active, tiles, used, extra, strict=True):
        if not (
            0 <= a <= 32
            and max(0, a + k - 32) <= b <= min(a, k)
            and b <= p <= b * (CHUNK // 32)
            and a - b <= t - p <= (a - b) * (CHUNK // 32)
        ):
            raise ValueError("Inconsistent active or padded W1 correction counts")
    maximum = max((84 + 3 * down) * a + 7 * blocks * b for a, b in zip(active, used, strict=True)) / 42
    up = max(6 * t + blocks * p for t, p in zip(tiles, extra, strict=True)) / 6
    up_us, down_us = _split_projections(up, max(tiles) * (1 + down / 14), chip_tflops)
    dram_us = maximum * size / (dram_gbs * 1e3)
    return dict(
        per_chip=k,
        active=sum(used),
        peak_matrices=maximum,
        peak_up_tiles=up,
        weight_us=dram_us,
        up_us=up_us,
        down_us=down_us,
        floor_us=max(dram_us, up_us, down_us),
    )


def bank_bytes(*, users, forward_chunks, depth=DEPTH):
    if users < 0 or forward_chunks not in (1, 4) or not 0 < depth <= DEPTH:
        raise ValueError("Invalid slot geometry")
    records = ceil(depth / (CHUNK * 8)) * 5
    # Per bank. Each SP/TP stripe has five 32-token records per chunk.
    dsa = (users + int(forward_chunks == 4)) * 6 * records * (32 * 704 + 4 * 1088)
    # Slot-major KdaStates. The two padded lanes on short SP rows are never exported.
    carry = ceil(users * 20 * 6 / 8) * 16384
    conv = ceil(users * 20 * 33 / 8) * 384
    return dsa + carry + conv


def prefix_workspace_bytes(depth=DEPTH, *, dispatch=True):
    """Shared scaled FP8 KV gather or dispatch buffer. Excludes planner metadata."""
    if not 0 < depth <= DEPTH:
        raise ValueError("Invalid workspace geometry")
    extent = ceil(depth / (8 * CHUNK)) * 8 * CHUNK
    # At most one distinct key per local query and top-k position. This
    # also covers the last whole-prefix gather below the dispatch cutoff.
    rows = min(extent, CHUNK // 16 * 2048) if dispatch else extent
    return rows * 704 // 8


def local_projection_work():
    """Compulsory weights and matmul work on one chip of the current 4x4 implementation.

    Counts include SP replicas of model weights and padded Flash heads. Per-user
    state is accounted separately. Biases, scale vectors and program padding
    beyond the logical matrices are omitted. As in TTNN indexer_score's
    Blackhole model, a HiFi4 operation takes four fidelity phases, HiFi3
    three, HiFi2 two and LoFi one. Report HiFi4-equivalent work as well.
    """
    h, rows = 5632, CHUNK // 4

    def projections(*matrices):
        return {
            "weight_bytes": sum(h * width * tile_bytes // 1024 for width, tile_bytes, _ in matrices),
            "flops": 2 * h * rows * sum(width for width, _, _ in matrices),
            "hifi4_equivalent_flops": 2 * h * rows * sum(width * phases for width, _, phases in matrices) // 4,
        }

    # Per TP column, project ten live Q/K/V heads on 640 rows, twelve gates
    # and four scalar tiles. Include the zero tile group and grid padding.
    # 10 * 704 + 12 * 64 + 128 + 512 = 11 * 24 * 32.
    bf8, bf16 = 1088, 2048
    return {
        "gdp": projections((8448, bf8, 2), (768, bf8, 3)),
        "dsa": projections(((2 * 8192 + 512) // 4, bf8, 4), ((8 * 128 + 32 + 128) // 4, bf16, 4)),
        "dense": projections((2 * 22528 // 4, bf8, 4)),
        "shared_latent_router": projections((2 * (7168 + 1536) // 4, bf8, 2), (512 // 4, bf16, 3)),
    }


def owner_roofline(
    owners, *, chip_tflops=148.5, dram_gbs=512, expert_reads=1, routed_bf8=False, extra_w1_fraction=0, extra_w2_blocks=0
):
    """Time floors for a measured, full F1 text chunk on two 26-layer stages.

    Use the heaviest owner on each resource, even when these are different
    chips. The routed kernel runs after the head and before the next layer.
    Bound each such phase by max(compute, DRAM), then add serial phases.
    chip_tflops is the assumed HiFi4 rate for this calculation. Flat routed
    experts use the donor default LoFi rate of 4x. Excludes attention scans,
    activation traffic, socket traffic, inter-layer overlap and collectives.

    extra_w1_fraction repeats this fraction of W1 on its 56 workers.
    extra_w2_blocks repeats this many of each down worker's 14 K blocks.
    Retain the measured tile counts and owner placement. Each projection
    consumes its own worker pool. DRAM sees the sum of the two transfers.
    """
    if type(extra_w1_fraction) not in (int, float) or extra_w1_fraction not in (0, *W1_FRACTIONS):
        raise ValueError("Expected an extra W1 fraction in quarters or whole K blocks from 0 to 1")
    if type(extra_w2_blocks) is not int or not 0 <= extra_w2_blocks <= 14:
        raise ValueError("Expected 0 to 14 extra W2 K blocks per down worker")
    w2_fraction = extra_w2_blocks / 14
    projected = extra_w1_fraction + w2_fraction
    if min(chip_tflops, dram_gbs, expert_reads) <= 0 or expert_reads < 1:
        raise ValueError("Invalid owner roofline rates")
    no_expert = {0, 1, 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47, 50, 51}
    proj = local_projection_work()
    expert = 2 * 1536 * 7168
    weight = expert * (17 if routed_bf8 else 9) // 16
    # Accept a mapping from global layer to the measured routing summary.
    rows = {int(i): r for i, r in owners.items()}
    if set(rows) != set(range(52)) - no_expert or len(owners) != 36:
        raise ValueError("Expected 36 routed Flash layers")
    stages = []
    for rank in (0, 1):
        stage_layers = set(range(26 * rank, 26 * (rank + 1)))
        layers = sorted(stage_layers.intersection(rows))
        serial_ms = {}
        for kind, count in (("gdp", 20), ("dsa", 6), ("dense", 2), ("shared_latent_router", 18)):
            w = proj[kind]
            serial_ms[kind] = count * max(
                w["hifi4_equivalent_flops"] / (chip_tflops * 1e9), w["weight_bytes"] / (dram_gbs * 1e6)
            )
        work = []
        for i in layers:
            r = rows[i]
            active, peak, load, tiles = (r[k] for k in ("active", "max_active", "max_load", "tiles"))
            if not (
                10 <= active <= 512
                and ceil(active / 16) <= peak <= min(32, active)
                and 1600 <= load <= CHUNK * 10
                and 800 <= tiles <= 800 + active
            ):
                raise ValueError(f"Invalid F1 owner counts for layer {i}")
            bandwidth_ms = peak * weight * expert_reads / (dram_gbs * 1e6)
            # Legacy owner-only reports have no physical tile distribution. In
            # those reports retain the ideal whole-chip arithmetic lower bound.
            math_ms = 2 * load * expert / (4 * chip_tflops * 1e9)
            peak_tiles = None
            split_floor = None
            correction = None
            if projected:
                if (
                    routed_bf8
                    or r.get("routed_weight_format") != "bfloat4_b"
                    or r.get("down_ksplit") != 8
                    or r.get("down_workers") != 48
                    or r.get("down_residual_k_blocks", 0)
                    or "up_residual_experts" in r
                ):
                    raise ValueError("Project additional weight reads only on an uncorrected BFP4_B split-down run")
                # W1 and W2 have the same number of tiles. Inactive experts read neither.
                bandwidth_ms *= 1 + projected / 2
            if "up_residual_experts" in r:
                if routed_bf8:
                    raise ValueError("Up residuals require BFP4_B weights")
                correction = corrected_owner_work(r, chip_tflops=chip_tflops, dram_gbs=dram_gbs)
                if sum(r["active_per_chip"]) != active or max(r["active_per_chip"]) != peak:
                    raise ValueError("Inconsistent corrected active owners")
                bandwidth_ms = correction["weight_us"] * expert_reads / 1000
            if r.get("down_ksplit") == 8 and not routed_bf8:
                per_chip = r["tiles_per_chip"]
                assigned = r["assignments_per_chip"]
                if (
                    r["down_workers"] != 48
                    or len(per_chip) != 16
                    or sum(per_chip) != tiles
                    or len(assigned) != 16
                    or max(assigned) != load
                    or sum(assigned) != CHUNK * 10
                    or any(
                        not (0 <= count <= n * 32 and n <= ceil(count / 32) + peak - 1)
                        for count, n in zip(assigned, per_chip)
                    )
                ):
                    raise ValueError(f"Invalid split-down workload at layer {i}")
                peak_tiles = max(per_chip)
                split = routed_owner_cost(peak, load, peak_tiles, chip_tflops=chip_tflops, dram_gbs=dram_gbs)
                up_us = correction["up_us"] if correction else split["up_us"] * (1 + extra_w1_fraction)
                down_us = correction["down_us"] if correction else split["down_us"] * (1 + w2_fraction)
                math_ms = max(up_us, down_us) / 1000
                split_floor = dict(dram=bandwidth_ms * 1000, w1=up_us, w2=down_us)
            work.append(
                dict(
                    layer=i,
                    active=active,
                    peak=peak,
                    load=load,
                    tiles=tiles,
                    peak_tiles=peak_tiles,
                    **({"split_floor_us": split_floor} if split_floor else {}),
                    **({"up_residual": correction} if correction else {}),
                    weight_ms=bandwidth_ms,
                    compute_ms=math_ms,
                    minimum_ms=max(bandwidth_ms, math_ms),
                )
            )
        serial_ms["routed"] = sum(r["minimum_ms"] for r in work)
        total = sum(serial_ms.values())
        stages.append(
            dict(
                rank=rank,
                serial_ms=serial_ms,
                stage_ms=total,
                tps_ceiling=CHUNK * 1000 / total,
                extra_resident_bytes_per_chip=sum(rows[i].get("extra_weight_bytes_per_chip", 0) for i in layers),
                routed_weight_ms=sum(r["weight_ms"] for r in work),
                routed_compute_ms=sum(r["compute_ms"] for r in work),
                layers=work,
            )
        )
    resident = max(s["extra_resident_bytes_per_chip"] for s in stages)
    projection = dict(extra_resident_bytes_per_chip=resident) if resident else {}
    if projected:
        projection = dict(
            extra_w1_fraction=extra_w1_fraction,
            extra_resident_bytes_per_chip=round(18 * 32 * (weight // 2) * projected),
        )
        if extra_w2_blocks:
            projection["extra_w2_blocks"] = extra_w2_blocks
        for stage in stages:
            stage["extra_resident_bytes_per_chip"] = projection["extra_resident_bytes_per_chip"]
    return dict(
        **projection,
        stages=stages,
        serial_ceiling=CHUNK * 1000 / sum(s["stage_ms"] for s in stages),
        sustained_ceiling=min(s["tps_ceiling"] for s in stages),
    )


def capacity(free_mib, forward_chunks):
    """Count real users that fit the state budget, up to the Flash service limit."""
    budget = free_mib * MIB
    for users in range(FlashConfig.MAX_USERS, 0, -1):
        if bank_bytes(users=users, forward_chunks=forward_chunks) <= budget:
            return users
    return 0


def routed_geometry(conversion, *, routed_bf8=False):
    """Stored products per expert and resident bytes per bank on a 26-layer stage."""
    if conversion not in ("plain", *CHECKPOINT_CONVERSIONS) or (routed_bf8 and conversion != "plain"):
        raise ValueError("Choose either a uniform BFP4_B conversion or a plain precision control")
    up, down = (3, 0) if conversion == "half-w1" else PAIR_BLOCKS.get(conversion, (0, 0))
    latent = FlashConfig.ROUTED_EXPERT_HIDDEN_SIZE
    hidden = FlashConfig.MOE_INTERMEDIATE_SIZE
    # One W1 block spans 256 latent inputs. Each of eight W2 workers
    # consumes 64 more hidden rows per block. Both retain the same 512 experts.
    products = 2 * latent * hidden + up * 256 * hidden + down * 8 * 64 * latent
    weight = products * (17 if routed_bf8 else 9) // 16
    return dict(
        weights_per_expert=products, bytes_per_expert=weight, bank_bytes=18 * 32 * weight // 8, up=up, down=down
    )


def roofline(
    context,
    mode,
    *,
    chip_tflops,
    dram_gbs,
    cut_gbs,
    seam_gbs,
    expert_reads=1,
    routed_bf8=False,
    conversion="plain",
    unique_rows=55000,
    kda_spill_mib=KDA_SPILL_MIB,
):
    """Both stages have the same layer counts. Account for the scaled FP8 gather-to-dispatch crossover."""
    if mode not in MODES:
        raise ValueError(mode)
    if not 2048 <= unique_rows <= 327680 or kda_spill_mib < 0:
        raise ValueError("Invalid dispatch or KDA workspace")
    chunks = 1 if mode == "F1" else 4
    runs = Counter("A" if mode == "F1" else mode)
    if (
        not CHUNK * max(runs.values()) <= context <= DEPTH
        or min(chip_tflops, dram_gbs, cut_gbs, seam_gbs, expert_reads) <= 0
    ):
        raise ValueError("Invalid context or rates")
    tokens = CHUNK * chunks
    h, l, i = 5632, 1536, 7168
    q = 17 / 16
    work = {}

    def matrix(name, params, traffic=None):
        work[name] = (2 * tokens * params, params * q if traffic is None else traffic)

    geometry = routed_geometry(conversion, routed_bf8=routed_bf8)
    matrix("routed", 18 * geometry["weights_per_expert"] * 10, 18 * geometry["bytes_per_expert"] * 512 * expert_reads)
    # Attention executes once per chunk. Dense, shared, router and latent
    # projections see all lanes together. All four SP rows read their own
    # TP-sharded model weights. Count no duplicate user state.
    proj = local_projection_work()
    gdp, dsa, dense = (proj[k] for k in ("gdp", "dsa", "dense"))
    matrix("gdp", 20 * h * 4 * (8448 + 768), 16 * 20 * chunks * gdp["weight_bytes"])
    matrix("shared_dense", 2 * h * (2 * 22528 + 18 * i), 2 * 16 * dense["weight_bytes"] + 4 * 18 * 2 * h * i * q)
    matrix("latent_router", 18 * h * (2 * l + 512), 4 * 18 * h * (2 * l * q + 512 * 2) + 16 * 18 * 512 * 4)
    matrix("dsa", 6 * h * (2 * 8192 + 512 + 8 * 128 + 32 + 128), 16 * 6 * chunks * dsa["weight_bytes"])
    ends = [context - CHUNK * j for count in runs.values() for j in range(count)]
    scan = sum(ends)
    positions = [p for end in ends for p in range(end - CHUNK, end)]
    # Mathematical lower bound for three rank-one updates plus a final read.
    # The padded KDA relay executes additional work. Its seven preparation
    # tensors total 45 MiB/chip. Six terms and the correction stay in L1
    # on a 12x10 grid. Count one DRAM write and read for the remaining term.
    work["delta_product"] = (20 * tokens * 40 * 128 * 64 * (3 * 4 + 2), 0)
    # Match the indexer's two-level threshold on the populated key length.
    full = sum(end for end in ends if end < 160 * 1024)
    sent = sum(min(end, unique_rows) for end in ends if end >= 160 * 1024)
    # Only the gate projection takes a full tile. Each query scores eight
    # index heads, while sparse SDPA below still sees all 32 attention heads.
    work["index"] = (6 * 2 * 8 * 128 * sum(p + 1 for p in positions), 6 * scan * 136)
    work["sparse"] = (6 * 2 * 32 * (256 + 256) * sum(min(2048, p + 1) for p in positions), 6 * (full + 16 * sent) * 704)
    # Aggregate DRAM scratch writes. Index keys still traverse the full mesh.
    work["gather"] = (0, 6 * 16 * (scan * 136 + (full + sent) * 704))
    work["exports"] = (0, 6 * tokens * 840 + 20 * 1479680 * len(runs))
    work["kda_intermediates"] = (0, 2 * 16 * 20 * chunks * kda_spill_mib * MIB)
    opposite = prod((256 - j) / (512 - j) for j in range(10))
    cut = (
        18 * tokens / 8 * (1 - opposite) * 1664
        + 18 * tokens * 10 / 16 * (2 * l + 32)
        + 6 * ((scan * 136 + full * 704) / 8 + sent * 704)
    )
    # Partition the plotted compute time without double-counting the dense and
    # shared FFN projections. These are contributions to a common compute bound.
    # A bandwidth-bound kernel can take longer even with perfect utilization.
    rate = 16 * chip_tflops * 1e9
    dense_flops = 2 * 16 * chunks * dense["flops"]
    compute_ms = {
        "gdp": (work["gdp"][0] + work["delta_product"][0]) / rate,
        "dsa": sum(work[k][0] for k in ("dsa", "index", "sparse")) / rate,
        "ffn": dense_flops / rate,
        "moe": (sum(work[k][0] for k in ("routed", "shared_dense", "latent_router")) - dense_flops) / rate,
    }
    times = {
        "compute": sum(f for f, _ in work.values()) / rate,
        "dram": sum(b for _, b in work.values()) / (16 * dram_gbs * 1e6),
        "sp": cut / (cut_gbs * 1e6),
        "seam": tokens * 3 * h * 2 / (seam_gbs * 1e6),
    }
    return dict(
        mode=mode,
        context=context,
        resource_ms=times,
        routed_mib_per_bank=geometry["bank_bytes"] / MIB,
        component_compute_ms=compute_ms,
        limiter=max(times, key=times.get),
        tps_ceiling=tokens * 1000 / max(times.values()),
        flops_and_bytes=work,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="F1")
    parser.add_argument("--context", type=int, default=10240)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--routed-bf8", action="store_true")
    precision.add_argument("--conversion", choices=("plain", *CHECKPOINT_CONVERSIONS), default="plain")
    parser.add_argument(
        "--unique-rows", type=int, default=55000, help="Estimated selected KV rows per chip with dispatch"
    )
    parser.add_argument("--kda-spill-mib", type=float, default=KDA_SPILL_MIB)
    parser.add_argument("--users", type=int, choices=range(1, FlashConfig.MAX_USERS + 1), default=FlashConfig.MAX_USERS)
    parser.add_argument("--free-mib", nargs=2, type=float, metavar=("STAGE0", "STAGE1"))
    for arg, default in [
        ("chip-tflops", 148.5),
        ("dram-gbs", 512),
        ("cut-gbs", 50),
        ("seam-gbs", 100),
        ("expert-reads", 1),
    ]:
        parser.add_argument("--" + arg, type=float, default=default)
    parser.add_argument("--owners", help="Evidence JSON from scripts/evidence.py --f1 with a full text profile")
    parser.add_argument(
        "--project-w1-fraction",
        type=float,
        choices=W1_FRACTIONS,
        help="Also project a uniform extra W1 product on the F1 split-down owners",
    )
    parser.add_argument(
        "--project-w2-blocks",
        type=int,
        choices=range(15),
        default=0,
        help="Project a second BFP4_B term on this many of each down worker's 14 K blocks",
    )
    args = vars(parser.parse_args())
    blocks = args.pop("project_w2_blocks")
    fraction = args.pop("project_w1_fraction")
    owners = args.pop("owners")
    if owners and args["conversion"] != "plain":
        if fraction or blocks:
            parser.error("Choose --conversion or an explicit owner cost projection")
        layout = routed_geometry(args["conversion"])
        fraction, blocks = layout["up"] / 6, layout["down"]
    if (fraction or blocks) and not owners:
        parser.error("Routed weight projections require --owners")
    users = args.pop("users")
    free = args.pop("free_mib")
    chunks = 1 if args["mode"] == "F1" else 4
    result = roofline(**args)
    result["assumptions"] = args
    result["state_mib_per_bank"] = bank_bytes(users=users, forward_chunks=chunks) / MIB
    result["prefix_workspace_mib_per_bank"] = prefix_workspace_bytes() / MIB
    if owners:
        if chunks != 1 or args["context"] != CHUNK:
            parser.error("Owner data refers to the first F1 text chunk. Select --context 2560 --mode F1")
        with open(owners) as f:
            data = json.load(f)["F1"]["owners"]
        rates = {k: args[k] for k in ("chip_tflops", "dram_gbs", "expert_reads", "routed_bf8")}
        result["owner_floor"] = owner_roofline(data, **rates)
        if fraction or blocks:
            result["projected_owner_floor"] = owner_roofline(
                data, extra_w1_fraction=fraction or 0, extra_w2_blocks=blocks, **rates
            )
    if free:
        result["paired_slot_limit"] = min(capacity(b, chunks) for b in free)
    print(json.dumps(result, indent=2))
