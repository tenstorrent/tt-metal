# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SC1 per-stage resource floors. CLI rates are assumptions, not measurements."""

import argparse
import json
from collections import Counter
from math import ceil, prod

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.kv_traffic import ROW_BYTES, VK_ROW_BYTES
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import BFP8_TILE_BYTES, RECORD
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH

MIB = 1 << 20
# One padded BF16 final_decay tile column per chunk. Other terms are in L1.
KDA_SPILL_MIB = (CHUNK // 4 * 3 // 32) * 12 * 128 * 32 * 2 / MIB
MODES = ("F1", "AAAA", "AAAB", "AABB", "AABC", "ABCD")


def combine_roofline(duration_us, *, live_tokens=CHUNK, active_experts=512, dram_gbs=512):
    """Useful routed work and a one-read routed weight floor for the 16-chip stage.

    A uniform distribution is optimistic. Count each selected expert once for the
    weight floor. No padding, rereads, routing, headers or local activation traffic.
    """
    if duration_us <= 0 or dram_gbs <= 0 or not 10 <= active_experts <= 512 or not 1 <= live_tokens <= 4 * CHUNK:
        raise ValueError("Invalid routed workload")
    matrices = 2 * 1536 * 7168
    weight_bytes = matrices * active_experts * 576 // 1024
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


def _split_projections(up_tiles, down_tiles, chip_tflops):
    flops = 2 * 1536 * 7168 * 32
    lofi_per_core = chip_tflops * 4 * 1e6 / 120
    return flops * up_tiles / (56 * lofi_per_core), flops * down_tiles / (48 * lofi_per_core)


def routed_owner_cost(max_active, max_load, max_tiles, *, chip_tflops=148.5, dram_gbs=512, width=1):
    """One Flash BFP4_B K-split combine. The two floors may come from different chips.

    With a 12x10 grid, 56 workers project up and 48 project down. A down worker
    processes one eighth of K for eight columns. The LoFi matmuls can overlap,
    so the smaller down group supplies the compute floor. Charge a tile for
    each expert's final partial row. Skip experts with no assignments.
    """
    if not (
        type(width) is int
        and width in (1, 4)
        and 1 <= max_active <= 32
        and 1600 * width <= max_load <= 10 * CHUNK * width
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


def state_bytes_by_kind(*, users, forward_chunks, depth=DEPTH):
    """Per DRAM bank on either stage. The F4 scratch holds token records only."""
    if users < 0 or forward_chunks not in (1, 4) or not 0 < depth <= DEPTH:
        raise ValueError("Invalid slot geometry")
    # Six DSA layers, five records per chip per chunk, eight banks.
    records = 6 * ceil(depth / (CHUNK * 8)) * 5
    main, index = records * RECORD * ROW_BYTES, records * 4 * BFP8_TILE_BYTES
    return dict(
        kvpe=users * main,
        index=users * index,
        kda_recurrent=ceil(users * 20 * 6 / 8) * 16384,
        kda_convolution=ceil(users * 20 * 33 / 8) * 384,
        scratch=main + index if forward_chunks == 4 else 0,
    )


def bank_bytes(*, users, forward_chunks, depth=DEPTH):
    return sum(state_bytes_by_kind(users=users, forward_chunks=forward_chunks, depth=depth).values())


def prefix_workspace_bytes(depth=DEPTH, *, dispatch=True):
    """Shared scaled FP8 KV gather or dispatch buffer. Excludes planner metadata."""
    if not 0 < depth <= DEPTH:
        raise ValueError("Invalid workspace geometry")
    extent = ceil(depth / (8 * CHUNK)) * 8 * CHUNK
    # Same row bound as SparseKvTransport. The last rotated prefix below
    # the start cutoff may touch one more slab than an aligned prefix.
    prefix = ceil((FlashConfig.TWO_LEVEL_FROM - 1) / CHUNK) * CHUNK
    compact = CHUNK // 16 * 2048
    rows = min(extent, max(prefix, compact)) if dispatch else extent
    return rows * VK_ROW_BYTES // 8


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
        "dsa": projections(((2 * 8192 + 512) // 4, bf8, 4), ((8 * 128 + 32 + 128) // 4, bf16, 2)),
        "dense": projections((2 * 22528 // 4, bf8, 4)),
        "shared_latent_router": projections((2 * (7168 + 1536) // 4, bf8, 2), (512 // 4, bf16, 3)),
    }


def capacity(free_mib, forward_chunks):
    """Count users within the per-bank state budget after reserving workspaces and weights."""
    budget = free_mib * MIB
    for users in range(FlashConfig.MAX_USERS, 0, -1):
        if bank_bytes(users=users, forward_chunks=forward_chunks) <= budget:
            return users
    return 0


def roofline(
    context,
    mode,
    *,
    chip_tflops,
    dram_gbs,
    cut_gbs,
    seam_gbs,
    expert_reads=1,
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

    products = 2 * l * i
    bytes_per_expert = products * 9 // 16  # BFP4_B, including shared exponents.
    matrix("routed", 18 * products * 10, 18 * bytes_per_expert * 512 * expert_reads)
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
    # A packed trace dispatches every lane if any one of them crosses
    # the cutoff. Per-lane top-k may still skip the two-level search.
    dispatch = max(ends) >= FlashConfig.TWO_LEVEL_FROM
    full = 0 if dispatch else scan
    sent = sum(min(end, unique_rows) for end in ends) if dispatch else 0
    # Only the gate projection takes a full tile. Each query scores eight
    # index heads, while sparse SDPA below still sees all 32 attention heads.
    work["index"] = (6 * 2 * 8 * 128 * sum(p + 1 for p in positions), 6 * scan * 136)
    # Both transports read the aligned V/K prefix from the wider cache.
    # Charge one source read per delivery. dispatch_cost() refines this for multicast.
    full_bytes, compact_bytes = full * VK_ROW_BYTES, sent * VK_ROW_BYTES
    work["sparse"] = (
        6 * 2 * 32 * (256 + 256) * sum(min(2048, p + 1) for p in positions),
        6 * (full_bytes + 16 * compact_bytes),
    )
    work["gather"] = (0, 6 * 16 * (scan * 136 + full_bytes + compact_bytes))
    work["exports"] = (0, 6 * tokens * 840 + 20 * 1479680 * len(runs))
    work["kda_intermediates"] = (0, 2 * 16 * 20 * chunks * kda_spill_mib * MIB)
    opposite = prod((256 - j) / (512 - j) for j in range(10))
    cut = (
        18 * tokens / 8 * (1 - opposite) * 1664
        + 18 * tokens * 10 / 16 * (2 * l + 32)
        + 6 * ((scan * 136 + full_bytes) / 8 + compact_bytes)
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
        routed_mib_per_bank=18 * 32 * bytes_per_expert / 8 / MIB,
        component_compute_ms=compute_ms,
        limiter=max(times, key=times.get),
        tps_ceiling=tokens * 1000 / max(times.values()),
        flops_and_bytes=work,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="F1")
    parser.add_argument("--context", type=int, default=10240)
    parser.add_argument(
        "--unique-rows", type=int, default=55000, help="Estimated selected KV rows per chip with dispatch"
    )
    parser.add_argument("--kda-spill-mib", type=float, default=KDA_SPILL_MIB)
    parser.add_argument("--users", type=int, choices=range(1, FlashConfig.MAX_USERS + 1), default=FlashConfig.MAX_USERS)
    parser.add_argument(
        "--free-mib",
        nargs=2,
        type=float,
        metavar=("STAGE0", "STAGE1"),
        help="Per-bank MiB available for state after weights, traces and all workspaces",
    )
    for arg, default in [
        ("chip-tflops", 148.5),
        ("dram-gbs", 512),
        ("cut-gbs", 50),
        ("seam-gbs", 100),
        ("expert-reads", 1),
    ]:
        parser.add_argument("--" + arg, type=float, default=default)
    args = vars(parser.parse_args())
    users = args.pop("users")
    free = args.pop("free_mib")
    chunks = 1 if args["mode"] == "F1" else 4
    result = roofline(**args)
    result["assumptions"] = args
    state = state_bytes_by_kind(users=users, forward_chunks=chunks)
    result["state_mib_per_bank"] = sum(state.values()) / MIB
    result["state_by_kind_mib_per_bank"] = {k: v / MIB for k, v in state.items()}
    result["prefix_workspace_mib_per_bank"] = prefix_workspace_bytes() / MIB
    if free:
        result["paired_slot_limit"] = min(capacity(b, chunks) for b in free)
    print(json.dumps(result, indent=2))
