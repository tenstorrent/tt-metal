# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare selected Flash F1 program spans with the work visible in those spans.

Use the profiler's clock conversion for the selected chip and sample. These
estimates use configured math fidelities, selected DRAM transfers and ring
payloads. They omit unmodeled collectives, SFPU, synchronization and launch
costs. The separate dispatch model includes row metadata for the fabric slots.
"""

import math

import numpy as np

from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

from .kv_traffic import ROW_BYTES, dispatch_cost
from .roofline import CHUNK, DEPTH, KDA_SPILL_MIB, MIB

GRID = 12 * 10
# Same ring assumption as deepseek_v3_d_p/tests/perf/benchmark_moe_tail.py.
# Two neighbors, two links per neighbor. Count outgoing payload only.
TP = 4
DIRECTED_LINKS = 2 * 2
LINK_GBS = 25
LOFI_OPS_PER_CYCLE = 4096  # ttnn/operations/experimental/kda/kda_performance_model.cpp
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def dsa_row_counts(indices, prior_kv, *, dispatch_payload=None, row_bytes=ROW_BYTES):
    """Count rows the Flash planner deduplicates on each 4×4 destination.

    Use the eager layer's global top-k, before compact renumbering. Owner i
    holds every sixteenth stripe, starting with stripe i. The matrix counts
    compact rows per (destination, owner). Multicast shares links, so its
    column sums describe demand, not bytes read from DRAM or sent on wire.
    """
    if type(prior_kv) is not int or prior_kv < 0 or prior_kv % CHUNK or prior_kv + CHUNK > DEPTH:
        raise ValueError("Expected a complete aligned F1 chunk within 1M")
    chips, k = 16, 2048
    stripe = CHUNK // chips
    ids = np.asarray(indices)
    if ids.shape != (chips, stripe, k) or ids.dtype != np.int32:
        raise ValueError("Expected signed int32 top-k on 16 chips with -1 for padding")
    requests = np.zeros(prior_kv + CHUNK, dtype=np.uint16)
    history, current, demand = [], [], []
    for dest, group in enumerate(ids):
        end = prior_kv + dest * stripe + np.arange(1, stripe + 1)
        if (group < -1).any() or (group >= end[:, None]).any():
            raise ValueError(f"Invalid or noncausal top-k on chip {dest}")
        if not np.array_equal((group >= 0).sum(axis=1), np.minimum(k, end)):
            raise ValueError(f"Incomplete top-k on chip {dest}")
        ordered = np.sort(group, axis=1)
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
            raise ValueError(f"Repeated top-k row within one query on chip {dest}")
        unique = np.unique(group[group >= 0])
        requests[unique] |= 1 << dest
        historical = int((unique < prior_kv).sum())
        history.append(historical)
        current.append(len(unique) - historical)
        demand.append(np.bincount((unique // stripe) % chips, minlength=chips))
    result = dict(
        historical=history,
        current=current,
        owner_rows=np.stack(demand).tolist(),
        global_distinct=int(np.count_nonzero(requests)),
    )
    if dispatch_payload is not None:
        result["dispatch"] = dispatch_cost(requests, payload_bytes=dispatch_payload, row_bytes=row_bytes)
    return result


def _summary_work():
    """KDA's SUMMARY model, including the zero and identity paths of the affine scan.

    The SP path calls summarize_chunk_recurrence with the preparation config
    (HiFi4). The following relay has its own HiFi3 kernel and timing window.
    See recurrent_chunk_scan_device_operation.cpp and kda_performance_model.cpp.
    """
    steps, heads, tile, width = 3, 12, 32, 128
    instances = heads * (CHUNK // 4 * steps // tile)
    # Both paths form v_beta - kd @ S, apply t_inv and update S.
    # emit_outputs also forms q_decay @ S + intra @ v_new on both paths.
    matmul = instances * (12 * tile * width**2 + 8 * tile**2 * width)
    mul = instances * 2 * width**2
    add = instances * 4 * tile * width
    # FPU lane-equivalents at LoFi. Adds are single-phase at any fidelity.
    return (matmul + 32 * mul) * PHASES["HiFi4"] + 32 * add


def indexer_score_cost(prior_kv, clock_ghz, *, dram_gbs=512, link_gbs=LINK_GBS):
    """Fused B1 ring gather and scoring on one 4×4 stage. Times are in µs per call.

    A fixed trace stripes the padded 1M cache over one closed 16-chip snake. Each of
    the five query tile rows has 22 lanes. Model the busiest lane, including partial
    320-key units. Count payload only, excluding DRAM alignment, fabric headers,
    gating, masking and the synchronization between waves.
    """
    if type(prior_kv) is not int or prior_kv < 0 or prior_kv % CHUNK or prior_kv + CHUNK > DEPTH:
        raise ValueError("Expected a complete aligned F1 chunk within 1M")
    if not all(math.isfinite(x) and x > 0 for x in (clock_ghz, dram_gbs, link_gbs)):
        raise ValueError("Expected positive finite clock and bandwidth")
    chips, heads, dim, key_chunk, tile = 16, 8, 128, 320, 32
    rows, keys = CHUNK // chips, prior_kv + CHUNK
    lanes = 2 * 11  # two row blocks on the indexer's 11×10 compute grid
    extent = math.ceil(DEPTH / (8 * CHUNK)) * (8 * CHUNK)
    capacity = math.ceil(extent / (chips * key_chunk))
    live = math.ceil(keys / (chips * key_chunk))

    # indexer_ring_schedule.hpp: one local shard, seven opposed pairs, one
    # opposite shard. The next wave starts after all capacity units, even
    # when only its live prefix has matmul work. Shards interleave per unit.
    counts = [0] * lanes
    offset = 0
    for shards in (1, *([2] * (chips // 2 - 1)), 1):
        for i in range(live * shards):
            counts[(offset + i) % lanes] += 1
        offset += capacity * shards
    # Each nonempty unit computes its whole key rectangle and masks after QK.
    ops = max(counts) * 2 * tile * heads * dim * key_chunk
    compute = ops * PHASES["HiFi2"] / (LOFI_OPS_PER_CYCLE * clock_ghz * 1000)

    # Read the local BFP8_B stripe for the gather, write the other 15 stripes,
    # and read each key once for scoring (K multicast). Each chip issues
    # one BF16 score per row/key, plus BF16 maxima for two-level top-k.
    key_bytes = (keys // tile) * (dim // tile) * 1088
    scores = rows * keys * 2
    maxima = scores // tile if keys >= FlashConfig.TWO_LEVEL_FROM else 0
    dram_bytes = 2 * key_bytes + scores + maxima
    dram = dram_bytes / (1000 * dram_gbs)

    # ccl_common.cpp::get_forward_backward_configuration splits 15 remote
    # targets 8/7. The busier direction has two outbound links.
    remote = key_bytes * (chips - 1) // chips
    direction = key_bytes // chips * (chips // 2)
    ring = direction / (2 * 1000 * link_gbs)
    return dict(
        block="dsa",
        region="score",
        calls=6,
        workers=lanes * (rows // tile),
        fidelity="HiFi2",
        prior_kv=prior_kv,
        keys=keys,
        key_chunk=key_chunk,
        max_units=max(counts),
        active_units=sum(counts),
        key_bytes=key_bytes,
        score_bytes=scores,
        maxima_bytes=maxima,
        remote_bytes=remote,
        direction_bytes=direction,
        dram_bytes=dram_bytes,
        compute_us=compute,
        dram_us=dram,
        tp_bytes=None,
        tp_us=None,
        ring_us=ring,
        estimate_us=max(compute, dram, ring),
    )


def operation_costs(
    clock_ghz,
    *,
    prior_kv=0,
    dram_gbs=512,
    link_gbs=LINK_GBS,
):
    """Return one-call estimates for each covered region of a 4x4 F1 stage.

    GDP and dense input projections use an 11x10 grid. KDA distributes four
    32-column value tiles for each of twelve padded heads over 48 workers
    per path, with both paths in parallel. The estimate excludes
    the FP32 join and does not assume that measured scan time halves.
    The collective projection grids match TTNN's F1 planner. Check them
    against the emitted geometry in the F1 and F4 eager controls in tests/layers/test_trace.py.
    """
    if not all(math.isfinite(x) and x > 0 for x in (clock_ghz, dram_gbs, link_gbs)):
        raise ValueError("Expected positive finite clock and bandwidth")
    h, m = 5632, CHUNK // 4
    cases = []

    def add(block, region, calls, dram_bytes, *, ops=0, fidelity=None, workers=None, tp_bytes=None):
        compute = ops / (workers * LOFI_OPS_PER_CYCLE * clock_ghz * 1000) if ops else None
        traffic = dram_bytes / (dram_gbs * 1000)
        tp_us = tp_bytes / (DIRECTED_LINKS * link_gbs * 1000) if tp_bytes else None
        cases.append(
            dict(
                block=block,
                region=region,
                calls=calls,
                fidelity=fidelity,
                workers=workers,
                dram_bytes=dram_bytes,
                compute_us=compute,
                dram_us=traffic,
                tp_bytes=tp_bytes,
                tp_us=tp_us,
                estimate_us=max(compute or 0, traffic, tp_us or 0),
            )
        )

    def matrix(
        block, region, calls, k, n, fidelity, workers, *, weight_reads=1, padded_n=None, gather=False, bf16=False
    ):
        # Gather the input for GDP and dense up. Other projections
        # reduce-scatter the BF16 output over the TP ring. Either operation
        # sends three of four shards per chip, whether split on M or N.
        # Count useful payload only, excluding padding and packet headers.
        tp_bytes = (TP - 1) * m * (k if gather else n) * 2 // TP
        input_bytes = 2 * m * (k // 4 if gather else k)
        weight_bytes = weight_reads * (k // 32) * (n // 32) * (2048 if bf16 else 1088)
        add(
            block,
            region,
            calls,
            input_bytes + weight_bytes,
            ops=2 * m * k * (padded_n or n) * PHASES[fidelity],
            fidelity=fidelity,
            workers=workers,
            tp_bytes=tp_bytes,
        )
        cases[-1].update(weight_reads=weight_reads, input_bytes=input_bytes, weight_bytes=weight_bytes)
        if not gather:
            cases[-1]["reduce_scatter"] = (k, n)

    matrix("gdp", "projection", 20, h, 8448, "HiFi2", 110, gather=True)
    add(
        "gdp",
        "scan",
        20,
        int(KDA_SPILL_MIB * MIB),
        ops=_summary_work(),
        fidelity="HiFi4",
        workers=12 * 4 * 2,
    )
    # N-scatter, single chunk, resident. The three outputs use 10x11
    # math cores and read each weight once.
    matrix("gdp", "output", 20, 768, h, "HiFi3", 110)
    # Three resident BF16 projections in the direct-query indexer. TTNN
    # matmul_reduce_scatter_prefill defaults to HiFi2 without an override.
    # On the 5x11 grid the longest Q worker processes 3 of 32 columns.
    # K row scatter gives a 5x4 grid, one tile per worker and ring step.
    matrix("dsa", "index_key", 6, h // 4, 128, "HiFi2", 20, bf16=True)
    matrix("dsa", "index_query", 6, h // 4, 1024, "HiFi2", 55, bf16=True, padded_n=33 * 32)
    matrix("dsa", "index_weight", 6, h // 4, 32, "HiFi2", 5, bf16=True)
    cases.append(indexer_score_cost(prior_kv, clock_ghz, dram_gbs=dram_gbs, link_gbs=link_gbs))
    # Row reduce-scatter streams W at each of the four ring steps.
    # The 5×12 grid assigns 23 output tiles to the busiest worker.
    matrix("dsa", "projection", 6, h // 4, 8192 + 256 + 256, "HiFi4", 60, weight_reads=4, padded_n=12 * 23 * 32)
    matrix("dsa", "output", 6, 8192 // 4, h, "HiFi4", 110)
    matrix("ffn", "up", 2, h, 22528 // 4, "HiFi4", 110, gather=True)
    matrix("ffn", "down", 2, 22528 // 4, h, "HiFi4", 110)
    # One [640, 1408] BF16 slice. Read three streams once for each
    # mixture (both mixtures together on MoE layers). RMSNorm reads the
    # mixture from L1 and writes its result to DRAM.
    size = m * (h // 4) * 2
    slices = 64 * 4 - 18 * 3
    add("read", "read", 64, slices * size // 64)
    add("write", "write", 46, 7 * size)
    add("moe", "input", 18, 5 * size, tp_bytes=(TP - 1) * size)

    def moe_phase(region, products, weights, inputs, fidelity, *, tp_bytes=None):
        # One tile product is [32,32] @ [32,32]. Model the longest
        # worker in each consecutive phase. Head and tail have distinct
        # collectives, each of which also contributes to the measured time.
        workers = 11 * 10
        ops = 2 * 32**3 * sum(tiles * PHASES[phase] for tiles, phase in products.values())
        add(
            "moe",
            region,
            18,
            inputs + weights,
            ops=ops * workers,
            fidelity=fidelity,
            workers=workers,
            tp_bytes=tp_bytes,
        )
        cases[-1].update(
            weight_reads=1,
            weight_bytes=weights,
            input_bytes=inputs,
            peak_tile_products={k: v[0] for k, v in products.items()},
        )

    # Cross-check against the shared test_head_plan_weight_traffic case.
    # Per chip, IU=56 shared tiles and 12 latent tiles. The busiest column
    # has six shared and two latent tiles. Each row handles two M tiles.
    # The router sees TP-local K. Its widest column holds two expert tiles.
    shared, latent = 7168 // 4 // 32, 1536 // 4 // 32
    rows, k = 2, h // 32
    moe_phase(
        "head",
        {
            "up": (rows * k * (math.ceil(shared / 11) + math.ceil(latent / 11)), "HiFi2"),
            "down": (rows * shared * (k // 11), "HiFi2"),
            "router": (rows * (k // 4) * math.ceil(512 / 32 / 11), "HiFi3"),
        },
        # Nongated up + down + latent, then the BF16 router matrix.
        k * (2 * shared + latent) * 1088 + (k // 4) * (512 // 32) * 2048,
        # Reuse one gathered input step at a time in the F1 head.
        (TP + 1) * size,
        "HiFi2 + HiFi3",
        tp_bytes=(TP - 1) * size,
    )
    # TailEngineGeometry splits K in half and spreads 20 M tiles
    # across five core pairs. Each column owns four of 44 output tiles.
    moe_phase(
        "tail",
        {"latent_up": ((m // 32 // 5) * (1536 // 32 // 2) * (k // 4 // 11), "HiFi2")},
        (1536 // 32) * (k // 4) * 1088,
        size + (m // 4) * 1536 * 2,
        "HiFi2",
        # The Kimi latent tail gathers the other three 160-row shards.
        tp_bytes=(TP - 1) * (m // TP) * 1536 * 2,
    )
    return cases
