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

from ..tt.model_config import FlashConfig
from .kv_traffic import dispatch_cost
from .roofline import CHUNK, DEPTH, KDA_SPILL_MIB, MIB, routed_owner_cost

GRID = 12 * 10
# Same ring assumption as deepseek_v3_d_p/tests/perf/benchmark_moe_tail.py.
# Two neighbors, two links per neighbor. Count outgoing payload only.
TP = 4
DIRECTED_LINKS = 2 * 2
LINK_GBS = 25
LOFI_OPS_PER_CYCLE = 4096  # ttnn/operations/experimental/kda/kda_performance_model.cpp
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def dsa_row_counts(indices, prior_kv, *, dispatch_payload=None, scaled_fp8_vk=False):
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
        result["dispatch"] = dispatch_cost(requests, payload_bytes=dispatch_payload, scaled_fp8_vk=scaled_fp8_vk)
    return result


def summary_storage(start, *, parallel, shared):
    """FP32 state L1 footprint and packs per chip for one full Flash GDP call.

    The 60 updates span the 640 local tokens, three steps at a time. Both
    paths retain four value tiles per head. Serial and parallel launches
    differ only in how the eight tiles per key row divide among workers.
    Count the extra seed on the rank that owns a separated tail.
    """
    if type(start) is not int or start % 32 or not 0 <= start <= DEPTH - CHUNK:
        raise ValueError("Expected a complete aligned GDP interval")
    if type(parallel) is not bool or type(shared) is not bool:
        raise ValueError("Expected boolean GDP path and storage policies")
    local_rows = CHUNK // 4
    workers = 12 * 4 * (2 if parallel else 1)
    copies = 1 if shared else 2
    tiles = 4 if parallel else 8
    state = workers * tiles * 4096
    updates = 3 * local_rows // 32
    first, offset = divmod(start % CHUNK, local_rows)
    seeds = [1 + int(rank == first and offset > 0) for rank in range(4)]
    return dict(
        copies=copies,
        workers=workers,
        state_per_worker_bytes=tiles * 4096 * copies,
        state_per_chip_bytes=state * copies,
        updates=updates,
        update_pack_bytes=updates * state * copies,
        seed_pack_bytes_by_rank=[n * state * copies for n in seeds],
    )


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
    wide_mix_l1=False,
    shared_shortcut_read=False,
    moe_shared_reuse=False,
    moe_head_gather=False,
    parallel_summary_paths=False,
    index_key_row_scatter=False,
    gather_qkv=False,
):
    """Return one-call estimates for each covered region of a 4x4 F1 stage.

    GDP and dense input projections use an 11x10 grid. KDA distributes four
    32-column value tiles for each of twelve padded heads over 48 workers.
    Splitting the two paths doubles the worker count. The estimate excludes
    the FP32 join and does not assume that measured scan time halves.
    The collective projection grids match TTNN's F1 planner. Check them
    against the emitted geometry with tests/perf/test_projection_plans.py.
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

    matrix("gdp", "projection", 20, h, 8448, "HiFi2", 110, gather=True)
    add(
        "gdp",
        "scan",
        20,
        int(KDA_SPILL_MIB * MIB),
        ops=_summary_work(),
        fidelity="HiFi4",
        workers=12 * 4 * (2 if parallel_summary_paths else 1),
    )
    # N-scatter, single chunk, resident. The three outputs use 10x11
    # math cores and read each weight once.
    matrix("gdp", "output", 20, 768, h, "HiFi3", 110)
    # Three resident BF16 projections in the direct-query indexer. TTNN
    # matmul_reduce_scatter_prefill defaults to HiFi2 without an override.
    # On the 5x11 grid the longest Q worker processes 3 of 32 columns.
    # K column scatter uses 10 workers. Row scatter gives a 5x4 grid,
    # one tile per worker and ring step. Both keep weights resident.
    matrix("dsa", "index_key", 6, h // 4, 128, "HiFi2", 20 if index_key_row_scatter else 10, bf16=True)
    matrix("dsa", "index_query", 6, h // 4, 1024, "HiFi2", 55, bf16=True, padded_n=33 * 32)
    matrix("dsa", "index_weight", 6, h // 4, 32, "HiFi2", 5, bf16=True)
    cases.append(indexer_score_cost(prior_kv, clock_ghz, dram_gbs=dram_gbs, link_gbs=link_gbs))
    if gather_qkv:
        # K3.1's column-parallel gather uses 10 columns of 7 tiles each,
        # with only 68 real tiles. The final column carries both Q and KV.
        matrix("dsa", "projection", 6, h, 2176, "HiFi4", 100, gather=True, padded_n=70 * 32)
        # The two all-to-alls follow the matmul. A TP4 ring sends a quarter
        # to each neighbor and one quarter two hops. Assume even link use.
        exchange = m * (2048 + 128) * 2 * (1 + 1 + 2) // TP
        transfer = exchange / (DIRECTED_LINKS * link_gbs * 1000)
        case = cases[-1]
        case.update(exchange_bytes=exchange, exchange_us=transfer)
        case["estimate_us"] += transfer
    else:
        # Row reduce-scatter streams W at each of the four ring steps.
        # The 5×12 grid assigns 23 output tiles to the busiest worker.
        matrix("dsa", "projection", 6, h // 4, 8192 + 256 + 256, "HiFi4", 60, weight_reads=4, padded_n=12 * 23 * 32)
    matrix("dsa", "output", 6, 8192 // 4, h, "HiFi4", 110)
    matrix("ffn", "up", 2, h, 22528 // 4, "HiFi4", 110, gather=True)
    matrix("ffn", "down", 2, 22528 // 4, h, "HiFi4", 110)
    # Current BF16 residual path, one [640, 1408] slice on each chip.
    # The mix reads three, writes one. Distributed RMS reads and writes one.
    # The writer reads three plus the update, then writes three. The shared
    # MoE input all-gather reads one local slice and writes the four TP slices.
    size = m * (h // 4) * 2
    # With L1 staging only the three input streams and normalized
    # output go through DRAM. Do not credit old profiles for this change.
    # All 64 normalizations remain. On the 18 MoE layers the two mixtures
    # use a single read of the three streams. Charge the mean per norm.
    slices = 64 * (4 if wide_mix_l1 else 6) - (18 * 3 if shared_shortcut_read else 0)
    add("read", "read", 64, slices * size // 64)
    add("write", "write", 46, 7 * size)
    if not moe_head_gather:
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

    # Cross-check against HeadPlanned.parts in tests/blocks/test_moe.py.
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
        # The two-input gather reads both local shards once. Otherwise the
        # shared projection reads a gathered tensor once or twice from DRAM.
        2 * size if moe_head_gather else (1 if moe_shared_reuse else 2) * (TP * size) + size,
        "HiFi2 + HiFi3",
        # TP all-gather payload only. The same total bytes move in both
        # paths, and may now overlap the head's arithmetic.
        tp_bytes=(2 if moe_head_gather else 1) * (TP - 1) * size,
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


def compare_programs(row, rank):
    """Pair like-for-like windows on one selected device, in microseconds per call."""
    if rank not in (0, 1) or row["mode"] != "pipeline" or row["end"] - row["start"] != CHUNK:
        raise ValueError("Expected a full F1 pipeline sample")
    cases = operation_costs(
        row["clock_ghz"][rank],
        prior_kv=row["start"],
        parallel_summary_paths=row.get("parallel_summary_paths", (False, False))[rank],
        wide_mix_l1=row.get("wide_mix_l1", (False, False))[rank],
        shared_shortcut_read=row.get("shared_shortcut_read", (False, False))[rank],
        moe_shared_reuse=row.get("moe_shared_reuse", (False, False))[rank],
        index_key_row_scatter=row.get("index_key_row_scatter", (False, False))[rank],
        gather_qkv=row.get("gather_qkv", (False, False))[rank],
    )
    for case in cases:
        block, region, calls = (case[k] for k in ("block", "region", "calls"))
        if block in ("read", "write"):
            actual_calls = len(row["residual_calls"][rank][block])
            ms = row["parts"][rank][block]
        else:
            actual_calls = sum(block in layer for layer in row["layers"][rank].values())
            if block == "dsa" and region.startswith("index_"):
                spans = row["indexer"][rank]
                if not math.isclose(sum(spans.values()), row["breakdown"][rank]["dsa"]["index"]):
                    raise ValueError("Indexer timing must reconcile with the DSA interval")
            else:
                spans = row["moe"][rank] if block == "moe" else row["breakdown"][rank][block]
            ms = spans[region]
        if actual_calls != calls or not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid {block} {region} interval or call count on stage {rank}")
        case["measured_us"] = 1000 * ms / calls
        case["gap_ms"] = ms - calls * case["estimate_us"] / 1000
    return cases


def schedule_estimate(
    row, rank, *, dram_gbs=512, link_gbs=LINK_GBS, moe_head_gather=False, parallel_summary_paths=None
):
    """Selected costs in order for one full BF16 F1 stage, in milliseconds.

    A separate model from the common-rate roofline. Use the largest of math,
    DRAM and link time inside a region. Add distinct regions. Assume each layer
    waits for the slowest expert owner. The owner may differ by layer, so
    this is a schedule assumption, not a device-wide physical limit.

    Leave out index normalization, top-k, SDPA, GDP preparation,
    relay, activation functions, other transfers, endpoints, synchronization
    and launches. Assume perfect overlap within each fused kernel,
    including routed up and down.
    """
    if rank not in (0, 1) or row["mode"] != "pipeline" or row["end"] - row["start"] != CHUNK:
        raise ValueError("Expected a full F1 pipeline sample")
    if parallel_summary_paths is None:
        parallel_summary_paths = row.get("parallel_summary_paths", (False, False))[rank]
    owners = row["owner_roofline"]["stages"][rank]
    layers = owners["layers"]
    ids = {x["layer"] for x in layers}
    if (
        owners["rank"] != rank
        or len(layers) != 18
        or len(ids) != 18
        or not ids.issubset(range(rank * 26, (rank + 1) * 26))
        or any(x["peak_tiles"] is None for x in layers)
    ):
        raise ValueError("Expected 18 distinct routed layers with K-split tile counts on this stage")

    clock = row["clock_ghz"][rank]
    times = {}
    for case in operation_costs(
        clock,
        prior_kv=row["start"],
        dram_gbs=dram_gbs,
        link_gbs=link_gbs,
        moe_head_gather=moe_head_gather,
        parallel_summary_paths=parallel_summary_paths,
        wide_mix_l1=row.get("wide_mix_l1", (False, False))[rank],
        shared_shortcut_read=row.get("shared_shortcut_read", (False, False))[rank],
        moe_shared_reuse=row.get("moe_shared_reuse", (False, False))[rank],
        index_key_row_scatter=row.get("index_key_row_scatter", (False, False))[rank],
        gather_qkv=row.get("gather_qkv", (False, False))[rank],
    ):
        key = case["block"]
        if key == "moe":
            key = "shared_gather" if case["region"] == "input" else "shared_latent_router"
        times[key] = times.get(key, 0) + case["calls"] * case["estimate_us"] / 1000

    # Routed + combine is the only modeled MoE phase still uncounted.
    hifi4_tflops = GRID * LOFI_OPS_PER_CYCLE * clock / (PHASES["HiFi4"] * 1000)
    per_layer = [
        routed_owner_cost(x["peak"], x["load"], x["peak_tiles"], chip_tflops=hifi4_tflops, dram_gbs=dram_gbs)
        for x in layers
    ]
    times["routed"] = sum(x["floor_us"] for x in per_layer) / 1000
    return dict(
        rank=rank,
        dram_gbs=dram_gbs,
        tp_gbs=DIRECTED_LINKS * link_gbs,
        hifi4_tflops=hifi4_tflops,
        weight_limited=sum(x["weight_us"] >= x["down_us"] for x in per_layer),
        peak_weight_bytes=sum(x["weight_bytes"] for x in per_layer),
        parts_ms=times,
        stage_ms=sum(times.values()),
    )


def schedule_comparison(row, rank, *, dram_gbs=512, link_gbs=LINK_GBS, target_tps=None):
    """Explain one measured stage with the same set of regions in every scenario.

    The profile covers the entire stage. The schedule model covers selected
    intervals, including the single routed + combine interval on the chosen chip.
    Pairing moves the whole shared gather into the head. Only the model changes.
    Preserve all original measurements and owner counts, including their skew.
    Only an explicit hypothetical rate sets a budget for routed weights.
    """

    if target_tps is not None and (not math.isfinite(target_tps) or target_tps <= 0):
        raise ValueError("Expected a positive finite stage target")

    def estimate(sample, **options):
        schedule = schedule_estimate(sample, rank, dram_gbs=dram_gbs, link_gbs=link_gbs, **options)
        regions = schedule["parts_ms"]
        return schedule, {
            "moe": regions.get("shared_gather", 0.0) + regions["shared_latent_router"] + regions["routed"],
            **{name: regions[name] for name in ("gdp", "dsa", "ffn", "read", "write")},
        }

    _, original = estimate(row)
    # Current B1 placement compared with the settings on the recorded trace.
    current = dict(
        row,
        wide_mix_l1=(True, True),
        shared_shortcut_read=(True, True),
        moe_shared_reuse=(True, True),
        index_key_row_scatter=(True, True),
    )
    _, baseline = estimate(current, parallel_summary_paths=False)
    selected, default = estimate(current, parallel_summary_paths=True)
    _, head = estimate(current, moe_head_gather=True, parallel_summary_paths=False)
    _, both = estimate(current, moe_head_gather=True, parallel_summary_paths=True)
    # Optimistic necessary rate for just the routed weights. Charge all
    # other modeled work first. Ignore unmodeled work and assume free
    # combine and perfect overlap of routed compute with weight reads.
    target_ms = budget = None
    if target_tps is not None:
        target_ms = CHUNK * 1000 / target_tps
        budget = target_ms - (selected["stage_ms"] - selected["parts_ms"]["routed"])
    peak_bytes = selected["peak_weight_bytes"]

    parts = row["parts"][rank]
    total = row["total"][rank]
    host = row["host"][rank]
    covered = dict.fromkeys(original, 0.0)
    if (
        set(parts) != set(covered)
        or not math.isclose(sum(parts.values()), total, abs_tol=1e-6)
        or not math.isfinite(host)
        or host <= 0
    ):
        raise ValueError("Incomplete measured stage for schedule comparison")
    for window in compare_programs(row, rank):
        covered[window["block"]] += window["calls"] * window["measured_us"] / 1000
    # Count the additive interval once, never sum maxima from different chips.
    covered["moe"] += row["moe"][rank]["combine"]
    omitted = {}
    for block, ms in covered.items():
        if not 0 < ms <= parts[block] + 1e-6:
            raise ValueError(f"Overlapping or invalid {block} windows in the measured stage")
        remainder = parts[block] - ms
        omitted[block] = 0.0 if abs(remainder) < 1e-6 else remainder
    # The difference of the two medians can include socket, host and clock effects.
    outside = host - total
    unchanged = sum(omitted.values()) + outside
    return dict(
        rank=rank,
        dram_gbs=dram_gbs,
        tp_gbs=DIRECTED_LINKS * link_gbs,
        covered_ms=covered,
        omitted_ms=omitted,
        outside_ms=outside,
        original_ms=original,
        serial_summary_ms=baseline,
        current_ms=default,
        current_with_remainder_ms=sum(default.values()) + unchanged,
        paired_head_ms=head,
        both_ms=both,
        both_with_remainder_ms=sum(both.values()) + unchanged,
        target_ms=target_ms,
        routed_budget_ms=budget,
        peak_weight_bytes=peak_bytes,
        required_weight_gbs=peak_bytes / (1e6 * budget) if budget is not None and budget > 0 else None,
    )
