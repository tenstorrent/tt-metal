# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Attribute dynamic F1 stage time to consecutive decoder regions on one clock per chip."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from ..reference.config import load_config
from .operation_cost import compare_programs, schedule_comparison, schedule_estimate
from .roofline import CHUNK, DEPTH, combine_roofline, owner_roofline, peak_weight_rate, roofline

WIDE = "/tt/kernels/wide/"
MOE = ("moe_head/", "sparse_dispatch_2d/", "routed_experts_combine/", "moe_tail/")
GATHER_QKV = "all_gather_minimal_matmul_async/"
# F1 projections use the shared K3.1 Python indexer with direct queries.
# Check all boundaries before attributing a projection time. A fused stem
# or changed order requires its own mapping.
INDEX_STEM = (
    ("index_key", "matmul_reduce_scatter_prefill/"),
    ("key_gather", "all_gather/"),
    ("key_norm", "/layernorm/"),
    ("index_write", "update_padded_kv_cache/"),
    ("query_norm", "dit_layernorm_fused_compute"),
    ("index_query", "matmul_reduce_scatter_prefill/"),
    ("query_heads", "nlp_create_qkv_heads"),
    ("index_weight", "matmul_reduce_scatter_prefill/"),
    ("weight_slice", "slice/"),
)


def _sequence(cfg, rank):
    if rank not in (0, 1):
        raise ValueError("Expected two ranks")
    for layer in range(26 * rank, 26 * rank + 26):
        attn = "dsa" if cfg["layer_types"][layer] == "deepseek_sparse_attention" else "gdp"
        ffn = cfg["ffn_layer_types"][layer]
        yield layer, attn, ffn


def _inside_block(block, paths, first, stop, *, gdp_direct_prep=False):
    """Start boundaries for the F1 programs inside a decoder block.

    The boundary after a fused program includes its collective. Attribute waits
    to the preceding launch and count overlapping programs only once.
    """

    def locate(kernel, after):
        for j in range(after, stop):
            if kernel in paths(j):
                return j
        raise ValueError(f"Missing {kernel} in {block} trace")

    output = "matmul_reduce_scatter_prefill/"
    if block == "gdp":
        conv = locate("qkv_causal_conv1d_silu/", first)
        prepare = locate("prepare_chunk_recurrence/", conv + 1)
        packs = [j for j in range(conv + 1, prepare) if "/tt/kernels/gdp/" in paths(j)]
        if len(packs) != int(not gdp_direct_prep):
            raise ValueError("Unexpected GDP pack count for this preparation mode")
        scan = locate("recurrent_chunk_scan/", prepare + 1)
        relay = locate("relay_chunk_scan/", scan + 1)
        gate = locate("sigmoid_gated_rms_norm/", relay + 1)
        return dict(
            projection=first,
            convolution=conv,
            coefficients=conv + 1,
            **({"pack": packs[0]} if packs else {}),
            prepare=prepare,
            scan=scan,
            relay=relay,
            gate=gate,
            output=locate(output, gate + 1),
        )
    if block == "dsa":
        score = locate("indexer_score/", first)
        # The main KV write follows the indexer cache write and score.
        projection = score + 1 if score + 1 < stop and GATHER_QKV in paths(score + 1) else locate(output, score + 1)
        kv = locate("update_padded_kv_cache/", projection + 1)
        sdpa = locate("sparse_sdpa", kv + 1)
        gather = locate("all_to_all_async_generic/", sdpa + 1)
        return dict(
            index=first,
            score=score,
            projection=projection,
            selection=kv + 1,
            sdpa=sdpa,
            heads=gather,
            output=locate(output, gather + 1),
        )
    if block == "ffn":
        return dict(up=first, activation=first + 1, down=locate(output, first + 1))
    raise ValueError(f"Unknown block {block}")


def _index_parts(paths, boundaries, span):
    """K can scatter whole rows to the owners or gather columns before its norm."""
    first, stop = boundaries["index"], boundaries["score"]
    order = INDEX_STEM if "all_gather/" in paths(first + 1) else INDEX_STEM[:1] + INDEX_STEM[2:]
    if stop - first != len(order):
        raise ValueError("Unexpected indexer stem length")
    stem = {}
    for j, (name, kernel) in enumerate(order, first):
        if kernel not in paths(j):
            raise ValueError(f"Expected {name} before indexer score")
        stem[name] = span(j, j + 1)
    if not math.isclose(sum(stem.values()), span(first, stop)):
        raise ValueError("Indexer spans do not reconcile")
    return stem


def _head_parts(paths, boundaries, span):
    """Return sequence-to-head exchange and concatenation on the same clock as their parent."""
    first, stop = boundaries["heads"], boundaries["output"]
    if stop != first + 2 or "nlp_concat_heads/" not in paths(first + 1):
        raise ValueError("Expected concat_heads after DSA head exchange")
    return dict(exchange=span(first, first + 1), concat=span(first + 1, stop))


def _main_kv_parts(paths, boundaries, span):
    """Charge both column exchanges to QKV, before the optional rotated gather."""
    first, stop = boundaries["projection"], boundaries["selection"]
    write = stop - 1
    parts = dict(qkv=span(first, first + 1))
    pos = first + 1
    if GATHER_QKV in paths(first):
        for name in ("query_exchange", "kv_exchange"):
            if pos >= write or "all_to_all_async_generic/" not in paths(pos):
                raise ValueError(f"Expected {name} after the gathered QKV matmul")
            parts[name] = span(pos, pos + 1)
            pos += 1
    if pos != write and (pos + 1 != write or "all_gather/" not in paths(pos)):
        raise ValueError("Unexpected KV transfer before the DSA cache write")
    parts["kv_gather"] = span(pos, write) if pos < write else 0.0
    parts["kv_write"] = span(write, stop)
    if not math.isclose(sum(parts.values()), span(first, stop)):
        raise ValueError("QKV spans do not reconcile")
    return parts


def _selection_parts(paths, boundaries, span):
    """Keep top-k and its overlapped gather on one clock. Dispatch has three serial programs."""
    first, stop = boundaries["selection"], boundaries["sdpa"]
    heads = stop - 2
    if heads <= first or "nlp_create_qkv_heads" not in paths(heads) or "/untilize/" not in paths(heads + 1):
        raise ValueError("Expected query heads and untilize just before sparse SDPA")
    count = heads - first
    topk = "topk_large_indices/" in paths(first)
    if (
        count == 3
        and topk
        and "sparse_kv_dispatch/plan/" in paths(first + 1)
        and "sparse_kv_dispatch/dispatch/" in paths(first + 2)
    ):
        parts = dict(topk=span(first, first + 1), plan=span(first + 1, first + 2), dispatch=span(first + 2, heads))
    elif (count == 1 or (count == 2 and topk)) and "high_bw_all_gather/" in paths(heads - 1):
        # Overlapped programs may appear as a single profiler entry.
        parts = dict(select_gather=span(first, heads))
    else:
        raise ValueError("Unexpected DSA selection programs")
    parts["query_layout"] = span(heads, stop)
    if not math.isclose(sum(parts.values()), span(first, stop)):
        raise ValueError("Selection spans do not reconcile")
    return parts


def isolated_profile(block, records, device_us, *, gdp_direct_prep=False):
    """Split one seven-sample device median. These are slowest-chip program sums, independent of trace latency."""
    if len(device_us) != 7 or any(not math.isfinite(t) or t <= 0 for t in device_us) or not records:
        raise ValueError("Expected seven positive device samples and their median profile")
    durations = []
    paths = []
    for ns, kernels in records:
        if not math.isfinite(ns) or ns <= 0 or not kernels:
            raise ValueError("Expected named, positive-duration device programs")
        durations.append(ns / 1000)
        paths.append("\n".join(kernels).replace("\\", "/"))
    if not math.isclose(sum(durations), median(device_us)):
        raise ValueError("Program durations do not match the median device sample")
    boundaries = _inside_block(block, paths.__getitem__, 0, len(paths), gdp_direct_prep=gdp_direct_prep)
    stops = [*list(boundaries.values())[1:], len(paths)]
    if boundaries["output" if block != "ffn" else "down"] != len(paths) - 1:
        raise ValueError("Unexpected programs after isolated output projection")
    result = {}
    for (name, start), stop in zip(boundaries.items(), stops, strict=True):
        if start > stop:
            raise ValueError("Invalid isolated program order")
        if stop > start:
            result[name] = sum(durations[start:stop])
    if not math.isclose(sum(result.values()), median(device_us)):
        raise ValueError("Isolated timings do not cover all programs")
    profile = dict(programs_us=result)
    if block == "dsa":

        def span(a, b):
            return sum(durations[a:b])

        lookup = paths.__getitem__
        profile["indexer_us"] = _index_parts(lookup, boundaries, span)
        profile["main_kv_us"] = _main_kv_parts(lookup, boundaries, span)
        profile["selection_us"] = _selection_parts(lookup, boundaries, span)
        profile["heads_us"] = _head_parts(lookup, boundaries, span)
    return profile


def _decode(sequence, markers, programs, *, shared_shortcut_read, gdp_direct_prep):
    """Use wide reader/writer boundaries, which enclose even overlapped SDPA and top-k.

    Program duration sums can double count parallel work or include maxima from
    different chips. Instead measure half-open intervals between markers. Include
    entry waits in the preceding interval. Only the last writer needs an end timestamp.
    """
    components = Counter()
    layers = {}
    moe = Counter()
    breakdown = {k: Counter() for k in ("gdp", "dsa", "ffn")}
    indexer = Counter()
    main_kv = Counter()
    heads = Counter()
    selection = Counter()
    combine_tail = {}
    adjacent = {}
    previous = None
    calls = []
    residual_calls = {"read": [], "write": []}
    read_parts = Counter()
    index = 0

    def start(i):
        return programs[i][0]

    def paths(i):
        return programs[i][2]

    def elapsed(a, b):
        if b <= a:
            raise ValueError("Invalid stage boundary")
        return (b - a) / 1e6

    def residual(key, a, b):
        duration = elapsed(a, b)
        residual_calls[key].append(duration)
        return duration

    def measure_block(layer, block, a, b, boundaries=None):
        nonlocal previous
        # Keep all operations of a call on the same chip and replay. A
        # boundary may repeat if two operations overlap completely.
        if boundaries is None:
            boundaries = _inside_block(block, paths, a, b, gdp_direct_prep=gdp_direct_prep)
        ends = [*list(boundaries.values())[1:], b]
        regions = {}
        for (name, left), right in zip(boundaries.items(), ends, strict=True):
            if right < left:
                raise ValueError(f"Invalid {block} program order")
            if left != right:
                regions[name] = elapsed(start(left), start(right))
        duration = elapsed(start(a), start(b))
        if not math.isclose(sum(regions.values()), duration):
            raise ValueError(f"Intervals do not cover {block} at layer {layer}")
        call = dict(layer=layer, block=block, ms=duration, parts_ms=regions)
        if block == "dsa":

            def span(first, stop):
                return elapsed(start(first), start(stop))

            stem = _index_parts(paths, boundaries, span)
            if indexer and indexer.keys() != stem.keys():
                raise ValueError("Different index-key scatter plans in the same stage sample")
            # This is a nested breakdown of the parent interval.
            call["indexer_ms"] = stem
            indexer.update(stem)

            movement = _main_kv_parts(paths, boundaries, span)
            if main_kv and main_kv.keys() != movement.keys():
                raise ValueError(f"Mixed QKV projection schedules at layer {layer}")
            call["main_kv_ms"] = movement
            main_kv.update(movement)

            split = _selection_parts(paths, boundaries, span)
            if selection and selection.keys() != split.keys():
                raise ValueError("Different KV transport paths in the same stage sample")
            call["selection_ms"] = split
            selection.update(split)

            call["heads_ms"] = _head_parts(paths, boundaries, span)
            heads.update(call["heads_ms"])
        # A chip can finish one block early and wait at a collective in
        # the next. Keep every intervening norm, projection and write in
        # the interval, including the second norm with shared mixtures.
        if previous is not None:
            last, source, left, right = previous
            if last == "moe" and block == "gdp" and source + 1 == layer:
                split, stop = boundaries["convolution"], boundaries["coefficients"]
            elif last == "dsa" and block == "moe" and source == layer:
                split, stop = boundaries["head"], boundaries["combine"]
            else:
                split = None
            if split is not None:
                adjacent[last + "_" + block, source] = (
                    1000 * elapsed(left, right),
                    1000 * elapsed(right, start(split)),
                    1000 * elapsed(start(split), start(stop)),
                )
        previous = block, layer, start(a), start(b)
        calls.append(call)
        (moe if block == "moe" else breakdown[block]).update(regions)
        return duration

    def read_end(j):
        # Attribute exactly the same interval as residual("read", ...).
        # Older full-row traces gather the TP shards between mix and norm.
        k = j + 1
        read_parts["mix"] += elapsed(start(j), start(k))
        if "all_gather/" in paths(k):
            read_parts["gather"] += elapsed(start(k), start(k + 1))
            k += 1
        if "rmsnorm_fused_compute" not in paths(k) and "/layernorm/" not in paths(k):
            raise ValueError("Missing norm after a residual reader")
        read_parts["norm"] += elapsed(start(k), start(k + 1))
        return k + 1

    for layer, attn, ffn in sequence:
        row = Counter()
        r, w = markers[index : index + 2]
        index += 2
        a = read_end(r)
        row["read"] += residual("read", start(r), start(a))
        if shared_shortcut_read and ffn == "moe":
            # The second mixture came from the same three input tiles. Its own
            # distributed norm finishes before attention starts.
            if "rmsnorm_fused_compute" not in paths(a):
                raise ValueError("Expected the shortcut RMSNorm after the attention RMSNorm")
            read_parts["norm"] += elapsed(start(a), start(a + 1))
            row["read"] += residual("read", start(a), start(a + 1))
            a += 1
        row[attn] += measure_block(layer, attn, a, w)
        if ffn != "none":
            fr = markers[index]
            index += 1
            row["write"] += residual("write", start(w), start(fr))
            entry = read_end(fr)
            row["read"] += residual("read", start(fr), start(entry))
            if ffn == "moe" and not shared_shortcut_read:
                if entry != markers[index]:
                    raise ValueError("MoE shortcut reader does not follow the shared input")
                # The shortcut and shared expert have independent reader and norm launches.
                entry = read_end(markers[index])
                row["read"] += residual("read", start(markers[index]), start(entry))
                index += 1
            w = markers[index]
            index += 1
            if ffn == "moe":
                found = [j for j in range(entry, w) if any(k in paths(j) for k in MOE)]
                if len(found) != 4 or any(k not in paths(j) for k, j in zip(MOE, found)):
                    raise ValueError(f"Incomplete MoE trace at layer {layer}")
                # Keep both intervals on the same chip. An early arrival at the TP
                # collective can lengthen the tail while the other chips finish combine.
                combine, tail = found[-2:]
                combine_tail[layer] = (
                    elapsed(start(combine), start(tail)),
                    elapsed(start(tail), programs[tail][1]),
                    elapsed(start(combine), programs[combine][1]),
                )
                cuts = dict(zip(("input", "head", "dispatch", "combine", "tail"), (entry, *found), strict=True))
                row["moe"] += measure_block(layer, "moe", entry, w, cuts)
            elif ffn == "dense":
                row["ffn"] += measure_block(layer, "ffn", entry, w)
            else:
                raise ValueError(f"Unexpected FFN {ffn} at layer {layer}")
        end = start(markers[index]) if index < len(markers) else programs[w][1]
        row["write"] += residual("write", start(w), end)
        components.update(row)
        layers[layer] = dict(row)
    span = elapsed(start(markers[0]), programs[markers[-1]][1])
    if (
        index != len(markers)
        or not math.isclose(sum(components.values()), span)
        or not math.isclose(sum(moe.values()), components["moe"])
        or not math.isclose(sum(read_parts.values()), components["read"])
        or any(not math.isclose(sum(ops.values()), components[k]) for k, ops in breakdown.items())
    ):
        raise ValueError("Stage attribution does not reconcile")
    return dict(
        ms=span,
        calls=calls,
        parts=dict(components),
        layers=layers,
        moe=dict(moe),
        breakdown={k: dict(ops) for k, ops in breakdown.items()},
        indexer=dict(indexer),
        index_key_row_scatter="key_gather" not in indexer,
        main_kv=dict(main_kv),
        heads=dict(heads),
        gather_qkv="query_exchange" in main_kv,
        selection=dict(selection),
        combine_tail=combine_tail,
        adjacent=adjacent,
        residual_calls=residual_calls,
        read_parts=dict(read_parts),
    )


def combine_tail_span(timings):
    """Compare the longest pair to separate chip maxima, including the local launch gap.

    Each chip supplies (combine start to tail start, tail duration, combine kernel) in ms.
    An early chip can wait for other chips in the tail collective.
    """
    critical = max(timings, key=lambda i: timings[i][0] + timings[i][1])
    last = max(timings, key=lambda i: timings[i][1])
    longest = max(timings, key=lambda i: timings[i][2])
    combine, tail, kernel = timings[critical]
    early, slowest_tail, early_kernel = timings[last]
    before = max(v[0] for v in timings.values())
    return dict(
        combine_kernel_us=1000 * timings[longest][2],
        combine_chip=longest,
        span_us=1000 * (combine + tail),
        critical_chip=critical,
        critical_combine_us=1000 * kernel,
        critical_gap_us=1000 * (combine - kernel),
        critical_tail_us=1000 * tail,
        max_tail_chip=last,
        max_tail_us=1000 * slowest_tail,
        max_tail_combine_us=1000 * early_kernel,
        before_max_tail_us=1000 * early,
        max_before_tail_us=1000 * before,
        independent_excess_us=1000 * ((before + slowest_tail) - (combine + tail)),
    )


def _combine_tail(rows):
    return {
        layer: combine_tail_span({r["chip"]: r["combine_tail"][layer] for r in rows})
        for layer in rows[0]["combine_tail"]
    }


def _adjacent_blocks(rows):
    """Measure chip-local consecutive intervals, including all work between the two blocks."""
    order = list(rows[0]["adjacent"])
    if any(list(row["adjacent"]) != order for row in rows):
        raise ValueError("Mismatched neighboring block boundaries")
    return [
        dict(
            path=path,
            layer=layer,
            # First block, intervening work, then the next collective, in µs.
            chip_us={r["chip"]: r["adjacent"][path, layer] for r in rows},
        )
        for path, layer in order
    ]


def adjacent_spreads(samples):
    """Compare local ranges on one replay. No timestamp subtraction between chips."""

    def span(x):
        return max(x) - min(x)

    results = []
    for rank, replays in enumerate(samples):
        for replay, entries in enumerate(replays):
            for entry in entries:
                chips = entry["chip_us"]
                if len(chips) != 16 or any(
                    len(parts) != 3 or any(not math.isfinite(v) or v <= 0 for v in parts) for parts in chips.values()
                ):
                    raise ValueError("Expected three local intervals on every chip")
                first, bridge, second = zip(*chips.values(), strict=True)
                before = [x + y for x, y in zip(first, bridge, strict=True)]
                combined = [sum(parts) for parts in chips.values()]
                results.append(
                    dict(
                        **entry,
                        rank=rank,
                        replay=replay,
                        first_range_us=span(first),
                        before_range_us=span(before),
                        next_range_us=span(second),
                        together_range_us=span(combined),
                        independent_excess_us=max(before) + max(second) - max(combined),
                    )
                )
    return results


def stage_sample(raw, cfg, rank, spans, *, shared_shortcut_read=False, gdp_direct_prep=False):
    if raw["rank"] != rank or raw["spans"] != spans or raw["dropped"]:
        raise ValueError("Incomplete or mismatched profile")
    sequence = list(_sequence(cfg, rank))
    per_moe = 2 if shared_shortcut_read else 3
    expected = sum(2 + {"none": 0, "dense": 2, "moe": per_moe}[ffn] for _, _, ffn in sequence)
    names = [" ".join(group) for group in raw["kernels"]]
    chips = defaultdict(list)
    for chip, _, start, end, freq, tag in raw["records"]:
        if not 0 <= tag < len(names) or not math.isfinite(freq) or freq <= 0:
            raise ValueError("Invalid program metadata")
        chips[chip].append((start, end, names[tag], freq))
    if len(chips) != 16:
        raise ValueError("Expected all 16 chips")
    # Legacy profiles identify local chips but do not establish the expert
    # placement. Never infer a mapping from chip order or another run.
    owners = raw.get("owner_chips")
    if owners is not None and (
        not isinstance(owners, list)
        or len(owners) != 16
        or any(type(c) is not int for c in owners)
        or set(owners) != set(chips)
    ):
        raise ValueError("Invalid chip mapping for routed expert owners")
    results = [[] for _ in spans]
    for chip, records in chips.items():
        # Timestamps are in ticks. One conversion factor per chip avoids a
        # discontinuity if the host profiler updates its frequency estimate.
        rate = median(r[3] for r in records)
        programs = [(s / rate, e / rate, k) for s, e, k, _ in sorted(records, key=lambda item: item[0])]
        markers = [i for i, (_, _, src) in enumerate(programs) if WIDE in src]
        if len(markers) != expected * len(spans):
            raise ValueError(f"Expected {expected} wide programs per chunk, saw {len(markers)} on chip {chip}")
        for i, rows in enumerate(results):
            decoded = _decode(
                sequence,
                markers[i * expected : (i + 1) * expected],
                programs,
                shared_shortcut_read=shared_shortcut_read,
                gdp_direct_prep=gdp_direct_prep,
            )
            rows.append(dict(decoded, chip=chip, clock_ghz=rate))
    # Use a single slowest chip, preserving additive costs within each sample.
    return [
        dict(
            max(rows, key=lambda x: x["ms"]),
            combine_tail=_combine_tail(rows),
            combine_chip_us={
                layer: {r["chip"]: 1000 * r["combine_tail"][layer][2] for r in rows}
                for layer in rows[0]["combine_tail"]
            },
            adjacent=_adjacent_blocks(rows),
            owner_chips=owners,
            # A chip can be early at one collective and wait at the next.
            # Retain the chip-local block lengths for matched comparisons.
            chip_ms={r["chip"]: [c["ms"] for c in r["calls"]] for r in rows},
        )
        for rows in results
    ]


def block_replays(samples):
    """Retain the additive call breakdown and match each chip to itself across replays."""
    first = samples[0]
    order = [(c["layer"], c["block"]) for c in first["calls"]]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate layer and block")
    matched = []
    for sample in samples:
        if sample["owner_chips"] != first["owner_chips"]:
            raise ValueError("Mismatched chip placement across replays")
        chips = sample["chip_ms"]
        if set(chips) != set(first["chip_ms"]) or len(chips) != 16 or sample["chip"] not in chips:
            raise ValueError("Mismatched chips in block profiles")
        if [(c["layer"], c["block"]) for c in sample["calls"]] != order:
            raise ValueError("Mismatched block order")
        if chips[sample["chip"]] != [c["ms"] for c in sample["calls"]] or any(
            len(durations) != len(order) or not all(math.isfinite(x) and x > 0 for x in durations)
            for durations in chips.values()
        ):
            raise ValueError("Incomplete block profile")
        matched.append(dict(chip=sample["chip"], calls=sample["calls"], chip_ms=chips))
    return matched


def bf16_profile(lines):
    """Only model the schedule confirmed by the same two-rank log as the routing counts."""
    runs = []
    for line in lines:
        match = re.search(r"Flash run rank=(\d+) F=(\d+) residual=DataType\.(\w+)", line)
        if match:
            runs.append(match.groups())
    return sorted(runs) == [("0", "1", "BFLOAT16"), ("1", "1", "BFLOAT16")]


def routing_work(lines, spans):
    """Validate one eager device routing record per MoE and chunk outside the trace clock."""
    work = {start: {} for start, _ in spans}
    for line in lines:
        _, marker, payload = line.partition("Flash routed work ")
        if not marker:
            continue
        record, _ = json.JSONDecoder().raw_decode(payload)
        start, layer = record["start"], record["layer"]
        if type(start) is not int or type(layer) is not int or start not in work or layer in work[start]:
            raise ValueError("Unexpected or duplicate routed workload")
        # The original BFP4_B replay logs predate explicit dtype reporting.
        if record.get("routed_weight_format", "bfloat4_b") != "bfloat4_b":
            raise ValueError("The K-split timing model requires BFP4_B routed weights")
        active, tokens, tiles = (record[k] for k in ("active", "assignments", "tiles"))
        if (
            any(
                not isinstance(row, list) or len(row) != 16 or any(type(v) is not int for v in row)
                for row in (active, tokens, tiles)
            )
            or sum(tokens) != CHUNK * 10
        ):
            raise ValueError("Expected 25,600 assignments across 16 owners")
        for n, count, padded in zip(active, tokens, tiles, strict=True):
            if not (
                0 <= n <= 32
                and n <= count <= n * CHUNK
                and max(n, math.ceil(count / 32)) <= padded <= (math.ceil(count / 32) + n - 1 if n else 0)
            ):
                raise ValueError("Invalid per-chip expert or tile count")
        work[start][layer] = dict(
            active=sum(active),
            max_active=max(active),
            max_load=max(tokens),
            tiles=sum(tiles),
            active_per_chip=active,
            assignments_per_chip=tokens,
            tiles_per_chip=tiles,
            down_ksplit=8,
            down_workers=48,
        )
    reports = {start: owner_roofline(owners) for start, owners in work.items()}
    for start, report in reports.items():
        for stage in report["stages"]:
            for call in stage["layers"]:
                call["active_per_chip"] = work[start][call["layer"]]["active_per_chip"]
    return reports


def routed_payload(active, peak, combine_us):
    """One-read BFP4_B payload divided by the slowest recorded kernel time.

    The chip with the most active experts can finish before the slowest chip.
    Its actual rate during weight transfer can therefore be higher. These
    are useful bytes per kernel window, not hardware bandwidth counters.
    """
    if not 10 <= active <= 512 or not math.ceil(active / 16) <= peak <= min(32, active):
        raise ValueError("Inconsistent active expert counts")
    if not math.isfinite(combine_us) or combine_us <= 0:
        raise ValueError("Expected a positive finite kernel duration")
    cost = combine_roofline(combine_us, active_experts=active)
    peak_bytes = cost["weight_bytes"] // active * peak
    return dict(
        total_bytes=cost["weight_bytes"],
        peak_owner_bytes=peak_bytes,
        peak_bank_bytes=peak_bytes // 8,
        mean_chip_gbs=cost["equivalent_weight_gbs"],
        peak_owner_gbs=peak_bytes / (combine_us * 1000),
    )


def moe_sensitivity(row):
    """Replace only the measured MoE intervals, holding all other stage time fixed.

    These are optimistic stage-rate scenarios, not completion rates. Use the
    additive spans of the representative chip, not a sum of per-layer maxima
    measured on different chips. The routed bound, in contrast, must allow for
    the slowest owner of each layer. It assumes one weight read, full compute /
    DRAM overlap and free combine. The full-block case also assumes free
    gather, routing overhead and dispatch. Both stages can change bottleneck.
    """
    measured = row["host"]
    owners = row["owner_roofline"]["stages"]
    if len(measured) != 2 or len(owners) != 2:
        raise ValueError("Expected two measured stages and routing summaries")
    cases = {"routed": [], "whole_moe": []}
    stages = []
    for rank, (elapsed, owner, parts, spans) in enumerate(zip(measured, owners, row["parts"], row["moe"], strict=True)):
        full, routed = parts["moe"], spans["combine"]
        if (
            owner["rank"] != rank
            or len(owner["layers"]) != 18
            or not math.isfinite(elapsed)
            or not 0 < routed <= full <= elapsed
            or not math.isclose(sum(spans.values()), full, abs_tol=1e-6)
        ):
            raise ValueError(f"Inconsistent stage {rank} intervals or routing summary")
        layers = owner["layers"]
        per_layer = [max(x["weight_ms"], x["compute_ms"]) for x in layers]
        floor = sum(per_layer)
        projections = owner["serial_ms"]["shared_latent_router"]
        if (
            not all(math.isfinite(x) and x > 0 for x in [*per_layer, projections])
            or not math.isclose(floor, owner["serial_ms"]["routed"])
            or floor > routed
            or floor + projections > full
        ):
            raise ValueError(f"Check the work, assumed rates and timing window on stage {rank}")
        stages.append(
            dict(
                rank=rank,
                routed_ms=routed,
                routed_floor_ms=floor,
                weight_limited=sum(x["weight_ms"] >= x["compute_ms"] for x in layers),
                moe_ms=full,
                moe_floor_ms=floor + projections,
                non_moe_ms=elapsed - full,
            )
        )
        cases["routed"].append(elapsed - routed + floor)
        cases["whole_moe"].append(elapsed - full + floor + projections)
    return dict(
        stages=stages,
        scenarios={
            key: dict(stage_ms=times, limiting_stage=times.index(max(times)), stage_tps=CHUNK * 1000 / max(times))
            for key, times in cases.items()
        },
    )


def selected_calls(row, rank):
    """Yield complete intervals on the chip used for the median stage sample.

    Each range follows that same chip through all repeats. The stage's
    slowest chip may change between repeats and across input chunks.
    """
    samples = row["block_replays"][rank]
    times = row["device_samples_ms"][rank]
    if len(times) != len(samples) or not times or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Invalid stage sample times")
    index = sorted(range(len(times)), key=times.__getitem__)[len(times) // 2]
    replay = samples[index]
    chip = replay["chip"]
    if row["total"][rank] != times[index]:
        raise ValueError("Inconsistent median stage duration")
    for i, call in enumerate(replay["calls"]):
        layer, block = call["layer"], call["block"]
        duration = row["layers"][rank][layer][block]
        # Do not compare the fastest stage chip with the slowest in another
        # replay. Per-operation timings and the selected total must reconcile.
        repeated = [sample["chip_ms"][chip][i] for sample in samples]
        if (
            duration != call["ms"]
            or repeated[index] != duration
            or not math.isclose(sum(call["parts_ms"].values()), duration)
        ):
            raise ValueError(f"Stage and block sample mismatch for {block} L{layer}")
        yield dict(
            start=row["start"],
            end=row["end"],
            stage=rank,
            replay=index + 1,
            chip=chip,
            layer=layer,
            block=block,
            call_us=duration * 1000,
            same_chip_range_us=1000 * (max(repeated) - min(repeated)),
            parts_us={k: 1000 * v for k, v in call["parts_ms"].items()},
        )


def call_ranges(calls):
    """Separate same-chip replay variation from changes between prompt chunks."""
    groups = defaultdict(lambda: defaultdict(list))
    for c in calls:
        groups[c["block"]][c["layer"]].append(c)
    results = {}
    for block, layers in groups.items():
        fixed = [c["same_chip_range_us"] for group in layers.values() for c in group]
        result = dict(calls=len(fixed), median_same_chip_range_us=median(fixed))
        results[block] = result
        if len(fixed) == len(layers):
            continue
        deltas = []
        for layer, group in layers.items():
            lo = min(group, key=lambda c: c["call_us"])
            hi = max(group, key=lambda c: c["call_us"])
            parts = {
                k: hi["parts_us"].get(k, 0.0) - lo["parts_us"].get(k, 0.0)
                for k in dict.fromkeys([*lo["parts_us"], *hi["parts_us"]])
            }
            deltas.append(
                dict(
                    layer=layer,
                    low_start=lo["start"],
                    high_start=hi["start"],
                    range_us=hi["call_us"] - lo["call_us"],
                    delta_us=parts,
                )
            )
        result.update(median_input_range_us=median(x["range_us"] for x in deltas), by_layer=deltas)
    return results


def write_calls(file, calls):
    """One row per call. Blank operation cells indicate a different block or omitted interval."""
    parts = list(dict.fromkeys(k for call in calls for k in call["parts_us"]))
    header = [k for k in calls[0] if k != "parts_us"]
    writer = csv.DictWriter(file, fieldnames=header + [k + "_us" for k in parts])
    writer.writeheader()
    for call in calls:
        row = {k: call[k] for k in header}
        writer.writerow(dict(row, **{k + "_us": v for k, v in call["parts_us"].items()}))


def analyze(root, cfg, *, routing_log=None, calls_csv=None):
    ranks = []
    samples = 5
    for rank in (0, 1):
        host = json.loads((root / f"host-{rank}.json").read_text())
        spans = host["spans"]
        # Earlier captures wrote the mixture to DRAM and read the shared input twice.
        for name in (
            "wide_mix_l1",
            "moe_shared_reuse",
            "shared_shortcut_read",
            "gdp_direct_prep",
            "parallel_summary_paths",
        ):
            if type(host.get(name, False)) is not bool:
                raise ValueError(f"Expected a boolean for {name}")
        if not spans or spans != [[i * CHUNK, (i + 1) * CHUNK] for i in range(len(spans))] or spans[-1][1] > DEPTH:
            raise ValueError("Expected consecutive full F1 chunks")
        if rank and ranks[0]["spans"] != spans:
            raise ValueError("Different prompts on stage 1")
        if len(host["clocks"]) != samples:
            raise ValueError("Missing host samples")
        for clock in host["clocks"]:
            if len(clock["stage"]) != len(spans) or len(clock["arrivals"]) != len(spans):
                raise ValueError("Missing stage clock")
            times = clock["arrivals"]
            clock["intervals"] = [b - a for a, b in zip([0, *times], times)]
            if (
                any(not math.isfinite(v) or v <= 0 for v in (*clock["stage"], *clock["intervals"], clock["elapsed"]))
                or times[-1] > clock["elapsed"]
            ):
                raise ValueError("Invalid host timing")
        host["device"] = [
            stage_sample(
                json.loads((root / f"device-{rank}-{i}.json").read_text()),
                cfg,
                rank,
                spans,
                shared_shortcut_read=host.get("shared_shortcut_read", False),
                gdp_direct_prep=host.get("gdp_direct_prep", False),
            )
            for i in range(samples)
        ]
        ranks.append(host)
    results = []
    for i, (start, end) in enumerate(spans):
        # Median by total duration, never sum independently selected medians.
        chosen = [sorted((x[i] for x in rank["device"]), key=lambda x: x["ms"])[samples // 2] for rank in ranks]
        model = roofline(end, "F1", chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)
        results.append(
            dict(
                start=start,
                end=end,
                mode="pipeline",
                clock_ghz=[r["clock_ghz"] for r in chosen],
                wide_mix_l1=[r.get("wide_mix_l1", False) for r in ranks],
                shared_shortcut_read=[r.get("shared_shortcut_read", False) for r in ranks],
                gdp_direct_prep=[r.get("gdp_direct_prep", False) for r in ranks],
                parallel_summary_paths=[r.get("parallel_summary_paths", False) for r in ranks],
                moe_shared_reuse=[r.get("moe_shared_reuse", False) for r in ranks],
                host=[median(c["stage"][i] for c in r["clocks"]) * 1000 for r in ranks],
                interval=1000 * median(c["intervals"][i] for c in ranks[1]["clocks"]),
                total=[r["ms"] for r in chosen],
                parts=[r["parts"] for r in chosen],
                layers=[r["layers"] for r in chosen],
                # Preserve each stage sample's original chip and complete block
                # intervals. Do not sum independently selected per-block medians.
                block_replays=[block_replays([sample[i] for sample in rank["device"]]) for rank in ranks],
                adjacent=adjacent_spreads([[x[i]["adjacent"] for x in rank["device"]] for rank in ranks]),
                residual_calls=[r["residual_calls"] for r in chosen],
                read_parts=[r["read_parts"] for r in chosen],
                moe=[r["moe"] for r in chosen],
                owner_chips=[r["owner_chips"] for r in chosen],
                breakdown=[r["breakdown"] for r in chosen],
                indexer=[r["indexer"] for r in chosen],
                index_key_row_scatter=[r["index_key_row_scatter"] for r in chosen],
                main_kv=[r["main_kv"] for r in chosen],
                heads=[r["heads"] for r in chosen],
                gather_qkv=[r["gather_qkv"] for r in chosen],
                selection=[r["selection"] for r in chosen],
                # Keep the five samples separate for every layer. The diagnostic
                # spans are not additive and never replace the per-program gates.
                combine_tail=[
                    {
                        layer: [sample[i]["combine_tail"][layer] for sample in rank["device"]]
                        for layer in chosen[r]["combine_tail"]
                    }
                    for r, rank in enumerate(ranks)
                ],
                budget=model["component_compute_ms"],
                bound=max(model["resource_ms"].values()),
                limiter=model["limiter"],
                resources=model["resource_ms"],
                device_samples_ms=[[sample[i]["ms"] for sample in r["device"]] for r in ranks],
                host_samples_ms=[[c["stage"][i] * 1000 for c in r["clocks"]] for r in ranks],
            )
        )
    if routing_log is not None:
        with routing_log.open() as lines:
            work = routing_work(lines, spans)
            lines.seek(0)
            covered = bf16_profile(lines)
        for i, row in enumerate(results):
            row["owner_roofline"] = work[row["start"]]
            if covered:
                row["programs"] = [compare_programs(row, rank) for rank in (0, 1)]
                row["schedule"] = [
                    [schedule_estimate(row, rank, dram_gbs=512 * fraction) for rank in (0, 1)]
                    for fraction in (1, 0.9, 0.8)
                ]
                row["schedule_comparison"] = [
                    [schedule_comparison(row, rank, dram_gbs=512 * fraction) for rank in (0, 1)]
                    for fraction in (1, 0.9, 0.8)
                ]
            for stage, calls in zip(row["owner_roofline"]["stages"], row["combine_tail"], strict=True):
                for call in stage["layers"]:
                    samples_us = [sample["combine_kernel_us"] for sample in calls[call["layer"]]]
                    call["combine_us"] = median(samples_us)
                    call["routed_payload"] = routed_payload(call["active"], call["peak"], call["combine_us"])
                    rank = stage["rank"]
                    call["peak_weight_rate"] = peak_weight_rate(
                        call["active_per_chip"],
                        [x[i]["combine_chip_us"][call["layer"]] for x in ranks[rank]["device"]],
                        owner_chips=row["owner_chips"][rank],
                    )
            row["moe_sensitivity"] = moe_sensitivity(row)
    clocks = ranks[1]["clocks"]
    wall = [len(spans) * CHUNK / c["elapsed"] for c in clocks]
    warm = [(len(spans) - 1) * CHUNK / (c["arrivals"][-1] - c["arrivals"][0]) for c in clocks] if len(spans) > 1 else []
    calls = [c for row in results for rank in (0, 1) for c in selected_calls(row, rank)]
    if calls_csv is not None:
        with calls_csv.open("w", newline="") as f:
            write_calls(f, calls)
    return dict(rows=results, wall_tps=wall, warm_tps=warm, call_ranges=call_ranges(calls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--routing-log", type=Path, help="Eager device counts from this same pipeline run")
    parser.add_argument("--calls-csv", type=Path, help="Save selected per-layer operation times and replay ranges")
    args = parser.parse_args()
    report = analyze(args.folder, load_config(args.checkpoint), routing_log=args.routing_log, calls_csv=args.calls_csv)
    print(json.dumps(report, indent=2, allow_nan=False))
