# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Export test counts, device accuracy, memory totals and timing for the Sites progress report."""

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

SUITES = {
    "host": "Host and d-gen",
    "local": "Single chip",
    "sparse-vk": "Single-chip scaled FP8 sparse attention",
    "top-conv": "Top convolution",
    "top-recurrence": "Top recurrence",
    "top-blocks": "Top blocks",
    "bottom-conv": "Bottom convolution",
    "bottom-recurrence": "Bottom recurrence",
    "bottom-blocks": "Bottom blocks",
}


def _prediction_counts(report, start):
    """Do not let a last-token match or a truncated line stand in for all positions."""
    rows, matches, eligible, hits = (report[k] for k in ("rows", "top1_matches", "eligible", "matched"))
    if any(type(n) is not int for n in (rows, matches, eligible, hits)):
        return False
    if not (
        rows == 2560
        and 0 < eligible <= rows
        and 0 <= hits <= min(matches, eligible)
        and matches - hits <= rows - eligible
    ):
        return False
    change = report["largest_flip"]
    if matches == rows:
        return change is None
    return (
        isinstance(change, dict)
        and type(change["position"]) is int
        and start <= change["position"] < start + rows
        and type(change["gap"]) in (int, float)
        and math.isfinite(change["gap"])
        and change["gap"] >= 0
        and (change["gap"] >= 1) == (hits < eligible)
    )


def _accuracy(pcc, error, *, limit=0.10):
    pcc, error = float(pcc), float(error)
    if not (math.isfinite(pcc) and math.isfinite(error)):
        return {"status": "Failed", "pcc": None, "nrmse": None}
    return {"pcc": pcc, "nrmse": error, "status": "Passed" if pcc >= 0.99 and error <= limit else "Failed"}


# Source excerpts in pytest tracebacks contain the format strings too.
_NUMBER = r"([-+]?(?:[0-9]+(?:[.][0-9]*)?(?:[eE][-+]?[0-9]+)?|inf|nan))"
_METRICS = rf"PCC={_NUMBER} NRMSE={_NUMBER}"


def _prompt_results(lines, *, require_trace):
    replay, top1, traced = {}, {}, {}
    packed, packed_top1 = {}, {}
    coverage, predictions, windows, margin = {}, {}, {}, {}
    failed = incomplete = False
    for line in lines:
        if m := re.search(
            r"Flash replay coverage tokens=(\d+) layer_start=(\d+) stride=(\d+)"
            r"(?: all=([01]) windows=([01]) stored=([01]))?",
            line,
        ):
            info = dict(
                zip(
                    ("tokens", "layer_start", "stride", "all", "windows", "stored"),
                    (int(v) if v is not None else None for v in m.groups()),
                    strict=True,
                )
            )
            incomplete |= bool(coverage and coverage != info)
            coverage = info
        if m := re.search(
            r"Flash (replay|packed) start=(\d+) layer=(\d+) field=(out|conv_state|gdp_state|key|index_key|value|logits|window) "
            + _METRICS,
            line,
        ):
            table = replay if m[1] == "replay" else packed
            result = _accuracy(m[5], m[6])
            table.setdefault(m[2], {}).setdefault(m[3], {})[m[4]] = result
            failed |= result["status"] == "Failed"
        if m := re.search(r"Flash (replay|packed) picks start=(\d+) layer=(\d+) matched=(\d+) picks=(\d+)", line):
            table = replay if m[1] == "replay" else packed
            table.setdefault(m[2], {}).setdefault(m[3], {})["router"] = dict(matched=int(m[4]), picks=int(m[5]))
        if m := re.search(r"Flash (replay|packed) last start=(\d+) top1=(\d+) reference=(\d+)", line):
            heads = top1 if m[1] == "replay" else packed_top1
            heads[m[2]] = dict(actual=int(m[3]), expected=int(m[4]))
            failed |= m[3] != m[4]
        if m := re.search(r"Flash trace state start_layer=(0|26) fields=(\d+) length=(\d+) exact=(True|False)", line):
            traced[m[1]] = dict(fields=int(m[2]), length=int(m[3]), equal=m[4] == "True")
            failed |= m[4] != "True"
        if m := re.search(r"Flash window start=(\d+) eligible=(\d+) matched=(\d+)", line):
            windows[m[1]] = dict(eligible=int(m[2]), matched=int(m[3]))
            failed |= m[2] != m[3] or int(m[2]) > 32
        if m := re.search(r"Flash high_margin matched=(\d+) eligible=(\d+) required=(\d+)", line):
            margin = dict(matched=int(m[1]), eligible=int(m[2]), required=int(m[3]))
            failed |= m[1] != m[2] or int(m[2]) < 8 or int(m[3]) != 8
        if m := re.search(r"Flash all predictions start=(\d+) (.*)", line):
            try:
                data = json.loads(m[2])
                if m[1] in predictions or not _prediction_counts(data, int(m[1])):
                    incomplete = True
                    continue
                predictions[m[1]] = data
                failed |= data["matched"] != data["eligible"]
            except (ValueError, KeyError, TypeError):
                incomplete = True
    tokens = coverage.get("tokens", len(replay) * 2560)
    offset = coverage.get("layer_start", 0)
    if (
        tokens <= 0
        or tokens % 2560
        or tokens > 1 << 20
        or offset >= tokens
        or offset % 2560
        or coverage.get("stride", 2560) != 2560
    ):
        incomplete = True
        tokens = 0
    starts = {str(i) for i in range(0, tokens, 2560)}
    retained = {str(i) for i in range(offset, tokens, 2560)}
    for table, heads in ((replay, top1), (packed, packed_top1)):
        if table is packed and not (packed or packed_top1 or coverage.get("stored")):
            continue
        incomplete |= set(table) != starts or set(heads) != starts
        for s, fields in table.items():
            incomplete |= "logits" not in fields.get("51", {})
            if s not in retained:
                continue
            for i in range(52):
                required = {"key", "index_key", "value"} if i in FlashConfig.DSA_LAYERS else {"gdp_state", "conv_state"}
                if not required.union({"out"}) <= fields.get(str(i), {}).keys():
                    incomplete = True
    if require_trace or traced:
        incomplete |= set(traced) != {"0", "26"} or any(
            row["fields"] != 58 or row["length"] != tokens for row in traced.values()
        )
    if coverage.get("all") or predictions:
        incomplete |= set(predictions) != starts
    if coverage.get("windows") or windows or margin:
        incomplete |= set(windows) != starts or not margin
        incomplete |= any("window" not in row.get("51", {}) for row in replay.values())
        incomplete |= any(margin.get(k) != sum(p[k] for p in windows.values()) for k in ("matched", "eligible"))
    return dict(
        replay=replay,
        top1=top1,
        packed=packed,
        packed_top1=packed_top1,
        traced_states=traced,
        coverage=coverage,
        predictions=predictions,
        windows=windows,
        high_margin=margin,
        replay_status="Failed" if failed else "Incomplete" if incomplete else "Passed",
    )


def resident_results(top, bottom, *, held_out=False):
    """Join stage scores only when the consumer verified the producer's exact boundaries.

    Each log can also contain an independent control at the very same token offsets.
    This diagnostic covers a sequential replay. It has no device-to-device timing.
    """
    name = "held-out" if held_out else "short"
    lines, manifests = [], []
    incomplete = False
    for rank, log in enumerate((top, bottom)):
        prefix = "Flash " + ("handoff " if rank else "") + ("held-out " if held_out else "")
        seen = set()
        markers = []
        for raw in log:
            if m := re.search(rf"Flash handoff rank={rank} prompt={name} chunks=(\d+) sha256=([0-9a-f]{{64}})\b", raw):
                markers.append((int(m[1]), m[2]))
            if prefix not in raw:
                continue
            entry = raw.split(prefix, 1)[1].strip()
            if not entry.startswith(("replay ", "all predictions ", "window ", "high_margin ")):
                continue
            if m := re.search(r" layer=(\d+) ", entry):
                if int(m[1]) // 26 != rank:
                    raise ValueError("Layer in wrong resident stage")
            # Neither duplicate measurements nor two launches in one file are evidence.
            identity = re.split(r" (?:PCC=|matched=|top1=|eligible=|\{)", entry, maxsplit=1)[0]
            if identity in seen:
                raise ValueError(f"Duplicate resident measurement: {identity}")
            seen.add(identity)
            lines.append("Flash " + entry)
        incomplete |= len(markers) != 1 or sum(key.startswith("replay coverage ") for key in seen) != 1
        manifests.extend(markers)
    if len(set(manifests)) > 1:
        raise ValueError("Different resident boundary manifests")
    result = _prompt_results(lines, require_trace=False)
    coverage = result["coverage"]
    chunks, digest = manifests[0] if manifests else (0, None)
    incomplete |= coverage != dict(
        tokens=chunks * 2560,
        layer_start=(chunks - 1) * 2560 if held_out else 0,
        stride=2560,
        all=1,
        windows=1,
        stored=0,
    )
    for offset, layers in result["replay"].items():
        if int(offset) < coverage.get("layer_start", 0):
            continue
        for rank in (0, 1):
            routers = [row["router"] for i, row in layers.items() if int(i) // 26 == rank and "router" in row]
            incomplete |= len(routers) != 18 or any(not 0 <= r["matched"] <= r["picks"] == 25600 for r in routers)
    if incomplete and result["replay_status"] == "Passed":
        result["replay_status"] = "Incomplete"
    return dict(boundary_sha256=digest if len(manifests) == 2 else None, **result)


def _packed_layers(lines, routed):
    """Keep the four physical lanes, reference checks and serial controls separate."""
    expected = set()
    for i in range(52):
        fields = ("key", "index_key", "value") if i in FlashConfig.DSA_LAYERS else ("gdp_state", "conv_state")
        for lane in range(4):
            expected.update((i, lane, k) for k in ("stream0", "stream1", "stream2", *fields))

    seen = {"checkpoint": set(), "serial": set()}
    missed, malformed = [], False
    spreads, routes = {}, {}
    expected_routes = {(layer, lane) for layer in routed for lane in range(4)}
    for line in lines:
        if m := re.search(r"Flash layer=(\d+) packed=([0-3]) (checkpoint|serial)=(\w+) rows=(\d+) " + _METRICS, line):
            i, lane, source, field, rows, pcc, error = m.groups()
            key = (int(i), int(lane), field)
            malformed |= rows != "2560" or key not in expected or key in seen[source]
            seen[source].add(key)
            limit = 0.01 if source == "serial" and field.startswith("stream") else 0.10
            score = _accuracy(pcc, error, limit=limit)
            if score["status"] != "Passed":
                missed.append(dict(layer=key[0], lane=key[1], field=field, source=source, **score))
        if m := re.search(
            r"Flash routing layer=(\d+) lane=(\d+) blocks=(\d+) changed_ids=(\d+) changed_weights=(\d+)", line
        ):
            i, lane, blocks, ids, weights = map(int, m.groups())
            malformed |= (i, lane) in routes or i >= 52 or lane >= 4 or max(ids, weights) > 25600
            if blocks != 4 or ids or weights:
                missed.append(dict(layer=i, lane=lane, field="routing", blocks=blocks, ids=ids, weights=weights))
            routes[i, lane] = dict(layer=i, lane=lane, blocks=blocks, changed_ids=ids, changed_weights=weights)
        if m := re.search(r"Flash lane spread layer=(\d+) lane=([1-3]) changed=(\d+) NRMSE=" + _NUMBER, line):
            index = (int(m[1]), int(m[2]))
            changed, error = int(m[3]), float(m[4])
            malformed |= index in spreads or changed > 2560 * 3 * 5632 or not math.isfinite(error) or error < 0
            if changed or error != 0:
                missed.append(dict(layer=index[0], lane=index[1], field="spread", changed=changed))
            spreads[index] = dict(
                layer=index[0], lane=index[1], changed=changed, nrmse=error if math.isfinite(error) else None
            )

    complete = all(rows == expected for rows in seen.values()) and set(spreads) == {
        (i, j) for i in range(52) for j in range(1, 4)
    }
    # The serial placement reports identify which layers must supply all four routing rows.
    complete &= all(sum(i // 26 == rank for i in routed) == 18 for rank in (0, 1))
    complete &= set(routes) == expected_routes
    status = "Failed" if missed or malformed else "Passed" if complete else "Incomplete"
    return dict(
        status=status,
        expected_per_reference=len(expected),
        checks={k: len(v) for k, v in seen.items()},
        misses=missed,
        spreads=[spreads[i] for i in sorted(spreads)],
        routing=[routes[i] for i in sorted(routes)],
    )


def _stability(lines, pipeline, prompts, width):
    plans, snapshots, repeats = set(), {}, {}
    duplicate = False
    for line in lines:
        if m := re.search(r"Flash stability plan runs=(\d+)", line):
            plans.add(int(m[1]))
        if m := re.search(
            r"Flash stable rank=([01]) case=(text|held-out) runs=(\d+) addresses=(\d+) dram=(\d+) l1=(\d+) l1_small=(\d+)",
            line,
        ):
            key = f"{m[2]}/{m[1]}"
            duplicate |= key in snapshots
            snapshots[key] = dict(
                zip(("runs", "addresses", "dram", "l1", "l1_small"), map(int, m.groups()[2:]), strict=True)
            )
        if m := re.search(r"Flash pipeline rank=([01]) case=trace-(text|held-out)-repeat-(\d+) ", line):
            repeats.setdefault(f"{m[2]}/{m[1]}", []).append(int(m[3]))
    if not (plans or snapshots or repeats):
        return None
    runs = next(iter(plans)) if len(plans) == 1 else 0
    expected = {f"{label}/{rank}" for label in prompts for rank in (0, 1)}
    complete = not duplicate and runs > 0 and set(snapshots) == set(repeats) == expected
    for key in expected:
        label, rank = key.split("/")
        tokens = prompts[label].get("coverage", {}).get("tokens", 0)
        detail = snapshots.get(key, {})
        seen = repeats.get(key, [])
        complete &= detail.get("runs") == runs and detail.get("addresses", 0) >= 6
        complete &= len(seen) == runs and all(value == i for i, value in enumerate(sorted(seen)))
        for i in seen:
            record = pipeline.get(f"trace-{label}-repeat-{i}", {}).get(rank, {})
            complete &= (
                tokens > 0 and record.get("tokens") == tokens and record.get("forwards") == -(-tokens // (width * 2560))
            )
    return dict(status="Passed" if complete else "Incomplete", runs=runs, snapshots=snapshots)


def pipeline_results(log, *, forward_chunks=1):
    """Read one tt-run attempt. Keep partial and chained results distinct from isolated passes."""
    layers = {}
    lanes = {}
    rates = {}
    trace_rates, pipeline, fixed, owners = {}, {}, {}, {}
    prompt_lines, held_lines, packed_lines, stability_lines = [], [], [], []
    routed = set()
    requests = set()
    status = "Running"

    def layer(i):
        return layers.setdefault(i, {"layer": i, "streams": {}, "state": {}})

    for line in log:
        if m := re.search(r"Flash placement layer=(\d+) matched=\d+ picks=25600\b", line):
            routed.add(int(m[1]))
        if "Flash stab" in line or ("Flash pipeline rank=" in line and "-repeat-" in line):
            stability_lines.append(line)
        if (
            "Flash lane spread layer=" in line
            or "Flash routing layer=" in line
            or ("Flash layer=" in line and " packed=" in line)
            or "Flash F4 controls enabled" in line
        ):
            packed_lines.append(line)
        if m := re.search(r"Flash layer=(\d+) stream=([012]) rows=(\d+) " + _METRICS, line):
            i, stream, n, pcc, error = m.groups()
            layer(int(i))["streams"][stream] = dict(rows=int(n), **_accuracy(pcc, error))
        if m := re.search(
            r"Flash layer=(\d+) state=(conv_state|gdp_state|key|index_key|value) rows=(\d+) " + _METRICS, line
        ):
            i, key, n, pcc, error = m.groups()
            layer(int(i))["state"][key] = dict(rows=int(n), **_accuracy(pcc, error))
        if m := re.search(r"Flash placement layer=(\d+) matched=(\d+) picks=(\d+)", line):
            layer(int(m[1]))["placement"] = dict(matched=int(m[2]), picks=int(m[3]))
        if m := re.search(r"Flash DRAM layer_(\d+) banks=(\d+) allocated=(\d+) free=(\d+) contiguous=(\d+)", line):
            i, banks, allocated, free, contiguous = map(int, m.groups())
            layer(i)["dram_per_bank"] = dict(banks=banks, allocated=allocated, free=free, largest_free=contiguous)
        if m := re.search(r"Flash parity failure (\d+)", line):
            layer(int(m[1]))["failed"] = True
        if m := re.search(r"Flash chain layer=(\d+) " + _METRICS, line):
            layer(int(m[1]))["chain"] = _accuracy(m[2], m[3])
        if m := re.search(r"Flash routes layer=(\d+) matched=(\d+) picks=(\d+)", line):
            layer(int(m[1]))["router"] = dict(matched=int(m[2]), picks=int(m[3]))
        if m := re.search(r"Flash rank=([01]) lane=([0-3]) checkpoint " + _METRICS, line):
            lanes[m[1] + "/" + m[2]] = _accuracy(m[3], m[4])
        if m := re.search(
            r"Flash eager mode=([ABCD]+) median_ms=([0-9.]+) tokens_per_second=([0-9.]+) runs=(\d+)", line
        ):
            rates[m[1]] = dict(milliseconds=float(m[2]), tokens_per_second=float(m[3]), runs=int(m[4]))
        if m := re.search(
            r"Flash trace mode=([ABCD]+) median_ms=([0-9.]+) tokens_per_second=([0-9.]+) runs=(\d+)", line
        ):
            trace_rates[m[1]] = dict(milliseconds=float(m[2]), tokens_per_second=float(m[3]), runs=int(m[4]))
        if m := re.search(
            r"Flash pipeline rank=([01]) case=([A-Za-z0-9_-]+) forwards=(\d+) tokens=(\d+) wall_ms=([0-9.]+) "
            r"tokens_per_second=([0-9.]+) stage_median_ms=([0-9.]+) first_ms=([0-9.]+)",
            line,
        ):
            pipeline.setdefault(m[2], {})[m[1]] = dict(
                forwards=int(m[3]),
                tokens=int(m[4]),
                wall_ms=float(m[5]),
                tokens_per_second=float(m[6]),
                stage_median_ms=float(m[7]),
                first_ms=float(m[8]),
            )
        if m := re.search(r"Flash fixed F1 rank=([01]) median_ms=([0-9.]+) runs=(\d+) equal=(True|False)", line):
            fixed[m[1]] = dict(milliseconds=float(m[2]), runs=int(m[3]), equal=m[4] == "True")
        if m := re.search(
            r"Flash owners layer=(\d+) active=(\d+) max_active=(\d+) min_load=(\d+) max_load=(\d+) tiles=(\d+)", line
        ):
            owners[m[1]] = dict(
                zip(("active", "max_active", "min_load", "max_load", "tiles"), map(int, m.groups()[1:]), strict=True)
            )
        if m := re.search(r"Flash prompt set count=([12]) trace=([01])", line):
            requests.add((int(m[1]), m[2] == "1"))
        if "Flash held-out " in line:
            held_lines.append(line.replace("Flash held-out ", "Flash ", 1))
        elif re.search(r"Flash (replay|packed|trace state|window|high_margin|all predictions) ", line):
            prompt_lines.append(line)
        if m := re.search(r"\[tt-run\] job end: outcome=\S+ exit=(-?\d+)", line):
            status = "Passed" if m[1] == "0" else "Failed"

    for row in layers.values():
        streams = row["streams"]
        state = row["state"]
        rows = {x["rows"] for x in (*streams.values(), *state.values())}
        expected_state = (
            {"key", "index_key", "value"} if row["layer"] in FlashConfig.DSA_LAYERS else {"gdp_state", "conv_state"}
        )
        if row.pop("failed", False) or any(x["status"] == "Failed" for x in (*streams.values(), *state.values())):
            row["isolated"] = "Failed"
        elif len(streams) == 3 and "dram_per_bank" in row and len(rows) == 1:
            if rows == {2560}:
                row["isolated"] = "Passed" if set(state) == expected_state else "Incomplete"
            else:
                row["isolated"] = "Probe"
        else:
            row["isolated"] = "Incomplete"
    counts = [sum(layers.get(i, {}).get("isolated") == "Passed" for i in range(start, start + 26)) for start in (0, 26)]
    controls = _packed_layers(packed_lines, routed) if packed_lines else None
    count, trace = next(iter(requests), (1, False))
    main = _prompt_results(prompt_lines, require_trace=trace or "trace-text" in pipeline)
    other = (
        _prompt_results(held_lines, require_trace=trace or "trace-held-out" in pipeline)
        if held_lines or count == 2
        else None
    )
    prompts = {"text": main, "held-out": other} if other else {"text": main}
    stability = _stability(stability_lines, pipeline, prompts, forward_chunks)
    if status == "Passed":
        expected = {f"{rank}/{lane}" for rank in (0, 1) for lane in range(forward_chunks)}
        if counts != [26, 26] or set(lanes) != expected or set(layers) != set(range(52)):
            status = "Incomplete"
        if any(x["status"] == "Failed" for x in lanes.values()) or any(
            row.get("chain", {}).get("status") == "Failed" or row["isolated"] == "Failed" for row in layers.values()
        ):
            status = "Failed"
        checks = [main["replay_status"]] if prompt_lines or requests or other else []
        if other:
            checks.append(other["replay_status"])
        if stability:
            checks.append(stability["status"])
        if controls:
            checks.append(controls["status"] if forward_chunks == 4 else "Failed")
        if "Failed" in checks or any(not row["equal"] for row in fixed.values()):
            status = "Failed"
        elif status == "Passed" and ("Incomplete" in checks or len(requests) > 1):
            status = "Incomplete"
    return dict(
        status=status,
        isolated_passes=counts,
        packed_layers=controls,
        layers=[layers[i] for i in sorted(layers)],
        lanes=lanes,
        timings=rates,
        trace_timings=trace_rates,
        stability=stability,
        pipeline=pipeline,
        fixed=fixed,
        owners=owners,
        **main,
        held_out=other,
    )


def prompt_qualification(short, held_out, cfg, *, resident=False):
    """Apply the same two fixed prompt contracts to F1 and F4 at every live chunk boundary."""
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import moe_layers

    routed = set(moe_layers(cfg))
    if any(sum(i // 26 == rank for i in routed) != 18 for rank in range(2)):
        raise ValueError("Expected 18 routed layers per stage")
    expected = 2560 * FlashConfig.NUM_EXPERTS_PER_TOKEN
    results = {}
    for name, row, tokens, start in (("short", short, 7680, 0), ("held_out", held_out, 56320, 53760)):
        row = row or {}
        problems = []
        coverage = row.get("coverage", {})
        if any(
            coverage.get(k) != v
            for k, v in dict(tokens=tokens, layer_start=start, stride=2560, all=1, windows=1).items()
        ):
            problems.append("prompt coverage")
        if resident:
            if not row.get("boundary_sha256"):
                problems.append("stage boundary")
        elif set(row.get("traced_states", {})) != {"0", "26"}:
            problems.append("both traced stages")
        for source in ("replay", "packed"):
            if source == "packed" and not (coverage.get("stored") or row.get(source)):
                continue
            for offset in range(start, tokens, 2560):
                layers = row.get(source, {}).get(str(offset), {})
                routes = {int(i): v["router"] for i, v in layers.items() if "router" in v}
                if set(routes) != routed or any(
                    not 0 <= r["matched"] <= r["picks"] == expected for r in routes.values()
                ):
                    problems.append(f"{source} routing at {offset}")
        status = row.get("replay_status", "Incomplete")
        if status == "Passed" and problems:
            status = "Incomplete"
        predictions = row.get("predictions", {}).values()
        results[name] = dict(
            status=status,
            missing=problems,
            positions=sum(m["rows"] for m in predictions),
            greedy_matches=sum(m["top1_matches"] for m in predictions),
            high_margin=sum(m["eligible"] for m in predictions),
            high_margin_misses=sum(m["eligible"] - m["matched"] for m in predictions),
        )
    statuses = {v["status"] for v in results.values()}
    status = "Failed" if "Failed" in statuses else "Passed" if statuses == {"Passed"} else "Incomplete"
    return dict(status=status, **results)


def resident_report(paths, cfg):
    """Read complete lines only, including while either resident process is running."""
    results = {}
    for name in ("short", "held_out"):
        with paths[0].open(errors="replace") as top, paths[1].open(errors="replace") as bottom:
            results[name] = resident_results(
                (s for s in top if s.endswith("\n")),
                (s for s in bottom if s.endswith("\n")),
                held_out=name == "held_out",
            )
    return dict(qualification=prompt_qualification(**results, cfg=cfg, resident=True), **results)


def compare_boundaries(f1, f4):
    """Check the saved, pre-normalization BF16 streams for both real prompts at the same offsets."""
    import torch
    from safetensors.torch import load_file

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import metrics

    if f1.resolve() == f4.resolve():
        raise ValueError("Supply distinct F1 and F4 captures")
    records, missing = {}, []
    for prompt, offsets in (("", (0, 2560, 5120)), ("held-out", (53760,))):
        for offset in offsets:
            for layer in (49, 50, 51):
                key = Path(prompt) / f"{offset}-L{layer}.safetensors"
                a, b = f1 / key, f4 / key
                if not (a.is_file() and b.is_file()):
                    missing.append(str(key))
                    continue
                if a.samefile(b):
                    raise ValueError(f"Both widths use the same capture for {key}")
                expected, actual = (load_file(filename)["out"] for filename in (a, b))
                for stream in (expected, actual):
                    if stream.dtype != torch.bfloat16 or stream.shape != (3 * 2560, 5632):
                        raise ValueError(f"Expected a full BF16 residual chunk for {key}")
                result = metrics(actual, expected)
                records[str(key)] = dict(
                    identical=torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
                    **_accuracy(result["pcc"], result["nrmse"], limit=0.01),
                )
    failed = any(r["status"] != "Passed" for r in records.values())
    return dict(
        status="Failed" if failed else "Incomplete" if missing else "Passed",
        identical=sum(r["identical"] for r in records.values()),
        missing=missing,
        records=records,
    )


def summarize(folder):
    evidence = []
    for key, label in SUITES.items():
        row = dict(name=label, passed=0, failed=0, skipped=0, seconds=None, status="Open")
        file = folder / (key + ".xml")
        if file.exists():
            try:
                xml = ElementTree.parse(file)
            except ElementTree.ParseError:
                row["status"] = "Incomplete"
                evidence.append(row)
                continue
            cases = xml.findall(".//testcase")
            row["seconds"] = round(sum(float(x.get("time", "0")) for x in xml.iter("testsuite")), 2)
            for case in cases:
                if case.find("error") is not None or case.find("failure") is not None:
                    row["failed"] += 1
                elif case.find("skipped") is not None:
                    row["skipped"] += 1
                else:
                    row["passed"] += 1
            row["status"] = "Passed" if cases and not (row["failed"] or row["skipped"]) else "Failed"
        elif (folder / (key + ".log")).exists():
            row["status"] = "Running"
        evidence.append(row)
    return dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), suites=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--f1", type=Path, help="Single F1 test_blaze tt-run log")
    parser.add_argument("--f4", type=Path, help="Single F4 test_blaze tt-run log")
    parser.add_argument(
        "--boundaries", nargs=2, type=Path, metavar=("F1", "F4"), help="Compare two M5_CAPTURE_BOUNDARY directories"
    )
    parser.add_argument("--full-depth", type=Path, metavar="CHECKPOINT", help="Audit runner.log and producer.log")
    parser.add_argument(
        "--checkpoint", type=Path, help="Check F1 and F4 prompt lengths and routed IDs against this checkpoint"
    )
    parser.add_argument("--resident", type=Path, nargs=2, metavar=("TOP", "BOTTOM"), help="Sequential stage logs")
    args = parser.parse_args()
    if args.resident and not args.checkpoint:
        parser.error("--resident requires --checkpoint for the exact routed layer IDs")
    report = summarize(args.results)
    if args.boundaries:
        report["boundary_comparison"] = compare_boundaries(*args.boundaries)
    if args.checkpoint or args.full_depth:
        from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config

    if args.full_depth:
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.depth_report import full_depth_results

        with (
            (args.results / "runner.log").open(errors="replace") as runner,
            (args.results / "producer.log").open(errors="replace") as producer,
        ):
            # A running worker may still be writing the last line.
            report["full_depth"] = full_depth_results(
                load_config(args.full_depth),
                (line for line in runner if line.endswith("\n")),
                (line for line in producer if line.endswith("\n")),
            )
    for key, path in (("F1", args.f1), ("F4", args.f4)):
        if path:
            with path.open(errors="replace") as log:
                report[key] = pipeline_results(log, forward_chunks=int(key[1]))
    if args.checkpoint:
        cfg = load_config(args.checkpoint)
        if args.resident:
            report["resident"] = resident_report(args.resident, cfg)
        for key in ("F1", "F4"):
            if key in report:
                row = report[key]
                row["qualification"] = prompt_qualification(row, row["held_out"], cfg)
    print(json.dumps(report, indent=2, allow_nan=False))
