# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the DRAM floor per active output from a recorded HTTP sweep.

Run via python -m models.autoports.nemochonk.report_http JOB. The service
logs include a separate warmup, the timed groups and a final flush request.
Only the timed groups contribute to the statistics. The measured mean HTTP
interval includes time spent admitting other requests.
"""

import argparse
import json
from pathlib import Path

import torch

from . import floors
from .serving import shadow
from .tt.cache_size import CacheSize
from .tt.route_observer import ARTIFACT


def join(job):
    saved = torch.load(job / ARTIFACT, weights_only=True, map_location="cpu")
    rows, ids = saved["rows"], saved["ids"]
    if ids.shape != (len(rows), floors.MOE, 16, 10):
        raise ValueError("Invalid recorder shape")
    cursor = 0
    answers = []
    with (job / "steps.jsonl").open("rb") as log:
        while line := log.readline():
            step = json.loads(line)
            if step["step"] != "decode":
                continue
            batch = 1 << (step["bucket"] - 1).bit_length()
            active = step["active"]
            if not 1 <= active <= batch <= 16:
                raise ValueError(f"Unexpected active rows {step}")
            if batch > 1:
                if cursor >= len(rows) or rows[cursor].item() != batch:
                    raise ValueError(f"Recorder does not match step {cursor}")
                route = ids[cursor, :, :active]
                cursor += 1
                if route.min() < 0 or route.max() >= 512 or (route.sort().values.diff() <= 0).any():
                    raise ValueError(f"Invalid or duplicated route at record {cursor}")
            else:
                # Exactly ten unique choices at B1, independent of identity.
                route = torch.arange(10).expand(floors.MOE, 1, 10)
            answers.append((log.tell() - len(line), batch, step, route))
    if cursor != len(rows):
        raise ValueError("Unmatched multi-user records")
    return answers


def contribution(point, batch, step, route):
    count = step["active"]
    context = step["contexts"]
    if len(context) != count or min(context) != step["context_min"] or max(context) != step["context_max"]:
        raise ValueError("Context history disagrees with step")
    length = (point["context"] + 1023) // 1024 * 1024
    compact = CacheSize(point["kv_tokens"], point["capacity"], bf16_million=point.get("bf16_million", False)).compact
    # Mirror the automatic index mode in tt.attention. Heads partition
    # both index and attention, while owners partition only index scoring.
    grouped = 4096 <= length <= 262144 and batch >= 4
    heads = grouped and not compact
    owners = grouped and compact and batch == 16
    full_head = {"bf16": 0, "bfp8": 65536, "mixed": 216 * 32 * 8}[point["head_precision"]]
    kv_bytes = 17 / 16 if compact else 2
    native = point.get("bfp8_w1" if batch == 1 else "batch_bfp8_w1", False)
    shared = point.get("bfp8_shared_layers", floors.MOE) if native else 0
    expert_bytes = (896 if point.get("dual") else 1088) / 1024
    parts = floors.decode(
        route[None],
        0,
        expert_bytes=expert_bytes,
        bfp8_vocab=full_head,
        bfp8_shared_layers=shared,
        bfp8_gdp_columns=point.get("bfp8_gdp_columns", shadow.columns() if point.get("shadow_v") else 0),
    )
    for c in context:
        shards = 4 if heads or owners or (batch == 1 and length >= 262144 and c >= 65535) else 1
        parts["DSA KV"] += floors.DSA * min(c, 2047) * 512 * kv_bytes / (4 if heads else 1)
        if c >= 2048:
            parts["indexer keys"] += c * floors.DSA * 128 * 2 / shards
    unions = parts["routed FFN"] / (floors.MOE * floors.EXPERT * expert_bytes)
    return unions, 1000 * sum(parts.values()) / floors.BANDWIDTH


def single_slot_floor(job, point):
    """A serial worker has exactly ten selected experts per layer per token."""
    expected = point["users"] * point["repeats"] * (point["outputs"] - 1)
    if not (point["capacity"] == 1 and expected > 0 and point["decode_steps"] == expected):
        raise ValueError("Expected one physical slot and one step per generated token after the first")
    if point["preemptions"] or point["recomputed_prompt_tokens"] or point["host_steps"]:
        raise ValueError("Single-slot admission replayed or sampled on host")
    choices = torch.arange(10).expand(floors.MOE, 1, 10)
    costs = {}
    total = 0
    count = 0
    with (job / "steps.jsonl").open("rb") as log:
        log.seek(point["stats_offset"])
        for line in log:
            step = json.loads(line)
            if step["step"] != "decode":
                continue
            c = point["length"] + count % (point["outputs"] - 1)
            if (step["bucket"], step["active"], step["context_min"], step["context_max"], step["host"]) != (
                1,
                1,
                c,
                c,
                False,
            ):
                raise ValueError(f"Unexpected single-slot step {count} at context {c}: {step}")
            if step.get("contexts", [c]) != [c]:
                raise ValueError("Incorrect slot context list")
            if c not in costs:
                _, costs[c] = contribution(point, 1, dict(step, contexts=[c]), choices)
            total += costs[c]
            count += 1
            if count == expected:
                return total / count
    raise ValueError(f"Incomplete single-slot decode log {count}/{expected}")


def summarize(job):
    records = join(job)
    previous = -1
    for raw in (job / "sweep.jsonl").read_text().splitlines():
        point = json.loads(raw)
        start = point["stats_offset"]
        group = [r for r in records if r[0] >= start][: point["decode_steps"]]
        if not group or len(group) != point["decode_steps"] or group[0][0] <= previous:
            raise ValueError("Missing or overlapping measurement")
        previous = group[-1][0]
        steps = tokens = user_time = total_time = hits = 0
        for _, batch, step, route in group:
            distinct, floor = contribution(point, batch, step, route)
            hits += distinct
            steps += 1
            tokens += step["active"]
            user_time += step["active"] * floor
            total_time += floor
        if tokens != point["users"] * point["repeats"] * (point["outputs"] - 1):
            raise ValueError(f"Expected one decode per token after the first, found {tokens}")
        per_token = user_time / tokens
        yield dict(
            batch=point["users"],
            prompt=point["length"],
            steps=steps,
            experts_per_layer=hits / steps,
            mean_step_floor_ms=total_time / steps,
            user_floor_ms=per_token,
            measured_user_ms=point["mean_step_ms"],
            user_share=per_token / point["mean_step_ms"],
            total_ceiling_tps=1000 * tokens / total_time,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    torch.set_num_threads(2)
    for result in summarize(parser.parse_args().job):
        print(json.dumps(result))
