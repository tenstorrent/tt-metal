# SPDX-License-Identifier: Apache-2.0
"""Reconstruct served measurements from sweep jobs and prompt route replays."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from . import report_http
from .reference.fp32 import Checkpoint
from .serving import grading
from .serving.launch import DEFAULT_PATH
from .serving.sweep import make_prompt, summarize
from .serving.trajectory import digest
from .tt.route_observer import ARTIFACT


def prompt_counts(folder, ids):
    """Recount the unique experts and check exact replay for each timed B1 input."""
    counts = {}
    for raw in (folder / "routes.jsonl").read_text().splitlines():
        record = json.loads(raw)
        n, i = record["length"], record["repeat"]
        values = counts.setdefault(n, [])
        if not record["exact_trace_logits"] or len(values) + 1 != i:
            raise ValueError(f"Invalid route replay for {n} repeat {i}")
        if digest(make_prompt(ids, n, i)) != record["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch for {n} repeat {i}")
        values.append(record["expert_union"])
    for length, values in counts.items():
        routes = torch.load(folder / f"routes_{length}.pt", weights_only=True, map_location="cpu")
        if values != [grading.unique_experts(x, length) for x in routes]:
            raise ValueError(f"Inconsistent prompt expert counts at {length}")
    return counts


def verify(job, row):
    """Recompute latency from each client response and count the actual timed decode steps."""
    b, n, k, reps = (row[key] for key in ("users", "length", "outputs", "repeats"))
    repeated = []
    skew = []
    for r in range(reps):
        requests = json.loads((job / f"b{b}-p{n}-o{k}-r{r}.json").read_text())
        if len(requests) != b or any(
            x["usage"]["prompt_tokens"] != n or x["usage"]["completion_tokens"] != k for x in requests
        ):
            raise ValueError(f"Bad usage for {b} × {n}+{k}")
        starts = [x["start_s"] for x in requests]
        skew.append(statistics.fmean(starts) - min(starts))
        repeated.append(summarize(requests))
    for field in repeated[0]:
        v = statistics.fmean(result[field] for result in repeated)
        if field == "user_tokens_per_s":
            v = 1000 / row["mean_step_ms"]
        if not math.isclose(v, row[field], rel_tol=1e-10):
            raise ValueError(f"{field} differs for {b} × {n}+{k}")
    active = host = steps = 0
    with (job / "steps.jsonl").open("rb") as log:
        log.seek(row["stats_offset"])
        while steps < row["decode_steps"]:
            step = json.loads(log.readline())
            if step["step"] == "decode":
                steps += 1
                active += step["active"]
                host += step["host"]
    if active != b * (k - 1) * reps or host != row["host_steps"] or row["host_fraction"] != host / steps:
        raise ValueError(f"Decode accounting mismatch for {b} × {n}+{k}")
    return statistics.fmean(skew)


def render(job, limits, counts, route_job=None):
    rows = [json.loads(x) for x in (job / "sweep.jsonl").read_text().splitlines()]
    if route_job is None and (job / ARTIFACT).exists():
        route_job = job
    recorded = {}
    if route_job:
        for item in report_http.summarize(route_job):
            recorded[item["batch"], item["prompt"]] = item
    text = [
        f"### HTTP job {job.name}",
        "",
        "| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    notes = []
    for row in rows:
        b, n, k, reps = (row[key] for key in ("users", "length", "outputs", "repeats"))
        skew = verify(job, row)
        if b == 1:
            hits = counts[n][:reps] if n in counts else None
            if hits is not None and len(hits) != reps:
                raise ValueError(f"Incomplete prompt route replay for {n}")
            info = grading.report(row, limits, hits)
            roof = info["floor"]
            first = 1000 * roof["ttft_s"]
            step = roof["decode_ms"]
            if hits:
                notes.append(f"T{n} expert unions across layers were {', '.join(map(str,hits))}.")
            if "grade" in info:
                tier = info["grade"]
                notes.append(
                    f"The 128/128 point meets **{tier['tier']}**, with {tier['decode_fraction']:.2%} of the BF16 decode ceiling ({limits['tokens_per_s']:.3f} tokens/s) and {tier['ttft_multiple']:.3f}× its TTFT ceiling ({limits['ttft_s']*1000:.3f} ms)."
                )
                for name, miss in tier["next_tier"].items():
                    notes.append(
                        f"Missed {name} by {miss.get('additional_tokens_per_s',0):.3f} tokens/s and {miss.get('reduce_ttft_s_by',0)*1000:.3f} ms."
                    )
        else:
            if row["capacity"] == 1:
                step = report_http.single_slot_floor(job, row)
                notes.append(
                    f"{b} simultaneous arrivals shared one slot. Each physical step reads ten experts per layer. TTFT includes time in the queue."
                )
            else:
                record = recorded[b, n]
                step = record["user_floor_ms"]
            # Even under perfect sharing, by the i-th completed prompt at
            # least i prompts' useful FPU work has occurred. Correct for
            # arrival skew relative to the first issued request.
            work = grading.roofline(n, context=row["context"])["fpu_s"]
            first = 1000 * max(work, work * (b + 1) / 2 - skew)
        ttft = 1000 * row["mean_ttft_s"]
        ms = row["mean_step_ms"]
        text.append(
            f"| {b} | {n} | {k} | {reps} | {ttft:.3f} | {first:.3f} | {first/ttft:.2%} | {ms:.4f} | {step:.4f} | {step/ms:.2%} | {row['user_tokens_per_s']:.3f} | {row['aggregate_decode_tokens_per_s']:.3f} | {row['aggregate_wall_tokens_per_s']:.3f} | {row['host_steps']}/{row['decode_steps']} | {row['host_first_tokens']}/{b*reps} |"
        )
    if any(r["users"] > 1 for r in rows):
        notes.append(
            "Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt."
        )
        if any(r["users"] > 1 and r["capacity"] > 1 for r in rows):
            notes.append(f"Batched DRAM time weights measured step floors by active users in {route_job.name}.")
    notes.append(
        f"Preemptions {sum(r['preemptions'] for r in rows):g}, recomputed prompt tokens {sum(r['recomputed_prompt_tokens'] for r in rows)}."
    )
    return "\n".join([*text, "", *notes, ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--prompt-routes", type=Path)
    p.add_argument("--goldens", type=Path)
    p.add_argument("--decode-routes", type=Path)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_PATH)
    a = p.parse_args()
    torch.set_num_threads(2)
    counts = {}
    if a.prompt_routes:
        if not a.goldens:
            p.error("--prompt-routes needs --goldens")
        ids = torch.load(a.goldens / "tokens.pt", weights_only=True, map_location="cpu")["input_ids"].tolist()
        counts = prompt_counts(a.prompt_routes, ids)
    limits = grading.ceilings(grading.parameters(Checkpoint(a.checkpoint)))
    print(render(a.job, limits, counts, a.decode_routes))


if __name__ == "__main__":
    main()
