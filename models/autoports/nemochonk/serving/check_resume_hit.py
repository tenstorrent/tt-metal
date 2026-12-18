# SPDX-License-Identifier: Apache-2.0
"""Preempt one request after another user's longer prompt cached its exact generated IDs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ..eval.common import collect_metrics, counter_delta, dump
from .check_preemption import OUTPUT, PREEMPTIONS, await_decode, request, send
from .check_prefix import reset
from .check_server import server
from .sweep import flags, make_prompt, settings, step_counts

PROMPT = 383
SHARED = 448
ORIGINAL = 352
# 25 usable pages. At A=545 and B near 593, A18+B19-11 needs 26.
# If a bad hit makes 14 pages shared, A19+B20-14 fits. A longer B
# crosses into page 21 and is itself evicted near 641. A correct hit
# retains 11 shared pages so A waits for B to finish before resuming.
B_SINGLE = 640 - (SHARED + 1)
ADMIT_AFTER = 16


def verify(case, control):
    if not case["preemptions"] or not case["steps"]["decode_buckets"].get(2):
        raise AssertionError("No concurrent pressure at two users")
    spans = case["spans"]
    expected = SHARED if control else ORIGINAL
    if spans[:2] != [(ORIGINAL, PROMPT), (SHARED, SHARED + 1)]:
        raise AssertionError(("Expected both prompt hits", spans))
    if len(spans) != 3 or spans[2][0] != expected or not SHARED < spans[2][1] < PROMPT + OUTPUT:
        raise AssertionError(("Missing resumed hit crossing the prompt boundary", spans))
    if case["replay"] != spans[2][1] - max(PROMPT, expected):
        raise AssertionError("Wrong number of forced output IDs")


def check_resumes(case, prefill, control, long):
    # The original three-span assertion continues to apply to every
    # single-eviction trial. In the two-eviction control, check each
    # resume independently, including the longer request's own boundary.
    repeated = control and long
    if not repeated:
        verify(case, control)
    if not case["steps"]["decode_buckets"].get(2):
        raise AssertionError("No concurrent decode")
    expected = [(ORIGINAL, PROMPT, 0), (SHARED, SHARED + 1, 0)]
    start = SHARED if control else ORIGINAL
    expected.append((start, 545, 545 - max(PROMPT, start)))
    if repeated:
        expected.append((SHARED, 641, 641 - (SHARED + 1)))
    if case["preemptions"] != len(expected) - 2 or len(prefill) != len(expected):
        raise AssertionError(("Wrong number of evictions", case))
    if case["replay"] != sum(n for _, _, n in expected) or case["spans"] != [(s, e) for s, e, _ in expected]:
        raise AssertionError(("Unexpected replay spans", case))
    for item, (start, end, replay) in zip(prefill, expected, strict=True):
        if (item["starts"], item["ends"], item["final"], item["reused"], item.get("replayed_generated", 0)) != (
            [start],
            [end],
            [True],
            start,
            replay,
        ):
            raise AssertionError(("Unexpected individual resume", item, start, end, replay))


def run_workload(base, source, stats, control, long):
    first = make_prompt(source, PROMPT, 0)
    reset(base)
    cold = send(base, request(first, "greedy", 0))
    if cold["cached"]:
        raise AssertionError("The cold baseline hit a cached prefix")
    second = first + cold["tokens"][: SHARED + 1 - PROMPT]
    reset(base)
    count = OUTPUT if long else B_SINGLE
    other = send(base, request(second, "greedy", 1, count))
    if other["cached"]:
        raise AssertionError("Second baseline hit a cached prefix")
    label = "long" if long else "single"
    evidence = dict(control=control, workload=label, admit_after=ADMIT_AFTER, original=cold, longer=other, trials=[])
    path = Path("resume-hit-long.json" if long else "resume-hit.json")
    dump(path, evidence)
    errors = []
    for trial in range(2):
        reset(base)
        send(base, request(first, "greedy", 0, 1))
        send(base, request(second, "greedy", 1, 1))
        offset = stats.stat().st_size
        before = collect_metrics(base, Path(f"clip-{label}-{trial}.before.txt"))
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(send, base, request(first, "greedy", 0))
            await_decode(stats, offset, a, minimum=ADMIT_AFTER)
            b = pool.submit(send, base, request(second, "greedy", 1, count))
            rows = [a.result(), b.result()]
        after = collect_metrics(base, Path(f"clip-{label}-{trial}.after.txt"))
        with stats.open() as stream:
            stream.seek(offset)
            prefill = [item for item in map(json.loads, stream) if item["step"] == "prefill"]
        case = dict(
            preemptions=counter_delta(before, after, PREEMPTIONS),
            steps=step_counts(stats, offset),
            replay=sum(item.get("replayed_generated", 0) for item in prefill),
            spans=[(start, end) for item in prefill for start, end in zip(item["starts"], item["ends"], strict=True)],
        )
        print("Resume collision", label, trial, case, flush=True)
        case["prefill"] = prefill
        case["rows"] = rows
        evidence["trials"].append(case)
        for i, (row, baseline) in enumerate(zip(rows, [cold, other], strict=True)):
            delta = next(
                (j for j, (a, b) in enumerate(zip(row["tokens"], baseline["tokens"], strict=True)) if a != b), None
            )
            if delta is not None:
                errors.append((label, trial, i, delta))
        evidence["differences"] = errors
        dump(path, evidence)
        check_resumes(case, prefill, control, long)
    return errors


def run(base, source, stats, control, workload):
    errors = []
    if workload in ("single", "both"):
        errors.extend(run_workload(base, source, stats, control, False))
    if workload in ("long", "both"):
        errors.extend(run_workload(base, source, stats, control, True))
    if errors:
        raise AssertionError(("Differences from cold", errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--no-resume-hit-cap", action="store_true", help="Development control, retain output assertions")
    p.add_argument("--workload", choices=("single", "long", "both"), default="both")
    settings(p, users=2, context=768)
    p.set_defaults(chunk=512, kv_tokens=768)
    args = p.parse_args()
    if (args.users, args.context, args.kv_tokens, args.chunk) != (2, 768, 768, 512):
        p.error("The collision probe uses two users, context and KV pool 768, chunk 512")
    source = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    opts = [*flags(args), "--dev-mode", "--prefix-slots", "4"]
    if args.no_resume_hit_cap:
        opts.append("--no-resume-hit-cap")
    stats = Path("steps.jsonl")
    with server(opts, stats=stats, ready_timeout=args.ready_timeout) as base:
        run(base, source, stats, args.no_resume_hit_cap, args.workload)


if __name__ == "__main__":
    main()
