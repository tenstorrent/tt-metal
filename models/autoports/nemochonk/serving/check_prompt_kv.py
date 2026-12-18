# SPDX-License-Identifier: Apache-2.0
"""Three-turn greedy HTTP replay with page-origin audit, cold controls and final logit hashes."""

import argparse
from pathlib import Path

from ..eval.common import dump
from .analyze import lines
from .check_long import difference, request
from .check_prefix import reset
from .check_server import server
from .sweep import flags, settings
from .trajectory import load_turns


def extend(previous, current, prompt, actual):
    """Keep the recorded tool observation verbatim and feed back this run's exact generated IDs."""
    source = previous["prompt"] + previous["output"]
    if current["prompt"][: len(source)] != source:
        raise ValueError("Choose three recorded SWE turns that append the previous action verbatim")
    observation = current["prompt"][len(source) :]
    if not observation:
        raise ValueError("No tool context for continuation")
    return prompt + actual + observation


def inspect(events, response):
    (hit,) = (e for e in events if e["event"] == "hit")
    (scores,) = (e for e in events if e["event"] == "logits")
    if hit["cached"] != response["cached"] or hit["prompt"] != response["prompt_length"]:
        raise AssertionError((hit, response["cached"], response["prompt_length"]))
    if scores["size"] != 262144 * 4:
        raise AssertionError("Expected one full FP32 vocabulary")
    return dict(
        response,
        logits=scores["sha256"],
        generated_hits=hit["generated"],
        published=sum(len(e["generated"]) for e in events if e["event"] == "published"),
    )


def probe(base, args, turns, audit, out):
    results = {}

    def send(name, prompt):
        if len(prompt) + args.tokens > args.context:
            raise ValueError("Increase --context for the selected turns")
        offset = audit.stat().st_size
        row = request(base, prompt, args.tokens, args.timeout)
        data = inspect(list(lines(audit, offset)), row)
        print(
            name,
            len(prompt),
            "cached",
            row["cached"],
            "generated pages used",
            len(data["generated_hits"]),
            "published",
            data["published"],
            "final logits",
            data["logits"][:16],
            flush=True,
        )
        results[name] = data
        dump(out, results)
        return data

    reset(base)
    warm = {}
    for i, turn in enumerate(turns):
        if i == 0 or args.recorded:
            prompt = turn["prompt"]
        else:
            prompt = extend(turns[i - 1], turn, prompt, previous["tokens"])
        name = f"turn{i}"
        previous = send(name, prompt)
        warm[name] = prompt
        if i and len(prompt) % 32:
            name += "_repeat"
            send(name, prompt)
            warm[name] = prompt

    mismatches = {}
    for name, prompt in warm.items():
        if name.endswith("_repeat"):
            continue
        reset(base)
        cold = send(name + "_cold", prompt)
        if cold["cached"]:
            raise AssertionError("Cold control had a cache hit")
        for key in (name, name + "_repeat"):
            if key not in warm:
                continue
            row = results[key]
            changed = difference(row, cold)
            equal = row["logits"] == cold["logits"]
            print(key, "cold logit match", equal, "greedy difference", changed, flush=True)
            if changed or not equal:
                mismatches[key] = dict(first_difference=changed, logits_equal=equal)
    if not results["turn1"]["cached"] or not results["turn2"]["cached"]:
        raise AssertionError("Missing multi-turn cache hits")
    stale = sum(len(r["generated_hits"]) for r in results.values())
    published = sum(r["published"] for r in results.values())
    print("summary", "decode pages published", published, "reused", stale, "mismatches", mismatches, flush=True)
    dump(out, dict(results=results, mismatches=mismatches, stale=stale, published=published))
    if args.negative_control:
        if not args.recorded and not stale:
            raise AssertionError("Control did not reproduce generated page reuse")
    elif stale or published or mismatches:
        raise AssertionError("Prompt-only cache failed the exact cold control")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=4, context=32768)
    p.set_defaults(chunk=2048, kv_tokens=524288)
    p.add_argument("--load-log", type=Path, required=True)
    p.add_argument("--task-id")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--prefix-retire", action="store_true")
    compare = p.add_mutually_exclusive_group()
    compare.add_argument(
        "--paired", action="store_true", help="Run the negative control then the default on the same build"
    )
    compare.add_argument("--negative-control", action="store_true", help="Observe the original publication policy")
    p.add_argument(
        "--recorded", action="store_true", help="Use all three recorded inputs without substituting generated actions"
    )
    args = p.parse_args()
    if args.prefix_retire and (args.users < 12 or args.negative_control or args.paired):
        p.error("Retirement requires 12 to 16 users and prompt-only snapshots")
    turns = load_turns(args.load_log, args.task_id, 3)
    if len(turns) != 3 or args.tokens < 64:
        p.error("Need three turns and enough generated tokens to finish a page")
    for control in (True, False) if args.paired else (args.negative_control,):
        label = "negative-" if args.paired and control else ""
        args.negative_control = control
        audit = Path(label + "page-audit.jsonl")
        extra = ["--no-prefix-prompt-only"] if control else []
        if args.prefix_retire:
            extra.append("--prefix-retire")
        opts = [*flags(args), "--dev-mode", "--prefix-slots", "16", "--audit-prefix-pages", str(audit), *extra]
        with server(opts, ready_timeout=args.ready_timeout, stats=Path(label + "steps.jsonl")) as base:
            probe(base, args, turns, audit, Path(label + "page-replay.json"))


if __name__ == "__main__":
    main()
