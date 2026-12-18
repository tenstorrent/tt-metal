# SPDX-License-Identifier: Apache-2.0
"""Replay B8 snapshot turnover or audit shared pages, cancellations and cold logits."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

from ..eval.common import dump
from . import check_prompt_kv, check_turns, launch
from .analyze import lines
from .check_long import difference, request
from .check_prefix import reset
from .check_server import server
from .trajectory import load_turns


def check_geometry(opt):
    if (
        not opt.dev_mode
        or opt.standin
        or opt.prefix_generated
        or opt.prefix_retire
        or opt.prefix_tail
        or not opt.prefix_prompt_only
        or opt.no_resume_hit_cap
        or opt.no_replay_generated
        or opt.pack_prefill
        or opt.prefill_256
        or opt.prefill_4096
        or not opt.prefill_1024
        or (opt.users, opt.prefix_slots, opt.chunk, opt.context, opt.kv_tokens) != (8, 32, 2048, 131072, 524288)
    ):
        raise ValueError("This development probe requires the B8 SWE prompt-only profile")


def worker():
    # Dedicated subprocess. The ordinary launcher and both controls still
    # enforce all restrictions on --prefix-retire, including the B12 minimum.
    opt = launch.options(sys.argv[2:])
    check_geometry(opt)
    launch.TARGET = __package__ + ".retire_adapter:RetirementProbe"
    os.environ["NEMO_RETIRE_PROBE"] = "retire" if sys.argv[1] == "--worker" else "control"
    launch.serve(opt)


def disconnect(base, prompt, timeout, audit):
    offset = audit.stat().st_size
    payload = dict(
        model=launch.NAME,
        prompt=prompt,
        stream=True,
        temperature=0.0,
        min_p=0.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=2048,
        return_token_ids=True,
    )
    req = Request(base + "/v1/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        for line in response:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                if any(c.get("token_ids") for c in json.loads(line[6:])["choices"]):
                    break
        else:
            raise AssertionError("Cancelled stream did not emit a token")
    deadline = time.monotonic() + 30
    while True:
        events = list(lines(audit, offset))
        hits = [e["request"] for e in events if e["event"] == "hit"]
        cancelled = [e["request"] for e in events if e["event"] == "abort"]
        if len(hits) == 1 and cancelled == hits:
            return
        if cancelled or time.monotonic() >= deadline:
            raise AssertionError(("Unexpected aborted request", hits, cancelled))
        time.sleep(0.25)


def shared_pages(base, prompt, timeout, audit):
    if len(prompt) < 384:
        raise ValueError("Need at least 384 source IDs")
    reset(base)
    offset = audit.stat().st_size
    seed = request(base, prompt[:224], 48, timeout)
    if seed["cached"]:
        raise AssertionError("Unexpected cold hit")
    disconnect(base, prompt[:266], timeout, audit)
    initial = list(lines(audit, offset))
    if [x["cached"] for x in initial if x["event"] == "hit"] != [0, 224]:
        raise AssertionError("Disconnect did not follow a snapshot restore")

    # The cancelled request publishes its first eight complete prompt
    # pages. Each branch has a private continuation after that boundary.
    prompts = [prompt[:256] + [(prompt[256] + i + 1) % 262144] + prompt[257:321] for i in range(8)]
    # Change one token of the first page while keeping everything else.
    prompts[-1][31] = (prompts[-1][31] + 1) % 262144
    gate = Barrier(8, timeout=60)

    def send(ids):
        gate.wait()
        return request(base, ids, 48, timeout)

    with ThreadPoolExecutor(8) as pool:
        warm = list(pool.map(send, prompts))
    cold = []
    for ids in prompts:
        reset(base)
        cold.append(request(base, ids, 48, timeout))
    hits = [x["cached"] for x in warm]
    dump(Path("cancel.json"), dict(warm=warm, cold=cold))
    if hits[-1] != 0 or max(hits) != 256 or any(x not in (0, 224, 256) for x in hits):
        raise AssertionError(("Shared or mutated first-page hit", hits))
    for a, b in zip(warm, cold, strict=True):
        if b["cached"] or difference(a, b):
            raise AssertionError(("Concurrent cancellation cold mismatch", b["cached"], difference(a, b)))
    events = list(lines(audit, offset))
    if sum(e["event"] == "hit" for e in events) != 18 or any(e.get("generated") for e in events):
        raise AssertionError("Missing page events or generated KV leaked across requests")
    print("Verified cancelled stream and concurrent branches", hits, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", choices=("turns", "pages"))
    p.add_argument("--control", action="store_true", help="Keep ordinary pin lifetimes in this diagnostic")
    p.add_argument("--load-log", type=Path, required=True)
    p.add_argument("--task-id", required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--shared-w1", type=int, choices=(0, 1, 2))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(
        users=8,
        prefix_slots=32,
        context=131072,
        generate=24,
        stagger_ms=7,
        timeout=600,
        tokens=128,
        negative_control=False,
        recorded=False,
    )
    args = p.parse_args()
    turns = load_turns(args.load_log, args.task_id, 5)
    if len(turns) != 5:
        p.error("Need five recorded turns")
    waves = check_turns.plan(turns, 8, args.context, args.generate)
    opts = [
        "--dev-mode",
        "--users",
        "8",
        "--context",
        "131072",
        "--kv-tokens",
        "524288",
        "--chunk",
        "2048",
        "--prefix-slots",
        "32",
        "--prefill-1024",
        "--prefix-prompt-only",
    ]
    if args.cache:
        opts += ["--cache", str(args.cache)]
    if args.shared_w1 is not None:
        opts += ["--shared-w1", str(args.shared_w1)]
    audit = Path("page-audit.jsonl")
    if args.scenario == "pages":
        opts += ["--audit-prefix-pages", str(audit)]
        for prev, nxt in zip(turns[:2], turns[1:3], strict=True):
            check_prompt_kv.extend(prev, nxt, prev["prompt"], prev["output"])
    check_geometry(launch.options(opts))
    expected = sum(s > 0 for wave in waves for _, _, s in wave)
    print(
        "Retirement", not args.control, args.scenario, opts, "unique restores in turns scenario", expected, flush=True
    )
    if args.dry_run:
        return
    stats = Path("steps.jsonl")
    if stats.exists() or audit.exists():
        raise FileExistsError("Need an empty diagnostic directory")
    flags = ["--worker-control" if args.control else "--worker", *opts]
    with server(flags, ready_timeout=1800, stats=stats, launcher="check_retire") as base:
        if args.scenario == "turns":
            check_turns.probe(base, waves, args, stats)
        else:
            check_prompt_kv.probe(base, args, turns[:3], audit, Path("page-replay.json"))
            shared_pages(base, turns[0]["prompt"], args.timeout, audit)
    retired = sum(x.get("retired_pins", 0) for x in lines(stats))
    if (
        args.control
        and retired
        or not args.control
        and (not retired or args.scenario == "turns" and retired != expected)
    ):
        raise AssertionError(("Unexpected retired pin count", retired))
    print("Retired pins", retired, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] in (["--worker"], ["--worker-control"]):
        worker()
    else:
        main()
