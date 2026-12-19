# SPDX-License-Identifier: Apache-2.0
"""Run a cold adapter measurement or seeded decode with the launcher's resolved model settings.

Use job.py serving.offline {prompt,accuracy,routes,decode,session,gdp} SERVER_FLAGS -- INPUTS MEASUREMENT_FLAGS.
A dry run is CPU-only. The model and physical traces are configured before
importing any worker code, just as they are on the HTTP path.
"""

import json
import runpy
import sys
import tempfile
from pathlib import Path

from . import launch
from .profiles import DECODE_AUX, POOL_REPLAYS

BUCKETS = {**DECODE_AUX, **POOL_REPLAYS}

MODULES = {
    **dict.fromkeys(BUCKETS, "tt.bench"),
    "decode": "tt.bench",
    "prompt": "tt.bench_prompt",
    "gdp": "tt.bench_prompt",
    "session": "serving.accuracy",
    "accuracy": "serving.accuracy",
    "routes": "serving.routes",
}
RESERVED = {
    "--batch",
    "--server-weights",
    "--capacity",
    "--pool-tokens",
    "--pool-context",
    "--context",
    "--kv-tokens",
    "--cache",
    "--mode",
    "--chunk",
    "--ring-kib",
    "--trace-bytes",
    "--page-order",
    "--sizes",
    "--session",
    "--prefix-tail",
    "--prefix-generated",
    "--paired-mode",
}


def resolve(argv):
    if not argv or argv[0] not in MODULES or "--" not in argv:
        raise ValueError(__doc__)
    kind = argv[0]
    boundary = argv.index("--")
    options = argv[1:boundary]
    rest = argv[boundary + 1 :]
    if not rest or any(x.split("=")[0] in RESERVED for x in rest):
        raise ValueError("Give the input path after -- and set geometry and weights on the server side only")
    striped = "--striped-tail" in options
    if striped:
        options.remove("--striped-tail")
    opt = launch.options(options)
    if opt.standin or opt.path.resolve() != launch.DEFAULT_PATH.resolve():
        raise ValueError("Measurements use the pinned real checkpoint")
    if kind == "session":
        if not opt.prefix_slots or not opt.prefix_prompt_only or opt.prefix_retire:
            raise ValueError("Session measurements require prompt-only snapshots without retirement")
        rest.append("--session")
        if opt.prefix_tail:
            rest.append("--prefix-tail")
    elif opt.prefix_slots:
        raise ValueError("Cold measurements use the pinned real checkpoint with no prefix snapshots")
    if striped and opt.context != 1048576:
        raise ValueError("Use --striped-tail with the million-token profile")
    flags = dict(
        capacity=opt.users,
        context=opt.context,
        kv_tokens=opt.kv_tokens,
        chunk=opt.chunk,
        trace_bytes=opt.trace_bytes,
        ring_kib=opt.ring_kib,
    )
    if kind == "gdp":
        if opt.rolling_gdp:
            raise ValueError("Rolling projection comparison requires an unmodified control")
        from .shadow import MODE

        if not (opt.shadow_v and opt.dual and opt.prefill_4096 and opt.chunk == 4096 and "--parts" in rest):
            raise ValueError("Rolling projection comparison requires mixed GDP, split experts and T4096 profiling")
        rest.extend(["--paired-mode", str(MODE | (1 << 36) | (1 << 62))])
    if kind == "decode" or kind in BUCKETS:
        if kind in BUCKETS and opt.users != 16:
            raise ValueError("Intermediate traces require the 16-slot release worker")
        if striped or opt.users not in (1, 2, 4, 8, 16):
            raise ValueError("Seeded decode uses one physical batch and no long prompt options")
        # The standard pool replays preserve both the worker capacity
        # and full physical KV arena, even during single-row sampling.
        flags = dict(batch=BUCKETS.get(kind, opt.users), trace_bytes=opt.trace_bytes, ring_kib=opt.ring_kib)
        if kind in BUCKETS:
            flags["capacity"] = opt.users
        if kind in POOL_REPLAYS:
            flags.update(pool_tokens=opt.kv_tokens, pool_context=opt.context)
        rest.append("--server-weights")
        if opt.page_order:
            flags["page_order"] = opt.page_order
    if opt.cache:
        flags["cache"] = opt.cache.resolve()
    for k, v in flags.items():
        rest.extend(["--" + k.replace("_", "-"), str(v)])
    command = [MODULES[kind], *rest]
    if striped:
        command = ["tt.dsa.prefill.trial", "--early-stream", "--striped-tail", *command]
    return opt, command


def main():
    opt, args = resolve(sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="nemo-offline-") as directory:
        env, _ = launch.command(opt, directory)
        plan = dict(worker={k: v for k, v in env.items() if k.startswith("NEMO_")}, command=args)
        print(json.dumps(plan), flush=True)
        if opt.dry_run:
            return
        Path("offline.json").write_text(json.dumps(plan, indent=2) + "\n")
        launch.worker_environment(env)
        sys.argv = args
        runpy.run_module(f"{__package__.rsplit('.',1)[0]}.{args[0]}", run_name="__main__")


if __name__ == "__main__":
    main()
