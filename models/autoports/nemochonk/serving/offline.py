# SPDX-License-Identifier: Apache-2.0
"""Run a cold adapter measurement with the launcher's resolved model settings.

Use job.py serving.offline {prompt,accuracy,routes} SERVER_FLAGS -- INPUTS MEASUREMENT_FLAGS.
A dry run is CPU-only. The model and physical traces are configured before
importing any worker code, just as they are on the HTTP path.
"""

import json
import runpy
import sys
import tempfile
from pathlib import Path

from . import launch

MODULES = {"prompt": "tt.bench_prompt", "accuracy": "serving.accuracy", "routes": "serving.routes"}
RESERVED = {
    "--capacity",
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
    if opt.standin or opt.prefix_slots or opt.path.resolve() != launch.DEFAULT_PATH.resolve():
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
