# SPDX-License-Identifier: Apache-2.0
"""Run card benchmarks against an unchanged release server, saving private evidence."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ..eval.common import SAMPLING, collect_metrics, dump
from .check_server import server
from .evaluate import EVAL, probe
from .launch import NAME
from .release import DEFAULT_ROOT, command, options
from .sweep import step_counts

CLIENTS = {"omniscience": 16, "atlas": 12, "terminal": 10}
PROFILES = {"omniscience": "extended", "terminal": "conversation", "atlas": "conversation"}
CAP = 245248


def flags(a):
    module, args = command(options(["serve", "--profile", PROFILES[a.task], "--root", str(a.root)]))
    assert module == "launch"
    return [*args, "--log-replies"]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=CLIENTS)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--assets", type=Path, required=True, help="Prepared local pinned client data")
    p.add_argument("--python", type=Path, default=Path(sys.executable), help="Client environment")
    p.add_argument("--workers", type=int)
    p.add_argument("--dataset", type=Path, help="Prepared Terminal-Bench tasks")
    p.add_argument("--rebuilt-images", type=Path, help="Image inventory from terminal_prepare.py on a fresh host")
    p.add_argument("--attempt", type=int, choices=(1, 2, 3), default=1, help="Independent Atlas trial")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.attempt != 1 and a.task != "atlas":
        p.error("--attempt requires atlas")
    if a.task == "terminal":
        if a.dataset is None or not a.dataset.is_dir():
            p.error("Specify the pinned Terminal-Bench task directory with --dataset")
        if a.rebuilt_images is not None and not a.rebuilt_images.is_file():
            p.error("Missing inventory of rebuilt images")
    elif a.dataset is not None or a.rebuilt_images is not None:
        p.error("--dataset and --rebuilt-images are for Terminal-Bench")
    if a.workers is None:
        a.workers = CLIENTS[a.task]
    if not 1 <= a.workers <= 16:
        p.error("The release pool admits 1 to 16 clients")
    if not a.assets.is_dir() or not a.python.is_file():
        p.error("Missing asset directory or interpreter")
    return a


def client(a, base):
    cmd = [
        str(a.python.absolute()),
        str(EVAL / (a.task + ".py")),
        "--out",
        str(Path(a.task).resolve()),
        "--workers",
        str(a.workers),
        "--api-base",
        base + "/v1",
        "--model",
        NAME,
        "--server-config",
        str(Path("server.json").resolve()),
    ]
    if a.task == "omniscience":
        return cmd + ["--data-dir", str(a.assets.resolve()), "--max-tokens", str(CAP), "--timeout", "1800"]
    if a.task == "atlas":
        cmd.extend(["--attempt", str(a.attempt)])
    if a.task == "terminal":
        cmd.extend(["--dataset", str(a.dataset.resolve()), "--portable"])
        if a.rebuilt_images is not None:
            cmd.extend(["--rebuilt-images", str(a.rebuilt_images.resolve())])
    return cmd + ["--assets", str(a.assets.resolve())]


def evaluate(a, base, notices):
    cmd = client(a, base)
    config = dict(
        model=NAME,
        flags=flags(a),
        base=base,
        sampling=SAMPLING,
        profile=PROFILES[a.task],
        workers=a.workers,
        task=a.task,
        client=cmd,
    )
    dump(Path("server.json"), config)
    probe(base, Path("replies"))
    collect_metrics(base + "/v1", Path("metrics.before.txt"))
    offset = notices.stat().st_size
    start = time.time_ns()
    try:
        # The client imports its own libraries, never the plugin or the engine.
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run(cmd, check=True, env=env)
    finally:
        end = time.time_ns()
        counts = step_counts(notices, offset)
        counts.update(task=a.task, start_ns=start, end_ns=end, step_offset=offset)
        dump(Path("accounting.json"), counts)
        print("evaluation step counts", counts, flush=True)
        collect_metrics(base + "/v1", Path("metrics.after.txt"))


def main():
    a = parse()
    opts = flags(a)
    notices = Path("steps.jsonl").resolve()
    if a.dry_run:
        print(opts, client(a, "http://127.0.0.1:8187"))
        return
    with server(opts, ready_timeout=650, stats=notices) as base:
        evaluate(a, base, notices)


if __name__ == "__main__":
    main()
