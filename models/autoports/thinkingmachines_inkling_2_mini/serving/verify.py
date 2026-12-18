# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Start a local server, run the complete pinned TTI parameter suite, and shut down."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .launch import NAME

TTI_REV = "024254b3abed6b4e428c56d08ef9e5f17a483182"


def run_tests(tti, name, url, output):
    checkout = tti / "tt-inference-server"
    command = [
        str(tti / "tti-env/bin/python"),
        "-m",
        "pytest",
        "llm_module/test_vllm_chat_completions.py",
        "-q",
        "--endpoint-url",
        url + "/v1/chat/completions",
        "--model-name",
        name,
        "--task-name",
        "vllm_chat_completions",
        "--chat-template-kwargs",
        '{"reasoning_effort":"none","enable_thinking":false}',
        "--output-path",
        str(output),
    ]
    # Local server has no credentials. Avoid inheriting unrelated credentials
    # or contacting any proxy from the test process.
    env = dict(PATH=os.environ["PATH"], PYTHONPATH=str(checkout), OPENAI_API_KEY="local-noauth", NO_PROXY="*")
    rc = subprocess.run(command, cwd=checkout, env=env).returncode
    report = json.loads((output / "parameter_report_vllm_chat_completions.json").read_text())
    cases = [test for group in report["results"].values() for test in group]
    failed = [test["test_node_name"] for test in cases if test["status"] != "passed"]
    print(f"TTI {TTI_REV}: {len(cases) - len(failed)}/{len(cases)} passed, failures {failed}", flush=True)
    if len(cases) != 22 or len({test["test_id"] for test in cases}) != 22:
        raise RuntimeError("Incomplete TTI parameter suite")
    return rc or int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tti", type=Path, required=True, help="Directory containing tt-inference-server and tti-env")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--standin", action="store_true")
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--speed-buckets", action="store_true", help="Measure 2, 4 and 8 users at 4096 tokens.")
    parser.add_argument(
        "--extra-point",
        type=int,
        nargs=2,
        action="append",
        metavar=("USERS", "LENGTH"),
        default=[],
        help="An additional cold TTFT and 128-token decode measurement. Repeatable.",
    )
    parser.add_argument("--cold-lengths", action="store_true", help="Also measure one user at 2K, 8K and 32K")
    parser.add_argument("--speed-long", action="store_true", help="Include 32K and B16 at 4K and 32K.")
    parser.add_argument("--controls", type=Path, help="Directory of offline generator controls.")
    parser.add_argument("--accepted", type=Path, help="Accepted served-check directory.")
    parser.add_argument(
        "--evaluation",
        type=Path,
        action="append",
        default=[],
        help="JSON list of evals/run.py arguments following run.",
    )
    args, extra = parser.parse_known_args()
    if args.accepted and not args.controls:
        parser.error("Use --accepted with --controls")
    sweep = args.speed or args.speed_long or args.cold_lengths or args.speed_buckets or args.extra_point
    if any(not (1 <= users <= 16 and 1 <= length <= 1048576 - 128) for users, length in args.extra_point):
        parser.error("Extra points must fit the TP4 model with 128 output tokens")
    if args.standin and (args.evaluation or args.controls or sweep):
        parser.error("Only run measurement and evaluation on the checkpoint")
    tti = args.tti.resolve()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tti / "tt-inference-server", text=True).strip()
    if rev != TTI_REV:
        raise ValueError(f"Expected TTI {TTI_REV}, found {rev}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    name = NAME + ("-standin" if args.standin else "")
    output = tti / "tti" / str(time.time_ns())
    output.mkdir(parents=True)
    launch = [sys.executable, "-m", __package__ + ".launch", "--port", str(port), *extra]
    if args.standin:
        launch.append("--standin")
    print(f"Running {rev=} on {name} at {url}, {output=}", flush=True)
    from .counters import read_counts

    counts = output / "counts.bin"
    server = subprocess.Popen(launch, env=dict(os.environ, INKLING_SAMPLING_COUNTS=str(counts)))
    try:
        while server.poll() is None:
            try:
                with urlopen(url + "/v1/models", timeout=5) as response:
                    served = json.load(response)
            except (URLError, TimeoutError):
                time.sleep(1)
                continue
            if [entry["id"] for entry in served["data"]] != [name]:
                raise RuntimeError("Unexpected served model")
            rc = run_tests(tti, name, url, output)
            previous = read_counts(counts)
            print("TTI sampling", previous, flush=True)
            if sweep:
                from .speed import measure, metrics, report_delta

                points = [(1, 128, 3), (16, 128, 1), (1, 4096, 1)]
                if args.speed_long or args.cold_lengths:
                    points.extend([(1, 2048, 1), (1, 8192, 1), (1, 32768, 1)])
                if args.speed_long:
                    points.extend([(16, 4096, 1), (16, 32768, 1)])
                if args.speed_buckets:
                    points.extend((n, 4096, 1) for n in (2, 4, 8))
                points.extend((batch, length, 1) for batch, length in args.extra_point)
                for batch, length, trials in points:
                    before = metrics(url)
                    result = measure(url, batch, length, 128, trials)
                    report_delta(before, metrics(url), result, trials)
                    current = read_counts(counts)
                    print("speed sampling", batch, length, {k: v - previous[k] for k, v in current.items()}, flush=True)
                    previous = current
            if args.controls:
                profile = json.loads((args.controls / "summary.json").read_text())["profile"]
                check = [
                    sys.executable,
                    "-m",
                    __package__.rpartition(".")[0] + ".tests.served",
                    "--generator",
                    str(args.controls),
                    "--port",
                    str(port),
                    "--output",
                    str(output / "served"),
                    "--profile",
                    profile,
                ]
                check.extend(["--accepted", str(args.accepted)] if args.accepted else ["--record"])
                subprocess.run(check, check=True)
                current = read_counts(counts)
                print("controls sampling", {k: v - previous[k] for k, v in current.items()}, flush=True)
            if args.evaluation:
                # The same dedicated engine stays active. Exclude earlier
                # clients from the counters in each evaluation.
                config = output / "server.json"
                config.write_text(
                    json.dumps(
                        dict(model=name, snapshot=Path.cwd().name, command=launch, tti=rev, engine_url=url), indent=2
                    )
                )
                for spec in args.evaluation:
                    argv = json.loads(spec.read_text())
                    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
                        raise TypeError("Expect a JSON list of evals/run.py arguments")
                    runner = Path(__file__).resolve().parents[1] / "evals" / "run.py"
                    cmd = [
                        sys.executable,
                        str(runner),
                        "run",
                        *argv,
                        "--upstream",
                        url + "/v1",
                        "--model",
                        name,
                        "--sampling-counts",
                        str(counts),
                        "--server-config",
                        str(config),
                    ]
                    env = dict(os.environ, INKLING_CAPTURE_IDS="1")
                    env.pop("OPENAI_API_KEY", None)
                    proc = subprocess.run(cmd, env=env)
                    print("evaluation", spec, "exit", proc.returncode, flush=True)
                    rc = rc or proc.returncode
            return rc
        raise RuntimeError(f"Server exited before becoming ready ({server.returncode})")
    finally:
        if server.poll() is None:
            server.terminate()
        print(f"Server exited with {server.wait()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
