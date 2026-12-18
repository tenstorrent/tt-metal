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
    args, extra = parser.parse_known_args()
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
            if args.speed:
                from .speed import measure

                for batch, length, trials in [(1, 128, 3), (16, 128, 1), (1, 4096, 1)]:
                    measure(url, batch, length, 128, trials)
                    current = read_counts(counts)
                    print("speed sampling", batch, length, {k: v - previous[k] for k, v in current.items()}, flush=True)
                    previous = current
            return rc
        raise RuntimeError(f"Server exited before becoming ready ({server.returncode})")
    finally:
        if server.poll() is None:
            server.terminate()
        print(f"Server exited with {server.wait()}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
