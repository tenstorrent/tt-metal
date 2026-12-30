# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the two grammar routes on one CI runner per model."""

import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(os.environ.get("TT_METAL_HOME", "/work"))
PLUGIN = Path(os.environ.get("PLUGIN_DIR", "/work/vllm-tt-plugin"))
BENCHMARK = Path("vllm-source/benchmarks/benchmark_serving_structured_output.py")
MEASURED_START = "Starting main benchmark run..."
MASKED_STEP = b"TT device grammar sampling active count="
BASE_URL = "http://127.0.0.1:8000"
OUTPUT = Path("output")
CAPABILITIES = {
    "google/gemma-4-12B-it": "gemma4",
    "Qwen/Qwen3.8-27B": "qwen38_27b_qb2",
    "ibm-granite/granite-4.2-30b": "granite42_30b_qb2",
}


def replace_once(path, original, replacement):
    text = path.read_text()
    if text.count(original) != 1:
        raise ValueError(f"{path}: expected one occurrence of {original!r}")
    path.write_text(text.replace(original, replacement))


def instrument_masked_steps():
    path = PLUGIN / "src/vllm_tt_plugin/async_decode.py"
    replace_once(
        path,
        """        logger.debug(
            "TT device grammar sampling active count=%d",
            self.device_grammar_sample_count,
        )""",
        """        if grammar_bitmask is not None:
            logger.debug(
                "TT device grammar sampling active count=%d",
                self.device_grammar_sample_count,
            )""",
    )


def configure_server(profile):
    model = profile["model"]
    env = os.environ.copy()
    env.update(
        HF_MODEL=model,
        TT_CACHE_PATH=f"{env['TT_CACHE_HOME']}/{model.replace('/', '--')}",
        MESH_DEVICE=profile["mesh-device"],
        VLLM_RPC_TIMEOUT="300000",
        VLLM_LOGGING_LEVEL="DEBUG",
        PYTHONUNBUFFERED="1",
    )
    args = shlex.split(profile["additional-server-args"])
    if model.startswith("google/gemma-4-"):
        env.update(
            TT_LEAN_DECODE_WARMUP="1",
            GEMMA4_TRACE_PREFILL_SEQ_LENS="128",
            GEMMA4_MAX_TOKENS_ALL_USERS=args[args.index("--max_model_len") + 1],
            GEMMA4_VLLM_SINGLE_CHUNK="0",
            GEMMA4_DEMO_SINGLE_CHUNK="0",
            GEMMA4_CHUNKED_PREFILL_TRACE="1",
        )
    env.update(dict(var.split("=", 1) for var in shlex.split(profile.get("extra-env", ""))))
    capacity = int(args[args.index("--max_num_seqs") + 1])
    cmd = [sys.executable, "-u", str(PLUGIN / "examples/server_example_tt.py"), "--model", model]
    if "server-default-top-k" in profile:
        cmd.extend(["--override-generation-config", json.dumps({"top_k": profile["server-default-top-k"]})])
    if "default-chat-template-kwargs" in profile:
        cmd.extend(["--default-chat-template-kwargs", profile["default-chat-template-kwargs"]])
    cmd.extend(args)
    cmd.extend(["--additional-config", json.dumps({"tt": json.loads(profile["tt-config"])})])
    return cmd, env, capacity


def wait_ready(server, minutes):
    deadline = time.monotonic() + 60 * minutes
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited with status {server.returncode} during startup")
        try:
            with urlopen(f"{BASE_URL}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"Server was not healthy within {minutes} minutes")


def stop_server(server):
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()
        raise RuntimeError("Server did not stop cleanly")


def run_benchmark(profile, env, route, concurrency, repetition, server_log):
    model = profile["model"]
    prompts = profile.get("benchmark-prompts", 32)
    path = OUTPUT / f"{route}-c{concurrency}-r{repetition}.json"
    command = [
        sys.executable,
        "-u",
        str(BENCHMARK),
        "--backend",
        profile.get("benchmark-backend", "vllm"),
        "--endpoint",
        profile.get("benchmark-endpoint", "/v1/completions"),
        "--base-url",
        BASE_URL,
        "--model",
        model,
        "--max-concurrency",
        str(concurrency),
        "--num-prompts",
        str(prompts),
        "--dataset",
        "json-unique",
        "--output-len",
        "1024",
        "--seed",
        "0",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,95,99",
        "--disable-tqdm",
        "--save-results",
        "--result-filename",
        str(path),
    ]
    if tokenizer_revision := profile.get("benchmark-tokenizer-revision"):
        tokenizer = Path(env["HF_HUB_CACHE"]) / f"models--{model.replace('/', '--')}" / "snapshots" / tokenizer_revision
        command.extend(["--tokenizer", str(tokenizer)])

    print(f"{route} concurrency {concurrency} repetition {repetition}")
    offset = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as client:
        for line in client.stdout:
            if MEASURED_START in line:
                offset = server_log.stat().st_size
            print(line, end="")
        if client.wait() != 0:
            return False

    if offset is None:
        raise RuntimeError(f"{path}: upstream benchmark start marker missing")
    with server_log.open("rb") as stream:
        stream.seek(offset)
        masked_steps = stream.read().count(MASKED_STEP)
    report = json.loads(path.read_text())
    report["masked_steps"] = masked_steps
    path.write_text(json.dumps(report, indent=2) + "\n")

    route_matches = (masked_steps > 0) == (route == "device")
    valid = route_matches and report["completed"] == prompts and report["correct_rate(%)"] == 100
    print(
        f"{path}: completed={report['completed']}/{prompts}, "
        f"correct_rate={report['correct_rate(%)']}, timed masked steps={masked_steps}"
    )
    return valid


def benchmark_route(route, command, env, profile, order):
    log = OUTPUT / f"server-{route}.log"
    route_env = dict(env, TT_GRAMMAR_BENCH_DEVICE=str(int(route == "device")))
    if profile["model"] == "zai-org/GLM-5.3-Flash":
        route_env["GLM53_DEVICE_GRAMMAR"] = route_env["TT_GRAMMAR_BENCH_DEVICE"]

    with log.open("wb") as stream:
        print(f"Starting {route} server. Log: {log}", flush=True)
        server = subprocess.Popen(
            command, env=route_env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            wait_ready(server, int(profile["server-timeout"]))
            passed = True
            for concurrency in order:
                for repetition in range(1, 4):
                    if not run_benchmark(profile, route_env, route, concurrency, repetition, log):
                        passed = False
            return passed
        finally:
            stop_server(server)


def main():
    profile = json.loads(os.environ["MODEL_PROFILE"])
    model = profile["model"]
    OUTPUT.mkdir(exist_ok=True)
    command, env, capacity = configure_server(profile)
    startup = {
        "tt_metal": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "plugin": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PLUGIN, text=True).strip(),
        "vllm_benchmark": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BENCHMARK.parents[1], text=True
        ).strip(),
        "packages": {package: importlib.metadata.version(package) for package in ("vllm", "transformers", "xgrammar")},
        "runner": os.environ.get("RUNNER_NAME"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "profile": profile,
        "server": command,
        "client_concurrency": [1, capacity],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(startup, indent=2) + "\n")

    instrument_masked_steps()
    if model in CAPABILITIES:
        adapter = ROOT / "models/demos" / CAPABILITIES[model] / "tt/generator_vllm.py"
        replace_once(
            adapter,
            '        "supports_device_grammar": True,',
            '        "supports_device_grammar": os.environ["TT_GRAMMAR_BENCH_DEVICE"] == "1",',
        )

    host_passed = benchmark_route("host", command, env, profile, [1, capacity])
    device_passed = benchmark_route("device", command, env, profile, [capacity, 1])
    return int(not (host_passed and device_passed))


if __name__ == "__main__":
    sys.exit(main())
