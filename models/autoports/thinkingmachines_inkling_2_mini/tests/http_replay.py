# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run recorded prompts through vLLM with exact teacher forcing at the host sampler."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

from ..serving.counters import read_counts
from ..serving.verify import NAME, TTI_REV, run_tests
from .replay import VOCAB, select


def scores(directory, i, n):
    x = np.load(directory / f"{i:05}.npy", mmap_mode="c", allow_pickle=False)
    if x.shape != (n, VOCAB) or x.dtype != np.float32:
        raise ValueError(f"Unexpected score file at reply {i}")
    return torch.from_numpy(x)


def measure(args, session, url, records):
    divergences = []
    hits = positions = cached = 0
    with (args.output / "positions.jsonl").open("x") as report:
        for i, row in enumerate(records):
            prompt, reply = row["prompt_token_ids"], row["token_ids"]
            payload = dict(
                model=NAME,
                prompt=prompt,
                temperature=0,
                max_tokens=len(reply),
                return_token_ids=True,
                ignore_eos=True,
                vllm_xargs={"inkling_replay": i},
            )
            response = session.post(url + "/v1/completions", json=payload, timeout=3600)
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            if (
                choice["prompt_token_ids"] != prompt
                or choice["token_ids"] != reply
                or choice["finish_reason"] != "length"
            ):
                raise ValueError(f"Token mismatch at turn {i}")
            usage = body["usage"]
            if usage["completion_tokens"] != len(reply) or usage["prompt_tokens"] != len(prompt):
                raise ValueError(f"Usage mismatch at turn {i}")
            cached += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            current = scores(args.output, i, len(reply))
            baseline = scores(args.accepted, i, len(reply)) if args.accepted else None
            for j in range(0, len(reply), 16):
                right = current[j : j + 16]
                if not torch.isfinite(right).all():
                    raise FloatingPointError(f"Nonfinite captured logits at {i}:{j}")
                actual = right.argmax(1)
                if baseline is not None:
                    left = baseline[j : j + 16]
                    expected = left.argmax(1)
                    p = left.double().log_softmax(1)
                    q = right.double().log_softmax(1)
                    kl = (p.exp() * (p - q)).sum(1)
                    if not torch.isfinite(kl).all():
                        raise FloatingPointError(f"Invalid divergence at {i}:{j}")
                    divergences.extend(kl.tolist())
                    hits += int((expected == actual).sum())
                for offset, token in enumerate(actual.tolist()):
                    fields = dict(turn=i, position=len(prompt) + j + offset - 1, got=token)
                    if baseline is not None:
                        fields.update(
                            kl=float(kl[offset]), expected=int(expected[offset]), top1=bool(expected[offset] == token)
                        )
                    report.write(json.dumps(fields) + "\n")
                positions += len(actual)
            print(
                "HTTP replay",
                i,
                "input",
                len(prompt),
                "output",
                len(reply),
                "scored",
                positions,
                "cached",
                cached,
                flush=True,
            )
    summary = dict(
        replies=len(records), scored=positions, cached=cached, accepted=str(args.accepted) if args.accepted else None
    )
    if divergences:
        assert len(divergences) == positions
        summary.update(
            kl_mean=float(np.mean(divergences)), kl_p95=float(np.quantile(divergences, 0.95)), top1=hits / positions
        )
    return summary


def run(args):
    records = select(args)
    manifest = dict(records=records, vocab=VOCAB)
    if args.accepted:
        info = json.loads((args.accepted / "summary.json").read_text())
        if info["accepted"] or info["tti"] != 0 or json.loads((args.accepted / "inputs.json").read_text()) != manifest:
            raise ValueError("Expected a completed reference with the same trajectory and a passing suite")
    args.output.mkdir(parents=True, exist_ok=False)
    space = sum(len(r["token_ids"]) for r in records) * VOCAB * 4
    if space + (1 << 30) > shutil.disk_usage(args.output).free:
        raise ValueError(f"Replay needs {space} bytes plus scratch space")
    (args.output / "inputs.json").write_text(json.dumps(manifest))
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.tti / "tt-inference-server", text=True).strip()
    if rev != TTI_REV:
        raise ValueError("Unexpected TTI revision")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    counts = args.output / "counts.bin"
    command = [
        sys.executable,
        "-m",
        __package__ + ".teacher_server",
        "--port",
        str(port),
        "--context",
        str(args.context),
        "--pool",
        str(args.context),
    ]
    server = subprocess.Popen(
        command, env=dict(os.environ, INKLING_HTTP_REPLAY=str(args.output), INKLING_SAMPLING_COUNTS=str(counts))
    )
    try:
        with requests.Session() as session:
            session.trust_env = False
            while server.poll() is None:
                try:
                    response = session.get(url + "/v1/models", timeout=5)
                except requests.RequestException:
                    time.sleep(1)
                    continue
                response.raise_for_status()
                if [x["id"] for x in response.json()["data"]] != [NAME]:
                    raise RuntimeError("Wrong served model")
                rc = run_tests(args.tti, NAME, url, args.output)
                before = read_counts(counts)
                print("TTI sampling", before, flush=True)
                result = measure(args, session, url, records)
                after = read_counts(counts)
                result.update(
                    tti=rc, revision=rev, snapshot=Path.cwd().name, steps={k: after[k] - v for k, v in before.items()}
                )
                (args.output / "summary.json").write_text(json.dumps(result, indent=2))
                print("HTTP replay summary", json.dumps(result), flush=True)
                return rc
        raise RuntimeError(f"Test server failed to start ({server.returncode})")
    finally:
        if server.poll() is None:
            server.terminate()
        print("Test server exit", server.wait(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1048576)
    parser.add_argument("--task", action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accepted", type=Path)
    parser.add_argument("--tti", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(4)
    sys.exit(run(options))
