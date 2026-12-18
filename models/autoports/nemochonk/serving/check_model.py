# SPDX-License-Identifier: Apache-2.0
"""Check real checkpoint completions through vLLM, including both sampling routes."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..tt.dispatch import DEFAULT_TRACE_BYTES, ring_option, service_options
from .check_server import server
from .launch import NAME, interleave_options
from .launch import options as launch_options
from .launch import sampling_options, weight_environment
from .sweep import flags

GREEDY = dict(temperature=0.0, min_p=0.0)
SEED = 2**60 + 17


def fixtures(goldens):
    def load(name):
        return torch.load(goldens / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)

    ids = load("tokens")["input_ids"].tolist()
    ref = load("logits")
    assert torch.equal(ref["positions"], torch.arange(len(ids))) and len(ids) >= 129
    return ids, ref["logits"]


def complete(base, prompt, count, timeout, **policy):
    data = dict(model=NAME, prompt=prompt, max_tokens=count, ignore_eos=True, return_token_ids=True, **policy)
    request = Request(
        base + "/v1/completions", data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}
    )
    start = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error
    choice = result["choices"][0]
    ids = choice["token_ids"]
    if choice["prompt_token_ids"] != prompt or len(ids) != count:
        raise AssertionError((len(prompt), count, choice))
    print(
        f"served {len(prompt)}+{count} {time.monotonic()-start:.3f}s",
        policy,
        ids[:16],
        repr(choice["text"][:100]),
        flush=True,
    )
    return ids


def probe(base, args, direct=None):
    with urlopen(base + "/v1/models", timeout=10) as response:
        assert json.load(response)["data"][0]["id"] == NAME
    ids, logits = fixtures(args.goldens)

    def run(prompt, count, **policy):
        return complete(base, prompt, count, args.request_timeout, **policy)

    observed = {}
    for n in args.lengths:
        prompt = ids[:n]
        result = run(prompt, args.generate, **GREEDY)
        expected = int(logits[n - 1].argmax())
        deficit = float(logits[n - 1, expected] - logits[n - 1, result[0]])
        print("first token at", n, "fp32", expected, "actual", result[0], "logit deficit", deficit, flush=True)
        assert result[0] == expected, (n, expected, result[0], deficit)
        if direct is not None:
            assert direct[str(n)] == result, (n, "direct generator differs", direct[str(n)], result)
        observed[n] = result
    n = args.lengths[0]
    prompt = ids[:n]
    # A fresh prefill of this exact continuation must agree with resident decode.
    cut = args.generate // 2
    assert run(prompt + observed[n][:cut], args.generate - cut, **GREEDY) == observed[n][cut:]
    assert run(prompt, args.generate, **GREEDY) == observed[n]
    for policy in (dict(top_k=16, min_p=0.0), dict(top_p=1.0, min_p=0.005)):
        repeats = [run(prompt, args.generate, temperature=1.0, seed=SEED, **policy) for _ in range(2)]
        assert repeats[0] == repeats[1], (policy, repeats)
    if args.users > 1:
        # Keep the same temperature, seed and prompt as the final solo
        # min-p probe. Concurrent users finish at different steps.
        reference = repeats[0]
        ready = Barrier(args.users, timeout=30)

        def together(i):
            count = max(2, args.generate - i % 4)
            ready.wait()
            sampled = run(prompt, count, temperature=1.0, seed=SEED, top_p=1.0, min_p=0.005)
            assert sampled == reference[:count], ("concurrent vs solo seeded", i, sampled, reference[:count])

        def stagger(i):
            length = args.lengths[i % len(args.lengths)]
            time.sleep(i * 0.01)
            count = max(2, args.generate - i % 4)
            assert run(ids[:length], count, **GREEDY) == observed[length][:count]

        with ThreadPoolExecutor(args.users) as pool:
            list(pool.map(stagger, range(args.users)))
            list(pool.map(together, range(args.users)))
        print("concurrent greedy and seeded results match solo", args.users, flush=True)
    print("Greedy, resumed prompt, host top-k and device min-p completed", flush=True)
    return observed


def stats(path, *, expect_chunks, users):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    prefill = [r for r in records if r["step"] == "prefill"]
    decode = [r for r in records if r["step"] == "decode"]
    host = sum(r["host"] for r in decode)
    steady = sum(not r["reload"] for r in decode)
    page = sum(r["page_only"] for r in decode)
    resumed = sum(s > 0 for r in prefill for s in r["starts"])
    print(f"decode calls {len(decode)} host {host} resident {steady} page-only {page} continued prompt rows {resumed}")
    sizes = Counter(r["bucket"] for r in decode)
    print("decode buckets", dict(sizes), "prefill batch sizes", dict(Counter(len(r["starts"]) for r in prefill)))
    assert 0 < host < len(decode) and steady > 0
    if users > 1:
        assert max(sizes) > 1, "no batched decode observed"
    if expect_chunks:
        assert resumed > 0


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path, help="Absolute path to reference/_local/short")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--users", type=int, default=1)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--kv-tokens", type=int)
    p.add_argument("--cache", type=Path)
    ring_option(p)
    sampling_options(p)
    interleave_options(p)
    service_options(p)
    p.add_argument("--lengths", type=int, nargs="+", default=[31, 32, 33, 65, 129])
    p.add_argument("--generate", type=int, default=12)
    p.add_argument("--request-timeout", type=float, default=240)
    p.add_argument("--ready-timeout", type=float, default=1800)
    p.add_argument("--base", help="Probe an existing local server instead of launching one")
    p.add_argument("--direct", action="store_true", help="Run direct TT generator first for a greedy comparison")
    p.add_argument("--compare", type=Path, help="Greedy token IDs from a previous check_direct or check_model run")
    args = p.parse_args(argv)
    if args.generate < 3 or not 1 <= min(args.lengths) <= max(args.lengths) <= 512:
        p.error("Choose prompt lengths 1..512 and generate at least three tokens")
    if args.context < max(args.lengths) + args.generate:
        p.error("Prompt and completion must fit the context")
    if args.direct and (args.base or args.compare):
        p.error("Use --direct only with a new server and no saved comparison")
    if args.base and not args.base.startswith("http://127.0.0.1:"):
        p.error("Use a localhost server")
    return args


def main():
    args = options()
    torch.set_num_threads(2)
    if args.cache:
        args.cache = args.cache.resolve()
    if args.direct:
        control = launch_options(flags(args))
        args.compare = Path("direct.json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                __package__ + ".check_direct",
                str(args.goldens),
                "--context",
                str(args.context),
                "--generate",
                str(args.generate),
                "--lengths",
                *map(str, args.lengths),
                "--trace-bytes",
                str(DEFAULT_TRACE_BYTES if args.trace_bytes is None else args.trace_bytes),
                "--ring-kib",
                str(args.ring_kib),
                "--out",
                str(args.compare),
                *(["--cache", str(args.cache)] if args.cache else []),
            ],
            check=True,
            env=dict(os.environ, **weight_environment(control), NEMO_PAGE_ORDER=control.page_order or ""),
        )
    direct = json.loads(args.compare.read_text()) if args.compare else None
    if args.base:
        probe(args.base, args, direct)
        return
    path = Path("model-stats.jsonl")
    with server(flags(args), ready_timeout=args.ready_timeout, stats=path) as base:
        result = probe(base, args, direct)
        Path("served.json").write_text(json.dumps(result))
    stats(path, expect_chunks=max(args.lengths) > args.chunk, users=args.users)


if __name__ == "__main__":
    main()
