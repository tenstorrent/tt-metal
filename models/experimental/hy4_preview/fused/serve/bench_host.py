# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host cost of a request on the serving path, per prompt size: JSON, chat template, tokenising (whole and
incremental), the prefix search, detokenising. CPU only, one thread.

Input: request bodies captured from the AgentX client (``server.py --dump-bodies DIR``, or the capture of
2026-11-20 in generated/hy4_preview/serve_runs/capture1/bodies), in arrival order. Every body is put through the
incremental encoder in that order (as the server does); the requests nearest to the target sizes that CONTINUE a
conversation are then measured again in detail, each with the conversation's previous prompt as the stored one.

    PYTHONPATH=<tree> python bench_host.py [--bodies DIR] [--targets 37000 94000 225000 756000] [--out host.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import orjson

from models.experimental.hy4_preview.fused.kv_store.manager import PrefixIndex
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder
from models.experimental.hy4_preview.fused.serve.scheduler import ChainIndex, block_chain, common_prefix

MODEL = "/path/to/Hy4-preview"


def best(fn, n=3):
    """Shortest of n runs, seconds, and the last result."""
    out, t = None, float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        t = min(t, time.perf_counter() - t0)
    return t, out


def other_thread_share(fn) -> float:
    """Fraction of full speed at which another Python thread runs while ``fn`` does (1: the GIL is released)."""
    count, stop = [0], [False]

    def spin():
        while not stop[0]:
            count[0] += 1

    th = threading.Thread(target=spin)
    th.start()
    time.sleep(0.2)
    c0, t0 = count[0], time.perf_counter()
    time.sleep(0.2)
    alone = (count[0] - c0) / (time.perf_counter() - t0)
    c0, t0 = count[0], time.perf_counter()
    fn()
    during = (count[0] - c0) / (time.perf_counter() - t0)
    stop[0] = True
    th.join()
    return during / alone


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", default="generated/hy4_preview/serve_runs/capture1/bodies")
    ap.add_argument("--targets", type=int, nargs="+", default=[37000, 94000, 225000, 756000])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    files = sorted(Path(args.bodies).glob("*.json"))
    enc = PromptEncoder(MODEL)
    whole = PromptEncoder(MODEL, incremental=False)
    # pass 1: every body in arrival order through the incremental encoder; who continues whom
    seen = []  # (file, tokens, reused, index of the previous prompt of the conversation or None, seconds)
    last_of = {}  # first 200 characters of the first message -> index of the conversation's latest request
    t_inc = 0.0
    for i, f in enumerate(files):
        body = orjson.loads(f.read_bytes())
        first = body["messages"][0]["content"]
        cid = first[:200] if isinstance(first, str) else json.dumps(first)[:200]
        t0 = time.perf_counter()
        e = enc.prepare(body)
        dt = time.perf_counter() - t0
        t_inc += dt
        seen.append((f, len(e.ids), e.reused_tokens, last_of.get(cid), dt))
        last_of[cid] = i
    cont = [s for s in seen if s[2] > 0]
    new = [s[1] - s[2] for s in cont]
    print(f"{len(seen)} bodies, {len(cont)} continue a stored prompt; tokens tokenised per continuation: "
          f"p50 {int(statistics.median(new))}, mean {int(statistics.fmean(new))}, max {max(new)}; "
          f"host template + incremental encode: p50 {statistics.median(s[4] for s in cont) * 1e3:.1f} ms, "
          f"mean {statistics.fmean(s[4] for s in cont) * 1e3:.1f} ms, max {max(s[4] for s in cont) * 1e3:.1f} ms; "
          f"encoder {enc.stats}")  # fmt: skip
    rows = []
    for target in args.targets:
        i = min(
            (k for k, s in enumerate(seen) if s[3] is not None and s[2] > 0), key=lambda k: abs(seen[k][1] - target)
        )
        f, n_tok, _, prev, _ = seen[i]
        raw, raw_prev = f.read_bytes(), seen[prev][0].read_bytes()
        r = {"target": target, "file": f.name, "bytes": len(raw)}
        r["json_s"], body = best(lambda: orjson.loads(raw))
        r["template_s"], text = best(lambda: whole.render(body))
        r["chars"], r["messages"] = len(text), len(body["messages"])
        r["encode_whole_s"], ids = best(lambda: whole.encode_whole(text), 2)
        r["tokens"] = len(ids)
        r["encode_whole_gil_held_s"], _ = best(lambda: whole.tokenizer.encode(text, add_special_tokens=False).ids, 1)
        r["other_thread_share_encode"] = other_thread_share(
            lambda: whole.tokenizer.encode(text, add_special_tokens=False)
        )
        r["other_thread_share_batch_fast"] = other_thread_share(lambda: whole.encode_whole(text))
        # incremental: the conversation's previous prompt is the stored one
        prev_text = whole.render(orjson.loads(raw_prev))
        inc_t, parts = [], None
        for _ in range(3):
            one = PromptEncoder(MODEL)
            one.encode(prev_text)
            t0 = time.perf_counter()
            e = one.encode(text)
            inc_t.append(time.perf_counter() - t0)
            parts = e
        assert np.array_equal(parts.ids, ids), "incremental ids differ from the whole tokenisation"
        r["encode_incremental_s"] = min(inc_t)
        r["incremental_parts_s"] = parts.timing
        r["new_tokens"] = len(ids) - parts.reused_tokens
        # the store's prefix search, as shipped (PrefixIndex on a list of ints) and with chains from the host
        prev_ids = whole.encode_whole(prev_text)
        index = PrefixIndex()
        r["prefix_register_s"], _ = best(lambda: index.register("c", prev_ids.tolist()), 2)
        r["prefix_match_s"], hit = best(lambda: index.match(ids.tolist()), 2)
        r["tolist_s"], _ = best(lambda: ids.tolist(), 2)
        r["block_chain_whole_s"], chain = best(lambda: block_chain(ids))
        prev_chain = block_chain(prev_ids)
        r["exact_prefix_s"], shared = best(lambda: common_prefix(prev_ids, ids))
        r["shared_tokens"] = shared
        r["block_chain_incremental_s"], chain2 = best(lambda: block_chain(ids, reuse=prev_chain, reuse_tokens=shared))
        assert chain == chain2 == index.chain(ids.tolist())
        ci = ChainIndex()
        ci.register_chain("c", prev_chain)
        r["chain_match_s"], hit2 = best(lambda: ci.match_chain(chain))
        assert hit == hit2
        # output side
        d = enc.detokenizer()
        sample = ids[-4000:].tolist()
        t0 = time.perf_counter()
        for t in sample:
            d.step(t)
        r["detok_per_token_s"] = (time.perf_counter() - t0) / len(sample)
        base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "tencent/Hy4-preview"}
        t0 = time.perf_counter()
        for _ in range(4000):
            (
                b"data: "
                + orjson.dumps(
                    {**base, "choices": [{"index": 0, "delta": {"content": " word"}, "finish_reason": None}]}
                )
                + b"\n\n"
            )
        r["sse_chunk_s"] = (time.perf_counter() - t0) / 4000
        rows.append(r)
        print(json.dumps(r), flush=True)

    def ms(x):
        return f"{x * 1e3:.1f}" if x >= 1e-4 else f"{x * 1e3:.3f}"

    print()
    print("| prompt tokens (target) | " + " | ".join(f"{r['tokens']:,} ({r['target'] // 1000}K)" for r in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for label, key in [
        ("body, bytes", None), ("JSON parse (orjson), ms", "json_s"), ("chat template, ms", "template_s"),
        ("tokenise whole, `encode` (holds the GIL), ms", "encode_whole_gil_held_s"),
        ("tokenise whole, `encode_batch_fast` (GIL released), ms", "encode_whole_s"),
        ("tokenise incrementally (lookup + tail + chains), ms", "encode_incremental_s"),
        ("new tokens tokenised", None), ("PrefixIndex.match as shipped (list of ints), ms", "prefix_match_s"),
        ("PrefixIndex.register as shipped, ms", "prefix_register_s"),
        ("block chain, whole prompt (numpy), ms", "block_chain_whole_s"),
        ("block chain, new blocks only, ms", "block_chain_incremental_s"), ("chain lookup in the index, ms", "chain_match_s"),
        ("exact common prefix with the stored ids, ms", "exact_prefix_s"),
        ("detokenise, us per token", "detok_per_token_s"), ("SSE chunk (JSON), us per token", "sse_chunk_s"),
    ]:  # fmt: skip
        if key is None:
            cells = [f"{r['bytes']:,}" if label.startswith("body") else f"{r['new_tokens']:,}" for r in rows]
        elif "per token" in label:
            cells = [f"{r[key] * 1e6:.2f}" for r in rows]
        else:
            cells = [ms(r[key]) for r in rows]
        print(f"| {label} | " + " | ".join(cells) + " |")
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "bodies": args.bodies,
                    "all": {"n": len(seen), "continuations": len(cont), "encoder": enc.stats},
                    "rows": rows,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
