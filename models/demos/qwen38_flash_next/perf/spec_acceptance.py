# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline acceptance of greedy speculative decoding with prompt-lookup drafts (tt/speculative.py), from greedy
transcripts: no device. Greedy verification accepts a draft exactly when it equals the plain greedy continuation, so a
transcript of prompt + greedy output fixes how many tokens every verify step would emit.

Inputs (any mix):
- bench golden files (perf/golden.py format: cases -> input_ids [users, isl], tokens [users, n]);
- JSON / JSONL records {"prompt_ids": [...], "output_ids": [...]};
- with --tokenizer: JSON / JSONL records {"prompt": str, "output": str} (e.g. served requests and their completions;
  tokenizing the output text approximates the generated ids).

Prefer transcripts of representative prompts (the evaluation tasks): the bench prompt repeats one paragraph, so the
model copies from its context and prompt lookup looks far better on it than on real requests.

    python -m models.demos.qwen38_flash_next.perf.spec_acceptance golden.pt requests.jsonl --tokenizer $HF_MODEL \
        --k 1 2 3 4 --step-cost 1=1.15 2=1.2 3=1.25 4=1.3

--step-cost k=r: the verify step's time over a plain step's (measured on the device); the report then gives the
expected decode speedup tokens_per_step / r.
"""

import argparse
import json
from pathlib import Path

import torch

from models.demos.qwen38_flash_next.tt.speculative import DEFAULT_MAX_NGRAM, DEFAULT_MIN_NGRAM, simulate


def _records_from_golden(path):
    golden = torch.load(path, map_location="cpu", weights_only=False)
    for case in golden["cases"].values():
        for prompt, out in zip(case["input_ids"].tolist(), case["tokens"].tolist()):
            yield prompt, out


def _records_from_json(path, tokenizer):
    text = Path(path).read_text()
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l]
    for row in rows:
        if "prompt_ids" in row:
            yield row["prompt_ids"], row["output_ids"]
        else:
            assert tokenizer is not None, f"{path}: text records need --tokenizer"
            yield (
                tokenizer.encode(row["prompt"], add_special_tokens=False),
                tokenizer.encode(row["output"], add_special_tokens=False),
            )


def load_records(paths, tokenizer=None):
    for path in paths:
        if str(path).endswith((".pt", ".pth")):
            yield from _records_from_golden(path)
        else:
            yield from _records_from_json(path, tokenizer)


def measure(records, ks, max_ngram=DEFAULT_MAX_NGRAM, min_ngram=DEFAULT_MIN_NGRAM):
    """{k: {tokens, steps, tokens_per_step, draft_acceptance, accepted_hist}} over the records' outputs (the first
    output token comes from the prefill and is not counted)."""
    records = [(p, o) for p, o in records if len(o) > 1]
    result = {}
    for k in ks:
        tokens = steps = accepted = 0
        hist = [0] * (k + 1)
        for prompt, out in records:
            emitted, n_steps, acc = simulate(prompt, out, k, max_ngram, min_ngram)
            assert emitted == [int(t) for t in out], "speculative output differs from the greedy continuation"
            tokens += len(out) - 1
            steps += n_steps
            accepted += sum(acc)
            for a in acc:
                hist[a] += 1
        result[k] = {
            "tokens": tokens,
            "steps": steps,
            "tokens_per_step": tokens / steps if steps else 0.0,
            "draft_acceptance": accepted / (k * steps) if steps else 0.0,
            "accepted_hist": hist,
        }
    return result


def _step_costs(items):
    costs = {}
    for item in items or ():
        k, r = item.split("=")
        costs[int(k)] = float(r)
    return costs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="golden .pt files and / or JSON / JSONL transcripts")
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4], help="draft tokens per verify step")
    p.add_argument("--max-ngram", type=int, default=DEFAULT_MAX_NGRAM)
    p.add_argument("--min-ngram", type=int, default=DEFAULT_MIN_NGRAM)
    p.add_argument("--tokenizer", help="tokenizer (checkpoint dir) for text records")
    p.add_argument("--step-cost", nargs="*", help="k=r: verify step time / plain step time, per k")
    p.add_argument("--output", type=Path, help="write the result as JSON")
    args = p.parse_args(argv)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    records = list(load_records(args.inputs, tokenizer))
    result = measure(records, args.k, args.max_ngram, args.min_ngram)
    costs = _step_costs(args.step_cost)
    print(f"{len(records)} transcripts, prompt lookup n = {args.max_ngram}..{args.min_ngram}")
    print("k  tokens/step  draft acceptance  speedup  accepted drafts per step (0..k)")
    for k, r in result.items():
        speedup = f"{r['tokens_per_step'] / costs[k]:.2f}x" if k in costs else "-"
        print(
            f"{k}  {r['tokens_per_step']:.3f}        {r['draft_acceptance']:.3f}            {speedup:>7}  {r['accepted_hist']}"
        )
        if k in costs:
            r["speedup"] = r["tokens_per_step"] / costs[k]
    if args.output:
        args.output.write_text(json.dumps({"records": len(records), "result": result}, indent=1))


if __name__ == "__main__":
    main()
