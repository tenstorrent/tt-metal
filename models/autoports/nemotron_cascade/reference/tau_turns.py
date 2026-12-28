# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-force observed τ³ prompts and replies, including actual prefix lengths."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from .compare import compare, replay
from .gpqa_diagnostic import scores
from .gpqa_stream import session
from .trajectory import generate


def cases(source, selection):
    """Cross-check the rendered fixture against the relay's compressed ID stream."""
    with selection.open() as f:
        records = [json.loads(line) for line in f]
    selected = {r["index"]: r for r in records}
    assert len(records) == len(selected) and records
    previous = defaultdict(list)
    seen = {}
    with (source / "replies.jsonl").open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if row["task"] == "probe":
                continue
            key = row["task"]
            n = row["prompt_prefix_length"]
            assert 0 <= n <= len(previous[key])
            prompt = previous[key][:n] + row["prompt_suffix_ids"]
            previous[key] = prompt
            assert len(prompt) == row["usage"]["prompt_tokens"]
            if i not in selected:
                continue
            r = selected[i]
            assert row["status"] == 200 and row["finish_reason"] in ("stop", "tool_calls")
            assert r["exact_ids"] and prompt == r["native"] == r["restored"] and key == r["task"]
            assert row["token_ids"] == r["generated_ids"]
            assert row["usage"]["completion_tokens"] == len(row["token_ids"]) > 0
            assert row["request"]["temperature"] == 1 and row["request"]["top_p"] == 0.95
            assert not row["request"].get("chat_template_kwargs")
            split = row["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert 0 <= split < len(prompt) and split % 128 == 0
            full = torch.tensor(prompt + row["token_ids"], dtype=torch.long)
            assert 0 <= full.min() and full.max() < 131072
            pos = torch.arange(len(prompt) - 1, len(full) - 1)
            seen[i] = (full, pos, split, r["eos"])
            if len(seen) == len(selected):
                break
    assert seen.keys() == selected.keys()
    for i, r in selected.items():
        full, pos, split, eos = seen[i]
        print(
            json.dumps(
                dict(
                    index=i,
                    task=r["task"],
                    side=r["side"],
                    prompt=int(pos[0]) + 1,
                    cached=split,
                    predicted=len(pos),
                    sha256=hashlib.sha256(full.numpy().tobytes()).hexdigest(),
                )
            ),
            flush=True,
        )
        yield i, full[:-1].clone(), pos, split, full[pos + 1], eos


def device(samples, output):
    output.mkdir(exist_ok=False)
    with session() as (adapter, cache):
        prefix = adapter.generator.prefix
        for i, tokens, pos, split, _, _ in samples:
            item = dict(tokens=tokens, positions=pos)
            cold = replay(adapter, cache, item, 1024)
            torch.save(cold, output / f"{i}.pt")
            if split:
                # Issue a separate prompt that ends one token after the desired
                # page. This saves the requested recurrent snapshot and fills
                # the same physical KV pages as the subsequent continuation.
                seed = dict(tokens=tokens[: split + 1], positions=torch.tensor([split]))
                replay(adapter, cache, seed, 1024)
                assert prefix.clip(tokens, split) == split
                before = prefix.hits
                restored = replay(adapter, cache, item, 1024, restore=split)
                assert prefix.hits == before + 1
                torch.testing.assert_close(restored, cold, atol=0, rtol=0)
            print(json.dumps(dict(index=i, matching_logits=cold.numel() if split else 0)), flush=True)


def observations(z, target, eos):
    p = z[0].double().softmax(0)
    return dict(
        first_top=int(p.argmax()),
        first_id=int(target[0]),
        first_prob=float(p[target[0]]),
        first_eos=float(p[eos].sum()),
        **scores(z, target, eos, {}),
    )


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    samples = list(cases(args.source, args.selection))
    if args.device:
        device(samples, args.device)
        return
    if args.check:
        return
    args.output.mkdir(exist_ok=True)
    for i, tokens, pos, _, target, eos in samples:
        path = args.output / f"{i}.pt"
        if args.weights and not path.exists():
            mask = torch.zeros_like(tokens, dtype=torch.bool)
            mask[pos] = True
            generate(args.weights, path, tokens, mask, pos)
        gold = torch.load(path, mmap=True, weights_only=True)
        assert torch.equal(gold["positions"], pos) and torch.equal(gold["tokens"], tokens)
        assert torch.equal(gold["score_mask"], torch.ones_like(pos, dtype=torch.bool))
        record = dict(index=i, fp32=observations(gold["logits"], target, eos))
        if args.compare:
            tt = torch.load(args.compare / path.name, mmap=True, weights_only=True)
            record.update(compare(tt, gold, aggregate=True), adapter=observations(tt, target, eos))
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="τ³ suite directory with original ID records")
    p.add_argument("selection", type=Path, help="Output of evals/residual_tau.py for the selected reply indices")
    p.add_argument("output", type=Path, help="CPU trajectory directory")
    p.add_argument("--threads", type=int, default=4)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path, help="Original checkpoint for CPU teacher forcing")
    mode.add_argument("--device", type=Path, help="Capture and verify adapter logits inside job.py")
    mode.add_argument("--compare", type=Path, help="Read and compare stored adapter logits on CPU")
    mode.add_argument("--check", action="store_true", help="Only validate the selected ID streams")
    run(p.parse_args())
