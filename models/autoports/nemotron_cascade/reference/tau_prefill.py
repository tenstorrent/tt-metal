# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only next-token diagnostics from locally reconstructed tau prompts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from .goldens import Checkpoint
    from .streaming import streamed_block
else:
    from goldens import Checkpoint
    from streaming import streamed_block


def cases(path, side, suffix, candidate_stop=False):
    for i, line in enumerate(path.read_text().splitlines()):
        sample = json.loads(line)
        if len(sample["native"]) != sample["prompt_tokens"]:
            raise ValueError(f"Prompt usage mismatch for record {i}")
        if side and sample["side"] != side:
            continue
        if candidate_stop:
            generated = sample["generated_ids"]
            if len(generated) + 1 != sample["completion_tokens"]:
                raise ValueError("Expected all completion IDs except one candidate stop")
            yield i, "retokenized_stop", sample["native"] + generated, sample
            continue
        if suffix:
            generated = sample.get("generated_ids")
            if generated:
                if len(generated) != sample["completion_tokens"] or len(generated) < 256:
                    raise ValueError("Reconstructed completion length differs from usage or is too short")
                yield i, "retokenized", sample["native"] + generated, sample
            continue
        for form in ("native", "restored"):
            if sample.get(form):
                yield i, form, sample[form], sample


def repetition(ids):
    # Find the nearest earlier occurrence of the final 128 IDs. Walk
    # backwards to the first ID of uninterrupted equality at this lag.
    lag = next((i for i in range(1, len(ids) - 127) if ids[-128:] == ids[-128 - i : -i]), None)
    if lag is None:
        return None, None
    start = len(ids) - 128
    while start > lag and ids[start - 1] == ids[start - 1 - lag]:
        start -= 1
    return lag, start


def summarize(logits, tokens, suffix, eos):
    probs = logits.softmax(-1)
    top = logits.argmax(-1)
    stop = probs[:, eos].sum(-1)
    if not suffix:
        best = int(top[0])
        eos_rank = int((logits[0] > logits[0, eos].max()).sum()) + 1
        values = logits[0].topk(2).values
        return dict(
            top_id=best,
            p_top=float(probs[0, best]),
            top_is_eos=best in eos,
            margin=float(values[0] - values[1]),
            p_eos=float(stop.item()),
            eos_rank=eos_rank,
            p_by_eos={k: float(probs[0, k]) for k in eos},
        )
    actual = tokens[-128:]
    likelihood = probs.gather(1, actual[:, None]).squeeze(-1)
    return dict(
        scored=len(actual),
        distinct=int(actual.unique().numel()),
        top_matches=int(top.eq(actual).sum()),
        top_is_eos=int(torch.isin(top, torch.tensor(eos)).sum()),
        p_actual_mean=float(likelihood.mean()),
        p_actual_min=float(likelihood.min()),
        p_eos_mean=float(stop.mean()),
        p_eos_max=float(stop.max()),
    )


@torch.inference_mode()
def probe(weights, path, output, side=None, suffix=False, candidate_stop=False):
    started_at = time.monotonic()
    eos = json.loads((weights / "generation_config.json").read_text())["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else list(eos)
    model = Checkpoint(weights)
    inputs = {}
    labels = {}
    ranges = {}
    for i, form, ids, sample in cases(path, side, suffix, candidate_stop):
        if sample["eos"] != eos:
            raise ValueError("EOS mismatch with checkpoint")
        tokens = torch.tensor(ids, dtype=torch.int64)
        if tokens.ndim != 1 or not 0 < tokens.numel() <= model.config.max_position_embeddings:
            raise ValueError(f"Invalid ID sequence in case {i}")
        digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
        inputs[digest] = tokens
        label = dict(
            index=sample["index"],
            side=sample["side"],
            kind=sample["kind"],
            form=form,
            api_length=sample["prompt_tokens"],
            length=len(ids),
            digest=digest,
        )
        if suffix:
            native = sample["prompt_tokens"]
            lag, start = repetition(sample["generated_ids"])
            label.update(lag=lag, repeat_from=start)
            windows = {"ending": len(ids) - 128}
            if start is not None:
                windows.update(first=native + start - lag, repeated=native + start)
            ranges[digest] = windows
        else:
            ranges[digest] = {"prompt": len(ids)}
        labels.setdefault(digest, []).append(label)
    if not inputs:
        raise ValueError("No matching diagnostics")
    print(f"Distinct sequences={len(inputs)} input_ids={sum(map(len,inputs.values()))} eos={eos}", flush=True)
    embedding = model.weight("backbone.embeddings.weight")
    hidden = {key: F.embedding(ids, embedding) for key, ids in inputs.items()}
    del embedding
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        for x in hidden.values():
            streamed_block(layer, x)
            if not all(torch.isfinite(part).all() for part in x.split(8192)):
                raise ArithmeticError(f"Nonfinite values at layer {i}")
        del layer
        print(f"Layer {i} {kind} elapsed={time.monotonic()-started_at:.2f}s", flush=True)
    # The last prompt ID predicts the first reply ID. For suffixes,
    # score only inputs whose next token is in the final 128 IDs.
    if suffix:
        selected = torch.cat([x[pos - 1 : pos + 127] for key, x in hidden.items() for pos in ranges[key].values()])
    else:
        selected = torch.cat([x[-1:] for x in hidden.values()])
    logits = model.logits(selected)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite logits")
    by_digest = {}
    blocks = iter(logits.split(128 if suffix else 1))
    for key, windows in ranges.items():
        by_digest[key] = {}
        for window, pos in windows.items():
            z = next(blocks)
            by_digest[key][window] = z
            metrics = summarize(z, inputs[key][pos : pos + 128], suffix, eos)
            for label in labels[key]:
                print(json.dumps(dict(**label, window=window, begin=pos, **metrics)), flush=True)
    if not suffix:
        by_digest = {key: value["prompt"] for key, value in by_digest.items()}
    torch.save(dict(labels=labels, logits=by_digest, eos=eos, ranges=ranges), output)
    print(f"Done elapsed={time.monotonic()-started_at:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", choices=("user", "agent"))
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--suffix", action="store_true")
    window.add_argument(
        "--candidate-stop",
        action="store_true",
        help="Predict the final ID given the reconstructed completion before a single stop",
    )
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    probe(args.weights, args.cases, args.output, args.side, args.suffix, args.candidate_stop)


if __name__ == "__main__":
    main()
