# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct and score selected GPQA reply windows without printing response text."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

if __package__:
    from .tau_prefill import repetition
    from .trajectory import generate
else:
    from tau_prefill import repetition
    from trajectory import generate


def reconstruct(weights, run, task):
    # Iterate JSON lines by LF. A prompt contains U+2028.
    with (run / "replies.jsonl").open() as source:
        (row,) = [r for r in map(json.loads, source) if r["task"] != "probe" and int(r["task"]) == task]
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    request = row["request"]
    assert row["status"] == 200 and request["temperature"] == 1 and request["top_p"] == 0.95
    assert request["top_k"] == -1 and not request.get("chat_template_kwargs")
    prompt = tokenizer.apply_chat_template(
        request["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert prompt.endswith("<|im_start|>assistant\n<think>")
    message = row["message"]
    stopped = row["finish_reason"] == "stop"
    assert stopped or row["finish_reason"] == "length"
    reply = message["reasoning"] or ""
    if stopped:
        assert message["content"]
        reply += "</think>" + message["content"]
    else:
        assert not message["content"]

    def ids(text):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        assert tokenizer.decode(encoded, skip_special_tokens=False, clean_up_tokenization_spaces=False) == text
        return encoded

    initial = ids(prompt)
    output = ids(reply)
    assert initial + output == ids(prompt + reply)
    assert len(initial) == row["usage"]["prompt_tokens"]
    n = row["usage"]["completion_tokens"]
    eos = json.loads((weights / "generation_config.json").read_text())["eos_token_id"]
    assert isinstance(eos, list) and len(output) >= 256
    windows = {"tail": len(output) - 128}
    info = dict(
        task=task,
        prompt=len(initial),
        retokenized=len(output),
        usage=n,
        omitted_stop=int(stopped),
        delta=len(output) + int(stopped) - n,
        finish=row["finish_reason"],
        text_roundtrip=True,
    )
    options = {}
    if stopped:
        assert info["delta"] == 0
        (close,) = ids("</think>")
        boundary = output.index(close)
        windows["closing"] = boundary - 127
        assert len(output) == len(ids(message["reasoning"])) + 1 + len(ids(message["content"]))
        for letter in "ABCD":
            (value,) = ids(" " + letter)
            options[letter] = value
        assert output[-1] in options.values()
        info["closing"] = boundary
    else:
        assert n == 65536
        lag, start = repetition(output)
        assert lag and start and output[start:] == output[start - lag : -lag]
        windows["onset"] = start - 64
        info.update(lag=lag, repeat_from=start, repeat_count=len(output) - start)
    tokens = torch.tensor(initial + output, dtype=torch.long)
    info["id_sha256"] = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    print(json.dumps(info), flush=True)
    rows = {}
    for tag, offset in windows.items():
        assert 0 <= offset <= len(output) - 128
        # A next-token target at k is read at the preceding input k-1.
        pos = len(initial) + offset - 1
        rows[tag] = torch.arange(pos, pos + 128)
    return tokens, rows, info, eos, options


def scores(z, targets, eos, options):
    assert z.ndim == 2 and z.shape[0] == targets.numel() and torch.isfinite(z).all()
    p = z.double().softmax(dim=1)
    obs = p.gather(1, targets[:, None])
    bigger = p > obs
    out = dict(
        rows=len(targets),
        top_matches=int((p.argmax(dim=1) == targets).sum()),
        mean_p=float(obs.mean()),
        min_p=float(obs.min()),
        max_rank=int(bigger.sum(dim=1).max()) + 1,
        outside_p95=int(((bigger * p).sum(dim=1) >= 0.95).sum()),
        max_eos=float(p[:, eos].sum(dim=1).max()),
        final_observed=int(targets[-1]),
        final_top=int(p[-1].argmax()),
        final_p=float(obs[-1]),
    )
    if options:
        out["choices"] = {name: float(p[-1, index]) for name, index in options.items()}
    return out


def report(path, directory=None):
    item = torch.load(path, weights_only=True, mmap=True)
    source = {"fp32": item["logits"]}
    if directory:
        source["device"] = torch.load(directory / (path.stem + "-cold.pt"), weights_only=True, mmap=True)
    groups = {"all": slice(None)}
    if item["window"] == "onset":
        groups.update(before=slice(0, 64), entry=slice(64, 80), after=slice(80, 128))
    for label, region in groups.items():
        targets = item["targets"][region]
        entry = dict(task=item["task"], window=item["window"], region=label, at=int(item["positions"][region][0] + 1))
        for name, z in source.items():
            score = scores(z[region], targets, item["eos"], item["options"])
            print(json.dumps(dict(**entry, source=name, **score)), flush=True)
        if directory:
            f, d = [z[region].double().log_softmax(-1) for z in source.values()]
            kl = (f.exp() * (f - d)).sum(dim=1)
            print(
                json.dumps(
                    dict(
                        **entry,
                        kl_mean=float(kl.mean()),
                        kl_p95=float(kl.quantile(0.95)),
                        kl_max=float(kl.max()),
                        matches=int((f.argmax(-1) == d.argmax(-1)).sum()),
                    )
                ),
                flush=True,
            )


def run(args):
    torch.set_num_threads(args.threads)
    if args.logits_dir is not None:
        paths = sorted(args.output.glob(f"gpqa-{args.task}-*.pt"))
        if len(paths) != 2:
            raise FileNotFoundError("Expected both generated reply fixtures")
        for path in paths:
            report(path, args.logits_dir)
        return
    tokens, windows, info, eos, options = reconstruct(args.weights, args.run, args.task)
    if args.check_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"joint-{args.task}.pt"
    selected = torch.unique(torch.cat(list(windows.values())), sorted=True)
    generate(args.weights, path, tokens[:-1], torch.ones(len(tokens) - 1, dtype=torch.bool), selected)
    joint = torch.load(path, weights_only=True, mmap=True)
    for tag, positions in windows.items():
        end = int(positions[-1]) + 1
        golden = dict(
            task=args.task,
            window=tag,
            tokens=tokens[:end].clone(),
            targets=tokens[positions + 1],
            eos=eos,
            options=options if tag == "tail" else {},
            positions=positions,
            logits=joint["logits"][torch.searchsorted(selected, positions)],
            score_mask=torch.ones(128, dtype=torch.bool),
            metadata=info,
        )
        dest = args.output / f"gpqa-{args.task}-{tag}.pt"
        torch.save(golden, dest)
        report(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--logits-dir", type=Path)
    run(parser.parse_args())
