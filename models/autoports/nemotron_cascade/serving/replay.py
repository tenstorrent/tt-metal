# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Freeze, replay and compare the two full short SWE trajectories through vLLM."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import requests

from .measure import API, SERVED

VOCAB = 131072
CANONICAL_COUNT = 20174
EXPECTED_TURNS = {"0": 54, "1": 17}


def messages(source):
    result = []
    for item in source:
        row = dict(item)
        if row["role"] == "assistant":
            if "reasoning" in item:
                row["reasoning_content"] = item["reasoning"]
            row["tool_calls"] = []
            for call in item["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
                row["tool_calls"].append(dict(function=function))
        result.append(row)
    return result


def records(path):
    # U+0085, U+2028 and U+2029 are legal inside raw JSON strings.
    # Iterate bytes on LF only so the original reply stays one record.
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def prepare(source, out):
    from transformers import AutoTokenizer

    checkpoint = (
        Path(__file__).resolve().parents[5]
        / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    def render(history, tools, add_generation_prompt):
        return tokenizer.apply_chat_template(
            messages(history),
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=True,
            truncate_history_thinking=False,
        )

    turns = Counter()
    cases = []
    for row in records(source):
        task = row["task"]
        if task == "probe":
            continue
        request = row["request"]
        assert task in EXPECTED_TURNS and row["finish_reason"] == "tool_calls"
        prompt = render(request["messages"], request["tools"], True)
        complete = render(request["messages"] + [row["message"]], request["tools"], False)
        assert complete.startswith(prompt) and complete.endswith("<|im_end|>\n")
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        # The history separator after the stop token is not a generated token.
        reply_ids = tokenizer.encode(complete[len(prompt) : -1], add_special_tokens=False)
        assert len(prompt_ids) == row["usage"]["prompt_tokens"]
        assert len(reply_ids) == row["usage"]["completion_tokens"]
        cases.append(dict(task=task, turn=turns[task], prompt=prompt_ids, reply=reply_ids))
        turns[task] += 1
    assert turns == EXPECTED_TURNS and sum(len(r["reply"]) for r in cases) == CANONICAL_COUNT
    save(cases, out)


def prepare_recorded(source, out):
    from ..evals.relay import read_replay

    expected = Counter(r["task"] for r in records(source) if r["task"] != "probe")
    assert set(expected) == set(EXPECTED_TURNS)
    turns = Counter()
    cases = []
    for row, prompt, reply in read_replay(source):
        task = row["task"]
        cases.append(dict(task=task, turn=turns[task], prompt=prompt, reply=reply))
        turns[task] += 1
    assert turns == expected
    save(cases, out)


def save(cases, out):
    count = validate(cases)
    with out.open("x") as f:
        for case in cases:
            print(json.dumps(case, separators=(",", ":")), file=f)
    print("Frozen SWE teacher turns", len(cases), "tokens", count, "plan SHA256", digest(out))


def validate(cases):
    turns = Counter()
    count = 0
    for case in cases:
        task = case["task"]
        assert case["turn"] == turns[task]
        assert case["prompt"] and case["reply"]
        for ids in (case["prompt"], case["reply"]):
            assert min(ids) >= 0 and max(ids) < VOCAB
        turns[task] += 1
        count += len(case["reply"])
    assert set(turns) == set(EXPECTED_TURNS)
    return count


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_path(folder, count, width=VOCAB):
    paths = [folder / name for name in ("teacher-logits.bf16", "teacher-logits.fp32")]
    files = [path for path in paths if path.exists()]
    if len(files) != 1:
        raise ValueError("Expected exactly one teacher logit capture")
    path = files[0]
    assert path.stat().st_size == count * width * (4 if path.suffix == ".fp32" else 2)
    return path


def capture_logits(folder, count, width=VOCAB):
    import torch

    path = capture_path(folder, count, width)
    dtype = torch.float32 if path.suffix == ".fp32" else torch.bfloat16
    return torch.from_file(str(path), size=count * width, dtype=dtype).view(count, width)


def replay():
    path = Path("teacher-plan.jsonl")
    print("Replaying plan SHA256", digest(path), flush=True)
    count = 0
    cases = list(records(path))
    total = validate(cases)
    with Path("teacher-requests.jsonl").open("x") as responses:
        for case in cases:
            expected = case["reply"]
            start = time.perf_counter()
            result = requests.post(
                API + "/completions",
                json=dict(
                    model=SERVED,
                    prompt=case["prompt"],
                    max_tokens=len(expected),
                    return_token_ids=True,
                    add_special_tokens=False,
                    temperature=0,
                    logprobs=1,
                    ignore_eos=True,
                    cache_salt=f"cascade-teacher-{case['task']}",
                ),
                timeout=(10, 600),
            )
            result.raise_for_status()
            data = result.json()
            actual = data["choices"][0]["token_ids"]
            assert actual == expected
            usage = data["usage"]
            assert usage["prompt_tokens"] == len(case["prompt"]) and usage["completion_tokens"] == len(expected)
            count += len(actual)
            capture_path(Path.cwd(), count)
            record = dict(
                task=case["task"], turn=case["turn"], id=data["id"], usage=usage, elapsed=time.perf_counter() - start
            )
            print(json.dumps(record), file=responses, flush=True)
            print("Verified teacher turn", case["task"], case["turn"], "total rows", count, flush=True)
    assert count == total


def compare(control, trial, out, *, equal_columns=0):
    import torch

    torch.set_num_threads(4)
    left, right = [d / "teacher-plan.jsonl" for d in (control, trial)]
    assert digest(left) == digest(right)
    cases = list(records(left))
    total = validate(cases)
    arrays = [capture_logits(folder, total) for folder in (control, trial)]
    if equal_columns:
        if not 1 <= equal_columns <= VOCAB // 4:
            raise ValueError("Invalid count of retained BF16 columns")
        # Interpret raw bits so a sign change on a zero is also detected.
        for start in range(0, total, 128):
            left, right = [
                a[start : start + 128].view(-1, 4, VOCAB // 4)[:, :, :equal_columns].float().view(torch.int32)
                for a in arrays
            ]
            if not torch.equal(left, right):
                raise ValueError(f"Retained BF16 logits differ within the first {equal_columns} columns per rank")
        print(json.dumps(dict(equal_columns_per_rank=equal_columns, exact_logits=total * 4 * equal_columns)))
    index = 0
    summaries = {}
    with out.open("x") as f:
        for case in cases:
            task = case["task"]
            values = summaries.setdefault(task, [])
            n = len(case["reply"])
            for offset in range(0, n, 32):
                size = min(32, n - offset)
                a, b = [array[index : index + size].double() for array in arrays]
                log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
                kl = (log_a.exp() * (log_a - log_b)).sum(-1)
                assert torch.isfinite(kl).all() and kl.min() >= -1e-10
                ids, other_ids = a.argmax(-1), b.argmax(-1)
                for j, (x, y, k) in enumerate(zip(ids.tolist(), other_ids.tolist(), kl.tolist(), strict=True)):
                    result = dict(task=task, turn=case["turn"], token=offset + j, control=x, trial=y, kl=k)
                    margin = float(a[j, x] - a[j, y]) if x != y else 0.0
                    assert margin >= 0
                    print(json.dumps(dict(result, control_margin=margin)), file=f)
                    values.append((x == y, k, margin))
                index += size
    assert index == total
    for task, values in [*summaries.items(), ("total", sum(summaries.values(), []))]:
        scores = torch.tensor(values, dtype=torch.float64)
        kl = scores[:, 1]
        print(
            json.dumps(
                dict(
                    task=task,
                    tokens=len(values),
                    top1=scores[:, 0].mean().item(),
                    different=int((scores[:, 0] == 0).sum().item()),
                    tied_differences=int(((scores[:, 0] == 0) & (scores[:, 2] == 0)).sum().item()),
                    largest_control_margin=scores[:, 2].max().item(),
                    mean=kl.mean().item(),
                    p95=kl.quantile(0.95).item(),
                    maximum=kl.max().item(),
                )
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    freeze = commands.add_parser("prepare")
    freeze.add_argument("source", type=Path)
    freeze.add_argument("out", type=Path)
    freeze.add_argument("--recorded-ids", action="store_true")
    commands.add_parser("replay")
    score = commands.add_parser("compare")
    score.add_argument(
        "--equal-columns",
        type=int,
        default=0,
        help="Check first N columns of every rank, 2048 for BF16 vs mixed and 32768 for unchanged math",
    )
    for name in ("control", "trial", "out"):
        score.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        (prepare_recorded if args.recorded_ids else prepare)(args.source, args.out)
    elif args.command == "replay":
        replay()
    else:
        compare(args.control, args.trial, args.out, equal_columns=args.equal_columns)


if __name__ == "__main__":
    main()
