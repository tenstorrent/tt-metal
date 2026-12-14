# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GPQA multiple-choice evaluation of the gpt-oss demo (text_demo.py batch128 with GPT_OSS_DEMO_PROMPTS).

    # 1. prompts (OpenAI simple-evals GPQA template; choices as shuffled in the source)
    python models/demos/gpt_oss/tools/gpqa_eval.py prompts --out gpqa_prompts.json
    # 2. generate on the device
    GPT_OSS_DEMO_PROMPTS=gpqa_prompts.json GPT_OSS_DEMO_OUTPUT_JSON=out.json GPT_OSS_DEMO_MAX_TOKENS=16384 \\
        pytest models/demos/gpt_oss/demo/text_demo.py -k "4x8 and batch128 and not logprobs"
    # 3. score
    python models/demos/gpt_oss/tools/gpqa_eval.py score --prompts gpqa_prompts.json out.json [other_out.json ...]

Source: a datasets Arrow file with input_question / input_choice_list / input_correct_responses columns (the GPQA
main set, 448 questions, of meta-llama/Llama-3.1-*-Instruct-evals "gpqa__details"), or a JSON list of
{"question", "choices": {"A": ...}, "answer": "A"}.
"""

import argparse
import glob
import json
import re

QUERY_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
    "{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)
DEFAULT_SOURCE = (
    "/proj_sw/user_dev/hf_data/datasets/meta-llama___llama-3.1-70_b-instruct-evals/"
    "Llama-3.1-70B-Instruct-evals__gpqa__details/0.0.0/*/llama-3.1-70_b-instruct-evals-latest.arrow"
)
ANSWER_RE = re.compile(r"(?i)\**answer\**\s*[:：]\s*\**\s*\(?\$?\s*([A-D])\b")


def load_source(path):
    if path.endswith(".json"):
        return json.load(open(path))
    import pyarrow as pa

    path = glob.glob(path)[0]
    try:
        table = pa.ipc.open_stream(open(path, "rb")).read_all()
    except pa.ArrowInvalid:
        table = pa.ipc.open_file(path).read_all()
    rows = table.select(["input_question", "input_choice_list", "input_correct_responses"]).to_pylist()
    return [
        {"question": r["input_question"], "choices": r["input_choice_list"], "answer": r["input_correct_responses"][0]}
        for r in rows
    ]


def final_text(output):
    """The final-channel text of a harmony-format completion (the whole text when there is no final channel)."""
    marker = "<|channel|>final<|message|>"
    if marker in output:
        output = output.rsplit(marker, 1)[1]
    for end in ("<|return|>", "<|end|>"):
        output = output.split(end, 1)[0]
    return output


def extract_choice(output):
    matches = ANSWER_RE.findall(final_text(output))
    return matches[-1].upper() if matches else None


def cmd_prompts(args):
    items = load_source(args.source)
    if args.limit:
        items = items[: args.limit]
    prompts = [
        {"prompt": QUERY_TEMPLATE.format(question=it["question"].strip(), **it["choices"]), "answer": it["answer"]}
        for it in items
    ]
    json.dump(prompts, open(args.out, "w"), indent=1)
    print(f"wrote {len(prompts)} prompts to {args.out}")


def cmd_score(args):
    prompts = json.load(open(args.prompts))
    answers = [p["answer"] for p in prompts]
    results = {}
    for path in args.outputs:
        outs = {o["index"]: o for o in json.load(open(path))}
        correct = no_answer = unfinished = 0
        for i, gold in enumerate(answers):
            o = outs.get(i)
            pred = extract_choice(o["output"]) if o else None
            correct += pred == gold
            no_answer += pred is None
            unfinished += bool(o) and not o.get("finished", True)
        n = len(answers)
        tokens = [o["num_generated_tokens"] for o in outs.values()]
        results[path] = {"correct": correct, "n": n, "missing": n - len(outs)}
        print(
            f"{path}: accuracy {correct}/{n} = {100 * correct / n:.2f}%  (no parsable answer: {no_answer}, "
            f"hit token limit: {unfinished}, missing: {n - len(outs)}, mean generated tokens: "
            f"{sum(tokens) / max(len(tokens), 1):.0f})"
        )
    if len(args.outputs) == 2:
        a, b = (json.load(open(p)) for p in args.outputs)
        pa = {o["index"]: extract_choice(o["output"]) == answers[o["index"]] for o in a}
        pb = {o["index"]: extract_choice(o["output"]) == answers[o["index"]] for o in b}
        common = sorted(set(pa) & set(pb))
        b01 = sum(pa[i] and not pb[i] for i in common)
        b10 = sum(pb[i] and not pa[i] for i in common)
        print(f"paired: only first correct {b01}, only second correct {b10} (McNemar discordant pairs)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--source", default=DEFAULT_SOURCE)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_prompts)
    s = sub.add_parser("score")
    s.add_argument("--prompts", required=True)
    s.add_argument("outputs", nargs="+")
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
