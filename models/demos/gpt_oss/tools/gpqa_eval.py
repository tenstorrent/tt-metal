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

Multiple-choice log-likelihood mode (one prefill per question, no decode): the prompt is the rendered chat with the
assistant's final channel opened and "Answer:" pre-filled; the score is the next-token log-prob of " A" .. " D".

    python models/demos/gpt_oss/tools/gpqa_eval.py prompts --mode mc --out gpqa_mc.json
    GPT_OSS_DEMO_PROMPTS=gpqa_mc.json GPT_OSS_DEMO_OUTPUT_JSON=out.json GPT_OSS_DEMO_PREFILL_ONLY=1 \
        GPT_OSS_HOST_SAMPLING=1 pytest models/demos/gpt_oss/demo/text_demo.py -k "4x8 and batch128 and not logprobs"
    python models/demos/gpt_oss/tools/gpqa_eval.py score --prompts gpqa_mc.json out.json [other_out.json]

Source: a datasets Arrow file with input_question / input_choice_list / input_correct_responses columns (the GPQA
main set, 448 questions, of meta-llama/Llama-3.1-*-Instruct-evals "gpqa__details"), or a JSON list of
{"question", "choices": {"A": ...}, "answer": "A"}.
"""

import argparse
import glob
import json
import os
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
MC_TEMPLATE = (
    "Given the following question and four candidate answers (A, B, C and D), choose the best answer.\n\n"
    "Question: {question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}\n\n"
    "Reply with only the letter of the best answer."
)
LETTERS = "ABCD"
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
    if args.mode == "cot":
        prompts = [
            {"prompt": QUERY_TEMPLATE.format(question=it["question"].strip(), **it["choices"]), "answer": it["answer"]}
            for it in items
        ]
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        letter_ids = [tok.encode(" " + c, add_special_tokens=False) for c in LETTERS]
        assert all(len(t) == 1 for t in letter_ids), letter_ids
        prompts = []
        for it in items:
            user = MC_TEMPLATE.format(question=it["question"].strip(), **it["choices"])
            chat = tok.apply_chat_template(
                [{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False
            )
            # the template stamps today's date into the system message: pin it so runs on other days match
            chat = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-14", chat)
            assert chat.startswith("<|start|>") and chat.endswith("<|start|>assistant"), chat[-80:]
            prompts.append(
                {
                    "prompt": chat + "<|channel|>final<|message|>Answer:",
                    "answer": it["answer"],
                    "score_token_ids": [t[0] for t in letter_ids],
                }
            )
    json.dump(prompts, open(args.out, "w"), indent=1)
    print(f"wrote {len(prompts)} prompts to {args.out}")


def score_mc(prompts, paths):
    import math

    answers = [p["answer"] for p in prompts]
    dists = {}
    for path in paths:
        outs = {o["index"]: o for o in json.load(open(path))}
        correct, letter_mass, dist = 0, [], {}
        for i, gold in enumerate(answers):
            lp = outs[i]["score_logprobs"]
            correct += LETTERS[max(range(4), key=lambda k: lp[k])] == gold
            mass = sum(math.exp(v) for v in lp)
            letter_mass.append(mass)
            dist[i] = [math.exp(v) / mass for v in lp]
        n = len(answers)
        dists[path] = dist
        print(
            f"{path}: accuracy {correct}/{n} = {100 * correct / n:.2f}%  (mean prob. mass on A-D: "
            f"{sum(letter_mass) / n:.3f}, results: {len(outs)})"
        )
    if len(paths) == 2:
        a, b = (dists[p] for p in paths)
        agree = sum(max(range(4), key=lambda k: a[i][k]) == max(range(4), key=lambda k: b[i][k]) for i in a)
        kl = sum(sum(a[i][k] * math.log(a[i][k] / max(b[i][k], 1e-12)) for k in range(4) if a[i][k] > 0) for i in a)
        pa = {i: LETTERS[max(range(4), key=lambda k: a[i][k])] == answers[i] for i in a}
        pb = {i: LETTERS[max(range(4), key=lambda k: b[i][k])] == answers[i] for i in b}
        print(
            f"paired: same choice {agree}/{len(a)}, mean KL(first || second) over A-D {kl / len(a):.4f}, "
            f"only first correct {sum(pa[i] and not pb[i] for i in a)}, only second correct "
            f"{sum(pb[i] and not pa[i] for i in a)}"
        )


def cmd_score(args):
    prompts = json.load(open(args.prompts))
    if "score_token_ids" in prompts[0]:
        return score_mc(prompts, args.outputs)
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
    p.add_argument("--mode", choices=["cot", "mc"], default="cot")
    p.add_argument("--tokenizer", default=os.environ.get("HF_MODEL", "openai/gpt-oss-120b"))
    p.set_defaults(fn=cmd_prompts)
    s = sub.add_parser("score")
    s.add_argument("--prompts", required=True)
    s.add_argument("outputs", nargs="+")
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
