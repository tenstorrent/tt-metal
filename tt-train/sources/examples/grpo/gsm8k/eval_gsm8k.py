#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""GSM8K pass@k evaluator for Qwen3 checkpoints on tt-transformers.

Generates with :class:`TTTRolloutSampler`, the same on-device path the GRPO
rollout rank uses, booted with real HuggingFace weights for each ``--models``
entry. Prints one pass@k table per criterion: correct answer, tags present,
tags exactly once, and the <think>/<answer> format regex. Rows follow the order
of ``--models``.

Every ``--models`` entry must be a HuggingFace-format checkpoint directory or
repo id; convert a ttml GRPO checkpoint with ../convert_ttml_ckpt_to_hf.py first.

Usage:
    python eval_gsm8k.py \\
        --models Qwen/Qwen3-0.6B-Base=base ichovpanTT/qwen3-0.6b-base-think-sft=sft \\
        --n-samples 16 --temperature 1.0 --limit 200
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from ttml.datasets.gsm8k import extract_hash_answer, extract_tag_answer, format_prompt
from ttml.trainers.grpo_trainer.remote_rollout.ttt_eval import (
    CRITERIA,
    generate_on_tt,
    parse_models,
    print_tables,
    score_sample,
)
from ttml.trainers.grpo_trainer.remote_rollout.ttt_presets import stop_and_pad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True, help="path_or_repo[=display_name] entries, in row order.")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--limit", type=int, default=200, help="Evaluate the first N questions; 0 runs the full split.")
    ap.add_argument("--n-samples", "-n", type=int, default=16, help="Samples per question (the pass@k horizon).")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; 0 decodes greedily.")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-batch-size", type=int, default=32, help="Per-device tt-transformers batch size.")
    ap.add_argument("--max-seq-len", type=int, default=1024, help="Must cover the longest prompt + --max-new-tokens.")
    ap.add_argument("--mesh-shape", type=int, nargs=2, default=[1, 1], help="Mesh rows and columns.")
    ap.add_argument("--tokenizer", default=None, help="Tokenizer repo/path; defaults to the first --models entry.")
    ap.add_argument("--show", type=int, default=0, help="Print the first sample of this many questions per model.")
    ap.add_argument("--show-chars", type=int, default=1200, help="Truncate printed completions to this many chars.")
    args = ap.parse_args()
    if args.temperature < 0.0:
        ap.error("--temperature must be >= 0.")
    if args.temperature == 0.0 and args.n_samples > 1:
        print(
            f"[info] At --temperature 0 the {args.n_samples} samples of each question are identical; "
            "-n 1 gives the same pass@1 in less time."
        )

    models = parse_models(args.models)

    ds = load_dataset("openai/gsm8k", "main")[args.split]
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))
    questions = [ex["question"] for ex in ds]
    golds = [extract_hash_answer(ex["answer"]) for ex in ds]
    print(f"{len(ds)} questions x {args.n_samples} samples per model")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or models[0][0], trust_remote_code=True)
    prompts = [tokenizer.encode(format_prompt(q), add_special_tokens=False) for q in questions]

    gen_kwargs = dict(
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        mesh_shape=args.mesh_shape,
    )

    # Read every model's config and tokenizer first, so a bad path or repo id fails before the long generation runs.
    for path, display in models:
        print(f"[preflight] {display} ({path})")
        AutoConfig.from_pretrained(path, trust_remote_code=True)
        stop_and_pad(path)

    ks = [k for k in (1, 2, 4, 8, 16) if k <= args.n_samples]
    rows: List[Tuple[str, List[List[List[bool]]]]] = []
    for path, display in models:
        print(f"\n=== Evaluating {display} ({path}) ===")
        completions = generate_on_tt(path, prompts, **gen_kwargs)
        texts = [[tokenizer.decode(s, skip_special_tokens=True) for s in q] for q in completions]

        hits: List[List[List[bool]]] = [[] for _ in CRITERIA]
        for samples, gold in zip(texts, golds):
            scores = [score_sample(t, gold) for t in samples]
            for c_idx, (_, criterion) in enumerate(CRITERIA):
                hits[c_idx].append([criterion(s) for s in scores])
        rows.append((display, hits))

        for q_idx in range(min(args.show, len(texts))):
            text = texts[q_idx][0]
            print("-" * 72)
            print(f" [{q_idx}] gold={golds[q_idx]} answer={extract_tag_answer(text)}")
            print(f" Q: {questions[q_idx]}")
            print(f" A:\n{text[: args.show_chars].strip()}")

    print_tables(rows, ks, args.temperature)


if __name__ == "__main__":
    main()
