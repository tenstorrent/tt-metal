#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Calc-gsm8k test and gsm-hard pass@k of Qwen3 checkpoints, with calculator tool turns on tt-transformers.

Each sample is a multi-turn rollout with the calculator tool, scored on the full completion text.
Every ``--models`` entry must be a HuggingFace-format checkpoint directory or repo id; convert a ttml GRPO
checkpoint with ../convert_ttml_ckpt_to_hf.py first.

Usage:
    python eval_calc_gsm8k.py --models Qwen/Qwen3-1.7B-Base=base ichovpanTT/qwen3-1.7b-calc-gsm8k-sft40=sft <converted dir>=grpo300
"""

from __future__ import annotations

import argparse

from transformers import AutoTokenizer
from ttml.datasets.gsm8k import extract_last_number, extract_tag_answer
from ttml.trainers import MultiTurnConfig
from ttml.trainers.grpo_trainer.remote_rollout.ttt_eval import (
    CRITERIA,
    generate_on_tt,
    parse_models,
    print_tables,
    score_sample,
)

from calc_gsm8k_utils import calculator, float_gold, load_calc_gsm8k, load_gsm_hard

# Each turn has its own <think> tags, so "tags exactly once" fails on a sample with a tool call.
CALC_CRITERIA = [c for c in CRITERIA if c[0] != "tags exactly once"]
DATASETS = {"calc-gsm8k": lambda: load_calc_gsm8k("test"), "gsm-hard": load_gsm_hard}


def score_calc_sample(text: str, gold: str) -> dict:
    """score_sample, with each answer written as float_gold writes the gold: 2e-06 becomes "0.000002"."""
    answers = [a for a in (extract_tag_answer(text), extract_last_number(text)) if a is not None]
    return {**score_sample(text, gold), "correct_answer": gold in [float_gold(a) for a in answers]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True, help="path_or_repo[=display_name] entries, in row order.")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--limit", type=int, default=0, help="Evaluate the first N questions; 0 runs the full set.")
    ap.add_argument("--n-samples", "-n", type=int, default=16, help="Samples per question (the pass@k horizon).")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; 0 decodes greedily.")
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="All turns and tool responses of one sample.")
    ap.add_argument("--max-turns", type=int, default=16, help="Assistant turns of one sample.")
    ap.add_argument("--max-batch-size", type=int, default=32, help="Per-device tt-transformers batch size.")
    ap.add_argument(
        "--max-seq-len", type=int, default=4096, help="Must cover the longest prompt + 2 x --max-new-tokens."
    )
    ap.add_argument("--mesh-shape", type=int, nargs=2, default=[1, 4], help="Mesh rows and columns.")
    args = ap.parse_args()

    ks = [k for k in (1, 2, 4, 8, 16) if k <= args.n_samples]
    for name in args.datasets:
        rows = DATASETS[name]()
        if args.limit > 0:
            rows = rows.select(range(min(args.limit, len(rows))))
        golds = [float_gold(a) for a in rows["answer"]]
        table = []
        for path, display in parse_models(args.models):
            tokenizer = AutoTokenizer.from_pretrained(path)
            prompts = [
                tokenizer.apply_chat_template(
                    p, tools=[calculator], add_generation_prompt=True, tokenize=True, return_dict=False
                )
                for p in rows["prompt"]
            ]
            completions = generate_on_tt(
                path,
                prompts,
                n_samples=args.n_samples,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                max_batch_size=args.max_batch_size,
                max_seq_len=args.max_seq_len,
                mesh_shape=args.mesh_shape,
                multi_turn=MultiTurnConfig(max_turns=args.max_turns),
                tools=[calculator],
            )
            texts = [[tokenizer.decode(s, skip_special_tokens=False) for s in q] for q in completions]
            hits = [
                [[criterion(score_calc_sample(t, gold)) for t in samples] for samples, gold in zip(texts, golds)]
                for _, criterion in CALC_CRITERIA
            ]
            table.append((display, hits))
        print(f"\n=== {name}: {len(rows)} questions x {args.n_samples} samples")
        print_tables(table, ks, args.temperature, CALC_CRITERIA)


if __name__ == "__main__":
    main()
