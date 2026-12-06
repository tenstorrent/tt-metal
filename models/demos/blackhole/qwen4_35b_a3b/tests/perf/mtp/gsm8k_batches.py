# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GSM8K (openai/gsm8k main, test split, public) token batches for the device chain dumps (b6-mtp-plan).

Text = lm-eval 0-shot format ``Question: {question}\\nAnswer: {reference solution}``, no BOS (as the b5 docs batches), teacher forced.
Examples: question <= 90 tokens and the annotation-stripped text >= S+1 tokens, first 96 in dataset order, 3 batches x 32 users.
Variants: ``gsm8k`` = the reference solution as is (with the ``<<a*b=c>>`` calculator annotations), ``gsm8kclean`` = annotations removed.
Writes ``b6/gsm8k/tokens_<variant><i>.pt`` ([32, S+1] int64) and ``meta_<variant><i>.pt`` (prompt length per user).

    env -u TT_VISIBLE_DEVICES python gsm8k_batches.py --steps 192
"""

import argparse
import glob
import re
from pathlib import Path

import pyarrow as pa
import torch
from tokenizers import Tokenizer

OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/gsm8k")


def load_rows(steps, batches):
    """first 32 * batches selected examples in dataset order: (prompt, reference answer, annotation-stripped answer, prompt tokens, tokenizer)."""
    arrow = glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow"))[0]
    with open(arrow, "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    tk = Tokenizer.from_file(
        glob.glob(
            str(
                Path.home()
                / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"
            )
        )[0]
    )
    rows = []
    for q, ans in zip(table.column("question").to_pylist(), table.column("answer").to_pylist()):
        prompt = f"Question: {q}\nAnswer:"
        clean = re.sub(r"<<[^>]*>>", "", ans)
        n_prompt = len(tk.encode(prompt).ids)
        ids_c = tk.encode(prompt + " " + clean).ids
        if n_prompt <= 90 and len(ids_c) >= steps + 1:
            rows.append((prompt, ans, clean, n_prompt))
    rows = rows[: 32 * batches]
    assert len(rows) == 32 * batches, len(rows)
    return rows, tk


def load_all_rows():
    """The WHOLE test split in dataset order, NO length filter (``load_rows`` keeps only the 96-190 long-solution questions: not a representative sample): (prompt, reference answer, annotation-stripped answer, prompt tokens), tokenizer."""
    arrow = glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow"))[0]
    with open(arrow, "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    tk = Tokenizer.from_file(
        glob.glob(
            str(
                Path.home()
                / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"
            )
        )[0]
    )
    rows = []
    for q, ans in zip(table.column("question").to_pylist(), table.column("answer").to_pylist()):
        prompt = f"Question: {q}\nAnswer:"
        rows.append((prompt, ans, re.sub(r"<<[^>]*>>", "", ans), len(tk.encode(prompt).ids)))
    return rows, tk


def fewshot_prefix(k: int, annotations: bool = True) -> str:
    """lm-eval style k-shot prefix: the first k TRAIN examples in dataset order, ``Question: {q}\\nAnswer: {reference solution}`` each followed by a blank line (lm-eval keeps the
    ``<<a*b=c>>`` calculator annotations, ``annotations=False`` strips them); the model ends its answer with ``#### N``.  Shared by every question of a k-shot run: the common
    prefix that puts the hybrid hand-off position above 128."""
    arrow = glob.glob(str(Path.home() / ".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-train.arrow"))[0]
    with open(arrow, "rb") as f:
        table = pa.ipc.open_stream(f).read_all()
    qs, ans = table.column("question").to_pylist()[:k], table.column("answer").to_pylist()[:k]
    return "".join(
        f"Question: {q}\nAnswer: {a if annotations else re.sub(r'<<[^>]*>>', '', a)}\n\n" for q, a in zip(qs, ans)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=192)
    ap.add_argument("--batches", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tk = load_rows(a.steps, a.batches)
    for variant, col in (("gsm8k", 1), ("gsm8kclean", 2)):
        for b in range(a.batches):
            toks, plen = [], []
            for r in rows[32 * b : 32 * (b + 1)]:
                ids = tk.encode(r[0] + " " + r[col]).ids[: a.steps + 1]
                assert len(ids) == a.steps + 1
                toks.append(ids)
                plen.append(r[3])
            torch.save(torch.tensor(toks), OUT / f"tokens_{variant}{b}.pt")
            torch.save(torch.tensor(plen), OUT / f"meta_{variant}{b}.pt")
    print(
        f"{len(rows)} examples, S+1 = {a.steps + 1}; prompt tokens median {sorted(r[3] for r in rows)[len(rows) // 2]}"
    )


if __name__ == "__main__":
    main()
