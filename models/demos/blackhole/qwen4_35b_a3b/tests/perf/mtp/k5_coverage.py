# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K5 coverage pre-gate (CPU only): how much of the reference solutions does a fixed 16K token set cover?

Reference = the full-head greedy generations of b6's ga run (``b6/integ/gsm_pf/gsm5_all_b*.pt``: 1319 GSM8K test questions, 5-shot, tokens [32, S], ``plen``, ``qidx``), cut at the end of the
first solution (``gsm8k_score.first_solution``).  A pruned head that always has the full head's token inside the set produces the SAME greedy text, so
  token coverage        P(a reference token is in S)                       gate: >= 99.9 %
  questions fully in S  every token of the solution is in S: the pruned run is IDENTICAL to the full-head run for these questions (exact, not a bound)
  accept factor bound   draft-only pruning: acceptance_pruned / acceptance_full >= 1 - (1 - coverage) / acceptance_full   (a draft that is right and outside S is lost; one that is wrong
                        inside S stays wrong); it pays only at a factor >= 0.986.
The set is built from data the evaluated questions never contributed to: 5-fold cross-validation over the questions (fold = qidx % 5; train text counts are leak-free by construction).
Sources of the counts: ``T`` = GSM8K TRAIN questions + reference solutions (annotated, as in the 5-shot prefix), ``G`` = the full-head generations (+ question tokens) of the other folds, ``TG`` = both
(each normalised by its token count).  Always kept: every ASCII single-character token, the stop tokens.

    nice -n 19 python k5_coverage.py [--sizes 4096,8192,16384,32768] [--acc 0.874] [--out DIR]       (CPU, ~1 min)
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[6]))  # repo root, for running as a script
from gsm8k_score import first_solution  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.head_prune import HeadSet, build_set  # noqa: E402

PROG = Path("/home/ttuser/ssinghal/qwen4_program")
PF = PROG / "b6/integ/gsm_pf"
HF = Path.home() / ".cache/huggingface"
VOCAB = 248320
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def tokenizer() -> Tokenizer:
    return Tokenizer.from_file(
        glob.glob(str(HF / "hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"))[0]
    )


def load_dumps(label: str) -> dict:
    """{question index: (token ids, prompt length)} of ``<label>_b*.pt``."""
    out = {}
    for f in sorted(glob.glob(str(PF / f"{label}_b*.pt")), key=lambda p: int(re.search(r"_b(\d+)\.pt$", p).group(1))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        for u, q in enumerate(d["qidx"]):
            if int(q) >= 0:
                out[int(q)] = (d["tokens"][u].tolist(), int(d["plen"][u]))
    return out


def solution_tokens(tk: Tokenizer, gen: list) -> tuple:
    """(the leading tokens of ``gen`` that make up the first solution, terminated)."""
    sol, term = first_solution(tk.decode(gen, skip_special_tokens=False))
    if not term:
        return gen, False
    lo, hi = 1, len(gen)  # smallest k whose decoded prefix reaches the solution text
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if len(tk.decode(gen[:mid], skip_special_tokens=False)) >= len(sol) else (mid + 1, hi)
    return gen[:lo], True


def train_corpus(tk: Tokenizer) -> torch.Tensor:
    arrow = glob.glob(str(HF / "datasets/openai___gsm8k/main/0.0.0/*/gsm8k-train.arrow"))[0]
    with open(arrow, "rb") as f:
        t = pa.ipc.open_stream(f).read_all()
    texts = [
        f"Question: {q}\nAnswer: {a}\n\n"
        for q, a in zip(t.column("question").to_pylist(), t.column("answer").to_pylist())
    ]
    return torch.tensor([i for e in tk.encode_batch(texts) for i in e.ids], dtype=torch.int64)


def counts_of(tokens, vocab=VOCAB) -> torch.Tensor:
    return torch.bincount(torch.as_tensor(tokens, dtype=torch.int64), minlength=vocab).float()


def always_keep(tk: Tokenizer) -> list:
    keep = [
        i for i in range(VOCAB) if (s := tk.decode([i], skip_special_tokens=False)) and len(s) == 1 and ord(s) < 128
    ]
    return keep + [i for t in STOP_TOKENS if (i := tk.token_to_id(t)) is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="gsm5_all")
    ap.add_argument("--sizes", default="4096,8192,16384,32768")
    ap.add_argument(
        "--acc", type=float, default=0.874, help="loop acceptance of the full-head k = 1 round (M4 cells: 0.874)"
    )
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(PROG / "b5/b5-model/k5"))
    a = ap.parse_args()
    torch.set_num_threads(2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tk = tokenizer()
    dumps = load_dumps(a.label)
    prefix = None  # the shared 5-shot prefix = the longest common prefix of every prompt
    for ids, plen in dumps.values():
        prefix = (
            ids[:plen]
            if prefix is None
            else prefix[
                : next((i for i, (x, y) in enumerate(zip(prefix, ids[:plen])) if x != y), min(len(prefix), plen))
            ]
        )
    npre = len(prefix)
    sol, quest = {}, {}
    for q, (ids, plen) in dumps.items():
        sol[q], _ = solution_tokens(tk, ids[plen:])
        quest[q] = ids[npre:plen]
    T = counts_of(train_corpus(tk))
    keep = always_keep(tk)
    print(
        f"{len(dumps)} questions, shared prefix {npre} tokens, solution tokens median {sorted(len(v) for v in sol.values())[len(sol) // 2]}, train corpus {int(T.sum())} tokens, always-keep {len(keep)}",
        flush=True,
    )
    sizes = [int(s) for s in a.sizes.split(",")]
    res = {}
    for size in sizes:
        for src in ("T", "G", "TG"):
            cov, full, nq, miss_q, miss_n, bound = 0, 0, 0, 0, 0, []
            ntok = nmiss = 0
            for f in range(a.folds):
                train_q = [q for q in dumps if q % a.folds != f]
                G = counts_of([t for q in train_q for t in sol[q] + quest[q]])
                score = {"T": T / T.sum(), "G": G / G.sum(), "TG": T / T.sum() + G / G.sum()}[src]
                hs = build_set(score, size, VOCAB, always=keep)
                for q in (q for q in dumps if q % a.folds == f):
                    toks = torch.tensor(sol[q])
                    inn = hs.contains(toks)
                    ntok += len(toks)
                    nmiss += int((~inn).sum())
                    full += bool(inn.all())
                    nq += 1
                    miss = toks[~inn]
                    miss_n += len(miss)
                    miss_q += int(sum(int(t) in set(quest[q]) for t in miss))
            c = 1 - nmiss / ntok
            res[f"{src}@{size}"] = dict(token_coverage=round(c, 5), tokens=ntok, missed=nmiss, questions_fully_in_set=round(full / nq, 4), accept_factor_lower_bound=round(1 - (1 - c) / a.acc, 5),
                                       missed_tokens_that_are_in_the_question=round(miss_q / max(miss_n, 1), 3))  # fmt: skip
            print(
                f"{src:2s} @ {size:6d}: token coverage {c * 100:.3f} %  fully-covered questions {full / nq * 100:.1f} %  accept-factor bound {res[f'{src}@{size}']['accept_factor_lower_bound']:.4f}  misses in question {res[f'{src}@{size}']['missed_tokens_that_are_in_the_question']:.2f}",
                flush=True,
            )
    # the in-sample ceiling and the shipped candidates (the T set is leak-free; TG uses every question's generation: its own held-out numbers are the 5-fold ones above)
    allG = counts_of([t for q in dumps for t in sol[q] + quest[q]])
    for src, score in (("T", T / T.sum()), ("TG", T / T.sum() + allG / allG.sum())):
        hs = build_set(score, 16384, VOCAB, always=keep)
        hs.save(out / f"set_{src}_16384.pt", meta=dict(source=src, label=a.label, always_keep=len(keep)))
        alltok = torch.tensor([t for q in dumps for t in sol[q]])
        res[f"final_{src}@16384"] = dict(
            digest=hs.digest, in_sample_coverage=round(float(hs.contains(alltok).float().mean()), 5)
        )
    (out / f"coverage_{a.label}.json").write_text(json.dumps(dict(acc=a.acc, folds=a.folds, results=res), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
