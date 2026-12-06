# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B7 batching for C1b / C2 (host only): the 1319 GSM8K test questions grouped by EXACT prompt length.

``MtpV2Model.generate_mtp`` needs B prompts of one length (and ``run_mtp_v2.gsm_group`` cuts prompts to the group's longest: unusable for an accuracy run), so C2 at B = 4 / 8 and its
same-composition comparator C1b (plain decode at the same B) use these batches: question indices sorted by (prompt length, dataset order), equal-length groups cut into batches of B; the
last batch of a group is padded with repeats of its OWN members (dead lanes: outputs ignored, ``real`` counts the live ones).  P1 = the 5-shot prompt (671-token prefix + the question).

    python b7_batches.py --B 4 --out /home/ttuser/ssinghal/qwen4_program/b6/integ/b7_batches_B4_P1.json      (prints the batch / dead-lane statistics)
"""

import argparse
import collections
import glob
import json
import sys
from pathlib import Path
from typing import Sequence

HOME = Path.home()


def equal_length_batches(lengths: Sequence[int], B: int) -> list[dict]:
    """[{q: [B question indices], real: n live lanes, plen: prompt length}] over all questions, deterministic (ascending length, dataset order inside a group)."""
    if B < 1:
        raise ValueError("B >= 1")
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for q, n in enumerate(lengths):
        groups[int(n)].append(q)
    out = []
    for n in sorted(groups):
        qs = groups[n]
        for i in range(0, len(qs), B):
            mem = qs[i : i + B]
            out.append(dict(q=mem + [mem[k % len(mem)] for k in range(B - len(mem))], real=len(mem), plen=n))
    return out


def stats(batches: Sequence[dict], B: int) -> dict:
    live = sum(b["real"] for b in batches)
    return dict(
        B=B,
        batches=len(batches),
        questions=live,
        dead_lanes=len(batches) * B - live,
        dead_frac=round(1 - live / (len(batches) * B), 4),
        lengths=len({b["plen"] for b in batches}),
        mean_prompt_len=round(sum(b["plen"] for b in batches) / len(batches), 1),
    )


def load_p1(k: int = 5):
    """All 1319 test questions as (questions, references, prompt token lists) for the k-shot P1 prompt (no length filter, dataset order)."""
    import pyarrow as pa
    from tokenizers import Tokenizer

    def table(split):
        path = glob.glob(str(HOME / f".cache/huggingface/datasets/openai___gsm8k/main/0.0.0/*/gsm8k-{split}.arrow"))[0]
        with open(path, "rb") as f:
            return pa.ipc.open_stream(f).read_all()

    tr, te = table("train"), table("test")
    shots = zip(tr.column("question").to_pylist()[:k], tr.column("answer").to_pylist()[:k])
    prefix = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in shots)  # = gsm8k_batches.fewshot_prefix(k)
    tk = Tokenizer.from_file(
        glob.glob(
            str(HOME / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json")
        )[0]
    )
    qs, refs = te.column("question").to_pylist(), te.column("answer").to_pylist()
    toks = [tk.encode(prefix + f"Question: {q}\nAnswer:").ids for q in qs]
    return qs, refs, toks


def manifest(B: int, k: int = 5) -> dict:
    qs, refs, toks = load_p1(k)
    batches = equal_length_batches([len(t) for t in toks], B)
    return dict(protocol=f"P1 {k}-shot", stats=stats(batches, B), batches=batches)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--fewshot", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    m = manifest(a.B, a.fewshot)
    print(json.dumps(m["stats"]))
    if a.out:
        Path(a.out).write_text(json.dumps(m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
