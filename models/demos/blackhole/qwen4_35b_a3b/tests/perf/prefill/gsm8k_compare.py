# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: GSM8K score (strict / flexible, Wilson 95 %) of generations written by ``sp4_users.py --mode gsm8k`` and their agreement with a baseline.

A dump = ``{tokens [32, S] (prompt, then the generated ids), plen [32], qidx [32] (dataset index of each lane)}``; ``baseline`` = the prefill-by-decode ring dumps
of ``run_loop_chain.py`` (``b6/gsm8k/dev/gsm_loop{0,1,2}_28_40.pt``, the 71/96 strict / 76/96 flexible run).  Scoring = ``tests/perf/mtp/gsm8k_score.py``.

    python gsm8k_compare.py --own <label> [--base baseline]     # own = b6/integ/gsm_pf/<label>_b*.pt
"""

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from gsm8k_batches import load_rows  # noqa: E402
from gsm8k_score import PROG, extract, first_solution, to_float, wilson  # noqa: E402

PF = PROG / "integ" / "gsm_pf"


def load_batches(label):
    """-> [(qidx of the 32 lanes, tokens [32, S], plen [32])] in batch order (the lane composition of the run; ``baseline`` = dataset order)."""
    files = (
        sorted(glob.glob(str(PROG / "gsm8k" / "dev" / "gsm_loop?_28_40.pt")))
        if label == "baseline"
        else sorted(glob.glob(str(PF / f"{label}_b*.pt")))
    )
    assert files, f"no dump for {label}"
    out = []
    for b, f in enumerate(files):
        d = torch.load(f)
        out.append(
            (list(d["qidx"]) if "qidx" in d else list(range(32 * b, 32 * b + 32)), d["tokens"], d["plen"].tolist())
        )
    return out


def load(label):
    """-> {dataset index: (ids [S], plen)}"""
    return {
        int(q): (tok[u].tolist(), int(pl[u]))
        for qidx, tok, pl in load_batches(label)
        for u, q in enumerate(qidx)
        if int(q) >= 0
    }  # -1 = a padded lane of --all


def mcnemar_p(b, c):
    """two-sided exact McNemar p from the discordant counts."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True)
    ap.add_argument("--base", default="baseline")
    a = ap.parse_args()
    rows, tk = load_rows(
        192, 5
    )  # 160 eligible questions at most (prompt <= 90 tokens, reference >= 193 tokens); the compared set = the intersection of the two dumps
    own, base = load(a.own), load(a.base)
    qs = sorted(set(own) & set(base))
    recs = {}
    for name, d in (("own", own), ("base", base)):
        for q in qs:
            ids, plen = d[q]
            text = tk.decode(ids[plen:], skip_special_tokens=False)
            sol, term = first_solution(text)
            strict, flex = extract(sol)
            ref = to_float(re.search(r"####\s*(.+)", rows[q][1]).group(1))
            ok = lambda v: v is not None and abs(v - ref) < 1e-6  # noqa: E731
            recs[name, q] = dict(
                strict=ok(strict), flex=ok(flex), sv=strict, fv=flex, sol=sol, gen=ids[plen:], term=term
            )
    n, res = len(qs), dict(own=a.own, base=a.base, n=len(qs))
    for name in ("own", "base"):
        for key in ("strict", "flex"):
            k = sum(recs[name, q][key] for q in qs)
            res[f"{name}_{key}"] = dict(correct=k, acc=round(k / n, 3), wilson95=wilson(k, n))
    for key in ("strict", "flex"):
        both = sum(recs["own", q][key] and recs["base", q][key] for q in qs)
        only_own = sum(recs["own", q][key] and not recs["base", q][key] for q in qs)
        only_base = sum(recs["base", q][key] and not recs["own", q][key] for q in qs)
        res[f"paired_{key}"] = dict(both=both, only_own=only_own, only_base=only_base, none=n - both - only_own - only_base,
                                    mcnemar_p=round(mcnemar_p(only_own, only_base), 4))  # fmt: skip
    div = []
    for q in qs:
        g, h = recs["own", q]["gen"], recs["base", q]["gen"]
        m = min(len(g), len(h))
        div.append(next((i for i in range(m) if g[i] != h[i]), None))
    res["same_generation"] = sum(d is None for d in div)
    res["same_answer"] = {
        k: sum(recs["own", q][v] == recs["base", q][v] for q in qs) for k, v in (("strict", "sv"), ("flex", "fv"))
    }  # extracted answer equal (right or wrong)
    res["same_first_solution"] = sum(recs["own", q]["sol"] == recs["base", q]["sol"] for q in qs)
    res["diverge_within"] = {str(k): sum(d is not None and d < k for d in div) for k in (16, 64, 271)}
    dv = sorted(d for d in div if d is not None)
    res["first_divergence_median"] = dv[len(dv) // 2] if dv else None
    PF.mkdir(parents=True, exist_ok=True)
    (PF / f"{a.own}_vs_{a.base}.json").write_text(
        json.dumps(dict(summary=res, first_divergence=dict(zip(qs, div))), indent=1)
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
