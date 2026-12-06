# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: GSM8K accuracy of a ``sp4_users.py --mode gsm8k --all`` run (the whole test split) or of any other gsm_pf dump set: strict / flexible exact match with Wilson 95 % intervals,
the fraction of generations that hit the token cap (no stop found: ``Question:`` / EOS / the newline after "answer is" / "####"), optionally paired against a second label (McNemar).

    python gsm8k_eval.py --label gsm5_all [--base gsm5_all_ctrl] [--rows all|filtered]
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsm8k_compare import load, mcnemar_p  # noqa: E402
from gsm8k_score import extract, first_solution, to_float, wilson  # noqa: E402


def score(items: dict, rows, decode) -> dict:
    """``items``: {dataset index: (token ids, prompt length)}; ``rows[q][1]`` = the reference answer; ``decode(ids) -> text``.  -> counts + per-question strict / flex flags."""
    flags, capped, glen = {}, 0, []
    for q, (ids, plen) in sorted(items.items()):
        sol, term = first_solution(decode(ids[plen:]))
        strict, flex = extract(sol)
        ref = to_float(re.search(r"####\s*(.+)", rows[q][1]).group(1))
        ok = lambda v: v is not None and abs(v - ref) < 1e-6  # noqa: E731
        flags[q] = (ok(strict), ok(flex))
        capped += not term
        glen.append(len(ids) - plen)
    n = len(flags)
    k = [sum(f[i] for f in flags.values()) for i in (0, 1)]
    return dict(n=n, strict=dict(correct=k[0], acc=round(k[0] / n, 4), wilson95=wilson(k[0], n)),
                flex=dict(correct=k[1], acc=round(k[1] / n, 4), wilson95=wilson(k[1], n)),
                cap_hit=capped, cap_hit_frac=round(capped / n, 4), gen_tokens_min=min(glen), gen_tokens_max=max(glen), flags=flags)  # fmt: skip


def paired(a: dict, b: dict) -> dict:
    out = {}
    for i, name in enumerate(("strict", "flex")):
        qs = sorted(set(a["flags"]) & set(b["flags"]))
        oa = sum(a["flags"][q][i] and not b["flags"][q][i] for q in qs)
        ob = sum(b["flags"][q][i] and not a["flags"][q][i] for q in qs)
        out[name] = dict(n=len(qs), only_own=oa, only_base=ob, mcnemar_p=round(mcnemar_p(oa, ob), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--rows", choices=["all", "filtered"], default="all")
    a = ap.parse_args()
    from gsm8k_batches import load_all_rows, load_rows

    rows, tk = load_all_rows() if a.rows == "all" else load_rows(192, 5)
    dec = lambda ids: tk.decode(ids, skip_special_tokens=False)  # noqa: E731
    own = score(load(a.label), rows, dec)
    res = {k: v for k, v in own.items() if k != "flags"} | dict(label=a.label, rows=a.rows)
    if a.base:
        res["base"] = a.base
        bs = score(load(a.base), rows, dec)
        res["base_score"] = {k: v for k, v in bs.items() if k != "flags"}
        res["paired"] = paired(own, bs)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
