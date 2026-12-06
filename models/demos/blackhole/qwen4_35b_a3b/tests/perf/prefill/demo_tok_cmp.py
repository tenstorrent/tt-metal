# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Report only (no verdict): generated ids of ``decode_demo.py --prefill decode`` vs ``--prefill sp4`` (``--tokens-out`` json files, one list per user).

    python demo_tok_cmp.py ctrl.json sp4.json      ->  one line: users, first token equal, all equal, first divergence per user

SP4 and prefill-by-decode differ numerically (D-84: batch composition alone moves ~1/3 of the users within 16 tokens), so this is NOT a gate: an exact match is a bonus,
the quality gate is the GSM8K one.  What it shows: the product path ran, the first tokens agree, where the streams part.
"""

import json
import statistics
import sys


def compare(a, b):
    n = min(len(a), len(b))
    div = []
    for x, y in zip(a, b):
        k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        div.append(k if k is not None or len(x) == len(y) else min(len(x), len(y)))
    first = sum(1 for x, y in zip(a, b) if x and y and x[0] == y[0])
    same = sum(d is None for d in div)
    divs = [d for d in div if d is not None]
    return dict(
        users=n,
        first_equal=first,
        all_equal=same,
        first_div=div,
        median_first_div=statistics.median(divs) if divs else None,
    )


if __name__ == "__main__":
    r = compare(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    print(
        f"TOKCMP users={r['users']} first_equal={r['first_equal']}/{r['users']} all_equal={r['all_equal']}/{r['users']} median_first_div={r['median_first_div']} first_div={r['first_div']}"
    )
