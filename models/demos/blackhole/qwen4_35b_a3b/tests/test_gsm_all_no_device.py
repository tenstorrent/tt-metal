# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``sp4_users.py --all`` (the whole GSM8K test split through the product path) and ``gsm8k_eval.py``, CPU only: the batch lane layout (the last batch padded with -1) and the scoring (pads never scored, strict / flexible, cap fraction)."""

import os
import sys
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
PERF = Path(__file__).resolve().parent / "perf"
for sub in ("prefill", "mtp"):
    sys.path.insert(0, str(PERF / sub))

import gsm8k_eval  # noqa: E402
import sp4_users  # noqa: E402


def test_batch_lanes_cover_every_question_once_and_pad_the_last_batch():
    n, users = 1319, 32
    nb = -(-n // users)
    lanes = [sp4_users.batch_lanes(n, users, b) for b in range(nb)]
    assert nb == 42 and all(len(x) == users for x in lanes)
    real = [q for x in lanes for q in x if q >= 0]
    assert real == list(range(n)) and lanes[-1].count(-1) == 25 and lanes[-1][:7] == list(range(1312, 1319))
    order = sorted(range(n), key=lambda q: -q)  # --sorted: the order decides, the padding does not
    assert sp4_users.batch_lanes(n, users, 0, order)[:2] == [1318, 1317]


def test_score_counts_strict_flex_cap_and_paired_ignores_missing():
    rows = {0: (None, "x\n#### 42"), 1: (None, "x\n#### 7"), 2: (None, "x\n#### 5")}
    text = {  # generated token ids -> text: ids are indexes into this table
        1: "so 6 + 36 = 42\n#### 42\n",  # strict + flex right, terminated
        2: "it is 7 apples, answer is 8\n",  # strict wrong
        3: "just rambling 5 and 5 and 5",  # no stop: capped, flex = last number 5
    }
    items = {0: ([9, 9, 1], 2), 1: ([9, 9, 2], 2), 2: ([9, 9, 3], 2)}
    s = gsm8k_eval.score(items, rows, lambda ids: text[ids[0]])
    assert (s["n"], s["strict"]["correct"], s["flex"]["correct"], s["cap_hit"]) == (3, 1, 2, 1)
    assert s["flags"] == {0: (True, True), 1: (False, False), 2: (False, True)} and s["gen_tokens_min"] == 1
    b = gsm8k_eval.score({0: ([9, 9, 2], 2), 2: ([9, 9, 3], 2)}, rows, lambda ids: text[ids[0]])
    p = gsm8k_eval.paired(s, b)
    assert p["strict"]["n"] == 2 and p["strict"]["only_own"] == 1 and p["strict"]["only_base"] == 0
