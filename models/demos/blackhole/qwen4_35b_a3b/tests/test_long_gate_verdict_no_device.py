# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the pre-registered long-gate rule (tests/perf/prefill/long_gate_verdict.decide) on synthetic inputs."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "prefill"))
import long_gate_verdict as lg  # noqa: E402


def cmp_(own, base, only_own=0, only_base=0, p=1.0, same=80):
    pr = lambda: dict(only_own=only_own, only_base=only_base, mcnemar_p=p)  # noqa: E731
    return dict(
        n=96,
        own_strict=dict(correct=own),
        base_strict=dict(correct=base),
        own_flex=dict(correct=own),
        base_flex=dict(correct=base),
        paired_strict=pr(),
        paired_flex=pr(),
        same_answer=dict(strict=same, flex=same),
    )


def clean(batch_p, policy):
    return dict(ok=True, errors=0, fallbacks=0, policy=policy, batch_p=batch_p, fewshot=dict(k=5, plen_min=705))


def base():
    sp4 = clean([707, 705, 720], [("sp4", 707), ("sp4", 705), ("sp4", 720)])
    return dict(
        run={
            lg.CTRL: clean([0, 0, 0], [("decode", 707)] * 3),
            lg.STOCK: sp4,
            lg.UNI: copy.deepcopy(sp4),
            "gsm5_div": clean([], []),
            lg.FLOOR: clean([0, 0, 0], [("decode", 707)] * 3),
        },
        cmp={lg.STOCK: cmp_(70, 72), lg.UNI: cmp_(69, 72), lg.FLOOR: cmp_(71, 72, same=70)},
        uni_vs_stock=cmp_(69, 70),
        gaps={lg.STOCK: [0.1] * 60 + [3.0] * 5, lg.UNI: [0.1] * 60 + [3.0] * 11},
        pre=dict(stock=True, unified=True),
    )


def test_pass_all():
    r = lg.decide(base())
    assert r["valid"] and r["stock"] and r["unified"], r["checks"]


def test_point_estimate_margin_and_floor_not_needed():
    d = base()
    d["cmp"][lg.STOCK] = cmp_(67, 72)  # exactly M = 5 below: still passes
    assert lg.decide(d)["stock"]
    d["cmp"][lg.STOCK] = cmp_(66, 72)  # 6 below: fails, and unified is then not eligible either
    r = lg.decide(d)
    assert not r["stock"] and not r["unified"]
    del d["run"][lg.FLOOR], d["cmp"][lg.FLOOR]  # no floor: C is not evaluated and does not block
    d["cmp"][lg.STOCK] = cmp_(70, 72)
    r = lg.decide(d)
    assert r["stock"] and ("C stock agreement vs floor", None, "not evaluated (no floor)") in r["checks"]


def test_significant_loss_fails_even_within_margin():
    d = base()
    d["cmp"][lg.STOCK] = cmp_(70, 72, only_own=1, only_base=9, p=0.0215)
    assert not lg.decide(d)["stock"]
    d["cmp"][lg.STOCK] = cmp_(74, 72, only_own=9, only_base=1, p=0.0215)  # a significant GAIN is not a loss
    assert lg.decide(d)["stock"]


def test_unified_only_fails_on_its_own_checks():
    d = base()
    d["gaps"][lg.UNI] = [3.0] * 12  # 12 > MAX_BIG
    r = lg.decide(d)
    assert r["stock"] and not r["unified"]
    d = base()
    d["pre"]["unified"] = False
    assert lg.decide(d)["stock"] and not lg.decide(d)["unified"]
    d = base()
    d["uni_vs_stock"] = cmp_(64, 70)  # unified 6 below stock
    assert lg.decide(d)["stock"] and not lg.decide(d)["unified"]
    d = base()
    d["cmp"][lg.UNI] = cmp_(69, 72, same=50)  # answers move more than the composition floor + slack
    assert not lg.decide(d)["unified"]


def test_invalid_run_gives_no_verdict():
    d = base()
    d["run"][lg.STOCK]["fallbacks"] = 1
    r = lg.decide(d)
    assert not r["valid"] and not r["stock"] and not r["unified"]
    d = base()
    d["run"][lg.STOCK]["policy"][1] = ("decode", 0)  # one batch silently went through prefill-by-decode
    assert not lg.decide(d)["valid"]
    d = base()
    d["gaps"][lg.STOCK] = []  # no first divergence at all: B holds (the div run exists)
    assert lg.decide(d)["stock"]


def test_hist():
    h = lg.hist([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert (h["near_tie"], h["g0_25_1"], h["g1_2"], h["gt2"], h["n"]) == (2, 2, 2, 1, 7)
