# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the router tap's host part (margins in bf16 ulps, SP4-vs-decode top-8 comparison) on synthetic data; the device wrappers are checked on chip."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf" / "prefill"))
import router_tap as rt  # noqa: E402

E, K, H = rt.E, rt.K, rt.H


def test_ulp_and_stats():
    assert rt.ulp_bf16(torch.tensor([1.0, 2.0, 0.75, -3.0])).tolist() == [2**-7, 2**-6, 2**-8, 2**-6]
    s = rt.router_stats(torch.arange(E, dtype=torch.float32).unsqueeze(0))  # logit of expert e = e
    assert s["top"][0].tolist() == list(range(255, 247, -1)) and int(s["ninth"][0]) == 247
    assert float(s["m89"][0]) == 1.0 and float(s["m89_ulp"][0]) == 1.0  # ulp of 248 in bf16 = 1
    assert abs(float(s["p8"][0]) - float(torch.softmax(torch.arange(255.0, 247.0, -1), 0)[-1])) < 1e-6


def _tap(swap_layer=None, x_noise_layer=None, n=704, lanes=(0, 1), rows=3, layers=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, H, generator=g).to(torch.bfloat16) * 0.05
    tap = dict(n=n, lanes=list(lanes), rows=rows, dec={}, sp4={})
    xd = {L: torch.randn(rows, len(lanes), H, generator=g).to(torch.bfloat16) for L in range(layers)}
    for L in range(layers):
        lg = torch.stack([rt.host_logits(xd[L][r], w) for r in range(rows)])  # [rows, lanes, E]
        tap["dec"][L] = dict(
            x=xd[L],
            logits=lg,
            pos=list(range(n - rows, n)),
            stats=dict(zip(("top", "ninth", "m89", "m89_ulp", "p8"), rt.RouterTap._stats3(lg))),
        )
        for li, lane in enumerate(lanes):
            x = xd[L][:, li].clone()
            if L == x_noise_layer:
                x = (x.float() + 0.5 * torch.randn(x.shape, generator=g)).to(torch.bfloat16)
            lgs = rt.host_logits(x, w)
            st = rt.router_stats(lgs)
            idx = st["top"].clone()
            if L == swap_layer and lane == lanes[0]:
                idx[2, K - 1] = st["ninth"][2]  # the SP4 router took the 9th expert instead of the 8th at the last row
            tap["sp4"][(lane, L)] = dict(
                pos0=0, n_real=n, x=x, logits_dev=lgs, idx_dev=idx, scores_dev=torch.zeros(rows, K), idx_replicated=True,
                stats_dev=st, stats_host=st, m89_ulp_all=rt.router_stats(rt.host_logits(torch.randn(n, H, generator=g).to(torch.bfloat16), w))["m89_ulp"],
            )  # fmt: skip
    return tap


def test_analyze_identical_has_no_flip():
    res = rt.analyze(_tap())
    for lane in res["lanes"].values():
        for s in lane.values():
            assert s["set_diff_layers"] == [] and not s["flip_clean_input"] and s["x_rel_max"] < 1e-6
    assert res["host_vs_dev"] == 0.0 and res["rows"] == [701, 702, 703]
    assert all(0.0 <= a <= b <= 1.0 for a, b in res["base_rate"].values())


def test_analyze_flags_a_swap_on_a_clean_input():
    res = rt.analyze(_tap(swap_layer=1))
    s = res["lanes"][0][2]  # lane 0, last row (position 703)
    assert s["set_diff_layers"] == [1] and s["flip_clean_input"] and s["first_x_layer"] is None
    assert s["diff_detail"][0]["swapped"][0] != s["diff_detail"][0]["swapped"][1]
    assert res["lanes"][1][2]["set_diff_layers"] == [] and res["lanes"][0][1]["set_diff_layers"] == []
    assert any("set-diff layers [1]" in line for line in rt.report(res))


def test_set_difference_after_an_x_error_is_not_a_clean_flip():
    res = rt.analyze(_tap(x_noise_layer=2))
    s = res["lanes"][0][0]
    assert s["first_x_layer"] == 2 and s["x_rel_max"] > 0.05 and not s["flip_clean_input"]
