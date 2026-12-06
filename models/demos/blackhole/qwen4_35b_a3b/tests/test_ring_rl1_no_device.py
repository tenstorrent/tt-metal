# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC R-in-L1 ring rung 0 (``tests/perf/hcdense/ring_rl1.py``): host test of its pure parts (sampler / gate, run plan, bit comparison, gain, canary diagnosis, hooks wrapper).
The device flow is exercised by the one-chip smoke on the ttsim simulator (``--chips 0 --ring-devices 4 --eager-only``)."""
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense import ring_rl1 as rl


def test_sampler_keeps_minimum_and_gate():
    vals = iter([880640, 876544, 874496, 880640])
    s = rl.L1Sampler(lambda: next(vals))
    s.note("built")
    s.note("ar_pre", (3, "attn"))
    s.note("gdn_launch")  # the minimum
    s.note("step", 0)
    r = s.report(cb_end=866240, need=8192)
    assert r["min_lowest"] == 874496 and r["at"] == ("gdn_launch", None)
    assert r["margin"] == 8256 and r["ok"] is True
    assert r["counts"] == {"built": 1, "ar_pre": 1, "gdn_launch": 1, "step": 1}
    assert s.report(cb_end=866240, need=8257)["ok"] is False  # one byte over the margin fails
    assert rl.L1Sampler(lambda: None).report()["ok"] is False  # no sample = no pass


def test_hooks_sample_around_every_allreduce():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

    cur = [900000]

    class Inner(M.Hooks):
        def allreduce(self, partial, seam):
            cur[0] -= 4096  # the call's temporaries live while it runs, freed at its end
            out = ("reduced", partial)
            cur[0] += 4096
            return out

    s = rl.L1Sampler(lambda: cur[0])
    h = rl.make_hooks(Inner(), s)
    seam = M.Seam("allreduce", 7, "mlp", None)
    assert h.allreduce("p", seam) == ("reduced", "p")
    assert s.n == {"ar_pre": 1, "ar_post": 1} and s.min == 900000 and s.at == ("ar_pre", (7, "mlp"))
    assert h.candidate_gather("c", M.Seam("candidate_gather", -1, "", None)) == "c"


def test_plan_key_ab_complete_after_round_zero():
    p = rl.plan([4, 32], 2)
    assert p[:8] == [
        (4, "eager", "off"), (4, "eager", "on"), (4, "traced", "off"), (4, "traced", "on"),
        (32, "eager", "off"), (32, "eager", "on"), (32, "traced", "off"), (32, "traced", "on"),
    ]  # fmt: skip
    assert p[8:] == [(4, "traced", "off"), (4, "traced", "on"), (32, "traced", "off"), (32, "traced", "on")]
    assert rl.plan([4], 3, eager_only=True) == [(4, "eager", "off"), (4, "eager", "on")]


def _outs(n=3, rows=32):
    g = torch.Generator().manual_seed(0)
    return [
        (
            torch.randint(0, 100, (rows,), generator=g),
            torch.randn(rows, 8, generator=g),
            torch.randn(rows, 4, generator=g),
        )
        for _ in range(n)
    ]


def test_same_live_rows_vs_all_rows():
    x = _outs()
    y = [tuple(t.clone() for t in s) for s in x]
    assert rl.same(x, y, 4, 3) == dict(live=True, all=True, steps=3)
    y[1][1][20, 0] += 1  # a dead row differs: live gate holds, all-rows does not
    assert rl.same(x, y, 4, 3) == dict(live=True, all=False, steps=3)
    y[2][2][0, 0] += 1  # a live row differs in a later step
    assert rl.same(x, y, 4, 3)["live"] is False and rl.same(x, y, 4, 2)["live"] is True  # only the first n steps count
    assert rl.sha(x, 3) == rl.sha([tuple(t.clone() for t in s) for s in x], 3) != rl.sha(y, 3)


def test_gain_matches_the_d85_arithmetic():
    g = rl.gain([100000.0, 100400.0], [100020.0, 100060.0])
    assert g["expected_us"] == 459.4  # 78 x (6.39 + 1.5) - 156
    assert g["saved_us"] == 160.0 and g["ratio_expected"] == 0.35
    assert rl.gain([1.0], [0.0], added_us=1000.0)["ratio_expected"] is None  # nothing expected: no ratio


def test_canary_diagnosis_per_device():
    pat = rl.canary_pattern(4, 64)
    ok = pat.clone()
    bad = pat.clone()
    bad[0, 0, 2, 5] += 1  # byte 10, bank 2
    r = rl.canary_bad([ok, bad], pat)
    assert r["intact"] is False
    assert r["devices"][0]["bad_banks"] == 0 and r["devices"][1] == dict(bad_banks=1, bytes_lo=10, bytes_hi=11)
    assert rl.canary_bad([ok, ok.clone()], pat)["intact"] is True


def test_clash_message_parse():
    e = "static circular buffers ... clash with L1 buffers: L1 buffer allocated at 862144 and static circular buffer region ends at 866240"
    assert rl.clash(e) == dict(clash=True, l1_buffer=862144, cb_end=866240)
    assert rl.clash("other")["clash"] is False
