# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): resume alignment, PONE_RESUME_ALIGN=1 (perf-trace audit_trace.md §14, option (d); default off).

P replays chunk-aligned starts only. An APC resume at h with h mod 5120 != 0 (the server's hits land on the 512 grid) shifted every later chunk off
the grid, so all of them ran eager ([M wire pb8] ~85-110 ms vs ~13 ms replayed). With the flag, the piece after an off-grid start ends at the next
chunk boundary b = ceil(h / 5120) * 5120 when b lies inside it, the rest does not fit one chunk, the zone cut does not apply there (it keeps
priority), and the aligned plan gains more replayed chunks than the pieces it adds (``p_tail.align_gain``: replays > extra).

Checked here: the closed form ``align_gain`` against a brute-force piece plan; the rule (examples, the zone-cut interplay, every 512-grid hit, a
suffix shorter than the boundary, a piece that ends before b); the served plan (plugin pieces + plan_chunks + zone flags) against the plan without
the flag (tiling, the 512 grid, zone chunks, replays gained, the cost model never worse); plan_chunks on a multi-chunk final piece and with the
lanes; the capability; the flag off is the old rule exactly; the plugin's rule equals p_tail's (skipped without the plugin).

Run: python -m pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_pone_resume_align_cpu.py (torch, no ttnn).
"""

import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

C = 5120
R = 3072
G = 512
SIZES_A = (5120,)
SIZES_ALL = (1024, 2048, 3072, 4096, 5120)
E_MS, T_MS = 95, 13  # cost model [C from M wire pb8]: an eager P chunk, a replayed one


@pytest.fixture
def env(monkeypatch):
    for k in ("PONE_RESUME_ALIGN", "PONE_TAIL_R", "PONE_TAIL_RESUME_B", "DSV41_PONE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    return monkeypatch


def _old_piece_end(pos, budget_end, total, chunk, R=R, start=0, split=True):
    """p_tail.piece_end before §14 (the reference for the flag off)"""
    if not split or total - pos <= chunk:
        return budget_end
    z = max(start, total - R)
    cut = max(start, z // 512 * 512)
    if pos < cut < budget_end and total - cut <= chunk:
        return cut
    return budget_end


def _pieces(h, n, align, R=R, split=True, chunk=C):
    """the plugin's pieces of [h, n) (one chunk of budget per step) under p_tail.piece_end"""
    out, pos = [], h
    while pos < n:
        end = min(pos + chunk, n)
        if end < n:  # (the plugin leaves a final piece alone)
            end = PT.piece_end(pos, end, n, chunk, R=R, split=split, align=align)
        out.append((pos, end))
        pos = end
    return out


def _replays(pieces, n, chunk=C):
    """pieces P replays (``pieces`` from the request's start h): chunk-aligned start, one full chunk, not final (a final / partial chunk
    runs eager), and a whole chunk before it (§14.2: after a partial piece, or at h itself, the window carry comes from the ring, which P
    does not capture: runners/adapter._ring_carry_blocked)"""
    return sum(
        1
        for i, (lo, hi) in enumerate(pieces)
        if lo % chunk == 0 and hi - lo == chunk and hi < n and i > 0 and pieces[i - 1][1] - pieces[i - 1][0] == chunk
    )


def _cost(pieces, n, x_ms=0):
    r = _replays(pieces, n)
    return r * T_MS + (len(pieces) - r) * E_MS + len(pieces) * x_ms


def _sweep(h_max=12 * C, l_max=10 * C):
    for h in range(G, h_max, G):
        if h % C:
            for L in range(C + G, l_max + 1, G):
                yield h, h + L


# ---- align_gain: the closed form -----------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1024, 3072, 4608])
@pytest.mark.parametrize("split", [True, False])
def test_align_gain_equals_the_brute_force_plan(env, rows, split):
    """(replays gained, pieces added) == the difference of the two plans, wherever the zone cut does not end the first piece (it keeps priority)"""
    seen = extra = 0
    for h, n in _sweep():
        if PT.piece_end(h, h + C, n, C, R=rows, split=split, align=False) != h + C:
            continue
        b = -(-h // C) * C
        unaligned = _pieces(h, n, align=False, R=rows, split=split)
        aligned = [(h, b)] + _pieces(b, n, align=False, R=rows, split=split)
        got = PT.align_gain(h, n, C, R=rows, split=split)
        assert got == (_replays(aligned, n) - _replays(unaligned, n), len(aligned) - len(unaligned)), (h, n)
        seen += 1
        extra += got[1]
    assert seen > 5000 and 0 < extra < seen


# ---- the rule --------------------------------------------------------------------------------------------------------------------------------------------------------


def test_rule_examples(env):
    pe = lambda pos, end, n: PT.piece_end(pos, end, n, C, R=R, split=True, align=True)
    # h 11776 = 2 * 5120 + 1536 (the device check's resume): the first piece ends at 15360, the rest replays
    assert pe(11776, 16896, 60000) == 15360
    assert _pieces(11776, 60000, align=True)[:3] == [(11776, 15360), (15360, 20480), (20480, 25600)]
    # on the grid already, or the rest fits one chunk (a suffix shorter than the boundary): unchanged
    assert pe(10240, 15360, 60000) == 15360
    assert pe(11776, 16000, 16000) == 16000 and pe(11776, 15000, 16896) == 15000
    # a piece that ends before b (a smaller budget): unchanged
    assert pe(11776, 14336, 60000) == 14336
    # the zone cut keeps priority: h 4096, n 11216 -> cut 7680 (not b 5120)
    assert pe(4096, 9216, 11216) == 7680
    # the gain test: h 11776, n 21504 -> aligned [11776, 15360) [15360, 18432) [18432, 21504) (three eager pieces: the zone cut makes the
    # aligned chunk partial) vs [11776, 16896) [16896, 21504): no replay gained, one piece added -> unchanged
    assert PT.align_gain(11776, 21504, C, R=R, split=True) == (0, 1) and pe(11776, 16896, 21504) == 16896
    # n 23552: [15360, 20480) is full but follows the partial [11776, 15360) (its carry from the ring: eager, §14.2) -> no gain, unchanged
    assert PT.align_gain(11776, 23552, C, R=R, split=True) == (0, 0) and pe(11776, 16896, 23552) == 16896
    # n 28672: [20480, 25600) replays, same number of pieces -> aligned
    assert PT.align_gain(11776, 28672, C, R=R, split=True) == (1, 0) and pe(11776, 16896, 28672) == 15360


def test_every_512_grid_hit_aligns_to_the_next_chunk_boundary(env):
    """every off-grid hit h on the 512 grid with a long suffix: the first piece ends at ceil5120(h), every later non-final piece is a full chunk on
    the grid (a replay), the final piece holds the zone"""
    n_off = 0
    for h in range(G, 40 * C, G):
        n = h + 20 * C + 2600
        got = _pieces(h, n, align=True)
        b = -(-h // C) * C
        if h % C == 0:
            assert got[0] == (h, h + C)
            continue
        n_off += 1
        assert got[0] == (h, b)
        assert all(lo % C == 0 for lo, _ in got[1:-1]) and all(hi - lo == C for lo, hi in got[1:-2])
        assert got[-1][1] == n and n - got[-1][0] <= C
    assert n_off == 40 * 9


def test_flag_off_is_the_old_rule(env):
    """PONE_RESUME_ALIGN unset / 0 / anything but 1: piece_end and plan_chunks are exactly as before §14"""
    for v in (None, "0", "", "true"):
        if v is None:
            env.delenv("PONE_RESUME_ALIGN", raising=False)
        else:
            env.setenv("PONE_RESUME_ALIGN", v)
        assert not PT.resume_align_on() and not PD.resume_align_on()
        for h, n in _sweep(h_max=4 * C, l_max=6 * C):
            for budget in (C, 2048):
                end = min(h + budget, n)
                assert PT.piece_end(h, end, n, C, R=R, split=True) == _old_piece_end(h, end, n, C), (h, n, v)
            assert [(c.lo, c.hi) for c in PD.plan_chunks(h, n, SIZES_A, total=n)] == _old_plan(h, n, SIZES_A)


def _old_plan(start, end, sizes, total=None, split=True):
    total = end if total is None else total
    big, out, lo = sizes[-1], [], start
    while end - lo > big:
        hi = _old_piece_end(lo, lo + big, end, big) if (split and total == end) else lo + big
        out.append((lo, hi))
        lo = hi
    return out + [(lo, end)]


# ---- the served plan --------------------------------------------------------------------------------------------------------------------------------------------------


def _served(h, n, align, sizes=SIZES_A):
    """[(lo, hi, size, zone flag)]: the plugin's pieces, each through plan_chunks, flagged by p_tail.zone_flag from the request's start h"""
    out = []
    for lo, hi in _pieces(h, n, align=align):
        for ch in PD.plan_chunks(lo, hi, sizes, total=n):
            out.append((ch.lo, ch.hi, ch.size, PT.zone_flag(ch.lo, ch.hi, n, R=R, start=h)))
    return out


def test_served_plan_against_the_flag_off(env):
    env.setenv("PONE_RESUME_ALIGN", "1")
    seen = aligned = 0
    for h, n in _sweep(h_max=8 * C, l_max=8 * C):
        on, off = _served(h, n, align=True), _served(h, n, align=False)
        assert [lo for lo, *_ in on] == [h] + [hi for _, hi, *_ in on[:-1]] and on[-1][1] == n  # tiles [h, n)
        assert all(hi % G == 0 for _, hi, *_ in on[:-1])  # every end but the last on the 512 grid (the APC's records)
        assert sum(f is None for *_, f in on) == sum(
            f is None for *_, f in off
        )  # the zone takes as many chunks as before
        p_on, p_off = [(lo, hi) for lo, hi, *_ in on], [(lo, hi) for lo, hi, *_ in off]
        assert len(p_on) <= len(p_off) + 1
        assert _replays(p_on, n) >= _replays(p_off, n)
        for x_ms in (0, 50):  # the gain test never costs time in the cost model (per-piece host overhead up to 50 ms)
            assert _cost(p_on, n, x_ms) <= _cost(p_off, n, x_ms), (h, n, x_ms)
        seen += 1
        aligned += p_on != p_off
    assert seen > 4000 and aligned > seen // 3


def test_long_suffix_gain(env):
    """a resume at 11776 of a 65536-token request (53760 to go): 8 chunks replay instead of 0, same number of pieces (656 ms saved per
    request in the cost model [C])"""
    env.setenv("PONE_RESUME_ALIGN", "1")
    n = 65536
    on, off = _pieces(11776, n, align=True), _pieces(11776, n, align=False)
    assert _replays(off, n) == 0 and _replays(on, n) == 8 and len(on) == len(off)
    assert _cost(off, n) - _cost(on, n) == 8 * (E_MS - T_MS)


# ---- plan_chunks -----------------------------------------------------------------------------------------------------------------------------------------------------


def test_plan_chunks_aligns_a_multi_chunk_final_piece(env):
    env.setenv("PONE_RESUME_ALIGN", "1")
    n = 65536
    got = PD.plan_chunks(11776, n, SIZES_A, total=n)
    assert [(c.lo, c.hi) for c in got] == _pieces(11776, n, align=True)
    # with the lanes: the first chunk takes the smallest size that holds [11776, 15360) (3584 -> 4096)
    got = PD.plan_chunks(11776, n, SIZES_ALL, total=n)
    assert tuple(got[0]) == (11776, 15360, 4096) and all(c.lo % C == 0 for c in got[1:])
    # a non-final multi-chunk piece (no total, or total past it): aligned too, against the split-on gain
    assert [(c.lo, c.hi) for c in PD.plan_chunks(11776, 11776 + 4 * C, SIZES_A, total=n)][:2] == [
        (11776, 15360),
        (15360, 20480),
    ]
    # one chunk or less: unchanged
    assert [tuple(c) for c in PD.plan_chunks(11776, 16000, SIZES_A, total=n)] == [(11776, 16000, 5120)]


def test_check_zone_cut_ignores_the_alignment(env):
    """an aligned plugin piece is not a missed zone cut"""
    env.setenv("PONE_RESUME_ALIGN", "1")
    logs = []
    pp = PD.PPrefill(None, PD.PCapacity(step_tokens=C, sizes=SIZES_A), log=logs.append)
    pp._check_zone_cut(0, "r", 11776, 16896, 60000)
    assert pp.stats.get("zone_cut_missed", 0) == 0 and not logs


# ---- the capability -----------------------------------------------------------------------------------------------------------------------------------------------------


def _caps(env, plugin_aligns=True):
    env.setenv("DSV41_PONE_FABRIC", "0")  # (no ttnn on the CPU host)
    if plugin_aligns is not None:
        # (the installed vllm_tt_plugin decides "align" (_plugin_aligns): the rel7 image's plugin has no get_tt_prefill_zone_align, rel8's
        #  70dac9c has it [M .45 12-04]; the capability tests pin the plugin side, test_capability_left_out_for_an_old_plugin covers both)
        env.setattr(PD, "_plugin_aligns", lambda: bool(plugin_aligns))
    return PD.plugin_capabilities(512, PD.PCapacity(step_tokens=C, sizes=SIZES_A))


def test_composed_under_dsv41_pone(env):
    """ON in the pone composition after its device check [M .46 ra_dev 12-04 00:58Z]: unset PONE_RESUME_ALIGN takes the composed value"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    assert ("PONE_RESUME_ALIGN", "1") in [(k, v) for k, v, _ in PW.composed_flags({})]
    assert not PD.resume_align_on()  # (DSV41_PONE unset: off)
    env.setenv("DSV41_PONE", "1")
    assert PD.resume_align_on()
    assert _caps(env)["prefill_zone_cut"].get("align") == 1
    env.setenv("PONE_RESUME_ALIGN", "0")  # (the environment wins)
    assert not PD.resume_align_on()


def test_capability_left_out_for_an_old_plugin(env):
    """a plugin without get_tt_prefill_zone_align (before 776324b) refuses the key at boot: the capability leaves it out"""
    import sys
    import types

    env.setenv("PONE_RESUME_ALIGN", "1")
    old = types.ModuleType("vllm_tt_plugin.config")
    pkg = types.ModuleType("vllm_tt_plugin")
    pkg.config = old
    env.setitem(sys.modules, "vllm_tt_plugin", pkg)
    env.setitem(sys.modules, "vllm_tt_plugin.config", old)
    assert "align" not in _caps(env, plugin_aligns=None)["prefill_zone_cut"]
    old.get_tt_prefill_zone_align = lambda cfg: True
    assert _caps(env, plugin_aligns=None)["prefill_zone_cut"]["align"] == 1


def test_capability(env):
    assert _caps(env)["prefill_zone_cut"] == {"rows": R, "unit": C, "grid": G}  # (off: the key set is unchanged)
    env.setenv("PONE_RESUME_ALIGN", "1")
    assert _caps(env)["prefill_zone_cut"] == {"rows": R, "unit": C, "grid": G, "align": 1}
    env.setenv("PONE_TAIL_STAIR", "off")  # (the plugin aligns inside its zone cut: no split, no capability)
    assert "prefill_zone_cut" not in _caps(env)


# ---- the plugin's rule ----------------------------------------------------------------------------------------------------------------------------------------------------


def test_plugin_rule_equals_p_tail(env):
    sched = pytest.importorskip("vllm_tt_plugin.scheduler")
    import inspect

    rule = getattr(sched, "zone_cut_piece_end", None)
    if rule is None or "align" not in inspect.signature(rule).parameters:
        pytest.skip("this vllm_tt_plugin's zone_cut_piece_end has no align (the perf-trace §14 hunk)")
    n_al = 0
    for total in list(range(C + 1, 8 * C + 2, 211)) + [21504, 23552, 28672, 65536, 1_044_480]:
        for pos in range(0, total, 512):
            for budget in (C, 4096):
                end = min(pos + budget, total)
                for align in (False, True):
                    want = PT.piece_end(pos, end, total, C, R=R, split=True, align=align)
                    assert rule(pos, end, total, R, C, G, align=align) == want, (pos, end, total, align)
                    n_al += align and want != PT.piece_end(pos, end, total, C, R=R, split=True, align=False)
    assert n_al > 1000
