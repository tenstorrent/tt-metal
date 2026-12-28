# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only gate for the Coarse-to-Sparse schedule maths (``pipelines/minimax_h3/c2s_schedule.py``).

No device. What is pinned:

* the authors' two per-step tables from the C2S project page (``c2s_page_schedules.json``): grid,
  listed time and window of every step, for the image model (FLUX 3, 50 steps) and the video model
  (WAN 2.2 720p, 40 steps);
* the formulas against numbers worked out earlier from the papers;
* the plan invariants on H3's own schedule and grids;
* the default cost model against the table it was taken from;
* the two named settings of the command line (``C2S_PRESETS``): ``h3``, the measured H3 setting and the one to
  use, and ``paper-wan``, the paper's WAN 2.2 setting for comparison.

The constants named ``IMAGE_*``, ``VIDEO_*`` and the two rule functions are inputs of this test that belong
to those two models. They are not defaults of the library (its named settings are the two presets).
"""

import json
import math
from pathlib import Path

import pytest
import torch

from ....pipelines.minimax_h3 import c2s_schedule as c2s
from ....pipelines.minimax_h3.c2s_schedule import C2SConfig, H3CostModel, PowerLaw, build_plan
from ....pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler

PAGE = json.loads((Path(__file__).parent / "c2s_page_schedules.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True, scope="module")
def _few_torch_threads():
    """These tests are tiny: keep them off the other cores (a device run may be timing on the same host)."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 4))
    yield
    torch.set_num_threads(before)


# ---- FLUX 3 at 4096^2 (image table): square grids from 64 to 256 tokens per side.
IMAGE_FULL = (1, 256, 256)
IMAGE_LOWEST_SIDE = 64
# The page prints beta = 1.48 (two decimals). The grid column needs the unrounded value: these reproduce it.
IMAGE_BETAS_THAT_FIT = (1.4779, 1.4780, 1.4781, 1.4782)
# With the printed 1.48 the rule gives a smaller grid at these steps: (step, page g, rule g).
IMAGE_PRINTED_BETA_GRID_MISMATCHES = [
    (24, 71, 70),
    (25, 76, 75),
    (28, 94, 93),
    (31, 119, 118),
    (32, 129, 128),
    (33, 141, 140),
    (34, 155, 154),
    (35, 171, 170),
    (36, 190, 189),
    (37, 213, 211),
    (38, 240, 238),
]


def _image_window_floor(grid):
    """The image window is a band of ``w`` rows; it must hold the 64 x 64 = 4096 tokens of the lowest grid."""
    _, height, width = grid
    return (1, math.ceil(4096 / width), math.ceil(4096 / height))


# ---- WAN 2.2 at 720p (video table): 21 x 45 x 80 tokens, lowest 11 x 30 x 52.
VIDEO_FULL = (21, 45, 80)
VIDEO_LOWEST_FRAMES = 11
VIDEO_LOWEST_SHORT = 30
VIDEO_WINDOW_FLOOR = (10, 23, 23)


def _wan_long_side(short):
    """A straight line from 30 x 52 (WAN's own 480 x 832) to 45 x 80, rounded up."""
    return 52 + -(-(short - 30) * 28 // 15)


def _page_sigmas(nsteps, shift):
    """The page's schedule: ``shift u / (1 + (shift - 1) u)``, ``u = 1 - i / nsteps``, one forward per value."""
    out = []
    for i in range(nsteps):
        u = 1 - i / nsteps
        out.append(shift * u / (1 + (shift - 1) * u))
    return out + [0.0]


def _image_plan(beta):
    image = PAGE["image"]
    config = C2SConfig(
        spatial=PowerLaw(image["A"], beta),
        delta=image["delta"],
        eta=image["eta"],
        min_short=IMAGE_LOWEST_SIDE,
        long_side=lambda side: side,
        window_floor=_image_window_floor,
    )
    return build_plan(_page_sigmas(image["nsteps"], image["shift"]), IMAGE_FULL, config)


def _video_plan(**overrides):
    video = PAGE["video"]
    settings = dict(
        spatial=PowerLaw(video["sp"]["A"], video["sp"]["beta"]),
        temporal=PowerLaw(video["tm"]["A"], video["tm"]["beta"]),
        delta=video["delta"],
        eta=video["eta"],
        min_short=VIDEO_LOWEST_SHORT,
        min_frames=VIDEO_LOWEST_FRAMES,
        long_side=_wan_long_side,
        window_floor=VIDEO_WINDOW_FLOOR,
    )
    settings.update(overrides)
    return build_plan(_page_sigmas(video["nsteps"], video["shift"]), VIDEO_FULL, C2SConfig(**settings))


def _image_mismatches(plan):
    bad = []
    for forward, step in zip(plan.forwards, PAGE["image"]["steps"], strict=True):
        side, rows = step["g"], step["w"]
        window = forward.grid if forward.window is None else forward.window
        if forward.grid != (1, side, side):
            bad.append((forward.index, "grid", side, forward.grid[1]))
        if round(forward.model_sigma, 4) != step["t"]:
            bad.append((forward.index, "time", step["t"], forward.model_sigma))
        if window != (1, rows, rows):
            bad.append((forward.index, "window", rows, window))
    return bad


def _video_mismatches(plan):
    bad = []
    for forward, step in zip(plan.forwards, PAGE["video"]["steps"], strict=True):
        window = forward.grid if forward.window is None else forward.window
        if forward.grid != (step["f"], step["h"], step["w"]):
            bad.append((forward.index, "grid", (step["f"], step["h"], step["w"]), forward.grid))
        if round(forward.model_sigma, 4) != step["t"]:
            bad.append((forward.index, "time", step["t"], forward.model_sigma))
        if window != (step["wt"], step["wh"], step["ww"]):
            bad.append((forward.index, "window", (step["wt"], step["wh"], step["ww"]), window))
    return bad


# ----------------------------------------------------------------------------------------------- 1. The authors' tables


def test_fixture_is_the_page_data():
    assert PAGE["image"]["nsteps"] == len(PAGE["image"]["steps"]) == 50
    assert PAGE["video"]["nsteps"] == len(PAGE["video"]["steps"]) == 40
    assert (PAGE["image"]["shift"], PAGE["image"]["delta"], PAGE["image"]["eta"]) == (16.0, 0.01, 0.3)
    assert (PAGE["video"]["shift"], PAGE["video"]["delta"], PAGE["video"]["eta"]) == (12.0, 0.005, 0.1)
    assert (PAGE["image"]["A"], PAGE["image"]["beta"]) == (698.33, 1.48)
    assert (PAGE["video"]["sp"]["A"], PAGE["video"]["sp"]["beta"]) == (1392.95, 2.4977)
    assert (PAGE["video"]["tm"]["A"], PAGE["video"]["tm"]["beta"]) == (9.9623, 1.1262)
    last = PAGE["video"]["steps"][-1]
    assert (last["f"], last["h"], last["w"]) == VIDEO_FULL
    assert PAGE["image"]["steps"][-1]["g"] == IMAGE_FULL[1]


@pytest.mark.parametrize("beta", IMAGE_BETAS_THAT_FIT)
def test_image_table_reproduced_step_for_step(beta):
    plan = _image_plan(beta)
    assert len(plan.forwards) == 50
    assert _image_mismatches(plan) == []


def test_image_table_is_not_reproduced_by_the_printed_beta():
    """Falsification: with beta = 1.48 exactly (as printed) the grid column comes out wrong at 11 steps."""
    plan = _image_plan(PAGE["image"]["beta"])
    grid_bad = [(i, page, rule) for i, what, page, rule in _image_mismatches(plan) if what == "grid"]
    assert grid_bad == IMAGE_PRINTED_BETA_GRID_MISMATCHES


@pytest.mark.parametrize("beta", [1.4778, 1.4783])
def test_image_beta_range_is_tight(beta):
    assert _image_mismatches(_image_plan(beta)) != []


def test_video_table_reproduced_step_for_step():
    plan = _video_plan()
    assert len(plan.forwards) == 40
    assert _video_mismatches(plan) == []


def test_video_table_is_not_reproduced_with_the_side_ratio():
    """Falsification of ``r = sqrt(N_new / N_old)``: SPEED's plain side ratio gives other listed times."""
    plan = _video_plan()
    wrong = 0
    for forward, step, previous in zip(plan.forwards[1:], PAGE["video"]["steps"][1:], plan.forwards):
        if forward.grew:
            side_ratio = forward.grid[1] / previous.grid[1] if forward.grid[1] != previous.grid[1] else 1.0
            wrong += round(c2s.aligned_sigma(forward.sigma, side_ratio), 4) != step["t"]
    assert wrong == 12  # all 12 growth steps: 6 grow frames only (side ratio 1), 6 grow in space


def test_page_tables_structure():
    image, video = _image_plan(IMAGE_BETAS_THAT_FIT[2]), _video_plan()
    # image: 23 steps at 64, one grid change per step for 17 steps, 11 steps at 256; dense for 25 steps
    assert [f.grid[1] for f in image.forwards[:23]] == [64] * 23
    assert sum(f.grew for f in image.forwards) == 17
    assert [f.index for f in image.forwards if f.grew] == list(range(23, 40))
    assert sum(f.grid == IMAGE_FULL for f in image.forwards) == 11
    assert sum(f.window is None for f in image.forwards) == 25
    assert len(image.stages) == 18
    # video: 13 steps at the lowest grid, 12 grid changes (time first, then space), 11 steps at full,
    # dense for 20 steps, the time window full until the last three steps
    assert sum(f.grid == (11, 30, 52) for f in video.forwards) == 13
    assert [f.index for f in video.forwards if f.grew] == [13, 14, 15, 16, 17, 18, 24, 25, 26, 27, 28, 29]
    assert sum(f.grid == VIDEO_FULL for f in video.forwards) == 11
    assert sum(f.window is None for f in video.forwards) == 20
    assert [f.window[0] for f in video.forwards[-3:]] == [18, 10, 10]
    assert all(f.window is None or f.window[0] == f.grid[0] for f in video.forwards[:-3])
    assert len(video.stages) == 13
    # the listed time is above the scheduled one exactly at the growth steps
    for plan in (image, video):
        for forward in plan.forwards:
            assert (forward.model_sigma > forward.sigma) == forward.grew
            assert forward.grew or forward.model_sigma == forward.sigma


# ---------------------------------------------------------------------------------------------------------- 2. Formulas


def test_activation_sigma_values():
    """Switch times worked out from the paper's Eq. (5) with its Tables S1 / S2."""
    table = [
        # w, A, beta, delta, sigma
        (5.25, 9.96, 1.13, 0.005, 0.9653),  # WAN frames leave scale 0.5
        (10.5, 9.96, 1.13, 0.005, 0.9390),  # WAN frames full
        (30, 1392.95, 2.50, 0.005, 0.8947),  # WAN space leaves 480p
        (45, 1392.95, 2.50, 0.005, 0.8259),  # WAN 720p full
        (60, 1392.95, 2.50, 0.005, 0.7637),  # WAN 960p full
        (64, 698.33, 1.48, 0.01, 0.9504),  # FLUX 3 leaves scale 0.25
        (256, 698.33, 1.48, 0.01, 0.8258),  # FLUX 3 full
        (64, 698.33, 1.48, 0.1, 0.8560),  # Ideogram 4
        (256, 698.33, 1.48, 0.1, 0.5904),
    ]
    for w, A, beta, delta, expected in table:
        assert c2s.activation_sigma(w, A, beta, delta) == pytest.approx(expected, abs=5e-5), (w, A, beta, delta)


def test_resolved_sigma_values():
    """Sigma at which the uncapped window of Eq. (12) is 1/k of its axis, eta = 0.1 (same note, section 5)."""
    table = [
        # k, A, beta, sigma
        (1, 1392.95, 2.50, 0.926),
        (2, 1392.95, 2.50, 0.840),
        (4, 1392.95, 2.50, 0.687),
        (8, 1392.95, 2.50, 0.480),
        (1, 9.96, 1.13, 0.513),
        (2, 9.96, 1.13, 0.416),
        (4, 9.96, 1.13, 0.325),
        (8, 9.96, 1.13, 0.245),
    ]
    for k, A, beta, expected in table:
        assert c2s.resolved_sigma(k, A, beta, 0.1) == pytest.approx(expected, abs=5e-4), (k, A, beta)


def test_cutoff_and_window_frequency_invert_their_times():
    for A, beta in ((1392.95, 2.4977), (698.33, 1.4781), (9.9623, 1.1262)):
        for sigma in (0.999, 0.97, 0.9, 0.75, 0.5, 0.2, 0.01):
            w_max = c2s.cutoff_frequency(sigma, A, beta, 0.005)
            assert c2s.activation_sigma(w_max, A, beta, 0.005) == pytest.approx(sigma, rel=1e-12)
            w_eta = c2s.resolved_frequency(sigma, A, beta, 0.1)
            assert c2s.resolved_sigma(w_eta, A, beta, 0.1) == pytest.approx(sigma, rel=1e-12)
            # the frequency at the cutoff has exactly the "active" power, and Eq. (9)'s uncertainty there is eta
            assert c2s.power_law(w_max, A, beta) == pytest.approx(c2s.active_power(sigma, 0.005), rel=1e-12)
            s2 = c2s.noise_to_signal(sigma) ** 2
            assert s2 / (c2s.power_law(w_eta, A, beta) + s2) == pytest.approx(0.1, rel=1e-12)


def test_active_power_is_the_root_of_eq5():
    for sigma in (0.99, 0.9, 0.5, 0.1, 1e-6):
        for delta in (0.005, 0.1):
            p = c2s.active_power(sigma, delta)
            s2 = c2s.noise_to_signal(sigma) ** 2
            assert p * (1 + p - delta) == pytest.approx(delta * s2, rel=1e-12)


def test_frequency_limits_and_monotony():
    A, beta = 1392.95, 2.4977
    assert c2s.cutoff_frequency(1.0, A, beta, 0.005) == 0.0
    assert c2s.cutoff_frequency(0.0, A, beta, 0.005) == math.inf
    assert c2s.resolved_frequency(1.0, A, beta, 0.1) == 0.0
    assert c2s.resolved_frequency(0.0, A, beta, 0.1) == math.inf
    assert c2s.noise_to_signal(1.0) == math.inf and c2s.noise_to_signal(0.0) == 0.0
    sigmas = c2s.shifted_sigmas(50, 12.0)[:-1]
    cutoffs = [c2s.cutoff_frequency(s, A, beta, 0.005) for s in sigmas]
    resolved = [c2s.resolved_frequency(s, A, beta, 0.1) for s in sigmas]
    assert all(a < b for a, b in zip(cutoffs, cutoffs[1:]))
    assert all(a < b for a, b in zip(resolved, resolved[1:]))
    # a larger tolerance or threshold lets the grid stay small / the window shrink earlier
    assert c2s.cutoff_frequency(0.9, A, beta, 0.1) < c2s.cutoff_frequency(0.9, A, beta, 0.005)
    assert c2s.resolved_frequency(0.9, A, beta, 0.3) > c2s.resolved_frequency(0.9, A, beta, 0.1)


def test_alignment_conditions():
    """SPEED App. A.2: kappa * sigma = sigma~ and kappa * (1 - sigma) = r * (1 - sigma~)."""
    for sigma in (0.99, 0.9, 0.7018, 0.3):
        for r in (1.0, math.sqrt(12 / 11), 1.2, 4 / 3, math.sqrt(2.0), 2.0, 3.394):
            k = c2s.kappa(sigma, r)
            aligned = c2s.aligned_sigma(sigma, r)
            assert k * sigma == pytest.approx(aligned, rel=1e-15)
            assert k * (1 - sigma) == pytest.approx(r * (1 - aligned), rel=1e-12)
            assert c2s.noise_to_signal(aligned) == pytest.approx(r * c2s.noise_to_signal(sigma), rel=1e-12)
            assert (aligned == sigma) if r == 1.0 else (sigma < aligned < 1.0 and 1.0 < k < r)


def test_alignment_matches_the_speed_example():
    """WAN 480p -> 720p in SPEED's own setting: 0.7018 -> 0.7792."""
    assert c2s.kappa(0.7018, 1.5) == pytest.approx(1.110, abs=5e-4)
    assert c2s.aligned_sigma(0.7018, 1.5) == pytest.approx(0.7792, abs=5e-4)
    assert c2s.growth_ratio(30 * 52, 45 * 78) == pytest.approx(1.5, rel=1e-15)
    assert c2s.growth_ratio(11, 12) == pytest.approx(math.sqrt(12 / 11), rel=1e-15)


def test_formula_argument_checks(expect_error):
    for bad in (0.0, 1.0, -0.1, 1.5):
        with expect_error(ValueError, "delta"):
            c2s.cutoff_frequency(0.5, 100.0, 2.0, bad)
        with expect_error(ValueError, "eta"):
            c2s.resolved_frequency(0.5, 100.0, 2.0, bad)
    with expect_error(ValueError, "sigma"):
        c2s.noise_to_signal(1.1)
    with expect_error(ValueError, "frequency"):
        c2s.power_law(0.0, 1.0, 1.0)
    with expect_error(ValueError, "positive"):
        PowerLaw(-1.0, 2.0)
    with expect_error(ValueError, "sigma points"):
        c2s.shifted_sigmas(1, 12.0)


# ---------------------------------------------------------------------------- 3. The rules of build_plan on small cases

WAN_SPATIAL = PowerLaw(1392.95, 2.4977)  # the paper's WAN 2.2 constants: NOT H3's, used here as plain numbers
WAN_TEMPORAL = PowerLaw(9.9623, 1.1262)
H3_FULL = c2s.H3_FULL_GRID
H3_GRIDS = c2s.H3_GRIDS


def test_grid_is_the_first_integer_strictly_above_the_cutoff():
    delta = 0.005
    edge = c2s.activation_sigma(12, WAN_SPATIAL.A, WAN_SPATIAL.beta, delta)  # here w_max is exactly 12
    above, below = edge + 1e-9, edge - 1e-9
    assert c2s.cutoff_frequency(above, WAN_SPATIAL.A, WAN_SPATIAL.beta, delta) < 12
    assert c2s.cutoff_frequency(below, WAN_SPATIAL.A, WAN_SPATIAL.beta, delta) > 12
    listed = C2SConfig(spatial=WAN_SPATIAL, delta=delta, grids=H3_GRIDS)
    ranged = C2SConfig(spatial=WAN_SPATIAL, delta=delta, min_short=6)
    # cutoff just under 12: a 12-token short side (Nyquist 12) is enough
    assert build_plan([above, 0.0], H3_FULL, listed).forwards[0].grid == (107, 12, 21)
    assert build_plan([above, 0.0], H3_FULL, ranged).forwards[0].grid == (107, 12, 21)
    # cutoff just over 12: 13 tokens are needed; the list moves up to 16 x 28, the range gives 13 x ceil(22.75)
    assert build_plan([below, 0.0], H3_FULL, listed).forwards[0].grid == (107, 16, 28)
    assert build_plan([below, 0.0], H3_FULL, ranged).forwards[0].grid == (107, 13, 23)


def test_grid_is_clipped_to_the_lowest_and_the_full_grid():
    config = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, min_short=6)
    plan = build_plan([1.0, 0.9999, 0.5, 0.0], H3_FULL, config)
    assert [f.grid for f in plan.forwards] == [(107, 6, 11), (107, 6, 11), H3_FULL]
    assert plan.forwards[0].cutoff == 0.0 and plan.forwards[2].cutoff > 24


def test_portrait_grids_use_the_short_side():
    config = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, min_short=12)
    plan = build_plan([1.0, 0.0], (107, 42, 24), config)
    assert plan.forwards[0].grid == (107, 21, 12)
    listed = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=[(21, 12), (28, 16)])
    assert build_plan([1.0, 0.0], (107, 42, 24), listed).forwards[0].grid == (107, 21, 12)


def test_frames_follow_the_temporal_law_only_when_asked():
    sigmas = _page_sigmas(40, 12.0)
    both_laws = dict(spatial=WAN_SPATIAL, temporal=WAN_TEMPORAL, delta=0.005, min_short=30)
    fixed = build_plan(sigmas, VIDEO_FULL, C2SConfig(**both_laws))
    assert {f.grid[0] for f in fixed.forwards} == {21}
    listed = build_plan(sigmas, VIDEO_FULL, C2SConfig(frame_counts=[11, 16], **both_laws))
    assert sorted({f.grid[0] for f in listed.forwards}) == [11, 16, 21]
    ranged = _video_plan(eta=None)
    for a, b in zip(listed.forwards, ranged.forwards):
        assert a.grid[0] >= b.grid[0]  # the list only ever moves a frame count up


def test_window_rule_floor_and_dense():
    eta = 0.1
    config = C2SConfig(spatial=WAN_SPATIAL, eta=eta, window_floor=(1, 12, 21))
    sigmas = c2s.shifted_sigmas(50, 12.0)
    plan = build_plan(sigmas, H3_FULL, config)
    assert len(plan.stages) == 1 and plan.stages[0].sigmas == tuple(sigmas)
    seen_dense = seen_window = seen_floor = False
    for forward in plan.forwards:
        w_eta = c2s.resolved_frequency(forward.sigma, WAN_SPATIAL.A, WAN_SPATIAL.beta, eta)
        raw_h = math.inf if w_eta == 0 else 24 / w_eta
        raw_w = math.inf if w_eta == 0 else 42 / w_eta
        want_h = 24 if raw_h >= 24 else min(24, max(12, math.floor(raw_h + 0.5)))
        want_w = 42 if raw_w >= 42 else min(42, max(21, math.floor(raw_w + 0.5)))
        if (want_h, want_w) == (24, 42):
            assert forward.window is None
            seen_dense = True
        else:
            assert forward.window == (107, want_h, want_w)  # no temporal law: the window spans all frames
            seen_window = True
            seen_floor |= forward.window == (107, 12, 21)
    assert seen_dense and seen_window and seen_floor
    # windows only shrink as sigma falls
    sizes = [f.window_tokens for f in plan.forwards]
    assert all(a >= b for a, b in zip(sizes, sizes[1:]))


def test_temporal_window_switch_and_floor_function():
    sigmas = c2s.shifted_sigmas(50, 12.0)
    base = dict(spatial=WAN_SPATIAL, temporal=WAN_TEMPORAL, eta=0.1)
    with_time = build_plan(sigmas, H3_FULL, C2SConfig(**base))
    without = build_plan(sigmas, H3_FULL, C2SConfig(temporal_window=False, **base))
    assert any(f.window is not None and f.window[0] < 107 for f in with_time.forwards)
    assert all(f.window is None or f.window[0] == 107 for f in without.forwards)
    for a, b in zip(with_time.forwards, without.forwards):
        if a.window is not None and b.window is not None:
            assert a.window[1:] == b.window[1:]
    floored = build_plan(sigmas, H3_FULL, C2SConfig(window_floor=lambda grid: (grid[0] // 2, 8, 8), **base))
    assert min(f.window[0] for f in floored.forwards if f.window) == 53
    assert min(f.window[1] for f in floored.forwards if f.window) == 8
    # a floor above the grid cannot enlarge the window past the grid
    huge = build_plan(sigmas, H3_FULL, C2SConfig(window_floor=(999, 999, 999), **base))
    assert all(f.window is None for f in huge.forwards)


def test_kept_fractions():
    plan = build_plan([0.5, 0.0], H3_FULL, C2SConfig(spatial=WAN_SPATIAL, eta=0.1, window_floor=(1, 12, 21)))
    forward = plan.forwards[0]
    assert forward.window == (107, 12, 21)
    assert forward.video_tokens == 107 * 24 * 42 == 107856
    assert forward.window_tokens == 107 * 12 * 21
    assert forward.window_fraction == pytest.approx(0.25)
    assert forward.kept_fraction() == pytest.approx(0.25)
    prefix, video, window = 1245, 107856, 107 * 12 * 21
    total = prefix + video
    expected = (video * (prefix + window) + prefix * total) / total**2
    assert forward.kept_fraction(prefix) == pytest.approx(expected, rel=1e-15)
    assert 0.25 < forward.kept_fraction(prefix) < 0.27
    dense = build_plan([0.5, 0.0], H3_FULL, C2SConfig(spatial=WAN_SPATIAL)).forwards[0]
    assert dense.window_fraction == 1.0 and dense.kept_fraction(prefix) == 1.0
    assert plan.rows(prefix) == [109101] and plan.padded_rows(prefix) == [109312]
    assert plan.video_tokens() == [107856] and plan.window_fractions() == [pytest.approx(0.25)]


def test_build_plan_argument_checks(expect_error):
    ok = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=H3_GRIDS)
    for bad_sigmas, word in (
        ([1.0], "sigma points"),
        ([1.0, 1.0, 0.0], "decreasing"),
        ([0.5, 0.6, 0.0], "decreasing"),
        ([1.2, 0.0], "lie in"),
        ([0.5, -0.1], "lie in"),
    ):
        with expect_error(ValueError, word):
            build_plan(bad_sigmas, H3_FULL, ok)
    with expect_error(ValueError, "a grid is"):
        build_plan([1.0, 0.0], (107, 24), ok)
    with expect_error(ValueError, "positive integers"):
        build_plan([1.0, 0.0], (107, 0, 42), ok)
    bad_configs = [
        (C2SConfig(spatial=WAN_SPATIAL, delta=1.0, grids=H3_GRIDS), "delta must"),
        (C2SConfig(spatial=WAN_SPATIAL, eta=0.0), "eta must"),
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005), "nothing to coarsen"),
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=H3_GRIDS, min_short=12), "either grids"),
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=[(30, 21)]), "does not fit"),  # taller than the full grid
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=[(12, 30), (16, 28)]), "never shrink"),  # width shrinks
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005, min_short=25), "min_short"),
        (C2SConfig(spatial=WAN_SPATIAL, delta=0.005, min_frames=50), "temporal"),  # frames without a temporal law
        (C2SConfig(spatial=WAN_SPATIAL, temporal=WAN_TEMPORAL, delta=0.005, min_frames=200), "min_frames"),
    ]
    for config, word in bad_configs:
        with expect_error(ValueError, word):
            build_plan([1.0, 0.0], H3_FULL, config)


# ---------------- 4. Plan invariants on H3's own schedule (50 sigma points, shift 12, 107 x 24 x 42 tokens, four grids)

# Constants of other models (paper Table S1), used only to exercise the rules. H3's own fitted law (the `h3`
# preset) is used in sections 6 and 7.
H3_SPATIAL = PowerLaw(40.81406110037094, 1.9691963311140177)
H3_CASES = {
    "wan-delta0.005": dict(spatial=WAN_SPATIAL, delta=0.005, grids=H3_GRIDS),
    "wan-delta0.1": dict(spatial=WAN_SPATIAL, delta=0.1, grids=H3_GRIDS),
    "wan-delta0.005-eta0.1": dict(spatial=WAN_SPATIAL, delta=0.005, eta=0.1, grids=H3_GRIDS),
    "wan-delta0.1-eta0.3-floor": dict(
        spatial=WAN_SPATIAL, delta=0.1, eta=0.3, grids=H3_GRIDS, window_floor=(1, 12, 21)
    ),
    "wan-time-window": dict(
        spatial=WAN_SPATIAL, temporal=WAN_TEMPORAL, delta=0.005, eta=0.1, grids=H3_GRIDS, window_floor=(10, 12, 21)
    ),
    "wan-range": dict(spatial=WAN_SPATIAL, delta=0.005, eta=0.1, min_short=12),
    "images-delta0.01": dict(spatial=PowerLaw(698.33, 1.4781), delta=0.01, eta=0.3, grids=H3_GRIDS),
    "lingbot-delta0.05": dict(spatial=PowerLaw(11.01, 1.89), delta=0.05, eta=0.3, grids=H3_GRIDS),
    "sparse-only": dict(spatial=WAN_SPATIAL, eta=0.1, grids=H3_GRIDS),
    "two-grids": dict(spatial=WAN_SPATIAL, delta=0.02, grids=[(12, 21)]),
}


def _h3_scheduler_sigmas():
    scheduler = MiniMaxH3Scheduler(shift=12.0)
    scheduler.set_timesteps(50)
    return [float(s) for s in scheduler.sigmas]


def _h3_formula_sigmas():
    u = torch.linspace(1.0, 0.0, 50, dtype=torch.float64)
    return [float(s) for s in 12.0 * u / (1.0 + 11.0 * u)]


H3_SIGMA_SOURCES = {"scheduler-float32": _h3_scheduler_sigmas, "formula-float64": _h3_formula_sigmas}


def test_h3_sigma_sources_agree():
    scheduler, formula, library = _h3_scheduler_sigmas(), _h3_formula_sigmas(), c2s.shifted_sigmas(50, 12.0)
    assert len(scheduler) == len(formula) == len(library) == 50
    assert scheduler[0] == formula[0] == library[0] == 1.0
    assert scheduler[-1] == formula[-1] == library[-1] == 0.0
    assert max(abs(a - b) for a, b in zip(scheduler, formula)) < 1e-6
    assert max(abs(a - b) for a, b in zip(library, formula)) < 1e-14
    assert formula[24] == pytest.approx(0.926, abs=5e-4) and formula[48] == pytest.approx(0.200, abs=5e-4)
    # the schedule is front-loaded: 29 of 49 forwards at sigma 0.9 or more (forward 28 sits on 0.9 itself)
    assert sum(s > 0.8999 for s in formula[:-1]) == 29
    # build_plan takes the scheduler's tensor as it is
    tensor_scheduler = MiniMaxH3Scheduler(shift=12.0)
    tensor_scheduler.set_timesteps(50)
    config = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, eta=0.1, grids=H3_GRIDS)
    assert build_plan(tensor_scheduler.sigmas, H3_FULL, config) == build_plan(scheduler, H3_FULL, config)


@pytest.mark.parametrize("case", list(H3_CASES))
def test_h3_plan_invariants(case):
    config = C2SConfig(**H3_CASES[case])
    for source in H3_SIGMA_SOURCES.values():  # the scheduler's own float32 values, and the formula in float64
        _check_h3_plan(build_plan(source(), H3_FULL, config), source(), config)


def _check_h3_plan(plan, sigmas, config):
    forwards, stages = plan.forwards, plan.stages

    # one entry per forward, in order, each at its scheduled sigma
    assert len(forwards) == 49
    assert [f.index for f in forwards] == list(range(49))
    assert [f.sigma for f in forwards] == sigmas[:-1]
    assert plan.sigmas == tuple(sigmas)

    # every forward is covered once by the stages
    covered = [i for stage in stages for i in range(stage.first, stage.first + stage.count)]
    assert covered == list(range(49))
    for stage in stages:
        members = forwards[stage.first : stage.last + 1]
        assert all(f.stage == stage.index and f.grid == stage.grid for f in members)
        assert stage.windows == tuple(f.window for f in members)
        assert len(stage.sigmas) == stage.count + 1
        # an Euler solver can walk the list: strictly decreasing
        assert all(a > b for a, b in zip(stage.sigmas, stage.sigmas[1:]))
        # first value: the model sigma of the first forward; then the scheduled sigmas; last: where the next starts
        assert stage.sigmas[0] == members[0].model_sigma
        assert list(stage.sigmas[1:-1]) == [f.sigma for f in members[1:]]
        assert stage.sigmas[-1] == sigmas[stage.last + 1]
        assert stage.entry_sigma == members[0].sigma and stage.ratio == members[0].ratio
        # only the first forward of a stage follows an expansion
        assert [f.grew for f in members] == [stage.index > 0] + [False] * (stage.count - 1)
    for a, b in zip(stages, stages[1:]):
        assert a.grid != b.grid and a.sigmas[-1] == b.entry_sigma < b.sigmas[0]
    assert stages[-1].sigmas[-1] == 0.0
    assert stages[0].sigmas[0] == 1.0 and stages[0].ratio == 1.0

    # grids: allowed, never shrinking, all frames kept, full at the end
    allowed = None if config.grids is None else {tuple(g) for g in config.grids} | {H3_FULL[1:]}
    for forward in forwards:
        assert forward.grid[0] == 107
        assert 1 <= forward.grid[1] <= 24 and 1 <= forward.grid[2] <= 42
        if allowed is not None:
            assert forward.grid[1:] in allowed
    for a, b in zip(forwards, forwards[1:]):
        assert all(x <= y for x, y in zip(a.grid, b.grid))
        assert b.grew == (b.grid != a.grid)
    assert stages[-1].grid == H3_FULL
    if config.delta is None:
        assert len(stages) == 1

    # the aligned sigma: only after a growth, with r from the position counts
    assert forwards[0].grew is False
    for previous, forward in zip(forwards, forwards[1:]):
        if forward.grew:
            r = math.sqrt(forward.video_tokens / previous.video_tokens)
            assert forward.ratio == pytest.approx(r, rel=1e-15) and r > 1.0
            assert forward.model_sigma == pytest.approx(c2s.aligned_sigma(forward.sigma, r), rel=1e-15)
            assert forward.sigma < forward.model_sigma < 1.0
        else:
            assert forward.ratio == 1.0 and forward.model_sigma == forward.sigma

    # windows: inside the grid, not below the floor, None exactly when every axis is full
    floor = config.window_floor if isinstance(config.window_floor, tuple) else (1, 1, 1)
    for forward in forwards:
        if config.eta is None:
            assert forward.window is None
        if forward.window is not None:
            assert forward.window != forward.grid
            for size, lowest, full in zip(forward.window, floor, forward.grid):
                assert min(lowest, full) <= size <= full
            if config.temporal is None:
                assert forward.window[0] == 107
        assert 0.0 < forward.window_fraction <= 1.0
        assert forward.window_fraction <= forward.kept_fraction(c2s.H3_PREFIX_ROWS) <= 1.0


def test_h3_plan_without_delta_and_eta_is_the_input_schedule():
    for source in H3_SIGMA_SOURCES.values():
        sigmas = source()
        for config in (C2SConfig(spatial=WAN_SPATIAL), C2SConfig(spatial=WAN_SPATIAL, grids=H3_GRIDS)):
            plan = build_plan(sigmas, H3_FULL, config)
            assert len(plan.stages) == 1
            stage = plan.stages[0]
            assert stage.grid == H3_FULL and stage.first == 0 and stage.count == 49
            assert list(stage.sigmas) == sigmas  # the very same numbers, nothing recomputed
            assert stage.windows == (None,) * 49
            assert all(f.model_sigma == f.sigma and not f.grew and f.window is None for f in plan.forwards)


def test_h3_plan_is_the_same_for_float32_and_float64_sigmas():
    for case, settings in H3_CASES.items():
        config = C2SConfig(**settings)
        a = build_plan(_h3_scheduler_sigmas(), H3_FULL, config)
        b = build_plan(_h3_formula_sigmas(), H3_FULL, config)
        shape_a = [(f.grid, f.window, f.grew) for f in a.forwards]
        shape_b = [(f.grid, f.window, f.grew) for f in b.forwards]
        assert shape_a == shape_b, case
        assert max(abs(x.model_sigma - y.model_sigma) for x, y in zip(a.forwards, b.forwards)) < 1e-6, case


def test_h3_plan_with_the_wan_constants():
    """First look with the paper's WAN constants (NOT H3's): where the four grids would switch."""
    sigmas = c2s.shifted_sigmas(50, 12.0)
    strict = build_plan(sigmas, H3_FULL, C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=H3_GRIDS))
    assert [(s.grid[1:], s.first, s.count) for s in strict.stages] == [
        ((12, 21), 0, 11),
        ((16, 28), 11, 5),
        ((20, 35), 16, 5),
        ((24, 42), 21, 28),
    ]
    assert [round(s.ratio, 4) for s in strict.stages] == [1.0, 1.3333, 1.25, 1.2]
    loose = build_plan(sigmas, H3_FULL, C2SConfig(spatial=WAN_SPATIAL, delta=0.1, grids=H3_GRIDS))
    assert sum(s.count for s in loose.stages if s.grid == H3_FULL) < 28  # a larger delta keeps the grid small longer
    for a, b in zip(strict.forwards, loose.forwards):
        assert a.video_tokens >= b.video_tokens


# ----------------------------------------------------------------------------------------- 5. Cost model and prediction


def test_cost_model_dense_table():
    """The cost model's own table: the 15 s clip with 1245 prefix rows, ms per forward."""
    table = [
        # grid, rows, padded rows, form 1, form 2
        ((107, 24, 42), 109101, 109312, 4806, 4810),
        ((107, 17, 30), 55815, 56064, 1569, 1564),
        ((107, 12, 21), 28209, 28416, 559, 582),
        ((107, 9, 14), 14727, 14848, 232, 276),
        ((107, 6, 10), 7665, 7680, 103, 161),
    ]
    model = H3CostModel()
    for grid, rows, padded, form1, form2 in table:
        assert grid[0] * grid[1] * grid[2] + c2s.H3_PREFIX_ROWS == rows
        assert model.padded(rows) == padded
        got1, got2 = model(rows)
        assert abs(got1 - form1) <= 0.5 and abs(got2 - form2) <= 0.5, grid
        assert model(rows, None) == model(rows, 1.0) == model.dense_ms(rows)
        assert model.note(rows) == ""


def test_cost_model_sparse_line_and_its_limits():
    model = H3CostModel()
    full = 109101
    for kept, expected in ((0.10, 1968), (0.15, 2117), (0.20, 2266)):  # same table, "full with sparse attention"
        assert model(full, kept) == (pytest.approx(expected, abs=0.6),) * 2  # the table is rounded to 1 ms
        assert model.note(full, kept) == ""
    assert model(full, 0.0)[0] == pytest.approx(1670.5)  # the floor: 4810 - 50 x (73.70 - 10.91)
    assert "extrapolated" in model.note(full, 0.03)
    # no measurement above 0.20 kept or at another length: the window gets no credit
    assert model(full, 0.5) == model.dense_ms(full) and "not credited" in model.note(full, 0.5)
    assert model(28209, 0.1) == model.dense_ms(28209) and "not credited" in model.note(28209, 0.1)


def test_cost_model_example_schedules():
    """The four example schedules of the same note: denoise seconds, form 1 to form 2."""
    model = H3CostModel()
    quarter, half, full = model(28209), model(55815), model(109101)
    sparse15, sparse10 = model(109101, 0.15), model(109101, 0.10)

    def seconds(*parts):
        return [sum(count * ms[j] for count, ms in parts) / 1000.0 for j in (0, 1)]

    for parts, low, high in (
        (((20, quarter), (15, half), (14, sparse15)), 64.3, 64.7),
        (((20, quarter), (15, half), (14, full)), 102.1, 102.4),
        (((20, full), (29, sparse15)), 157.6, 157.6),
        (((30, quarter), (10, half), (9, sparse10)), 50.2, 50.8),
    ):
        got = seconds(*parts)
        assert got[0] == pytest.approx(low, abs=0.15) and got[1] == pytest.approx(high, abs=0.15)


def test_predict_sums_the_forwards():
    sigmas = c2s.shifted_sigmas(50, 12.0)
    prefix = c2s.H3_PREFIX_ROWS
    plan = build_plan(sigmas, H3_FULL, C2SConfig(spatial=WAN_SPATIAL, delta=0.005, grids=H3_GRIDS))
    model = H3CostModel()
    prediction = plan.predict(prefix_rows=prefix)
    assert prediction.names == ("form1", "form2")
    assert len(prediction.per_forward_ms) == 49 and prediction.notes == ("",) * 49
    for forward, ms in zip(plan.forwards, prediction.per_forward_ms):
        assert ms == model(prefix + forward.video_tokens)
    for j in (0, 1):
        assert prediction.total_s[j] == pytest.approx(sum(ms[j] for ms in prediction.per_forward_ms) / 1000.0)
        assert prediction.baseline_s[j] == pytest.approx(49 * model(109101)[j] / 1000.0)
        assert prediction.speedup[j] == pytest.approx(prediction.baseline_s[j] / prediction.total_s[j])
    assert prediction.baseline_s == (pytest.approx(235.5, abs=0.05), pytest.approx(235.7, abs=0.05))
    assert 1.0 < prediction.speedup[0] < 49 * 4.81 / (49 * 0.55)  # between no gain and "all forwards at a quarter"

    # the fully dense plan costs the baseline
    dense = build_plan(sigmas, H3_FULL, C2SConfig(spatial=WAN_SPATIAL)).predict(prefix_rows=prefix)
    assert dense.total_s == pytest.approx(dense.baseline_s) and dense.speedup == pytest.approx((1.0, 1.0))

    # a stage overhead is added once per stage
    slow = plan.predict(prefix_rows=prefix, stage_overhead_ms=500.0)
    assert slow.total_s[0] == pytest.approx(prediction.total_s[0] + 0.5 * len(plan.stages))


def test_predict_with_windows_a_custom_model_and_overrides(expect_error):
    sigmas = c2s.shifted_sigmas(50, 12.0)
    prefix = c2s.H3_PREFIX_ROWS
    config = C2SConfig(spatial=WAN_SPATIAL, delta=0.005, eta=0.1, grids=H3_GRIDS, window_floor=(1, 6, 11))
    plan = build_plan(sigmas, H3_FULL, config)
    prediction = plan.predict(prefix_rows=prefix)
    model = H3CostModel()
    credited = 0
    for forward, ms, note in zip(plan.forwards, prediction.per_forward_ms, prediction.notes):
        rows = prefix + forward.video_tokens
        kept = forward.kept_fraction(prefix)
        if forward.window is None:
            assert ms == model.dense_ms(rows) and note == ""
        elif forward.grid == H3_FULL and kept <= 0.20:
            assert ms == (pytest.approx(1670.5 + 2975.0 * kept),) * 2
            credited += 1
        else:
            assert ms == model.dense_ms(rows) and "not credited" in note
    assert credited > 0

    # a plain function is a cost model too: one estimate, named estimate1
    flat = plan.predict(cost_model=lambda rows, kept: 1000.0 if kept is None else 250.0, prefix_rows=prefix)
    assert flat.names == ("estimate1",)
    windows = sum(f.window is not None for f in plan.forwards)
    assert flat.total_s == (pytest.approx((49 - windows) * 1.0 + windows * 0.25),)

    # kept fractions measured on a real block mask can replace the token-level ones
    override = [None] * 49
    override[-1] = 0.2
    assert plan.forwards[-1].window is not None
    swapped = plan.predict(prefix_rows=prefix, kept_fractions=override)
    assert swapped.per_forward_ms[-1] == (pytest.approx(1670.5 + 2975.0 * 0.2),) * 2
    assert swapped.per_forward_ms[:-1] == prediction.per_forward_ms[:-1]
    with expect_error(ValueError, "kept_fractions"):
        plan.predict(kept_fractions=[0.1])


# --------------------------------------------------------------------------------------------- 6. Command line and JSON


def _preset_config(name, **overrides):
    """A preset of the command line (`c2s.C2S_PRESETS`) as a config on H3's four grids."""
    laws = c2s.C2S_PRESETS[name]
    settings = dict(
        spatial=PowerLaw(*laws["spatial"]),
        temporal=PowerLaw(*laws["temporal"]),
        delta=laws["delta"],
        eta=laws["eta"],
        grids=H3_GRIDS,
        window_floor=laws["window_floor"],
    )
    settings.update(overrides)
    return C2SConfig(**settings)


def test_presets_are_the_measured_h3_setting_and_the_paper_wan_setting():
    """`h3` (the default to use) holds H3's fitted laws with the clean delta, eta and window floor; `paper-wan` holds
    the page's WAN 2.2 constants, delta and eta with no floor."""
    assert sorted(c2s.C2S_PRESETS) == ["h3", "paper-wan"] and c2s.C2S_DEFAULT_PRESET == "h3"
    h3, wan = c2s.C2S_PRESETS["h3"], c2s.C2S_PRESETS["paper-wan"]
    assert set(h3) == set(wan) == {"spatial", "temporal", "delta", "eta", "window_floor"}
    assert PowerLaw(*h3["spatial"]) == H3_SPATIAL and h3["temporal"] == (2.684677, 1.017587)
    assert (h3["delta"], h3["eta"], h3["window_floor"]) == (0.002, 0.7, (17, 12, 21))
    assert PowerLaw(*wan["spatial"]) == WAN_SPATIAL and PowerLaw(*wan["temporal"]) == WAN_TEMPORAL
    assert (wan["delta"], wan["eta"], wan["window_floor"]) == (PAGE["video"]["delta"], PAGE["video"]["eta"], None)


def test_command_line_prints_the_plan(capsys):
    assert c2s.main(["--preset", "h3"]) == 0
    out = capsys.readouterr().out
    assert "49 forwards, 4 stage(s)" in out
    assert "preset h3; spatial A=40.8141 beta=1.9692; temporal A=2.68468 beta=1.01759; delta=0.002; eta=0.7" in out
    assert "window floor 17x12x21" in out and "retime on" in out
    lines = out.splitlines()
    rows = [line.split() for line in lines if line[:3].strip().isdigit()]
    assert [int(row[0]) for row in rows] == list(range(49))
    assert rows[0][1:4] == ["1.00000", "1.00000", "107x12x21"]
    assert rows[23][1:6] == ["0.93134", "0.94761", "107x16x28", "1.3333", "dense"]
    assert rows[30][1:6] == ["0.88372", "0.90119", "107x24x42", "1.2000", "107x22x39"]
    assert rows[48][3] == "107x24x42" and rows[48][5] == "17x12x21"  # the floor
    assert sum("stage " in line and "forwards" in line for line in lines) == 4
    assert lines[-1].startswith("predicted denoise: ")
    prediction = build_plan(c2s.shifted_sigmas(50, 12.0), H3_FULL, _preset_config("h3")).predict(
        prefix_rows=c2s.H3_PREFIX_ROWS
    )
    assert f"{prediction.total_s[0]:.1f} s (form1), {prediction.total_s[1]:.1f} s (form2)" in lines[-1]
    # the same setting given by hand prints the same table (the preset is a name for these values)
    by_hand = ["--A", str(H3_SPATIAL.A), "--beta", str(H3_SPATIAL.beta), "--delta", "0.002", "--eta", "0.7"]
    by_hand += ["--tA", "2.684677", "--tbeta", "1.017587", "--floor", "17x12x21"]
    assert c2s.main(by_hand) == 0
    assert capsys.readouterr().out.replace("preset none;", "preset h3;") == out


def test_command_line_json_and_options(capsys, expect_error):
    # the paper's WAN setting with its delta and the window floor overridden
    assert c2s.main(["--preset", "paper-wan", "--delta", "0.1", "--floor", "10x12x21", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    config = C2SConfig(
        spatial=WAN_SPATIAL, temporal=WAN_TEMPORAL, delta=0.1, eta=0.1, grids=H3_GRIDS, window_floor=(10, 12, 21)
    )
    plan = build_plan(c2s.shifted_sigmas(50, 12.0), H3_FULL, config)
    assert data == json.loads(json.dumps(plan.to_dict()))
    assert len(data["forwards"]) == 49 and data["full_grid"] == [107, 24, 42]
    assert data["stages"][-1]["sigmas"][-1] == 0.0
    assert data["config"]["window_floor"] == [10, 12, 21]

    assert c2s.main(["--preset", "h3", "--delta", "none", "--eta", "none"]) == 0
    assert "49 forwards, 1 stage(s)" in capsys.readouterr().out
    assert c2s.main(["--preset", "h3", "--min-short", "12"]) == 0
    assert "range from short side 12" in capsys.readouterr().out
    with expect_error(SystemExit, None):
        c2s.main(["--preset", "h3", "--grids", "12x21", "--min-short", "12"])
    with expect_error(SystemExit, None):
        c2s.main(["--preset", "h3", "--tA", "9.9"])
    capsys.readouterr()


def test_command_line_presets_give_their_plans(capsys, expect_error):
    """`--preset h3` is the measured setting (23 / 4 / 3 / 19 forwards on the four grids); `--preset paper-wan` is
    the paper's WAN 2.2 setting (11 / 5 / 5 / 28: what a user of those constants gets), the same as the constants
    given by hand; an explicit option overrides the preset's value; without a preset the law is required."""

    def plan_of(args):
        assert c2s.main(args + ["--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        return data, [stage["count"] for stage in data["stages"]]

    sigmas = c2s.shifted_sigmas(50, 12.0)
    h3, h3_counts = plan_of(["--preset", "h3"])
    assert h3_counts == [23, 4, 3, 19]
    assert h3 == json.loads(json.dumps(build_plan(sigmas, H3_FULL, _preset_config("h3")).to_dict()))
    assert h3["config"]["window_floor"] == [17, 12, 21]
    wan, wan_counts = plan_of(["--preset", "paper-wan"])
    assert wan_counts == [11, 5, 5, 28]
    assert wan == json.loads(json.dumps(build_plan(sigmas, H3_FULL, _preset_config("paper-wan")).to_dict()))
    assert wan["config"]["window_floor"] is None
    by_hand = ["--A", "1392.95", "--beta", "2.4977", "--delta", "0.005", "--eta", "0.1", "--tA", "9.9623"]
    assert plan_of(by_hand + ["--tbeta", "1.1262"])[0] == wan
    # the paper's delta on H3's laws, the floor dropped; H3's law on the paper's setting
    mixed, mixed_counts = plan_of(["--preset", "h3", "--delta", "0.005", "--floor", "none"])
    assert mixed_counts == [29, 4, 2, 14] and mixed["config"]["window_floor"] is None
    expected = build_plan(sigmas, H3_FULL, _preset_config("h3", delta=0.005, window_floor=None))
    assert mixed == json.loads(json.dumps(expected.to_dict()))
    swapped, _ = plan_of(["--preset", "paper-wan", "--A", str(H3_SPATIAL.A), "--beta", str(H3_SPATIAL.beta)])
    expected = build_plan(sigmas, H3_FULL, _preset_config("paper-wan", spatial=H3_SPATIAL))
    assert swapped == json.loads(json.dumps(expected.to_dict()))
    with expect_error(SystemExit, None):  # neither a preset nor a law
        c2s.main(["--delta", "0.005"])
    with expect_error(SystemExit, None):  # not a preset
        c2s.main(["--preset", "wan"])
    with expect_error(SystemExit, None):  # half a law
        c2s.main(["--A", "1392.95"])
    capsys.readouterr()


# ------------------------------------------- 7. Fixed grids of the distilled students, and plans without re-timing

# The HyperFlow 8-step adapter's header grid and the FastH3 4-step ladder (raw, before the video shift of 12).
HYPERFLOW_RAW_GRID = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
FASTH3_RAW_LADDER = (0.999, 0.749, 0.5, 0.25, 0.0)


def _shifted(raw, shift=12.0):
    return [shift * u / (1.0 + (shift - 1.0) * u) for u in raw]


@pytest.mark.parametrize(
    ("name", "raw", "delta", "counts"),
    [
        ("hyperflow-delta0.002", HYPERFLOW_RAW_GRID, 0.002, [((12, 21), 4), ((16, 28), 1), ((24, 42), 3)]),
        ("hyperflow-delta0.005", HYPERFLOW_RAW_GRID, 0.005, [((12, 21), 5), ((20, 35), 1), ((24, 42), 2)]),
        ("fast-delta0.002", FASTH3_RAW_LADDER, 0.002, [((12, 21), 2), ((16, 28), 1), ((24, 42), 1)]),
        ("fast-delta0.005", FASTH3_RAW_LADDER, 0.005, [((12, 21), 3), ((24, 42), 1)]),
    ],
)
def test_student_grids_plan_short_stages(name, raw, delta, counts):
    """A plan on a student's fixed grid: the same step count and schedule (the paper's recipe for a distilled model),
    stages of one forward included, the last stage on the full grid."""
    sigmas = _shifted(raw)
    config = C2SConfig(spatial=H3_SPATIAL, delta=delta, eta=0.7, grids=H3_GRIDS, window_floor=(17, 12, 21))
    plan = build_plan(sigmas, H3_FULL, config)
    assert plan.sigmas == tuple(sigmas) and len(plan.forwards) == len(raw) - 1
    assert [(stage.grid[1:], stage.count) for stage in plan.stages] == counts, name
    assert plan.stages[-1].grid == H3_FULL and plan.stages[-1].count >= 1
    assert sum(stage.count for stage in plan.stages) == len(raw) - 1
    # the stage lists chain through the grid: each ends where the next one is scheduled to start
    for a, b in zip(plan.stages, plan.stages[1:]):
        assert a.sigmas[-1] == b.entry_sigma == sigmas[b.first]
        assert b.sigmas[0] == b.aligned_sigma > b.entry_sigma  # re-timed by default
    assert plan.stages[-1].sigmas[-1] == 0.0


@pytest.mark.parametrize("source", ["h3-50", "hyperflow", "fast"])
def test_plan_without_retime_runs_every_forward_at_its_scheduled_sigma(source):
    sigmas = {
        "h3-50": c2s.shifted_sigmas(50, 12.0),
        "hyperflow": _shifted(HYPERFLOW_RAW_GRID),
        "fast": _shifted(FASTH3_RAW_LADDER),
    }[source]
    settings = dict(spatial=H3_SPATIAL, delta=0.002, eta=0.7, grids=H3_GRIDS, window_floor=(17, 12, 21))
    retimed = build_plan(sigmas, H3_FULL, C2SConfig(**settings))
    plain = build_plan(sigmas, H3_FULL, C2SConfig(**settings, retime=False))
    assert plain.config.retime is False and retimed.config.retime is True
    assert len(plain.stages) == len(retimed.stages) >= 2
    for a, b in zip(retimed.forwards, plain.forwards):
        # same grids, growth and expansions; only the model sigma of a grown forward differs
        assert (a.grid, a.grew, a.ratio, a.stage, a.sigma, a.cutoff) == (
            b.grid,
            b.grew,
            b.ratio,
            b.stage,
            b.sigma,
            b.cutoff,
        )
        assert a.aligned_sigma == b.aligned_sigma
        assert b.model_sigma == b.sigma
        if a.grew:
            assert a.model_sigma == a.aligned_sigma == pytest.approx(c2s.aligned_sigma(a.sigma, a.ratio), rel=1e-15)
            assert b.aligned_sigma > b.model_sigma
        else:
            assert a.model_sigma == a.sigma and a.aligned_sigma is None and b.aligned_sigma is None
    for a, b in zip(retimed.stages, plain.stages):
        assert (a.grid, a.first, a.count, a.entry_sigma, a.ratio, a.aligned_sigma) == (
            b.grid,
            b.first,
            b.count,
            b.entry_sigma,
            b.ratio,
            b.aligned_sigma,
        )
        # without re-timing the stage's sigma list is the schedule's own slice, boundaries included
        assert list(b.sigmas) == sigmas[b.first : b.first + b.count + 1]
        if b.index > 0:
            assert b.sigmas[0] == b.entry_sigma < b.aligned_sigma == a.sigmas[0]
        assert list(a.sigmas[1:]) == list(b.sigmas[1:])
    # the windows follow the model sigma, so a grown forward's window may differ; the dense/sparse pattern of the
    # last stage (no expansion inside it) is the same
    assert [f.window for f in retimed.forwards[retimed.stages[-1].first + 1 :]] == [
        f.window for f in plain.forwards[plain.stages[-1].first + 1 :]
    ]
    data = plain.to_dict()
    assert data["config"]["retime"] is False
    assert [s["aligned_sigma"] for s in data["stages"]][0] is None
    assert all(s["aligned_sigma"] > s["sigmas"][0] for s in data["stages"][1:])


def test_command_line_raw_sigmas_and_no_retime(capsys):
    raw = ",".join(str(v) for v in HYPERFLOW_RAW_GRID)
    args = ["--preset", "h3", "--raw-sigmas", raw]
    assert c2s.main(args) == 0
    out = capsys.readouterr().out
    assert "9 sigma points from the raw grid" in out and "8 forwards, 3 stage(s)" in out and "retime on" in out
    assert "(aligned from" in out and "not re-timed" not in out
    assert c2s.main(args + ["--no-retime"]) == 0
    out = capsys.readouterr().out
    assert "retime off" in out and "not re-timed" in out and "(aligned from" not in out
    assert c2s.main(args + ["--no-retime", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    plan = build_plan(_shifted(HYPERFLOW_RAW_GRID), H3_FULL, _preset_config("h3", retime=False))
    assert data == json.loads(json.dumps(plan.to_dict()))
    assert [s["count"] for s in data["stages"]] == [4, 1, 3] and data["config"]["retime"] is False
