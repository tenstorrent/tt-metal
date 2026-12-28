# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the mode `c2s` presets: the request key `preset` (`c2s_minimax_h3.C2S_PRESETS`) and the laws
behind it (`c2s_schedule.C2S_PRESETS`, the schedule command line's `--preset`). No device.

Two groups: standard library only (the two preset tables agree with each other and with the test support's clean
constants; the command line's `--preset h3` prints the plan of the clean setting given by hand at 5 / 10 / 15 s and
`--preset paper-wan` the paper's 11 / 5 / 5 / 28; source claims about the harness and the pipeline docstring); torch
(the request: `"preset": "h3"` is the explicit clean request, plan and windows, at 15 / 10 / 5 s; `"paper-wan"`
gives 11 / 5 / 5 / 28 with no floor; a mode `c2s` request with neither a preset nor `spatial` is refused with a
message naming the presets; explicit keys override the preset; the report records the preset's name). Runs under
pytest and as a plain script by path on a machine without torch or pytest:

    python3 -I test_c2s_presets_minimax_h3.py            (tree root = four folders up, or C2S_TREE_ROOT)
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

try:
    import pytest
except ImportError:  # the plain-script run on a machine without pytest
    pytest = None

try:
    import torch
except ImportError:  # the Mac: the standard-library group only
    torch = None

HERE = Path(__file__).resolve().parent
_AS_SCRIPT = False  # set by the plain-script runner below


def _local_module(name: str):
    """A module of this folder: by its relative import under pytest in the tree, else by path (a plain-script run)."""
    if __package__:
        try:
            return importlib.import_module(f".{name}", __package__)
        except ImportError:
            pass
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


S = _local_module("c2s_cpu_test_support")
_Skip, raises, _load, _source = S.Skip, S.raises, S.load_module, S.source
SPATIAL, TEMPORAL, WINDOW_FLOOR, TOKEN_GRIDS = S.SPATIAL, S.TEMPORAL, S.WINDOW_FLOOR, S.TOKEN_GRIDS
FULL_LATENT, PATCH, VIDEO_SHIFT = S.FULL_LATENT, S.PATCH, S.VIDEO_SHIFT

# Duration -> latent frames, and the text + audio prefix rows of the fox request (39 text tokens, 2 rows per audio
# latent: 207 / 405 / 603 latents).
FRAMES = {5: 37, 10: 72, 15: 107}
PREFIX_ROWS = {5: 453, 10: 849, 15: 1245}
# The measured H3 setting as a request given by hand (the bench job files spell it out this way).
CLEAN = {
    "mode": "c2s",
    "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]},
    "temporal": {"A": TEMPORAL[0], "beta": TEMPORAL[1]},
    "delta": 0.002,
    "eta": 0.7,
    "noise": "coupled",
    "attn_dense_above": {"24x42": 0.75, "20x35": 0.6},
    "window": {"floor": list(WINDOW_FLOOR)},
    "retime": True,
}
# The C2S paper's WAN 2.2 setting (its Tables S1 / S2).
PAPER_WAN = {"spatial": (1392.95, 2.4977), "temporal": (9.9623, 1.1262), "delta": 0.005, "eta": 0.1}
PAPER_WAN_BY_HAND = {
    "mode": "c2s",
    "spatial": {"A": 1392.95, "beta": 2.4977},
    "temporal": {"A": 9.9623, "beta": 1.1262},
    "delta": 0.005,
    "eta": 0.1,
}
# Forwards per grid (12x21, 16x28, 20x35, 24x42) on the base pipeline's 49 forwards.
H3_COUNTS = [23, 4, 3, 19]
PAPER_WAN_COUNTS = [11, 5, 5, 28]
H3_LAWS_AT_PAPER_DELTA_COUNTS = [29, 4, 2, 14]


def skip(reason: str):
    if pytest is not None and not _AS_SCRIPT:
        pytest.skip(reason)
    raise _Skip(reason)


def _need_torch():
    if torch is None:
        skip("torch is not installed here (the torch group runs on the host's venv)")


def _cli_json(schedule, args: list) -> dict:
    """The schedule command line's JSON output for `args` (`--json` added here)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert schedule.main(args + ["--json"]) == 0
    return json.loads(out.getvalue())


# ------------------------------------------------------------------------------ standard library: tables and the CLI


def test_preset_tables_agree():
    """`c2s_schedule.C2S_PRESETS` holds the two presets: `h3` is the test support's clean constants, `paper-wan` the
    paper's WAN 2.2 setting without a floor; the request layer's table (read from the source: that module imports
    torch) builds on it and adds the dense-above limits of the measured setting."""
    schedule = _load("c2s_schedule")
    assert sorted(schedule.C2S_PRESETS) == ["h3", "paper-wan"] and schedule.C2S_DEFAULT_PRESET == "h3"
    h3, wan = schedule.C2S_PRESETS["h3"], schedule.C2S_PRESETS["paper-wan"]
    assert h3 == {"spatial": SPATIAL, "temporal": TEMPORAL, "delta": 0.002, "eta": 0.7, "window_floor": WINDOW_FLOOR}
    assert wan == {**PAPER_WAN, "window_floor": None}
    source = _source("c2s_minimax_h3")
    assert "C2S_PRESETS = {" in source and '"h3": {' in source and '"paper-wan": {' in source
    assert '**_preset_request_keys(_PRESET_LAWS["h3"])' in source
    assert '**_preset_request_keys(_PRESET_LAWS["paper-wan"])' in source
    assert '"attn_dense_above": {"24x42": 0.75, "20x35": 0.6}' in source
    assert '"preset",' in source.split("_REQUEST_KEYS = {")[1].split("}")[0]
    assert '"preset",' in source.split("_C2S_ONLY_KEYS = (")[1].split(")")[0]


def test_command_line_presets_are_the_explicit_plans():
    """`--preset h3` prints the plan of the clean setting given by hand at 5 / 10 / 15 s (23 / 4 / 3 / 19 forwards on
    the four grids), `--preset paper-wan` the paper's setting's (11 / 5 / 5 / 28); an explicit option overrides the
    preset's value; without a preset the law is required."""
    schedule = _load("c2s_schedule")
    by_hand = ["--A", str(SPATIAL[0]), "--beta", str(SPATIAL[1]), "--delta", "0.002", "--eta", "0.7"]
    by_hand += ["--tA", str(TEMPORAL[0]), "--tbeta", str(TEMPORAL[1]), "--floor", "x".join(map(str, WINDOW_FLOOR))]
    for seconds, frames in FRAMES.items():
        size = ["--full", f"{frames}x24x42", "--prefix-rows", str(PREFIX_ROWS[seconds])]
        explicit, preset = _cli_json(schedule, by_hand + size), _cli_json(schedule, ["--preset", "h3"] + size)
        assert preset == explicit, seconds
        assert [stage["count"] for stage in preset["stages"]] == H3_COUNTS, seconds
        assert preset["config"]["window_floor"] == list(WINDOW_FLOOR) and preset["config"]["eta"] == 0.7
    wan = _cli_json(schedule, ["--preset", "paper-wan"])
    assert [stage["count"] for stage in wan["stages"]] == PAPER_WAN_COUNTS and wan["config"]["window_floor"] is None
    wan_by_hand = ["--A", "1392.95", "--beta", "2.4977", "--delta", "0.005", "--eta", "0.1"]
    assert wan == _cli_json(schedule, wan_by_hand + ["--tA", "9.9623", "--tbeta", "1.1262"])
    mixed = _cli_json(schedule, ["--preset", "h3", "--delta", "0.005", "--floor", "none"])
    assert [stage["count"] for stage in mixed["stages"]] == H3_LAWS_AT_PAPER_DELTA_COUNTS
    assert mixed["config"]["window_floor"] is None and mixed["config"]["eta"] == 0.7
    assert mixed == _cli_json(schedule, by_hand[:4] + ["--delta", "0.005", "--eta", "0.7"] + by_hand[8:12])
    for bad in (["--delta", "0.005"], ["--preset", "wan"], ["--A", "1392.95"], ["--preset", "h3", "--tA", "9.9"]):
        with contextlib.redirect_stderr(io.StringIO()):
            raises(lambda bad=bad: schedule.main(bad + ["--json"]), kind=SystemExit)


def test_source_claims_about_the_harness_and_the_pipeline():
    """The bench harness passes `preset` with the mode c2s keys and lists it with the job keys; the pipeline module's
    docstring names both presets and says which one is the measured setting."""
    harness = (HERE / "test_c2s_bench_minimax_h3.py").read_text(encoding="utf-8")
    assert '"preset",' in harness.split("_JOB_KEYS = {")[1].split("}")[0]
    assert '"preset",' in harness.split("_C2S_KEYS = (")[1].split(")")[0]
    jobs = _local_module("c2s_bench_jobs")
    assert "preset" in jobs.JOB_KEYS
    pipeline = _source("pipeline_minimax_h3_c2s")
    docstring = pipeline.split('"""')[1]
    assert '`"h3"`, the measured H3 setting and the one to use' in docstring
    assert '`"paper-wan"`, the C2S paper\'s WAN 2.2 setting for comparison' in docstring


# ------------------------------------------------------------------------------------------- torch: the request


def _plan(c2s, request: dict, seconds: int):
    """The request and its plan on the base pipeline's 50-point schedule at the 1344x768 canvas."""
    schedule = _load("c2s_schedule")
    parsed = c2s.C2SRequest.from_any(request)
    sigmas = torch.tensor(schedule.shifted_sigmas(50, VIDEO_SHIFT), dtype=torch.float32)
    plan = c2s.build_c2s_plan(parsed, sigmas, FRAMES[seconds], FULL_LATENT, PATCH[1:], video_shift=VIDEO_SHIFT)
    return parsed, plan


def test_preset_h3_is_the_explicit_clean_request():
    """`"preset": "h3"` parses to the clean request given by hand (every field but the name), gives the same plan and
    the same windows at 15 / 10 / 5 s, and the report carries the name; the hand-written request reports no name."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    for seconds in (15, 10, 5):
        by_hand, plan_by_hand = _plan(c2s, CLEAN, seconds)
        named, plan_named = _plan(c2s, {"mode": "c2s", "preset": "h3"}, seconds)
        assert named == replace(by_hand, preset="h3"), seconds
        assert plan_named == plan_by_hand, seconds
        assert [stage.count for stage in plan_named.stages] == H3_COUNTS, seconds
        assert [tuple(stage.grid[1:]) for stage in plan_named.stages] == list(TOKEN_GRIDS), seconds
        windows = c2s.request_windows(named, plan_named, len(plan_named.forwards))
        assert windows == c2s.request_windows(by_hand, plan_by_hand, len(plan_by_hand.forwards)), seconds
        assert windows is not None and windows[-1] == WINDOW_FLOOR and None in windows, seconds
        assert named.c2s_settings() == {"preset": "h3", **by_hand.c2s_settings()}, seconds
        assert "preset" not in by_hand.c2s_settings() and by_hand.preset is None
    assert named.dense_above_setting == {"24x42": 0.75, "20x35": 0.6} and named.window_floor == WINDOW_FLOOR
    assert (named.spatial, named.temporal, named.delta, named.eta) == (SPATIAL, TEMPORAL, 0.002, 0.7)
    assert named.noise == "coupled" and named.retime is True and named.wants_windows


def test_preset_paper_wan_is_the_papers_setting():
    """`"preset": "paper-wan"` is the paper's WAN 2.2 setting: 11 / 5 / 5 / 28 forwards on the 15 s grid, no window
    floor and no dense-above limit, the same plan as those constants given by hand."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    request, plan = _plan(c2s, {"mode": "c2s", "preset": "paper-wan"}, 15)
    assert [stage.count for stage in plan.stages] == PAPER_WAN_COUNTS
    assert [tuple(stage.grid[1:]) for stage in plan.stages] == list(TOKEN_GRIDS)
    assert (request.spatial, request.temporal) == (PAPER_WAN["spatial"], PAPER_WAN["temporal"])
    assert (request.delta, request.eta, request.window_floor) == (0.005, 0.1, None)
    assert request.attn_dense_above is None and request.attn_dense_above_by_grid is None
    assert request.noise == "coupled" and request.retime is True and request.preset == "paper-wan"
    assert request.c2s_settings()["preset"] == "paper-wan"
    by_hand, plan_by_hand = _plan(c2s, PAPER_WAN_BY_HAND, 15)
    assert plan_by_hand == plan and request == replace(by_hand, preset="paper-wan")
    windows = c2s.request_windows(request, plan, len(plan.forwards))
    assert windows[-1] is not None and windows[-1][1] < WINDOW_FLOOR[1]  # no floor: the last window is a sliver


def test_mode_c2s_without_a_preset_or_a_law_is_refused():
    """A mode c2s request names a preset or gives `spatial`; the refusal names both presets. The key belongs to mode
    c2s only, and an unknown name is refused by name. A plan by hand (`stage_forwards`) evaluates no law and needs
    neither."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    for request in (
        {"mode": "c2s"},
        {"mode": "c2s", "delta": 0.002},
        {"mode": "c2s", "eta": 0.7},
        {"mode": "c2s", "preset": None},
        {"mode": "c2s", "preset": None, "delta": None},
    ):
        raises(lambda request=request: c2s.C2SRequest.from_any(request), match="needs a 'preset' ('h3'")
        raises(lambda request=request: c2s.C2SRequest.from_any(request), match="'paper-wan'")
    raises(lambda: c2s.C2SRequest.from_any({"mode": "c2s", "preset": "wan"}), match="preset must be one of")
    raises(lambda: c2s.C2SRequest.from_any({"mode": "off", "preset": "h3"}), match="belong to mode 'c2s'")
    raises(
        lambda: c2s.C2SRequest.from_any({"mode": "fixed_grid", "grid": [24, 42], "preset": "h3"}),
        match="belong to mode 'c2s'",
    )
    # a law without a preset is the request given by hand, as before; delta null on a preset is the one full-grid
    # stage (the identity gate), not a refusal
    assert c2s.C2SRequest.from_any({"mode": "c2s", "spatial": {"A": 400.0, "beta": 2.0}, "delta": None}).delta is None
    gate = c2s.C2SRequest.from_any({"mode": "c2s", "preset": "h3", "delta": None})
    assert gate.delta is None and gate.spatial == SPATIAL and gate.preset == "h3"
    assert [stage.count for stage in _plan(c2s, {"mode": "c2s", "preset": "h3", "delta": None}, 5)[1].stages] == [49]
    # a plan by hand needs no law: the stage counts are the request's; with a preset its delta / eta contradict it
    by_hand, plan = _plan(c2s, {"mode": "c2s", "noise": "coupled", "stage_forwards": [36, 3, 2, 8]}, 15)
    assert by_hand.spatial is None and by_hand.preset is None
    assert [stage.count for stage in plan.stages] == [36, 3, 2, 8]
    raises(
        lambda: c2s.C2SRequest.from_any({"mode": "c2s", "preset": "h3", "stage_forwards": [36, 3, 2, 8]}),
        match="neither 'delta' nor 'eta'",
    )
    assert c2s.C2SRequest.from_any(
        {"mode": "c2s", "preset": "h3", "delta": None, "eta": None, "stage_forwards": [36, 3, 2, 8]}
    ).stage_forwards == (36, 3, 2, 8)


def test_explicit_keys_override_the_preset():
    """A key the request gives wins over the preset's, null included; `window` as a dict merges key by key; the plan
    follows the overridden value; the given dict is left as it is."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    base = {"mode": "c2s", "preset": "h3"}
    assert c2s.C2SRequest.from_any({**base, "delta": 0.005}).delta == 0.005
    no_eta = c2s.C2SRequest.from_any({**base, "eta": None})
    assert no_eta.eta is None and no_eta.wants_windows is False and no_eta.delta == 0.002
    assert c2s.C2SRequest.from_any({**base, "spatial": {"A": 1392.95, "beta": 2.4977}}).spatial == (1392.95, 2.4977)
    assert c2s.C2SRequest.from_any({**base, "temporal": None}).temporal is None
    kept = c2s.C2SRequest.from_any({**base, "window": {"temporal_window": False}})
    assert kept.window_floor == WINDOW_FLOOR and kept.temporal_window is False
    assert c2s.C2SRequest.from_any({**base, "window": {"floor": None}}).window_floor is None
    assert c2s.C2SRequest.from_any({**base, "window": {"floor": [54, 12, 21]}}).window_floor == (54, 12, 21)
    assert c2s.C2SRequest.from_any({**base, "attn_dense_above": 0.5}).dense_above_setting == 0.5
    assert c2s.C2SRequest.from_any({**base, "attn_dense_above": None}).dense_above_setting is None
    assert c2s.C2SRequest.from_any({**base, "noise": "fresh"}).noise == "fresh"
    assert c2s.C2SRequest.from_any({**base, "retime": False}).retime is False
    # the paper's delta on the H3 laws: 29 / 4 / 2 / 14 on 49 forwards
    mixed, plan = _plan(c2s, {**base, "delta": 0.005}, 15)
    assert [stage.count for stage in plan.stages] == H3_LAWS_AT_PAPER_DELTA_COUNTS and mixed.eta == 0.7
    assert mixed.c2s_settings()["preset"] == "h3" and mixed.c2s_settings()["delta"] == 0.005
    given = {**base, "delta": 0.005, "window": {"temporal_window": False}}
    filled = c2s.apply_c2s_preset(given)
    assert given == {**base, "delta": 0.005, "window": {"temporal_window": False}}
    assert filled["preset"] == "h3" and filled["delta"] == 0.005 and filled["eta"] == 0.7
    assert filled["window"] == {"floor": list(WINDOW_FLOOR), "temporal_window": False}
    assert set(filled) == set(given) | set(c2s.C2S_PRESETS["h3"])
    # a window given as a list is the attention window by hand, which the preset's eta contradicts unless eta is off
    raises(lambda: c2s.C2SRequest.from_any({**base, "window": [107, 12, 21]}), match="not both")
    assert c2s.C2SRequest.from_any({**base, "eta": None, "window": [107, 12, 21]}).attn_window == (107, 12, 21)


if __name__ == "__main__":
    sys.exit(S.run_as_script(globals()))
