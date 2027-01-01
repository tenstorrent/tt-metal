# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the MiniMax-H3 step cache (`step_cache_minimax_h3`) alone and inside C2S. No device.

Three groups: standard library only (the setting and its environment form, the decision rule on fabricated residual
series through the shared `DBCacheContext`, the TaylorSeer forecaster's order-0 and order-1 arithmetic through the
shared `ResidualForecaster` over list tensors, the rows measured on the dynamic-length path, the job-file side,
source claims about the hook); torch (the shared `DBCache` runner over a fabricated transformer: which steps compute,
what a cached step returns, the row cut keeps a NaN in the padding out of the measure where a mask would not, the
`H3StepCache` object's report and release, the C2S request key, the fixed-window rule); ttnn, under pytest in the
tree with the stand-in or the real ttnn (the mixin through `__call__` with a fabricated base `_denoise`: one cache
per stage, nothing hooked without a setting, `windows_fixed` on the planned windows). Runs under pytest and as a
plain script by path on a machine without torch or pytest:

    python3 -I test_c2s_stepcache_minimax_h3.py            (tree root = four folders up, or C2S_TREE_ROOT)
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

try:
    import pytest
except ImportError:  # the plain-script run on a machine without pytest
    pytest = None

try:
    import torch
except ImportError:  # no torch here: the standard-library group only
    torch = None

HERE = Path(__file__).resolve().parent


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
J = _local_module("c2s_bench_jobs")
raises, _load, _source = S.raises, S.load_module, S.source
skip, _need_torch, _need_ttnn = S.skip, S.need_torch, S.need_ttnn
TREE_ROOT, clean_config, clean_request = S.TREE_ROOT, S.clean_config, S.clean_request
SPATIAL, TEMPORAL, WINDOW_FLOOR, PATCH, CHANNELS = S.SPATIAL, S.TEMPORAL, S.WINDOW_FLOOR, S.PATCH, S.CHANNELS
VIDEO_SHIFT, AUDIO_SHIFT = S.VIDEO_SHIFT, S.AUDIO_SHIFT
AUDIO_CHANNELS = 32

UTILS = TREE_ROOT / "models" / "tt_dit" / "utils"
TRANSFORMERS = TREE_ROOT / "models" / "tt_dit" / "models" / "transformers" / "minimax_h3"
PIPELINES = TREE_ROOT / "models" / "tt_dit" / "pipelines" / "minimax_h3"
MODULE_NAMES = (
    "models.tt_dit.utils.dbcache",
    "models.tt_dit.utils.dbcache_runner",
    "models.tt_dit.models.transformers.minimax_h3.step_cache_minimax_h3",
)
# A threshold-only setting (the environment variable's form) and a reported preset with every knob.
DEFAULT = {"threshold": 0.06276}
PRESET = {"threshold": 0.12, "warmup": 4, "max_consecutive": 2, "taylorseer": 1}
# The full-grid stage's planned windows of the 15 s clean run (forwards 30..48; None = dense by the plan).
STAGE_WINDOWS = [None, None, None, (107, 14, 25), (107, 13, 23)] + [(107, 12, 21)] * 6 + [
    (94, 12, 21), (69, 12, 21), (49, 12, 21), (32, 12, 21), (20, 12, 21), (17, 12, 21), (17, 12, 21), (17, 12, 21),
]  # fmt: skip


# ------------------------------------------------------------------------------------- loading the modules under test

_MODULES = None


def _stub_module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class _PassThroughTracer:
    """`utils.tracing.Tracer` for an untraced run: calls the function."""

    def __init__(self, function, *, device=None, prep_run=True):
        self._function = function
        self.inputs = {}

    def __call__(self, *args, traced=True, tracer_blocking_execution=True, **kwargs):
        assert not traced, "the step cache runs untraced forwards only"
        return self._function(*args, **kwargs)

    def release_trace(self):
        pass


def _load_modules():
    """`(dbcache, dbcache_runner, step_cache_minimax_h3)`: by their real names under pytest in the tree, else by path
    under those names with stand-ins for what they import at load time (`torch`, `ttnn`, the tracer, the tensor
    upload), none of which stays in `sys.modules` afterwards."""
    if __package__ and not S.AS_SCRIPT and not os.environ.get("C2S_NO_TTNN"):
        try:
            return tuple(importlib.import_module(name) for name in MODULE_NAMES)
        except ImportError:
            pass
    packages = {
        "models": TREE_ROOT / "models",
        "models.tt_dit": TREE_ROOT / "models" / "tt_dit",
        "models.tt_dit.utils": UTILS,
        "models.tt_dit.models": TREE_ROOT / "models" / "tt_dit" / "models",
        "models.tt_dit.models.transformers": TRANSFORMERS.parent,
        "models.tt_dit.models.transformers.minimax_h3": TRANSFORMERS,
    }
    stand_ins = {
        "torch": _stub_module("torch"),
        "ttnn": _stub_module("ttnn", Tensor=type("Tensor", (), {})),
        "models.tt_dit.utils.tracing": _stub_module("models.tt_dit.utils.tracing", Tracer=_PassThroughTracer),
        # The mask upload (`from_torch`): the host mask as it is, until a test patches its own in.
        "models.tt_dit.utils.tensor": _stub_module(
            "models.tt_dit.utils.tensor", from_torch=lambda mask, **kwargs: mask
        ),
    }
    touched = [*packages, *stand_ins, *MODULE_NAMES]
    saved = {name: sys.modules.get(name) for name in touched}
    try:
        for name, path in packages.items():
            if name not in sys.modules:
                package = types.ModuleType(name)
                package.__path__ = [str(path)]
                sys.modules[name] = package
        for name, module in stand_ins.items():
            if name == "models.tt_dit.utils.tracing" or name not in sys.modules:
                sys.modules[name] = module
        return tuple(importlib.import_module(name) for name in MODULE_NAMES)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _modules():
    global _MODULES
    if _MODULES is None:
        _MODULES = _load_modules()
    return _MODULES


# ----------------------------------------------------------------------------------- list tensors and a fake ttnn


class Vec:
    """A tensor stand-in for the forecaster's arithmetic: a flat list of floats."""

    def __init__(self, values):
        self.values = [float(v) for v in values]

    def __repr__(self):
        return f"Vec({self.values})"


class _VecOps:
    """The `ttnn` functions the shared forecaster calls, over `Vec`."""

    Tensor = Vec

    def __init__(self):
        self.freed = []

    @staticmethod
    def copy(src, dst):
        dst.values[:] = src.values

    @staticmethod
    def clone(t):
        return Vec(t.values)

    @staticmethod
    def multiply(a, b):
        if isinstance(b, Vec):
            return Vec(x * y for x, y in zip(a.values, b.values))
        return Vec(x * b for x in a.values)

    @staticmethod
    def subtract(a, b):
        return Vec(x - y for x, y in zip(a.values, b.values))

    @staticmethod
    def add(a, b):
        return Vec(x + y for x, y in zip(a.values, b.values))

    def deallocate(self, t):
        self.freed.append(t)


@contextlib.contextmanager
def _patched(module, **attributes):
    """Replace module attributes for the time of a test."""
    originals = {key: getattr(module, key) for key in attributes}
    for key, value in attributes.items():
        setattr(module, key, value)
    try:
        yield
    finally:
        for key, value in originals.items():
            setattr(module, key, value)


def _run_rule(dbcache, config, residuals):
    """The step cache's decision rule over a fabricated series of block-0 residuals (one list per step), driven as
    the runner drives the shared context: `(cached steps, computed steps, relative change by step)`."""
    context = dbcache.DBCacheContext(config, name="test", num_branches=1)
    previous = None
    cached, computed, diffs = [], [], {}
    for step, residual in enumerate(residuals):
        context.mark_step_begin()
        gate = context.gate(0)
        if gate == "dynamic":
            change = sum(abs(a - b) for a, b in zip(residual, previous))
            size = sum(abs(b) for b in previous)
            diff = change / size if size > 0 else math.inf
            diffs[step] = diff
            cache = context.decide(0, diff)
        else:
            cache = gate == "cache"
        if cache:
            context.add_cached_step(0)
            cached.append(step)
        else:
            context.add_computed_step(0)
            computed.append(step)
            previous = residual
    assert context.summary()["cached_steps"] == [cached]
    return cached, computed, diffs


# ---------------------------------------------------------------------------- standard library: the setting


def test_setting_from_the_argument_and_the_environment():
    """The `step_cache` dict: `threshold` alone gives the environment variable's knobs (no warm-up, no cap, order 0); 0 is
    off; the preset's four knobs map onto the shared config (one leading block, no trailing block, the cap as the
    continuous-cached limit); unknown keys, a missing threshold and bad values are refused. The variable is a
    threshold alone; the argument wins over it, an explicit 0 included."""
    _, _, sc = _modules()
    assert sc.step_cache_setting(None) is None
    assert sc.step_cache_setting({"threshold": 0}) is None
    default = sc.step_cache_setting(DEFAULT)
    assert (default.threshold, default.warmup, default.max_consecutive, default.taylorseer) == (0.06276, 0, None, 0)
    assert default.source == "kwarg"
    config = default.config()
    assert (config.Fn_compute_blocks, config.Bn_compute_blocks) == (1, 0)
    assert (config.residual_diff_threshold, config.max_warmup_steps) == (0.06276, 0)
    assert (config.max_continuous_cached_steps, config.max_cached_steps, config.taylorseer_order) == (-1, -1, 0)
    assert config.enabled
    preset = sc.step_cache_setting(PRESET)
    assert (preset.threshold, preset.warmup, preset.max_consecutive, preset.taylorseer) == (0.12, 4, 2, 1)
    config = preset.config()
    assert (config.max_warmup_steps, config.max_continuous_cached_steps, config.taylorseer_order) == (4, 2, 1)
    assert preset.record() == {**PRESET, "source": "kwarg"}
    assert sc.step_cache_setting(preset) is preset
    assert sc.step_cache_setting({"threshold": 0.1, "warmup": None, "max_consecutive": None}).warmup == 0
    for bad in (
        {"warmup": 4},
        {"threshold": 0.1, "cap": 2},
        {"threshold": -0.1},
        {"threshold": "x"},
        {"threshold": 0.1, "warmup": -1},
        {"threshold": 0.1, "max_consecutive": 0},
        {"threshold": 0.1, "taylorseer": 2},
        [0.1],
    ):
        raises(lambda bad=bad: sc.step_cache_setting(bad))
    assert sc.step_cache_setting_from_env({}) is None
    assert sc.step_cache_setting_from_env({sc.STEP_CACHE_ENV: ""}) is None
    assert sc.step_cache_setting_from_env({sc.STEP_CACHE_ENV: "0"}) is None
    env = sc.step_cache_setting_from_env({sc.STEP_CACHE_ENV: " 0.06276 "})
    assert (env.threshold, env.warmup, env.max_consecutive, env.taylorseer, env.source) == (0.06276, 0, None, 0, "env")
    for bad in ("on", "-0.1", "0.1,4", "inf"):
        raises(lambda bad=bad: sc.step_cache_setting_from_env({sc.STEP_CACHE_ENV: bad}), match=sc.STEP_CACHE_ENV)
    environ = {sc.STEP_CACHE_ENV: "0.08"}
    assert sc.resolve_step_cache_setting(None, environ).threshold == 0.08
    assert sc.resolve_step_cache_setting(PRESET, environ).threshold == 0.12
    assert sc.resolve_step_cache_setting({"threshold": 0}, environ) is None
    assert sc.resolve_step_cache_setting(None, {}) is None
    assert "threshold 0.12, warmup 4, max 2 in a row, taylorseer 1" == preset.describe()


# ------------------------------------------------------------------------- standard library: the decision rule


def test_decision_rule_threshold_against_the_last_computed_step():
    """A step is cached while block 0's residual stays within the threshold of the last *computed* step's, so a
    slow drift ends the reuse: 1.03 is within 5 % of 1.00, 1.06 is not although it is within 5 % of 1.03; the
    first step always computes (nothing to compare with). A zero reference never caches."""
    dbcache, _, sc = _modules()
    config = sc.step_cache_setting({"threshold": 0.05}).config()
    cached, computed, diffs = _run_rule(dbcache, config, [[1.0, 1.0], [1.03, 1.03], [1.06, 1.06], [1.07, 1.07]])
    assert (cached, computed) == ([1, 3], [0, 2])
    assert sorted(diffs) == [1, 2, 3]
    assert abs(diffs[1] - 0.03) < 1e-9 and abs(diffs[2] - 0.06) < 1e-9 and abs(diffs[3] - 0.01 / 1.06) < 1e-9
    cached, computed, diffs = _run_rule(dbcache, config, [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    assert (cached, computed) == ([], [0, 1, 2]) and diffs[1] == math.inf


def test_decision_rule_warmup_and_cap():
    """Warm-up steps always compute, the cap bounds the cached steps in a row, and a computed step resets the
    streak: the preset's warm-up 4 and cap 2 on a flat series computes 0-3, then caches 4-5, computes 6, caches 7-8,
    computes 9. Without either (the environment variable's knobs) a flat series computes step 0 only."""
    dbcache, _, sc = _modules()
    flat = [[1.0, 2.0]] * 10
    cached, computed, _ = _run_rule(dbcache, sc.step_cache_setting(PRESET).config(), flat)
    assert (cached, computed) == ([4, 5, 7, 8], [0, 1, 2, 3, 6, 9])
    short = sc.step_cache_setting({"threshold": 0.05, "warmup": 2, "max_consecutive": 2}).config()
    cached, computed, _ = _run_rule(dbcache, short, [[1.0]] * 7)
    assert (cached, computed) == ([2, 3, 5, 6], [0, 1, 4])
    cached, computed, _ = _run_rule(dbcache, sc.step_cache_setting(DEFAULT).config(), flat)
    assert (cached, computed) == (list(range(1, 10)), [0])


def test_forecaster_order_0_reuses_and_order_1_extrapolates():
    """The shared forecaster over list tensors: order 0 adds the last computed body residual whatever the elapsed
    steps; order 1 forms the first derivative from the last two computed steps over their step distance and adds
    it times the elapsed steps. `steps_to_fill` says how many computed steps form every derivative."""
    _, runner, _ = _modules()
    ops = _VecOps()
    with _patched(runner, ttnn=ops):
        order0 = runner.ResidualForecaster(0, lambda: Vec([0.0, 0.0]))
        assert not order0.has_data
        order0.update(Vec([1.0, 2.0]), 0)
        assert order0.has_data and order0.apply(Vec([10.0, 10.0]), 1).values == [11.0, 12.0]
        assert order0.apply(Vec([10.0, 10.0]), 5).values == [11.0, 12.0]
        order0.update(Vec([4.0, 4.0]), 5)
        assert order0.apply(Vec([0.0, 0.0]), 6).values == [4.0, 4.0]

        order1 = runner.ResidualForecaster(1, lambda: Vec([0.0, 0.0]))
        order1.update(Vec([1.0, 2.0]), 0)
        assert order1.valid_cur == 1  # no derivative from one point
        assert order1.apply(Vec([10.0, 10.0]), 1).values == [11.0, 12.0]
        order1.update(Vec([3.0, 2.0]), 2)
        assert order1.valid_cur == 2 and order1.cur[1].values == [1.0, 0.0]  # ([3, 2] - [1, 2]) / (2 - 0)
        assert order1.apply(Vec([10.0, 10.0]), 3).values == [14.0, 12.0]  # + 1 step of slope
        assert order1.apply(Vec([10.0, 10.0]), 4).values == [15.0, 12.0]  # + 2 steps of slope
        order1.reset()
        assert not order1.has_data and order1.last_step is None
        assert runner.ResidualForecaster.steps_to_fill(0) == 1 and runner.ResidualForecaster.steps_to_fill(1) == 3
        before = len(ops.freed)  # the derivative's scratch was freed in `update`
        order1.release()
        assert len(ops.freed) == before + 4  # two ladders of two buffers


# --------------------------------------------------------------- standard library: rows measured, fixed windows


def test_rows_measured_on_the_dynamic_length_path():
    """The last SP shard's valid rows floored to a tile: the 15 s clip (109,101 rows on 109,312 over 8 shards of
    13,664) measures 13,440 rows per shard; a sequence that fills its padding measures the whole shard; a
    sequence whose last shard holds under a tile is refused (the warm-up's forced lengths); misalignment too."""
    _, _, sc = _modules()
    assert sc.measured_rows(109_101, 109_312, 8) == 13_440
    assert sc.measured_rows(28_301, 28_416, 8) == 3_424  # 3552 per shard, the last holds 3437 = 107 tiles + 13
    assert sc.measured_rows(2048, 2048, 8) == 256
    assert sc.measured_rows(2048 - 31, 2048, 8) == 224
    raises(lambda: sc.measured_rows(100, 256, 8), match="at least 32 rows")
    raises(lambda: sc.measured_rows(2048 - 7 * 256 - 1, 2048, 8), match="at least 32 rows")
    raises(lambda: sc.measured_rows(1000, 1000, 8), match="multiple")


# ------------------------------------------------------------------------- standard library: the job-file side


def test_job_file_step_cache_and_windows_fixed(tmp_path):
    """`c2s_bench_jobs` takes the two keys, checks `step_cache` as the pipeline will (every key typed, 0 off), hands
    the object on as given (`step_cache_argument`: an explicit 0 stays an explicit off at the pipeline, which then
    does not read MINIMAX_H3_STEP_CACHE; absent or null, the argument is left out) and checks `windows_fixed` as a
    boolean; a job file with them loads, a malformed one is refused."""
    assert {"step_cache", "windows_fixed"} <= set(J.JOB_KEYS)
    assert J.STEP_CACHE_KEYS == ("threshold", "warmup", "max_consecutive", "taylorseer")
    assert J.step_cache_setting({}) is None
    assert J.step_cache_setting({"step_cache": None}) is None
    assert J.step_cache_setting({"step_cache": {"threshold": 0}}) is None
    filled = {**DEFAULT, "warmup": 0, "max_consecutive": None, "taylorseer": 0}
    assert J.step_cache_setting({"step_cache": DEFAULT}) == filled
    assert J.step_cache_setting({"step_cache": PRESET}) == PRESET
    for bad in (
        {"threshold": 0.1, "cap": 1},
        {"warmup": 1},
        {"threshold": -1},
        {"threshold": 0.1, "taylorseer": 3},
        0.1,
    ):
        raises(lambda bad=bad: J.step_cache_setting({"step_cache": bad}))
        raises(lambda bad=bad: J.step_cache_argument({"step_cache": bad}))
    assert J.step_cache_argument({}) is None and J.step_cache_argument({"step_cache": None}) is None
    assert J.step_cache_argument({"step_cache": {"threshold": 0}}) == {"threshold": 0}
    assert J.step_cache_argument({"step_cache": PRESET}) == PRESET
    assert J.step_cache_argument({"step_cache": DEFAULT}) is not DEFAULT  # a copy, the job file's object untouched
    # Through the pipeline's own resolution with the variable set: the job's explicit 0 stays off, whereas leaving
    # the argument out (the parsed setting of an explicit 0 is None) would let the variable turn the cache on.
    _, _, sc = _modules()
    environ = {sc.STEP_CACHE_ENV: "0.12"}
    assert sc.resolve_step_cache_setting(J.step_cache_argument({"step_cache": {"threshold": 0}}), environ) is None
    assert (
        sc.resolve_step_cache_setting(J.step_cache_setting({"step_cache": {"threshold": 0}}), environ).threshold == 0.12
    )
    spec = {
        "defaults": {"prompt": "CALIBRATED_FOX_PROMPT", "seed": 0, "steps": 50, "pipeline": {"class": "base"}},
        "jobs": [
            {"name": "off", "mode": "off", "duration_s": 5},
            {"name": "sc", "mode": "off", "duration_s": 5, "step_cache": PRESET},
            {"name": "c2s", "mode": "c2s", "delta": 0.002, "step_cache": DEFAULT, "windows_fixed": True},
        ],
    }
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(spec))
    defaults, jobs = J.load_jobs(path)
    assert J.step_cache_setting(jobs[0]) is None and J.step_cache_setting(jobs[1]) == PRESET
    assert J.step_cache_argument(jobs[0]) is None and J.step_cache_argument(jobs[1]) == PRESET
    assert J.step_cache_setting(jobs[2]) == {**DEFAULT, "warmup": 0, "max_consecutive": None, "taylorseer": 0}
    assert J.pipeline_spec(defaults, jobs).class_name == "base"
    spec["jobs"][1]["step_cache"] = {"threshold": 0.1, "taylorseer": 2}
    path.write_text(json.dumps(spec))
    raises(lambda: J.load_jobs(path), match="taylorseer")
    spec["jobs"][1]["step_cache"] = PRESET
    spec["jobs"][2]["windows_fixed"] = "yes"
    path.write_text(json.dumps(spec))
    raises(lambda: J.load_jobs(path), match="windows_fixed")


# --------------------------------------------------------------------------- standard library: source claims


def _function(tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name:
                    return item
    raise AssertionError(f"{class_name}.{name} not found")


def _calls(function: ast.FunctionDef) -> list[str]:
    """The dotted names called by the function's statements, statement by statement in source order."""
    names = []
    for statement in function.body:
        for call in ast.walk(statement):
            if isinstance(call, ast.Call):
                names.append(ast.unparse(call.func))
    return names


def test_source_claims_about_the_hook():
    """Mode off is the plain path: the pipeline's loop calls the transformer itself unless a cache was opened, the
    cache is opened after the preamble and released in the loop's `finally`, the warm-up gets none, the cache makes
    its own measure (the row count, or the mask it uploads) and frees what it made; the
    transformer's `forward` is `prologue`, `run_blocks` over every block and `epilogue` in that order, `run_blocks`
    (the runner's protocol method, untraced itself) runs the traced block loop and copies a partial result out of
    the CCL buffers, and the cache hands the transformer itself to the shared runner; the mixin records every
    stage's cache from the base's report."""
    pipeline = ast.parse(_source("pipeline_minimax_h3"))
    denoise = _function(pipeline, "MiniMaxH3Pipeline", "_denoise")
    text = ast.unparse(denoise)
    assert "run = transformer if step_cache is None else step_cache.forward" in text
    assert "(video_velocity, audio_velocity) = run(" in text  # ast.unparse parenthesises the tuple target
    assert "transformer(" not in text, "mode off must call the transformer through `run` only"
    assert "self.last_step_cache_report = None" in text
    assert "step_cache.release()" in text and "step_cache.report()" in text
    opened = _function(pipeline, "MiniMaxH3Pipeline", "_open_step_cache")
    opened_text = ast.unparse(opened)
    assert "self._warming" in opened_text and "H3StepCache(" in opened_text
    assert "dynamic_length=self.dynamic_length" in opened_text and "sp_axis=self.sp_axis" in opened_text
    assert "measured_rows" not in opened_text and "valid_rows_mask" not in opened_text
    assert "trace_denoise" in opened_text and "using_distributed_env" in opened_text
    assert "vsa_geometry is not None" in opened_text
    call = _function(pipeline, "MiniMaxH3Pipeline", "__call__")
    assert "step_cache" in {a.arg for a in call.args.kwonlyargs}
    assert "self._step_cache_setting = None" in ast.unparse(call)

    transformer = ast.parse((TRANSFORMERS / "transformer_minimax_h3.py").read_text(encoding="utf-8"))
    forward = _function(transformer, "MiniMaxH3Transformer3DModel", "forward")
    calls = _calls(forward)
    assert [c for c in calls if c in ("self.prologue", "self.run_blocks", "self.epilogue")] == [
        "self.prologue",
        "self.run_blocks",
        "self.epilogue",
    ]
    assert "self.run_blocks(hidden, carry, start=0, end=self.num_blocks, traced=traced)" in ast.unparse(forward)
    run_blocks = _function(transformer, "MiniMaxH3Transformer3DModel", "run_blocks")
    assert not run_blocks.decorator_list
    assert "ttnn.clone(hidden)" in ast.unparse(run_blocks) and "end < self.num_blocks" in ast.unparse(run_blocks)
    assert "tracer_trace_key=carry.trace_key" in ast.unparse(run_blocks)
    loop = _function(transformer, "MiniMaxH3Transformer3DModel", "_block_range")
    assert any("traced_function" in ast.unparse(d) for d in loop.decorator_list)
    assert "range(start, end)" in ast.unparse(loop)
    cache_source = (TRANSFORMERS / "step_cache_minimax_h3.py").read_text(encoding="utf-8")
    assert "DBCache([transformer]" in cache_source and "class _CachedTransformer" not in cache_source
    cache_module = ast.parse(cache_source)
    made = ast.unparse(_function(cache_module, "H3StepCache", "__init__"))
    assert "measured_rows(" in made and "valid_rows_mask(" in made and "from_torch(" in made
    assert "ttnn.deallocate(self._mask)" in ast.unparse(_function(cache_module, "H3StepCache", "release"))

    mixin = ast.parse(_source("pipeline_minimax_h3_c2s"))
    stage_denoise = _function(mixin, "MiniMaxH3C2SMixin", "_denoise")
    assert "record.step_cache = self.last_step_cache_report" in ast.unparse(stage_denoise)
    windows = _function(mixin, "MiniMaxH3C2SMixin", "_request_windows")
    assert "fix_stage_windows(" in ast.unparse(windows) and "request.windows_fixed" in ast.unparse(windows)


# ------------------------------------------------------------------------------------------ torch: the runner


class _FakeOps:
    """The `ttnn` the shared runner calls, over torch tensors on the host."""

    def __init__(self):
        self.Tensor = torch.Tensor
        self.freed = 0

    @staticmethod
    def abs(t):
        return torch.abs(t)

    @staticmethod
    def sum(t, dim, keepdim):
        return torch.sum(t, dim=tuple(dim), keepdim=keepdim)

    @staticmethod
    def concat(parts, dim):
        return torch.cat(parts, dim=dim)

    @staticmethod
    def slice(t, starts, ends):
        index = tuple(slice(s, e) for s, e in zip(starts, ends))
        return t[index].clone()

    @staticmethod
    def clone(t):
        return t.clone()

    @staticmethod
    def copy(src, dst):
        dst.copy_(src)

    @staticmethod
    def multiply(a, b):
        return a * b

    @staticmethod
    def subtract(a, b):
        return a - b

    @staticmethod
    def add(a, b):
        return a + b

    @staticmethod
    def to_torch(t, mesh_composer=None):
        return t

    @staticmethod
    def ConcatMeshToTensor(device, dim):
        return None

    def deallocate(self, t):
        self.freed += 1


class _FakeTransformer:
    """A `CachedTransformer` of four blocks over `[1, 1, rows, 2]` tensors: block 0 adds the step's fabricated
    residual (and `pad_value` on the rows from `valid` on), each later block adds 10 * (step + 1); the epilogue
    halves. The step is the value of the `step` input."""

    num_blocks = 4

    def __init__(self, residuals, rows, valid, pad_value=0.0):
        self.residuals = residuals
        self.rows, self.valid, self.pad_value = rows, valid, pad_value
        self.ran = []  # (step, [blocks run])

    def prologue(self, *, hidden, step):
        self.ran.append((step, []))
        return hidden, {"step": step}

    def run_blocks(self, hidden, carry, /, *, start, end):
        step = carry["step"]
        out = hidden
        for index in range(start, end):
            self.ran[-1][1].append(index)
            if index == 0:
                residual = torch.full((1, 1, self.rows, 2), float(self.residuals[step]))
                residual[:, :, self.valid :] = self.pad_value
                out = out + residual
            else:
                out = out + 10.0 * (step + 1)
        return (out.clone() if end < self.num_blocks else out), carry

    def epilogue(self, hidden, carry, /):
        return hidden * 0.5


def _run_fake(runner, config, residuals, *, rows=4, valid=4, pad_value=0.0, diff_mask=None, diff_rows=None):
    ops = _FakeOps()
    model = _FakeTransformer(residuals, rows, valid, pad_value)
    outputs = []
    with _patched(runner, ttnn=ops, Tracer=_PassThroughTracer):
        cache = runner.DBCache([model], config, devices=[None], name="test")
        for step in range(len(residuals)):
            hidden = torch.full((1, 1, rows, 2), float(step))
            cache.start(0, traced=False, diff_mask=diff_mask, diff_rows=diff_rows, hidden=hidden, step=step)
            outputs.append(cache.finish()[0])
        cached, diffs = cache.cached_steps, cache.diffs
        cache.release()
    return model, outputs, cached, diffs, ops


def test_runner_caches_steps_and_adds_the_stored_body_residual():
    """Through the shared runner over the fabricated transformer: a cached step runs block 0 only and adds what
    blocks 1..3 added at the last computed step (order 0), the computed steps run every block, and the forecaster
    of order 1 adds the slope of the body residual over the computed steps."""
    _need_torch()
    _, runner, sc = _modules()
    config = sc.step_cache_setting({"threshold": 0.05}).config()
    model, outputs, cached, diffs, ops = _run_fake(runner, config, [1.00, 1.03, 1.06, 1.07])
    assert cached == [1, 3] and sorted(diffs) == [1, 2, 3]
    assert [blocks for _, blocks in model.ran] == [[0, 1, 2, 3], [0], [0, 1, 2, 3], [0]]
    # step s starts at s: computed steps add 3 blocks of 10 (s + 1); step 1 adds step 0's 30, step 3 step 2's 90.
    expected = [0 + 1.00 + 30, 1 + 1.03 + 30, 2 + 1.06 + 90, 3 + 1.07 + 90]
    assert [float(o[0, 0, 0, 0]) * 2 for o in outputs] == pytest_approx(expected)
    assert ops.freed >= 2  # the released buffers

    # Order 1 on a flat series with warm-up 3: the forecaster forms the first derivative on a computed step of index
    # 2 or more that follows another computed step (`steps_to_fill(1) == 3`), here from the body residuals 60 (step 1)
    # and 90 (step 2); the cached steps 3 and 4 then add 90 + 30 * elapsed.
    config = sc.step_cache_setting({"threshold": 0.05, "warmup": 3, "taylorseer": 1}).config()
    model, outputs, cached, _, _ = _run_fake(runner, config, [1.0] * 5)
    assert cached == [3, 4]
    assert [float(o[0, 0, 0, 0]) * 2 for o in outputs] == pytest_approx(
        [0 + 1 + 30, 1 + 1 + 60, 2 + 1 + 90, 3 + 1 + 90 + 30 * 1, 4 + 1 + 90 + 30 * 2]
    )
    # With warm-up 2 the second computed step is step 1, too early for a derivative: the cached steps reuse 60.
    config = sc.step_cache_setting({"threshold": 0.05, "warmup": 2, "taylorseer": 1}).config()
    model, outputs, cached, _, _ = _run_fake(runner, config, [1.0] * 5)
    assert cached == [2, 3, 4]
    assert [float(o[0, 0, 0, 0]) * 2 for o in outputs] == pytest_approx([31, 62, 63, 64, 65])


def test_runner_row_cut_keeps_padding_garbage_out_of_the_measure():
    """On the dynamic-length path the padding rows hold anything: with a NaN there, the masked measure is NaN and
    never caches (the mask multiplies it by 0), the row cut leaves those rows out and caches as the valid rows say.
    Without garbage the two measures agree."""
    _need_torch()
    _, runner, sc = _modules()
    config = sc.step_cache_setting({"threshold": 0.05}).config()
    mask = torch.ones(1, 1, 4, 1)
    mask[:, :, 3] = 0.0
    flat = [1.0, 1.0, 1.0, 1.0]
    _, _, with_mask, diffs_mask, _ = _run_fake(runner, config, flat, valid=3, pad_value=5.0, diff_mask=mask)
    _, _, with_rows, diffs_rows, _ = _run_fake(runner, config, flat, valid=3, pad_value=5.0, diff_rows=3)
    assert with_mask == with_rows == [1, 2, 3] and diffs_mask == diffs_rows
    nan = float("nan")
    _, _, with_mask, diffs_mask, _ = _run_fake(runner, config, flat, valid=3, pad_value=nan, diff_mask=mask)
    # Both sums are NaN; the runner reads a non-positive reference as an infinite change, which never caches.
    assert with_mask == [] and all(not math.isfinite(d) for d in diffs_mask.values()) and len(diffs_mask) == 3
    _, _, with_rows, diffs_rows, _ = _run_fake(runner, config, flat, valid=3, pad_value=nan, diff_rows=3)
    assert with_rows == [1, 2, 3] and all(d == 0.0 for d in diffs_rows.values())


def test_h3_step_cache_object_report_and_release():
    """`H3StepCache` over the fabricated transformer: `forward` takes the transformer's keyword inputs (with
    `traced=False`, which it drops; True is refused), the report carries the knobs, the path, the counts and the
    change by step (None where none was measured), `release` frees once. The object measures where the path says:
    on the last shard's valid rows floored to a tile with `dynamic_length` (a shard under a tile is refused), else
    under the packed-rows mask it uploads itself, sharded on `sp_axis`, and frees with its buffers."""
    _need_torch()
    _, runner, sc = _modules()
    setting = sc.step_cache_setting(PRESET)
    ops = _FakeOps()
    rows = 32  # one tile: the dynamic path's row cut is tile-aligned
    model = _FakeTransformer([1.0] * 8, rows, rows)
    uploaded = []

    def upload(mask, **kwargs):
        uploaded.append((mask, kwargs))
        return mask

    with _patched(runner, ttnn=ops, Tracer=_PassThroughTracer), _patched(sc, ttnn=ops, from_torch=upload):
        geometry = dict(mesh_device=None, sequence_length=rows, pad_to=rows, sp_factor=1, sp_axis=1)
        cache = sc.H3StepCache(model, setting, steps=8, dynamic_length=True, **geometry)
        for step in range(8):
            cache.forward(hidden=torch.full((1, 1, rows, 2), float(step)), step=step, traced=False)
        raises(lambda: cache.forward(hidden=torch.zeros(1, 1, rows, 2), step=8, traced=True), RuntimeError, "untraced")
        report = cache.report()
        assert report["cached_steps"] == [4, 5, 7] and (report["computed"], report["cached"]) == (5, 3)
        assert {k: report[k] for k in PRESET} == PRESET and report["source"] == "kwarg"
        assert (report["path"], report["measure_rows"], report["steps"]) == ("dynamic", rows, 8)
        assert report["diff_by_step"][:4] == [None] * 4 and report["diff_by_step"][4] == 0.0
        assert report["diff_by_step"][6] is None  # the cap: computed without a measure
        assert "reused 3 of 8 steps [4, 5, 7]" in cache.summary_line()
        assert uploaded == []  # the dynamic path measures on a row count: no mask
        freed = ops.freed
        cache.release()
        cache.release()
        assert ops.freed > freed
        # The warm-up's forced lengths leave the last shard under a tile: refused before anything is made.
        short = dict(geometry, sequence_length=100, pad_to=256, sp_factor=8)
        raises(lambda: sc.H3StepCache(model, setting, steps=8, dynamic_length=True, **short), match="at least 32 rows")
        bucketed = dict(geometry, sequence_length=40, pad_to=64)
        masked = sc.H3StepCache(model, setting, steps=2, dynamic_length=False, **bucketed)
        assert (masked.report()["path"], masked.report()["measure_rows"]) == ("bucketed", None)
        [(mask, kwargs)] = uploaded
        assert tuple(mask.shape) == (1, 1, 64, 1) and mask.flatten().tolist() == [1.0] * 40 + [0.0] * 24
        assert kwargs == {"device": None, "mesh_axes": [None, None, 1, None]}
        before = ops.freed
        masked.release()
        assert ops.freed == before + 1  # no step ran, so no buffers were made: the mask alone
    valid = sc.valid_rows_mask(40, 64)
    assert tuple(valid.shape) == (1, 1, 64, 1) and valid.flatten().tolist() == [1.0] * 40 + [0.0] * 24
    raises(lambda: sc.valid_rows_mask(65, 64))


def test_c2s_request_takes_windows_fixed():
    """`windows_fixed` is a boolean of every mode but off, off by default."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    clean = clean_request(eta=0.7)
    assert c2s.C2SRequest.from_any(clean).windows_fixed is False
    assert c2s.C2SRequest.from_any({**clean, "windows_fixed": True}).windows_fixed is True
    assert c2s.C2SRequest.from_any({"mode": "off", "windows_fixed": False}).windows_fixed is False
    raises(lambda: c2s.C2SRequest.from_any({"mode": "off", "windows_fixed": True}), match="windows_fixed")
    raises(lambda: c2s.C2SRequest.from_any({**clean, "windows_fixed": "yes"}), match="windows_fixed")
    assert "windows_fixed" in c2s._REQUEST_KEYS


def test_fixed_windows_take_the_stage_middle_forward():
    """`windows_fixed` on the 15 s clean run's full-grid stage: every one of its 19 forwards gets forward 39's window
    (107, 12, 21), the 10th of the stage; a dense middle makes the stage dense; one forward is its own middle."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    fixed, chosen = c2s.fix_stage_windows(list(STAGE_WINDOWS))
    assert chosen == (107, 12, 21) and fixed == [(107, 12, 21)] * 19 and STAGE_WINDOWS[9] == chosen
    assert c2s.fix_stage_windows([None, (1, 1, 1), None]) == ([(1, 1, 1)] * 3, (1, 1, 1))
    assert c2s.fix_stage_windows([(1, 1, 1), None, (2, 2, 2)]) == ([None, None, None], None)
    assert c2s.fix_stage_windows([(2, 2, 2)]) == ([(2, 2, 2)], (2, 2, 2))
    assert c2s.fix_stage_windows([]) == ([], None)
    assert STAGE_WINDOWS == list(STAGE_WINDOWS)  # untouched


def pytest_approx(values):
    """`pytest.approx` where pytest is there, else a list that compares within 1e-6."""
    if pytest is not None:
        return pytest.approx(values)

    class _Approx(list):
        def __eq__(self, other):
            return len(self) == len(other) and all(abs(a - b) < 1e-6 for a, b in zip(self, other))

    return _Approx(values)


# ----------------------------------------------------------------------------- ttnn: the mixin, one cache per stage


class _StandIn:
    """The mixin on a pipeline object made without its constructor (as the references test does), with a fabricated
    `_denoise` that keeps the real one's step-cache contract: one cache per call, built from the setting `__call__`
    resolved (the request's argument, else the variable), its report on `last_step_cache_report`, nothing when
    there is no setting."""

    SEED = 3
    FRAMES = 37  # 5 s
    AUDIO = 207

    def __init__(self):
        self.mod = _load("pipeline_minimax_h3_c2s")
        self.base_mod = _load("pipeline_minimax_h3")
        self.dbcache, _, self.sc = _modules()
        self.calls: list[dict] = []
        self.flat = 0.0  # the relative change every measured step reports (0 = well under any threshold)

    def fake_denoise(
        self, pipe, transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, **kwargs
    ):
        pipe.last_step_cache_report = None
        setting = pipe._step_cache_setting  # `__call__` resolved the argument, else the variable, before the call
        steps = int(scheduler.timesteps.numel())
        self.calls.append({"grid": pipe._c2s.grid, "steps": steps, "setting": setting})
        if setting is not None:
            config = setting.config()
            cached, computed, diffs = _run_rule(self.dbcache, config, [[1.0, 1.0 + self.flat]] * steps)
            pipe.last_step_cache_report = {
                **setting.record(),
                "path": "dynamic",
                "measure_rows": 1,
                "steps": steps,
                "computed": len(computed),
                "cached": len(cached),
                "cached_steps": cached,
                "diff_by_step": [diffs.get(i) for i in range(steps)],
            }
        num_cond = int(layout.num_condition_video_rows)
        target, target_audio = S.euler(video_rows[num_cond:], audio_rows, scheduler.sigmas, audio_scheduler.sigmas)
        return torch.cat([video_rows[:num_cond], target]), target_audio

    def make_pipeline(self, cls):
        pipe = object.__new__(cls)
        pipe._c2s = None
        pipe.last_c2s_report = None
        pipe._c2s_mask_cache = None
        pipe.vsa_config = None
        pipe.sol_config = None
        pipe.hyperflow = None
        pipe._warming = False
        pipe._force_bucket = None
        pipe._force_pad_to = None
        pipe._step_cache_setting = None
        pipe.last_step_cache_report = None
        pipe.dynamic_length = True
        pipe.resident_kv_gather_pair = False
        pipe.sp_factor, pipe.tp_factor, pipe.sp_axis = 8, 4, 1
        pipe.max_sequence_length = 326656
        pipe.transformer_config = {"num_attention_heads": 56, "patch_size": PATCH}
        pipe.vae_config = types.SimpleNamespace(latent_channels=CHANNELS, spatial_compression_ratio=16)
        # `audio_sampling_rate` is a read-only property: the product of these rates times 40 latents/s = 32 kHz.
        pipe.audio_config = {"latent_channels": AUDIO_CHANNELS, "decoder_rates": [2, 4, 5, 4, 5]}
        pipe.video_shift, pipe.audio_shift = VIDEO_SHIFT, AUDIO_SHIFT
        pipe.mesh_device = types.SimpleNamespace(num_program_cache_entries=lambda: 7)
        pipe.last_seq_len = None
        pipe.last_program_cache_misses = {}
        pipe.vae_output_type = "yuv420"
        pipe._vae = "vae"
        pipe._prepare_transformer = lambda: types.SimpleNamespace(
            set_vsa_prepass=lambda prepass: None, set_static_block_routing=lambda routing: None
        )

        @contextlib.contextmanager
        def track(on_event, name):
            yield

        pipe._track_cache_misses = track
        pipe._prepare_audio_decoder = lambda: "audio decoder"
        pipe._log = lambda message: None
        return pipe

    @contextlib.contextmanager
    def patched(self):
        base = self.base_mod.MiniMaxH3Pipeline
        mod = self.mod
        stand_in = self
        names = ("encode_prompt", "_denoise", "_decode_video", "_decode_audio")
        originals = {name: getattr(base, name) for name in names}
        real = {"ttnn": mod.ttnn, "dram_summary": mod.dram_summary}
        base.encode_prompt = lambda pipe, prompt, *, keyframes=(), references=(): (
            "embeds",
            torch.ones(39, dtype=torch.long),
        )
        base._denoise = lambda pipe, *args, **kwargs: stand_in.fake_denoise(pipe, *args, **kwargs)
        base._decode_video = lambda pipe, vae, rows, frames, *rest: torch.zeros(frames * 4, 2, 2)
        base._decode_audio = lambda pipe, *args, **kwargs: torch.zeros(2, 16)
        mod.ttnn = types.SimpleNamespace(clone=lambda tensor: f"copy of {tensor}")
        mod.dram_summary = lambda mesh_device: None
        try:
            yield
        finally:
            for name, value in originals.items():
                setattr(base, name, value)
            for name, value in real.items():
                setattr(mod, name, value)


def test_mixin_one_cache_per_stage_and_no_hook_without_a_setting():
    """Through the mixin's `__call__` with the fabricated base `_denoise`: without `step_cache` no stage has a cache
    and the report says so; with the preset every stage's `_denoise` call builds its own (the stage's first step
    computes, the warm-up and the cap count from the stage's start), the report carries the per-stage and total
    counts, and the setting is gone from the pipeline after the call; mode off takes it too."""
    _need_torch()
    _need_ttnn()
    stand_in = _StandIn()
    mod = stand_in.mod
    clean = clean_request(noise="coupled", decode="none")
    canvas = dict(num_frames=124, height=768, width=1344, seed=_StandIn.SEED)
    with stand_in.patched():
        base = stand_in.make_pipeline(mod.MiniMaxH3C2SPipeline)
        out = base("p", c2s=clean, **canvas)
        counts = [call["steps"] for call in stand_in.calls]
        assert counts == [23, 4, 3, 19] and all(call["setting"] is None for call in stand_in.calls)
        assert out.c2s["step_cache"] is None and [s["step_cache"] for s in out.c2s["stages"]] == [None] * 4
        assert base._step_cache_setting is None

        stand_in.calls.clear()
        out = base("p", c2s=clean, step_cache=PRESET, **canvas)
        assert [call["steps"] for call in stand_in.calls] == counts
        assert all(call["setting"].threshold == 0.12 for call in stand_in.calls)
        assert base._step_cache_setting is None
        per_stage = [s["step_cache"] for s in out.c2s["stages"]]
        assert all(report["computed"] + report["cached"] == steps for report, steps in zip(per_stage, counts))
        # Every stage starts its own cache: its first four steps are its warm-up, then two cached, one computed.
        assert [report["cached_steps"][:3] for report in per_stage] == [[4, 5, 7], [], [], [4, 5, 7]]
        assert [report["cached"] for report in per_stage] == [13, 0, 0, 10]
        assert [report["computed"] for report in per_stage] == [10, 4, 3, 9]
        summary = out.c2s["step_cache"]
        assert (summary["stages"], summary["steps"], summary["computed"], summary["cached"]) == (4, 49, 26, 23)
        assert summary["cached_per_stage"] == [13, 0, 0, 10] and summary["computed_per_stage"] == [10, 4, 3, 9]
        assert {k: summary[k] for k in PRESET} == PRESET and summary["source"] == "kwarg"

        stand_in.calls.clear()
        out = base("p", c2s={"mode": "off"}, step_cache=DEFAULT, **canvas)
        assert [call["steps"] for call in stand_in.calls] == [49]
        assert out.c2s["stages"][0]["step_cache"]["cached"] == 48 and out.c2s["step_cache"]["computed"] == 1


def test_mixin_windows_fixed_holds_one_window_over_the_full_grid_stage():
    """With `eta` and `windows_fixed` the full-grid stage's forwards all get the stage's middle forward's planned
    window, the coarse stages keep theirs, the plan's own list stays reported as `requested_windows` and the
    choice is recorded; without the switch the planned windows stand."""
    _need_torch()
    _need_ttnn()
    stand_in = _StandIn()
    mod = stand_in.mod
    windowed = clean_request(
        noise="coupled",
        eta=0.7,
        temporal={"A": TEMPORAL[0], "beta": TEMPORAL[1]},
        window={"floor": list(WINDOW_FLOOR)},
        decode="none",
    )
    canvas = dict(num_frames=124, height=768, width=1344, seed=_StandIn.SEED)
    with stand_in.patched():
        base = stand_in.make_pipeline(mod.MiniMaxH3C2SPipeline)
        plain = base("p", c2s=windowed, **canvas).c2s["attention"]
        assert plain["windows_fixed"] == [] and plain["requested_windows"] is None
        planned = plain["windows"]
        counts = [c["steps"] for c in stand_in.calls]
        assert sum(counts) == len(planned) == 49
        first = sum(counts[:-1])
        stage = planned[first:]
        assert len(stage) == counts[-1] and len({tuple(w) if w else None for w in stage}) > 1

        stand_in.calls.clear()
        fixed = base("p", c2s={**windowed, "windows_fixed": True}, **canvas).c2s["attention"]
        chosen = stage[len(stage) // 2]
        assert fixed["windows_fixed"] == [[3, chosen]]
        assert fixed["windows"][:first] == planned[:first]
        assert fixed["windows"][first:] == [chosen] * counts[-1]
        assert fixed["requested_windows"] == planned


# ------------------------------------------------------------------------------------------------ plain-script run

if __name__ == "__main__":
    sys.exit(S.run_as_script(globals()))
