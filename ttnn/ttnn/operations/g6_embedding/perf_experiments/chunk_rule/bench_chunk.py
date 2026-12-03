"""bench_cases.py - the case bench of a meta campaign (template, plain ASCII).

Why: a golden test launches the op once, and launch 1 of a program is never a timing. This file
runs chosen LOOSE_CASES entries of the op's golden suite through the suite's own runner, with
the op dispatched BENCH_LAUNCHES times on the same inputs in one process. The runner checks one
result against the suite's reference; launches 2..N are what the profiler readers take the
median of.

Where: copy this template to generated/meta/<op>/bench/bench_cases.py under the tt-metal root
of the pipeline checkout. That folder is git-ignored and lies outside the op's test folder and
the suite, so no pipeline gate collects it and no pipeline agent commits it.

Adapt: the block between the two ADAPT lines, nothing else.

Run, from the tt-metal root, never as a bare pytest (chip_run.sh pins one chip and holds the
locks; the procedure is references/measure.md of the meta skill):
    T=.claude/skills/tooling; B=generated/meta/<op>/bench/bench_cases.py
    BENCH_CASES=<case> BENCH_LAUNCHES=2 $T/scripts/chip_run.sh 0 <run> -t 600 -- pytest $B
    BENCH_CASES=<case> $T/scripts/chip_run.sh 0 <run> -t 600 -- \
        $T/scripts/profile_op.sh --direct --op GenericOp --skip-first 1 $B

Environment:
    BENCH_CASES     comma list of case ids to run. Default: all of them (more than 8 must be
                    named). One case per process for anything that goes on the page: cases
                    can share a program hash
    BENCH_LAUNCHES  dispatches of the op per runner call. Default 12: launch 1 and 11 measured
    BENCH_KEEP      first (default): the result of launch 1 goes to the reference check and
                    stays allocated while the others run. last: every result is freed before
                    the next launch and the last one is checked (two outputs do not fit in L1)
    BENCH_TIMEOUT   seconds allowed per case. Default 3000; pytest.ini alone allows 300

Output, one line each, grep '^BENCH_':
    BENCH_DEVICE    arch and worker grid of the chip that ran
    BENCH_CASE      case id, index in LOOSE_CASES, inputs, axes
    BENCH_NOTE      the suite marks this case xfail (the op does not claim it yet) or skip (an
                    INVALID cell; the bench runs it all the same: take another case)
    BENCH_LAUNCHES  launches done, programs per launch, op id of the first and of the last
                    program (--run-id of zone_table.py and grid_check.py), last trace ID
                    (None: this ttnn does not tell the ids)
    BENCH_OK        the suite's reference check passed

Checked against eval/golden_harness.py, the suites' helpers.py and test_golden.py and
skills/golden-tests/SKILL.md of tt_ops_code_gen b93830b, and against conftest.py and pytest.ini
of tt-metal 204116418f. NOT RUN with ttnn and not on a device: only the control flow ran,
against stand-in modules for ttnn and the suite (pytest 7.2.2 and 9.2.0). The first use on a
checkout proves or refutes: that the op can be dispatched again on the same input tensors;
ttnn.deallocate of a repeated result; ttnn.synchronize_device between launches; that
ttnn._ttnn.get_device_operation_id() moves by one per program; the timeout marker. So begin
with the BENCH_LAUNCHES=2 line above (pytest without a profiler, still through chip_run.sh) and
read the BENCH_ lines before any capture.
"""

from __future__ import annotations

import importlib
import os
import random
import zlib
from pathlib import Path

import pytest
import ttnn

# ================================ ADAPT: start ================================
# The op. In generated/meta/<op>/bench/ the folder names it; write the name when the file lives elsewhere.
OP = "g6_embedding"
# The suite's runner in eval/golden_tests/<op>/helpers.py.
RUNNER = "run_" + OP
# The name under which helpers.py holds the op: "from ...axes import observed as <name>" or "import <name>".
OP_CALLABLE = OP
# Campaign case id -> index into the suite's LOOSE_CASES, for example {"s4096": 0, "s1024": 2}.
# Empty: every loose case, named L0, L1, ... in file order.
#
# EXTENSION (g6_embedding, round r01): a case id maps either to an int (an index into LOOSE_CASES,
# as in the template) or to ("input", i): entry i of the suite's INPUTS (the cartesian scenarios,
# in the order of the lead's case list: Qwen 191 is INPUTS[0], Qwen <n> is INPUTS[n - 191], FLUX 41..45
# are INPUTS[44..48]), run with the suite's pins (feature_spec._PINS) and no extras, through the same
# runner and the same bit-exact reference check.
# Case ids: q<lead case id>; p1..p4 are the flagged loose cases.
CASES = {
    "p1": 0,
    "p2": 1,
    "p3": 2,
    "p4": 3,
    # losses, large table [248320, 1280]
    "q220": ("input", 220 - 191),
    "q226": ("input", 226 - 191),
    "q202": ("input", 202 - 191),
    "q198": ("input", 198 - 191),
    "q230": ("input", 230 - 191),
    # losses, small table [262144, 64]
    "q233": ("input", 233 - 191),
    "q205": ("input", 205 - 191),
    "q211": ("input", 211 - 191),
    "q229": ("input", 229 - 191),
    "q203": ("input", 203 - 191),
    "q223": ("input", 223 - 191),
    "q191": ("input", 191 - 191),
    "q193": ("input", 193 - 191),
    # guards next to the losses (already faster than stock)
    "q224": ("input", 224 - 191),
    "q234": ("input", 234 - 191),
    "q201": ("input", 201 - 191),
    "q197": ("input", 197 - 191),
    "q219": ("input", 219 - 191),
    "q225": ("input", 225 - 191),
    "q216": ("input", 216 - 191),
    "q196": ("input", 196 - 191),
    "q194": ("input", 194 - 191),
    # chunk_rule additions: every D>64 cell (Qwen large, FLUX)
    **{f"q{n}": ("input", n - 191) for n in range(192, 235, 2)},
    "f41": ("input", 44),
    "f42": ("input", 45),
    "f43": ("input", 46),
    "f45": ("input", 48),
}

# EXTENSION: BENCH_IMPL=new (default) dispatches g6_embedding; BENCH_IMPL=stock dispatches stock
# ttnn.embedding on the same tensors with the kwargs the A/B harness gave it
# (/localdev/pmilojevic/campaign/group6/ab/embedding/ab_harness.py, stock_kwargs): layout, plus
# memory_config where the scenario passes one (Qwen), plus runtime_rows where it passes no
# memory_config (FLUX). Stock is timed as a black box; the same reference check grades its result.
IMPL = os.environ.get("BENCH_IMPL", "new")


def stock_embedding(index, weight, **kwargs):
    stock = {"layout": kwargs["layout"]}
    if "memory_config" in kwargs:
        stock["memory_config"] = kwargs["memory_config"]
    elif "runtime_rows" in kwargs:
        stock["runtime_rows"] = kwargs["runtime_rows"]
    return ttnn.embedding(index, weight, **stock)


def launch_again(real_op, args, kwargs):
    """One more dispatch after launch 1. Rewrite it when the op cannot run twice on the same
    tensors (it works in place, frees its inputs or advances a state): rebuild what it needs here."""
    return real_op(*args, **kwargs)


# ================================ ADAPT: end ==================================


class BenchSetupError(RuntimeError):
    pass


def _load(name):
    try:
        return importlib.import_module(name)
    except Exception as err:
        raise BenchSetupError(
            f"bench_cases.py: cannot import {name} ({type(err).__name__}: {err}). Check OP in the ADAPT block, "
            "run from the tt-metal root and keep that root on PYTHONPATH (chip_run.sh sets it)."
        ) from err


def _number(name, default, lowest):
    text = os.environ.get(name, str(default))
    if not text.isdigit() or int(text) < lowest:
        raise BenchSetupError(f"bench_cases.py: {name}={text!r} must be a whole number of at least {lowest}")
    return int(text)


LAUNCHES = _number("BENCH_LAUNCHES", 12, 1)
TIMEOUT_S = _number("BENCH_TIMEOUT", 3000, 1)
KEEP = os.environ.get("BENCH_KEEP", "first")
if KEEP not in ("first", "last"):
    raise BenchSetupError(f"bench_cases.py: BENCH_KEEP={KEEP!r} must be first or last")
# More loose cases than this run only when BENCH_CASES names them: a suite can hold hundreds.
MOST_UNNAMED_CASES = 8

SPEC = _load(f"eval.golden_tests.{OP}.feature_spec")
HELPERS = _load(f"eval.golden_tests.{OP}.helpers")
OP_PACKAGE = _load(f"ttnn.operations.{OP}")
HARNESS = _load("eval.golden_harness")

for _name in (RUNNER, OP_CALLABLE):
    if not callable(getattr(HELPERS, _name, None)):
        _public = sorted(key for key, value in vars(HELPERS).items() if callable(value) and not key.startswith("_"))
        raise BenchSetupError(
            f"bench_cases.py: eval/golden_tests/{OP}/helpers.py has no callable {_name!r}. "
            f"Set RUNNER and OP_CALLABLE in the ADAPT block. Callables there: {', '.join(_public)}"
        )


def _selected_cases():
    loose = list(getattr(SPEC, "LOOSE_CASES", []))
    if not loose:
        raise BenchSetupError(f"bench_cases.py: eval/golden_tests/{OP}/feature_spec.py has no LOOSE_CASES entry")
    if IMPL not in ("new", "stock"):
        raise BenchSetupError(f"bench_cases.py: BENCH_IMPL={IMPL!r} must be new or stock")
    # EXTENSION: INPUTS entries become pseudo loose cases (suite pins, no extras), appended after LOOSE_CASES.
    scenarios = list(SPEC.INPUTS)
    pins = dict(SPEC._PINS)
    entries = loose + [{"inputs": scenario, **pins} for scenario in scenarios]
    # The suite's own entry point computes the axes; its ids and marks are not used as they are.
    rows = HARNESS.parametrize_loose_cases(
        entries,
        OP_PACKAGE.INPUT_TAGGERS,
        OP_PACKAGE.SUPPORTED,
        OP_PACKAGE.EXCLUSIONS,
        getattr(SPEC, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    index_of = {}
    for case_id, target in (dict(CASES) or {f"L{index}": index for index in range(len(loose))}).items():
        if isinstance(target, tuple) and len(target) == 2 and target[0] == "input":
            if not isinstance(target[1], int) or not 0 <= target[1] < len(scenarios):
                raise BenchSetupError(
                    f"bench_cases.py: CASES[{case_id!r}] = {target!r}, but INPUTS has entries 0..{len(scenarios) - 1}"
                )
            index_of[case_id] = len(loose) + target[1]
        else:
            if not isinstance(target, int) or not 0 <= target < len(loose):
                raise BenchSetupError(
                    f"bench_cases.py: CASES[{case_id!r}] = {target!r}, but LOOSE_CASES has entries 0..{len(loose) - 1}"
                )
            index_of[case_id] = target
    wanted = [item.strip() for item in os.environ.get("BENCH_CASES", "").split(",") if item.strip()]
    unknown = [item for item in wanted if item not in index_of]
    if unknown:
        raise BenchSetupError(f"bench_cases.py: BENCH_CASES names {unknown}; the case ids are {sorted(index_of)}")
    if not wanted and len(index_of) > MOST_UNNAMED_CASES:
        raise BenchSetupError(
            f"bench_cases.py: {len(index_of)} cases and no BENCH_CASES: name the cases to run "
            "(BENCH_CASES=<id>[,<id>]) or fill CASES in the ADAPT block"
        )
    selected = []
    for case_id in wanted or list(index_of):
        row = rows[index_of[case_id]]
        inputs, axes, extras = row.values
        notes = [
            f"{mark.name}: {mark.kwargs.get('reason', '')}" for mark in row.marks if mark.name in ("skip", "xfail")
        ]
        selected.append(pytest.param(case_id, index_of[case_id], inputs, axes, extras, notes, id=case_id))
    return selected


def _op_id():
    """The id the next device program gets, or None when this ttnn does not tell."""
    try:
        return int(ttnn._ttnn.get_device_operation_id())
    except Exception:
        return None


def _tensors(value):
    if isinstance(value, ttnn.Tensor):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    return []


def _release(result, protected):
    """Free the device memory of one launch's result. Never an input and never the kept result:
    an op may hand one of its inputs back."""
    for tensor in _tensors(result):
        if not any(tensor is other for other in protected):
            ttnn.deallocate(tensor)


def _launch(dispatch, device):
    before = _op_id()
    result = dispatch()
    # Back-to-back launches start their cores further apart, and that spread is part of the kernel span.
    ttnn.synchronize_device(device)
    return result, before, _op_id()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(TIMEOUT_S)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _selected_cases())
def test_bench(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    # The suite's conftest seeds its tests; this file is outside it. Same data on every chip and in every run.
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    random.seed(seed)
    # The leading newline: pytest -v leaves the test name on the open line, and the greps anchor on ^BENCH_.
    try:
        grid = device.compute_with_storage_grid_size()
        print(f"\nBENCH_DEVICE arch={device.arch()} worker_grid={grid.x}x{grid.y}", flush=True)
    except Exception as err:
        print(f"\nBENCH_DEVICE unknown ({type(err).__name__}: {err})", flush=True)
    shown_axes = " ".join(f"{key}={axes[key]}" for key in sorted(axes))
    print(
        f"BENCH_CASE case={case_id} impl={IMPL} loose_index={loose_index} inputs={inputs} axes: {shown_axes}",
        flush=True,
    )
    for note in notes:
        print(f"BENCH_NOTE case={case_id} the suite marks this case {note}", flush=True)

    # EXTENSION: BENCH_OP_SET="NAME=value[,NAME=value]" sets host plan constants of the op module for this
    # process only (they are read at call time and are part of the program cache key), e.g.
    # BENCH_OP_SET=LOAD_BALANCE_SLACK=0.25. Nothing in the op tree changes.
    for item in filter(None, (x.strip() for x in os.environ.get("BENCH_OP_SET", "").split(","))):
        name, value = item.split("=", 1)
        module = importlib.import_module(f"ttnn.operations.{OP}.{OP}")
        if not hasattr(module, name):
            raise BenchSetupError(
                f"bench_cases.py: BENCH_OP_SET names {name}, which ttnn.operations.{OP}.{OP} does not define"
            )
        old = getattr(module, name)
        monkeypatch.setattr(module, name, type(old)(value) if old is not None else int(value))
        print(f"BENCH_OP_SET {name}={getattr(module, name)!r} (was {old!r})", flush=True)
    # chunk_rule: CHUNK_RULE=new installs the candidate _plan; CHUNK_W=<w> forces block_width_tiles.
    if IMPL == "new" and (os.environ.get("CHUNK_RULE") or os.environ.get("CHUNK_W")):
        import sys

        sys.path.insert(0, os.environ.get("CHUNK_DIR", str(Path(__file__).resolve().parent)))
        import chunk_plan

        module = importlib.import_module(f"ttnn.operations.{OP}.{OP}")
        monkeypatch.setattr(module, "_plan", chunk_plan.make_plan(module))
        module._descriptor_cache.clear()
        print(f"BENCH_CHUNK rule={os.environ.get('CHUNK_RULE')} force_w={os.environ.get('CHUNK_W')}", flush=True)
    if IMPL == "new":
        module = importlib.import_module(f"ttnn.operations.{OP}.{OP}")
        _orig_plan_for = module.plan_for

        def _logged_plan_for(*a, **k):
            p = _orig_plan_for(*a, **k)
            print(
                f"BENCH_PLAN w={p['block_width_tiles']} units={p['num_units']} cores={p['num_cores']} "
                f"upc={p['units_per_core']} btr={p['block_tile_rows']}",
                flush=True,
            )
            return p

        monkeypatch.setattr(module, "plan_for", _logged_plan_for)
    # EXTENSION: BENCH_IMPL=stock swaps the dispatched callable; the runner, its inputs and its check stay.
    real_op = stock_embedding if IMPL == "stock" else getattr(HELPERS, OP_CALLABLE)
    calls = []

    def repeated(*args, **kwargs):
        given = _tensors(args) + _tensors(kwargs)
        kept, first_op, after = _launch(lambda: real_op(*args, **kwargs), device)
        per_launch = None if None in (first_op, after) else after - first_op
        for number in range(2, LAUNCHES + 1):
            try:
                if KEEP == "last":
                    _release(kept, given)
                result, _, after = _launch(lambda: launch_again(real_op, args, kwargs), device)
                if KEEP == "last":
                    kept = result
                else:
                    _release(result, given + _tensors(kept))
            except Exception as err:
                # pytest.fail and not a re-raise: the runner's oom_guard would turn an allocation error into a skip.
                pytest.fail(
                    f"launch {number} of {LAUNCHES} failed after launch 1 ran: {type(err).__name__}: "
                    f"{' '.join(str(err).split())[:400]}. If memory ran out, two outputs do not fit: BENCH_KEEP=last. "
                    "If the op cannot run again on the same tensors, rewrite launch_again in the ADAPT block.",
                    pytrace=False,
                )
        calls.append(1)
        last_op = None if after is None else after - 1
        trace_id = None if last_op is None else last_op << 10
        print(
            f"BENCH_LAUNCHES case={case_id} impl={IMPL} call={len(calls)} launches={LAUNCHES} keep={KEEP} "
            f"programs_per_launch={per_launch} first_op={first_op} last_op={last_op} last_trace_id={trace_id}",
            flush=True,
        )
        return kept

    monkeypatch.setattr(HELPERS, OP_CALLABLE, repeated)
    getattr(HELPERS, RUNNER)(inputs, device=device, extras=extras, **axes)
    if not calls:
        pytest.fail(
            f"{RUNNER} never called helpers.{OP_CALLABLE}: nothing was repeated. Set OP_CALLABLE in the ADAPT "
            "block to the name helpers.py calls the op by.",
            pytrace=False,
        )
    checked = 1 if KEEP == "first" else LAUNCHES
    print(f"BENCH_OK case={case_id} the suite's check passed on the result of launch {checked}", flush=True)
