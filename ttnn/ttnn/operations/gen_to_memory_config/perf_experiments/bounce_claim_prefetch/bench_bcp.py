"""bench_cases.py - the case bench of a meta campaign (template, plain ASCII).

gen_to_memory_config copy, round r07 (operator's extension, outside the template's ADAPT block):
- CASES may also name a production case that is not a LOOSE_CASES entry, as ("Qwen", 2177): the
  bench builds a loose-style entry around feature_spec.CASES[("Qwen", 2177)] (extras: exact gate,
  randn, seed 0). The suite itself is not changed.
- BENCH_SIDE=stock runs the same case with stock ttnn.to_memory_config(input, memory_config) in
  place of the op (a black-box timing of the incumbent, same inputs, same reference check);
  BENCH_SIDE=new (default) runs gen_to_memory_config. One side per process.
- BENCH_AB=1 dispatches each launch the way the lead's A/B session does (and a model runs): no
  device synchronize between launches; a softmax on a [1,1,32,32] bf16 tile before and one on a
  [1,1,32,64] tensor after every launch, back to back, and the new side calls the raw op
  ttnn.operations.gen_to_memory_config.gen_to_memory_config (no observe wrapper). Read the op's rows with bench_median.py,
  which skips the softmax rows. Default 0: the template's form (synchronize after each launch).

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

torch = importlib.import_module("torch")
import ttnn

# ================================ ADAPT: start ================================
# The op. In generated/meta/<op>/bench/ the folder names it; write the name when the file lives elsewhere.
OP = "gen_to_memory_config"
# The suite's runner in eval/golden_tests/<op>/helpers.py.
RUNNER = "run_" + OP
# The name under which helpers.py holds the op: "from ...axes import observed as <name>" or "import <name>".
OP_CALLABLE = OP  # helpers.py: "from ...axes import observed as gen_to_memory_config"
# Campaign case id -> index into the suite's LOOSE_CASES, for example {"s4096": 0, "s1024": 2}.
# Empty: every loose case, named L0, L1, ... in file order.
CASES = {
    # r07 groups (ab.json of /localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7)
    "q2183": 0,  # PERF FOCUS (LOOSE_CASES[0]), bf4b DRAM -> DRAM WS bounce
    "q2179": 3,  # LOOSE_CASES[3], bf4b DRAM -> DRAM WS bounce, 192 calls
    "q2184": 1,
    "q2182": 2,
    "q2181": ("Qwen", 2181),
    "q2180": ("Qwen", 2180),
    "q2163": 5,  # LOOSE_CASES[5], L1 WS 8 -> 40 cores, 3840 calls
    "q2172": ("Qwen", 2172),  # LOSS: L1 WS 40 -> 8 cores [1,1,1,5120], 209 calls
    "q2073": ("Qwen", 2073),  # LOSS: L1 WS 40 -> 8 cores [1,1,16,5120]
    "q2162": ("Qwen", 2162),  # L1 WS 36 cores -> L1 interleaved [1,1,1,9216], 1920 calls
    "q2177": ("Qwen", 2177),  # DRAM interleaved -> L1 interleaved [1,128,5120], 4416 calls
    "q2164": ("Qwen", 2164),  # DRAM interleaved -> L1 WS [1,1,1,1536], 1920 calls
    "q2137": ("Qwen", 2137),  # DRAM interleaved -> L1 WS 40 cores [1,1,8,5120], thinnest win
}
# Extras of a production case that is not a LOOSE_CASES entry (the suite's defaults).
PRODUCTION_EXTRAS = {"math_fidelity": None, "gate": "exact", "input_gen": "randn", "seed": 0}


def stock_op(input_tensor, memory_config, *args, **kwargs):
    """BENCH_SIDE=stock: the incumbent, timed as a black box through its public call."""
    return ttnn.to_memory_config(input_tensor, memory_config, *args, **kwargs)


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
SIDE = os.environ.get("BENCH_SIDE", "new")
if SIDE not in ("new", "stock"):
    raise BenchSetupError(f"bench_cases.py: BENCH_SIDE={SIDE!r} must be new or stock")
KEEP = os.environ.get("BENCH_KEEP", "first")
if KEEP not in ("first", "last"):
    raise BenchSetupError(f"bench_cases.py: BENCH_KEEP={KEEP!r} must be first or last")
# More loose cases than this run only when BENCH_CASES names them: a suite can hold hundreds.
MOST_UNNAMED_CASES = 8

SPEC = _load(f"eval.golden_tests.{OP}.feature_spec")
HELPERS = _load(f"eval.golden_tests.{OP}.helpers")
OP_PACKAGE = _load(f"ttnn.operations.{OP}")
HARNESS = _load("eval.golden_harness")


# bounce_claim_prefetch: BCP_KERNELS=exp points the op's descriptor at this experiment's kernel copies, and
# BCP_DEFINES=A,B adds kernel defines (variant switches) to both movers. Host plan otherwise untouched.
_DESC = _load(f"ttnn.operations.{OP}.{OP}_program_descriptor")
if os.environ.get("BCP_KERNELS", "real") == "exp":
    _KD = Path(__file__).resolve().parent / "kernels"
    _DESC.PULL_KERNEL = _KD / "gen_to_memory_config_reader.cpp"
    _DESC.PUSH_KERNEL = _KD / "gen_to_memory_config_writer.cpp"
_DEFS = tuple(d for d in os.environ.get("BCP_DEFINES", "").split(",") if d)
if _DEFS:
    _DESC.ABLATE_DEFINES = _DEFS
print(f"BCP kernels={os.environ.get('BCP_KERNELS', 'real')} defines={_DEFS} pull={_DESC.PULL_KERNEL}", flush=True)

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
    cases = dict(CASES)
    for case_id, index in list(cases.items()):
        if isinstance(index, tuple):
            if index not in SPEC.CASES:
                raise BenchSetupError(
                    f"bench_cases.py: CASES[{case_id!r}] = {index!r} is no production case of feature_spec.CASES"
                )
            loose.append({"inputs": SPEC.CASES[index], "extras": dict(PRODUCTION_EXTRAS)})
            cases[case_id] = len(loose) - 1
    # The suite's own entry point computes the axes; its ids and marks are not used as they are.
    rows = HARNESS.parametrize_loose_cases(
        loose,
        OP_PACKAGE.INPUT_TAGGERS,
        OP_PACKAGE.SUPPORTED,
        OP_PACKAGE.EXCLUSIONS,
        getattr(SPEC, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    index_of = cases or {f"L{index}": index for index in range(len(rows))}
    for case_id, index in index_of.items():
        if not isinstance(index, int) or not 0 <= index < len(rows):
            raise BenchSetupError(
                f"bench_cases.py: CASES[{case_id!r}] = {index!r}, but LOOSE_CASES has entries 0..{len(rows) - 1}"
            )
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


AB_FORM = os.environ.get("BENCH_AB", "0") == "1"
_MARKERS = []


def _launch(dispatch, device):
    if AB_FORM:
        if not _MARKERS:
            _MARKERS.extend(
                ttnn.from_torch(torch.randn(1, 1, 32, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                for w in (32, 64)
            )
        before = _op_id()
        ttnn.deallocate(ttnn.softmax(_MARKERS[0], dim=-1))
        result = dispatch()
        ttnn.deallocate(ttnn.softmax(_MARKERS[1], dim=-1))
        return result, before, _op_id()
    before = _op_id()
    result = dispatch()
    # Back-to-back launches start their cores further apart, and that spread is part of the kernel span.
    ttnn.synchronize_device(device)
    return result, before, _op_id()


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(TIMEOUT_S)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _selected_cases())
def test_bench(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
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
    print(f"BENCH_CASE case={case_id} loose_index={loose_index} inputs={inputs} axes: {shown_axes}", flush=True)
    for note in notes:
        print(f"BENCH_NOTE case={case_id} the suite marks this case {note}", flush=True)

    real_op = getattr(HELPERS, OP_CALLABLE) if SIDE == "new" else stock_op
    if AB_FORM and SIDE == "new":
        # The A/B session calls the raw op (no observe wrapper and its host-side tagging).
        real_op = getattr(OP_PACKAGE, OP)
    print(f"BENCH_SIDE case={case_id} side={SIDE} ab_form={int(AB_FORM)}", flush=True)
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
            f"BENCH_LAUNCHES case={case_id} call={len(calls)} launches={LAUNCHES} keep={KEEP} "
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
