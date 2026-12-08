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
OP = "g6_split"  # perf_experiments copy: the folder no longer names the op
# The suite's runner in eval/golden_tests/<op>/helpers.py.
RUNNER = "run_" + OP
# The name under which helpers.py holds the op: "from ...axes import observed as <name>" or "import <name>".
OP_CALLABLE = OP
# Campaign case id -> index into the suite's LOOSE_CASES, for example {"s4096": 0, "s1024": 2}.
# Empty: every loose case, named L0, L1, ... in file order.
CASES = {"prod": 0}

# ---- g6_split extension (outside the template; see "EXTENSION" at the end of this file) ----
# BENCH_IMPL=g6 (default) | stock | both. stock dispatches the stock ttnn.split on the same input
# (a black box, as /localdev/pmilojevic/campaign/group6/new12/run_new12.py does); both runs stock,
# then g6, in one process and one profiler session, each block of launches between the signposts
# BENCH_B_<impl> / BENCH_E_<impl> (launch 1 of each block is outside its signposts).
# EXTRA_CASES are A/B forms that are not in the suite's LOOSE_CASES (same ids, shapes and
# arguments as tests/ttnn/unit_tests/operations/g6_split/test_g6_split_ab_stock.py); they are
# checked bit-exactly against torch.split. Losses of r01: tile_small, tile_hs_in. The others are
# small latency-bound guards that a fix for the two losses could slow down.
EXTRA_CASES = {
    # id: (shape, dtype, layout, input memory, split_size, dim, kwargs)
    "tile_small": ([64, 64], "bfloat16", "TILE", "L1", 32, -1, {}),
    "tile_hs_in": ([128, 64], "bfloat16", "TILE", "HS4x32x64", 32, -1, {}),
    "rm_small": ([64, 64], "bfloat16", "ROW_MAJOR", "L1", 32, -1, {}),
    "rm_hs_in": ([128, 64], "bfloat16", "ROW_MAJOR", "HS4x32x64", 32, -1, {}),
    "tile_l1_to_dram": ([1, 1, 256, 512], "bfloat16", "TILE", "L1", 128, -1, {"memory_config": "DRAM"}),
    "tile_batch": ([8, 4, 64, 256], "bfloat16", "TILE", "DRAM", 2, 0, {}),
    # perf idea C guard forms (piece-table modes / output memory / RM permute)
    "tile_list": ([1, 2, 256, 512], "bfloat16", "TILE", "DRAM", [64, 128, 320], -1, {}),
    "tile_h_k3": ([2, 3, 96, 64], "bfloat16", "TILE", "DRAM", 32, 2, {}),
    "tile_shard_out": ([128, 64], "bfloat16", "TILE", "L1", 32, -1, {"memory_config": "HS4x32x32"}),
    "rm_dim0": ([4, 32, 64], "bfloat16", "ROW_MAJOR", "DRAM", 1, 0, {}),
    "tile_big_l1": ([1, 1, 1024, 1024], "bfloat16", "TILE", "L1", 256, -1, {}),
    "tile_k128": ([1, 1, 64, 4096], "bfloat16", "TILE", "DRAM", 32, -1, {}),
    "tile_multiblock": ([1, 1, 2048, 2048], "bfloat16", "TILE", "DRAM", 512, -1, {}),
    "rm_dim1_list": ([2, 50, 64], "bfloat16", "ROW_MAJOR", "L1", [10, 25, 15], 1, {}),
}


def launch_again(real_op, args, kwargs):
    """One more dispatch after launch 1. Rewrite it when the op cannot run twice on the same
    tensors (it works in place, frees its inputs or advances a state): rebuild what it needs here."""
    return real_op(*args, **kwargs)


# ================================ ADAPT: end ==================================


def _impl_fn(impls, impl):
    if impl.startswith("cand"):
        lev = impl.split(":", 1)[1] if ":" in impl else ""
        return lambda *a, **k: impls["cand"](*a, _levers=lev, **k)
    return impls[impl]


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
    # The suite's own entry point computes the axes; its ids and marks are not used as they are.
    rows = HARNESS.parametrize_loose_cases(
        loose,
        OP_PACKAGE.INPUT_TAGGERS,
        OP_PACKAGE.SUPPORTED,
        OP_PACKAGE.EXCLUSIONS,
        getattr(SPEC, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    index_of = dict(CASES) or {f"L{index}": index for index in range(len(rows))}
    for case_id, index in index_of.items():
        if not isinstance(index, int) or not 0 <= index < len(rows):
            raise BenchSetupError(
                f"bench_cases.py: CASES[{case_id!r}] = {index!r}, but LOOSE_CASES has entries 0..{len(rows) - 1}"
            )
    wanted = [item.strip() for item in os.environ.get("BENCH_CASES", "").split(",") if item.strip()]
    unknown = [item for item in wanted if item not in index_of and item not in EXTRA_CASES]  # g6_split extension
    if unknown:
        raise BenchSetupError(f"bench_cases.py: BENCH_CASES names {unknown}; the case ids are {sorted(index_of)}")
    if not wanted and len(index_of) > MOST_UNNAMED_CASES:
        raise BenchSetupError(
            f"bench_cases.py: {len(index_of)} cases and no BENCH_CASES: name the cases to run "
            "(BENCH_CASES=<id>[,<id>]) or fill CASES in the ADAPT block"
        )
    selected = []
    for case_id in [item for item in wanted if item in index_of] if wanted else list(index_of):  # g6_split extension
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
    import torch  # local: no global torch import under ttnn/ttnn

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

    real_ops = {"g6": getattr(HELPERS, OP_CALLABLE), "stock": _stock_split, "cand": _cand_split}
    calls = []
    current = {"impl": "g6"}

    def repeated(*args, **kwargs):
        impl = current["impl"]
        real_op = _impl_fn(real_ops, impl)
        given = _tensors(args) + _tensors(kwargs)
        kept, first_op, after = _launch(lambda: real_op(*args, **kwargs), device)
        _signpost(f"BENCH_B_{impl}")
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
        _signpost(f"BENCH_E_{impl}")
        calls.append(1)
        last_op = None if after is None else after - 1
        trace_id = None if last_op is None else last_op << 10
        print(
            f"BENCH_LAUNCHES case={case_id} impl={impl} call={len(calls)} launches={LAUNCHES} keep={KEEP} "
            f"programs_per_launch={per_launch} first_op={first_op} last_op={last_op} last_trace_id={trace_id}",
            flush=True,
        )
        return kept

    monkeypatch.setattr(HELPERS, OP_CALLABLE, repeated)
    for impl in _IMPLS:
        current["impl"] = impl
        torch.manual_seed(seed)
        random.seed(seed)
        getattr(HELPERS, RUNNER)(inputs, device=device, extras=extras, **axes)
    if not calls:
        pytest.fail(
            f"{RUNNER} never called helpers.{OP_CALLABLE}: nothing was repeated. Set OP_CALLABLE in the ADAPT "
            "block to the name helpers.py calls the op by.",
            pytrace=False,
        )
    checked = 1 if KEEP == "first" else LAUNCHES
    print(f"BENCH_OK case={case_id} the suite's check passed on the result of launch {checked}", flush=True)


# ================================ EXTENSION (g6_split, r01) ================================
# Not part of the template. Adds (1) BENCH_IMPL=g6|stock|both to every case, and (2) the
# EXTRA_CASES of the ADAPT block as test_bench_extra[<id>]. Read a profiled run with
# bench_report.py of this folder (median device kernel ns per call between the signposts).

_IMPL_ENV = os.environ.get("BENCH_IMPL", "g6")
_IMPLS = (
    {"g6": ["g6"], "stock": ["stock"], "both": ["stock", "g6"]}.get(_IMPL_ENV)
    or [t.strip() for t in _IMPL_ENV.split(",") if t.strip() in ("g6", "stock") or t.strip().startswith("cand")]
    or None
)
if _IMPLS is None:
    raise BenchSetupError(
        f"bench_cases.py: BENCH_IMPL={_IMPL_ENV!r} must be g6, stock, both or a comma list of g6,stock,cand"
    )


def _cand_split(x, split_size, dim=0, _levers="", **kwargs):
    """Perf idea C candidate (perf_experiments/cheap_issue_path/cand_split.py); impl token
    cand:<lever>+<lever> picks CAND_LEVERS."""
    os.environ["CAND_LEVERS"] = _levers.replace("+", ",")
    import importlib.util

    spec = importlib.util.spec_from_file_location("cand_split_mod", Path(__file__).resolve().parent / "cand_split.py")
    mod = _CAND_MOD.get("m")
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CAND_MOD["m"] = mod
    return mod.cand_split(x, split_size, dim, **kwargs)


_CAND_MOD = {}


def _stock_split(x, split_size, dim=0, **kwargs):
    """The stock op, timed as a black box through its public call."""
    return ttnn.split(x, split_size, dim, **kwargs)


def _signpost(name):
    try:
        from tracy import signpost

        signpost(name)
    except Exception:
        pass


def _memory_config(name):
    if name == "DRAM":
        return ttnn.DRAM_MEMORY_CONFIG
    if name == "L1":
        return ttnn.L1_MEMORY_CONFIG
    if name == "HS4x32x64":  # height-sharded on cores (0,0)..(0,3), shard [32, 64]
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
    if name == "HS4x32x32":  # height-sharded on cores (0,0)..(0,3), shard [32, 32]
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
    raise BenchSetupError(f"bench_cases.py: unknown memory {name!r} in EXTRA_CASES")


def _extra_selected():
    wanted = [item.strip() for item in os.environ.get("BENCH_CASES", "").split(",") if item.strip()]
    return [pytest.param(case_id, id=case_id) for case_id in (wanted or list(EXTRA_CASES)) if case_id in EXTRA_CASES]


@pytest.mark.parametrize("case_id", _extra_selected())
def test_bench_extra(case_id, device):
    import torch  # local: no global torch import under ttnn/ttnn

    shape, dtype, layout, mem, split_size, dim, kwargs = EXTRA_CASES[case_id]
    kwargs = {key: (_memory_config(value) if key == "memory_config" else value) for key, value in kwargs.items()}
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    grid = device.compute_with_storage_grid_size()
    print(f"\nBENCH_DEVICE arch={device.arch()} worker_grid={grid.x}x{grid.y}", flush=True)
    print(
        f"BENCH_CASE case={case_id} extra shape={shape} dtype={dtype} layout={layout} memory={mem} "
        f"split_size={split_size} dim={dim} kwargs={sorted(kwargs)}",
        flush=True,
    )
    torch.manual_seed(seed)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x,
        dtype=getattr(ttnn, dtype),
        layout=ttnn.TILE_LAYOUT if layout == "TILE" else ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_memory_config(mem),
    )
    ttnn.synchronize_device(device)
    expected = torch.split(torch_x, split_size, dim)
    impls = {"g6": getattr(HELPERS, OP_CALLABLE), "stock": _stock_split, "cand": _cand_split}
    for impl in _IMPLS:
        real_op = _impl_fn(impls, impl)
        kept, first_op, after = _launch(lambda: real_op(x, split_size, dim, **kwargs), device)
        per_launch = None if None in (first_op, after) else after - first_op
        _signpost(f"BENCH_B_{impl}")
        for _ in range(2, LAUNCHES + 1):
            result, _, after = _launch(lambda: real_op(x, split_size, dim, **kwargs), device)
            _release(result, [x] + _tensors(kept))
        _signpost(f"BENCH_E_{impl}")
        last_op = None if after is None else after - 1
        print(
            f"BENCH_LAUNCHES case={case_id} impl={impl} launches={LAUNCHES} keep=first "
            f"programs_per_launch={per_launch} first_op={first_op} last_op={last_op}",
            flush=True,
        )
        assert len(kept) == len(expected), f"{impl}: {len(kept)} pieces, torch has {len(expected)}"
        for index, (piece, ref) in enumerate(zip(kept, expected)):
            got = ttnn.to_torch(piece).to(torch.bfloat16)
            assert list(got.shape) == list(
                ref.shape
            ), f"{impl} piece {index}: shape {list(got.shape)} != {list(ref.shape)}"
            assert torch.equal(
                got.view(torch.int16), ref.contiguous().view(torch.int16)
            ), f"{impl} piece {index} differs"
        _release(kept, [x])
        print(f"BENCH_OK case={case_id} impl={impl} bit-exact against torch.split on launch 1", flush=True)
