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
import importlib as _importlib_torch

torch = _importlib_torch.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn

# ================================ ADAPT: start ================================
# The op. In generated/meta/<op>/bench/ the folder names it; write the name when the file lives elsewhere.
OP = "gen_repeat"
# The suite's runner in eval/golden_tests/<op>/helpers.py.
RUNNER = "run_" + OP
# The name under which helpers.py holds the op: "from ...axes import observed as <name>" or "import <name>".
OP_CALLABLE = OP
# Campaign case id -> index into the suite's LOOSE_CASES, for example {"s4096": 0, "s1024": 2}.
# Empty: every loose case, named L0, L1, ... in file order.
CASES = {"p1": 0}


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
    unknown = [item for item in wanted if item not in index_of and item not in DIRECT_CASE_IDS]
    wanted = [item for item in wanted if item in index_of] if wanted else []
    if os.environ.get("BENCH_CASES", "").strip() and not wanted:
        return [
            pytest.param(
                None,
                None,
                None,
                None,
                None,
                None,
                id="none",
                marks=pytest.mark.skip(reason="BENCH_CASES names direct cases only"),
            )
        ]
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


DIRECT_CASE_IDS = [f"r{index}" for index in range(26)]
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

    real_op = getattr(HELPERS, OP_CALLABLE)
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


# ============================ EXTENSION (round r01): direct cases, stock or gen ============================
# Not from the template. The cases of the lead's routing A/B (/localdev/pmilojevic/rec13/routing_ab.py; the
# same inputs, kwargs and placements, case r<i> = its case i) are not in the golden suite's LOOSE_CASES, so
# they are built here directly. BENCH_IMPL=gen (default) times gen_repeat, BENCH_IMPL=stock times ttnn.repeat
# as a black box on the same input. Launch 1 is a warm-up; launches 2..N lie between the tracy signposts
# BENCH_BEGIN_<case>_<impl> / BENCH_END_<case>_<impl>, each launch followed by a device synchronize.
# Read the profiler CSV with bench_median.py (same folder): median over launches of the summed
# DEVICE KERNEL DURATION of the programs of one launch.
# The check: gen and stock outputs are compared with torch's x.repeat bit for bit, except stock on the
# non-default tiles r10 and r11 (stock's values there are not torch's: changelog.md, Refinement 3).


def _hs(shape, x, strategy):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=x, y=1),
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


def _direct_cases():
    H, W = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH
    rm, f32, bf = ttnn.ROW_MAJOR_LAYOUT, ttnn.float32, ttnn.bfloat16
    L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    rows = []  # (shape, dtype, layout, input placement, tile, kwargs)
    for dt in (f32, bf):  # r0, r1
        rows.append(
            (
                [1, 2, 128, 64],
                dt,
                rm,
                _hs((1, 2, 128, 64), 4, H),
                None,
                {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 2, 128, 128), 4, H)},
            )
        )
    for dt in (f32, bf):  # r2, r3
        rows.append(
            (
                [1, 2, 256, 128],
                dt,
                rm,
                _hs((1, 2, 256, 128), 8, H),
                None,
                {"repeat_dims": ttnn.Shape([2, 1, 1, 1]), "memory_config": L1},
            )
        )
    for mc in (DR, L1):  # r4..r7
        for dt in (bf, f32):
            rows.append(
                (
                    [1, 2, 64, 128],
                    dt,
                    rm,
                    _hs((1, 2, 64, 128), 4, W),
                    None,
                    {"repeat_dims": ttnn.Shape([2, 1, 1, 1]), "memory_config": mc},
                )
            )
    for dt in (bf, f32):  # r8, r9
        rows.append(
            (
                [1, 2, 64, 128],
                dt,
                rm,
                _hs((1, 2, 64, 128), 4, W),
                None,
                {"repeat_dims": ttnn.Shape([2, 1, 1, 1]), "memory_config": _hs((2, 2, 64, 128), 4, W)},
            )
        )
    for tile in (ttnn.Tile([16, 16]), ttnn.Tile([32, 32], transpose_tile=True)):  # r10, r11
        rows.append(([1, 1, 32, 64], bf, ttnn.TILE_LAYOUT, None, tile, {"repeat_dims": ttnn.Shape([1, 1, 3, 1])}))
    rows.append(([1, 2, 2, 131072], bf, rm, None, None, {"repeat_dims": ttnn.Shape([1, 1, 1, 3])}))  # r12
    # Perf 1 guard set (coordinator): height-sharded L1 x on 8 shards, the shard-stationary split's own cases.
    tl = ttnn.TILE_LAYOUT
    big = [1, 1, 1024, 256]
    rows.append(
        (big, bf, tl, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": L1})
    )  # r13 big_h8_W2
    rows.append(
        (big, bf, tl, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([4, 1, 1, 1]), "memory_config": DR})
    )  # r14 big_h8_N4
    rows.append(
        (big, bf, rm, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([2, 1, 1, 1]), "memory_config": L1})
    )  # r15 rm_h8_N2 bf16
    rows.append(
        (big, f32, rm, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([2, 1, 1, 1]), "memory_config": L1})
    )  # r16 rm_h8_N2 fp32
    rows.append(
        (big, f32, tl, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([4, 1, 1, 1]), "memory_config": DR})
    )  # r17 big_h8_N4 fp32
    rows.append((big, bf, rm, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([1, 1, 1, 3])}))  # r18 rm_h8_W3
    rows.append(
        (big, bf, rm, _hs(tuple(big), 8, H), None, {"repeat_dims": ttnn.Shape([4, 1, 1, 1]), "memory_config": DR})
    )  # r19 rm_h8_N4 DRAM
    # interleaved guards (Refinement 1/2 A/B shapes)
    rows.append(([1, 1, 256, 384], bf, tl, DR, None, {"repeat_dims": ttnn.Shape([64, 1, 1, 1])}))  # r20 il_N64
    rows.append(([1, 1, 256, 384], bf, rm, DR, None, {"repeat_dims": ttnn.Shape([64, 1, 1, 1])}))  # r21 il_rm_N64
    rows.append(([1, 1, 256, 512], bf, tl, DR, None, {"repeat_dims": ttnn.Shape([1, 16, 1, 1])}))  # r22 il_mla
    rows.append(([1, 1, 1024, 256], bf, rm, L1, None, {"repeat_dims": ttnn.Shape([1, 1, 1, 2])}))  # r23 rm_il_W2_l1
    rows.append(([1, 1, 1, 9600], bf, tl, DR, None, {"repeat_dims": ttnn.Shape([1, 1, 16, 1])}))  # r24 il_9600
    # Round r02 control: r10 / r11 with the default 32x32 tile (same shape, reps, placement).
    rows.append(([1, 1, 32, 64], bf, tl, None, None, {"repeat_dims": ttnn.Shape([1, 1, 3, 1])}))  # r25
    return rows


DIRECT_ROWS = _direct_cases()
assert len(DIRECT_ROWS) == len(DIRECT_CASE_IDS)
# shard_gather_issue_cost: extra sharded-out cells (> 32 tiles) routed to the shard gather today.
_bf, _f32, _rm, _tl = ttnn.bfloat16, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_HS = ttnn.ShardStrategy.HEIGHT
_big = [1, 1, 1024, 256]
DIRECT_ROWS += [
    # s1: TILE bf16 HS8 W x2 -> HS8 out (local tile pages, 2 KB reads, rep_w 1)
    (
        _big,
        _bf,
        _tl,
        _hs(tuple(_big), 8, _HS),
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 1024, 512), 8, _HS)},
    ),
    # s2: TILE bf16 HS8 H x2 -> HS8 out (every out shard reads REMOTE x shards)
    (
        _big,
        _bf,
        _tl,
        _hs(tuple(_big), 8, _HS),
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 2, 1]), "memory_config": _hs((1, 1, 2048, 256), 8, _HS)},
    ),
    # s3: RM bf16 L1-interleaved x, W x2 -> HS8 out (scattered remote sticks, coordinate change per read)
    (
        _big,
        _bf,
        _rm,
        ttnn.L1_MEMORY_CONFIG,
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 1024, 512), 8, _HS)},
    ),
    # s4: RM fp32 HS8 W x2 -> HS8 out (local 1 KB sticks)
    (
        _big,
        _f32,
        _rm,
        _hs(tuple(_big), 8, _HS),
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 1024, 512), 8, _HS)},
    ),
]
_mid = [1, 1, 512, 256]
DIRECT_ROWS += [
    # s5 / s6: RM bf16 HS on 1 / 2 cores, W x2 -> same cores (local, few shard cores: gather vs spread crossover)
    (
        _mid,
        _bf,
        _rm,
        _hs(tuple(_mid), 1, _HS),
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 512, 512), 1, _HS)},
    ),
    (
        _mid,
        _bf,
        _rm,
        _hs(tuple(_mid), 2, _HS),
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 512, 512), 2, _HS)},
    ),
]
DIRECT_ROWS += [
    # s7: RM bf16 DRAM-interleaved x, W x2 -> HS8 out (1 MB: gather today by GATHER_MIN_BYTES; DRAM sources)
    (
        _big,
        _bf,
        _rm,
        ttnn.DRAM_MEMORY_CONFIG,
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 1024, 512), 8, _HS)},
    ),
    # s8: RM bf16 DRAM-interleaved x [1,1,128,256], W x2 -> HS8 out (128 KB: spread today by GATHER_BALANCE)
    (
        [1, 1, 128, 256],
        _bf,
        _rm,
        ttnn.DRAM_MEMORY_CONFIG,
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 1, 2]), "memory_config": _hs((1, 1, 128, 512), 8, _HS)},
    ),
]
DIRECT_CASE_IDS = DIRECT_CASE_IDS + ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]
IMPL = os.environ.get("BENCH_IMPL", "gen")
if IMPL not in ("gen", "stock"):
    raise BenchSetupError(f"bench_cases.py: BENCH_IMPL={IMPL!r} must be gen or stock")


def _direct_selected():
    wanted = [item.strip() for item in os.environ.get("BENCH_CASES", "").split(",") if item.strip()]
    wanted = [item for item in wanted if item in DIRECT_CASE_IDS]
    if not wanted:
        return [pytest.param("none", id="none", marks=pytest.mark.skip(reason="BENCH_CASES names no direct case r<i>"))]
    return [pytest.param(item, id=item) for item in wanted]


@pytest.mark.parametrize("case_id", _direct_selected())
def test_bench_direct(case_id, device):
    from tracy import signpost

    shape, dtype, layout, placement, tile, kwargs = DIRECT_ROWS[DIRECT_CASE_IDS.index(case_id)]
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    x = torch.rand(shape, dtype=torch.bfloat16)
    upload = {"dtype": dtype, "layout": layout, "device": device}
    if placement is not None:
        upload["memory_config"] = placement
    if tile is not None:
        upload["tile"] = tile
    xt = ttnn.from_torch(x, **upload)
    if IMPL == "gen":
        op = getattr(importlib.import_module("ttnn.operations.gen_repeat"), "gen_repeat")
        # BENCH_KNOBS="NAME=int,..." sets knob constants of the op's descriptor module in this process only
        # (an experiment, never the op): every knob is in the op's program cache key.
        descriptor = importlib.import_module("ttnn.operations.gen_repeat.gen_repeat_program_descriptor")
        if os.environ.get("BENCH_KERNEL_DIR"):
            descriptor.KERNEL_DIR = Path(os.environ["BENCH_KERNEL_DIR"]).resolve()
            print(f"BENCH_KNOB KERNEL_DIR={descriptor.KERNEL_DIR}", flush=True)
        for item in filter(None, os.environ.get("BENCH_KNOBS", "").split(",")):
            name, value = item.split("=")
            if not hasattr(descriptor, name):
                raise BenchSetupError(f"bench_cases.py: BENCH_KNOBS names {name!r}, not a constant of the descriptor")
            old = getattr(descriptor, name)
            setattr(descriptor, name, int(value) if old is None else type(old)(int(value)))
            print(f"BENCH_KNOB {name}={getattr(descriptor, name)!r} (op default {old!r})", flush=True)
    else:
        op = ttnn.repeat
    print(
        f"\nBENCH_CASE case={case_id} impl={IMPL} shape={shape} dtype={dtype} layout={layout} "
        f"in={'interleaved DRAM' if placement is None else placement.memory_layout} tile={tile} "
        f"reps={list(kwargs['repeat_dims'])} out={kwargs.get('memory_config', 'default')}",
        flush=True,
    )
    first, before, after = _launch(lambda: op(xt, **kwargs), device)
    per_launch = None if None in (before, after) else after - before
    signpost(f"BENCH_BEGIN_{case_id}_{IMPL}")
    for _ in range(2, LAUNCHES + 1):
        result, _, _ = _launch(lambda: op(xt, **kwargs), device)
        _release(result, [xt, first])
    signpost(f"BENCH_END_{case_id}_{IMPL}")
    print(
        f"BENCH_LAUNCHES case={case_id} impl={IMPL} launches={LAUNCHES} measured={LAUNCHES - 1} "
        f"programs_per_launch={per_launch}",
        flush=True,
    )
    if IMPL == "stock" and tile is not None:
        print(f"BENCH_NOTE case={case_id} stock on a non-default tile: no value check", flush=True)
        return
    expected = x.repeat(*list(kwargs["repeat_dims"])).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    got = ttnn.to_torch(first)
    assert list(got.shape) == list(expected.shape), f"shape {list(got.shape)} != {list(expected.shape)}"
    assert torch.equal(got.to(expected.dtype), expected), "output differs from torch x.repeat"
    print(f"BENCH_OK case={case_id} impl={IMPL} bit-exact against torch x.repeat (launch 1)", flush=True)
