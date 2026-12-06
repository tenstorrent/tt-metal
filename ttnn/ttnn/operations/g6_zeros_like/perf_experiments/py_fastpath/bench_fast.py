"""bench_cases.py - the case bench of the g6_zeros_like campaign, round r01 (plain ASCII).

Made from the meta skill's template (bench_cases.template.py beside this file) and EXTENDED in two ways:
  1. BENCH_IMPL=g6|stock|both (default both): the same case is run through g6_zeros_like and through stock
     ttnn.zeros_like (public call, timed as a black box) in one process, stock first, each block between
     tracy signposts B_<case>_<impl> / E_<case>_<impl>. This is what the group-6 A/B harness does.
  2. FORMS: call forms that are not LOOSE_CASES entries of the suite (the forms where g6 loses on host time,
     and the guard forms), built directly like the R7 A/B test (tests/ttnn/unit_tests/operations/
     g6_zeros_like/test_g6_zeros_like_perf.py::HOST_WRITTEN_FORMS). Their check: every output byte is 0 and
     g6's output equals stock's in shape, padded shape, dtype, layout and memory config; into an
     optional_tensor the returned tensor is that tensor.
  The LOOSE_CASES entries (L0, L1, L2) still run through the suite's runner and its reference check.

Per case and impl, one line each (grep '^BENCH_'):
  BENCH_LAUNCHES  BENCH_LAUNCHES launches, a device synchronize after each; programs_per_launch (0 = the call
                  launched no device program); op ids of the first and last program
  BENCH_HOST      host wall time per call, two clocks, medians over BENCH_HOST_REPS repetitions:
                    pipelined_us   = 11 calls back to back, one synchronize at the end, / 11 (the A/B harness's clock)
                    call_to_done_us = one call + synchronize (the R7 A/B test's clock)
                  Default on in a plain run and OFF under the profiler (BENCH_HOST=1 forces it): profiled host
                  times are inflated and the extra launches would mix with the counted ones.
  BENCH_OK        the check passed

Run from the tt-metal root (pipeline form):
  device time:  BENCH_CASES=<case> scripts/run_safe_pytest.sh --profile generated/meta/g6_zeros_like/bench/bench_cases.py::test_bench
                then python3 generated/meta/g6_zeros_like/bench/bench_read.py <the PROFILER CSV path it prints>
  host time:    BENCH_CASES=<case> scripts/run_safe_pytest.sh generated/meta/g6_zeros_like/bench/bench_cases.py::test_bench
                then grep '^BENCH_' on the output
Environment: BENCH_CASES (comma list; default all), BENCH_IMPL, BENCH_LAUNCHES (12), BENCH_HOST, BENCH_HOST_REPS (7),
BENCH_TIMEOUT (3000).
"""

from __future__ import annotations

import importlib
import os
import random
import statistics
import time
import zlib

import pytest
import ttnn

OP = "g6_zeros_like"
RUNNER = "run_" + OP
OP_CALLABLE = OP

# Suite LOOSE_CASES entries: campaign case id -> index.
CASES = {
    "L0": 0,  # Qwen 2243/2245: fp32 TILE (1,12,128,128) DRAM interleaved, new output (perf-flagged)
    "L1": 1,  # Qwen 2247: same, into a NaN-filled optional_tensor
    "L2": 2,  # Qwen 2242: bfloat8_b TILE (5,1,32,256) DRAM interleaved
}


def _hs8(shape):
    return ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.HEIGHT
    )


# Forms outside LOOSE_CASES: id -> (shape, input dtype, layout, memory config (callable or value), kwargs, optional?)
_FORM_BASE = {
    # LOSSES (stock fills these on the host, no device program; g6 launches one program)
    "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),  # Qwen 2244/2246
    "u16": ((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {"dtype": ttnn.uint16}),
    "bf4b": ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {"dtype": ttnn.bfloat4_b}),
    # GUARDS (g6 already faster than stock on host time)
    "rm_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
    "hs_l1_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, _hs8, {}),
}
FORMS = {}
for _name, _form in _FORM_BASE.items():
    FORMS[_name] = _form + (False,)
    FORMS[_name + "_opt"] = _form + (True,)


class BenchSetupError(RuntimeError):
    pass


def _load(name):
    try:
        return importlib.import_module(name)
    except Exception as err:
        raise BenchSetupError(
            f"bench_cases.py: cannot import {name} ({type(err).__name__}: {err}); run from the tt-metal root"
        ) from err


def _number(name, default, lowest):
    text = os.environ.get(name, str(default))
    if not text.isdigit() or int(text) < lowest:
        raise BenchSetupError(f"bench_cases.py: {name}={text!r} must be a whole number of at least {lowest}")
    return int(text)


LAUNCHES = _number("BENCH_LAUNCHES", 12, 1)
TIMEOUT_S = _number("BENCH_TIMEOUT", 3000, 1)
HOST_REPS = _number("BENCH_HOST_REPS", 7, 1)
_PROFILING = os.environ.get("TT_METAL_DEVICE_PROFILER", "") not in ("", "0")
HOST = os.environ.get("BENCH_HOST", "0" if _PROFILING else "1") == "1"
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "py_fastpath_fast", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast.py")
)
FAST = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(FAST)
IMPLS = [i.strip() for i in os.environ.get("BENCH_IMPL", "baseline,v1_addr,v2_mesh,v3_raw").split(",") if i.strip()]
for _i in IMPLS:
    if _i != "stock" and _i not in FAST.VARIANTS:
        raise BenchSetupError(f"bench_fast.py: BENCH_IMPL names {_i!r}; known: stock, {list(FAST.VARIANTS)}")

SPEC = _load(f"eval.golden_tests.{OP}.feature_spec")
HELPERS = _load(f"eval.golden_tests.{OP}.helpers")
OP_PACKAGE = _load(f"ttnn.operations.{OP}")
HARNESS = _load("eval.golden_harness")
# The raw op, not the suite's observed() wrapper (it tags the call and opens a metrics window: host time).
G6 = OP_PACKAGE.g6_zeros_like
IMPL_FN = {"stock": ttnn.zeros_like, **FAST.VARIANTS}

try:
    from tracy import signpost as _signpost
except Exception:  # not under tracy

    def _signpost(*_a, **_k):
        pass


def _selected_cases():
    loose = list(SPEC.LOOSE_CASES)
    rows = HARNESS.parametrize_loose_cases(
        loose,
        OP_PACKAGE.INPUT_TAGGERS,
        OP_PACKAGE.SUPPORTED,
        OP_PACKAGE.EXCLUSIONS,
        getattr(SPEC, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    known = list(CASES) + list(FORMS)
    wanted = [item.strip() for item in os.environ.get("BENCH_CASES", "").split(",") if item.strip()]
    unknown = [item for item in wanted if item not in known]
    if unknown:
        raise BenchSetupError(f"bench_cases.py: BENCH_CASES names {unknown}; the case ids are {known}")
    selected = []
    for case_id in wanted or known:
        if case_id in CASES:
            inputs, axes, extras = rows[CASES[case_id]].values
            selected.append(pytest.param(case_id, inputs, axes, extras, id=case_id))
        else:
            selected.append(pytest.param(case_id, None, None, None, id=case_id))
    return selected


def _op_id():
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


def _address(tensor):
    try:
        return tensor.buffer_address() if tensor.is_allocated() else None
    except Exception:
        return None


def _release(result, protected):
    """Free a repeated launch's result, never an input: an optional_tensor call returns the optional_tensor,
    possibly as another Python object over the same buffer (stock does), so buffers are compared too."""
    kept_addresses = {_address(other) for other in protected} - {None}
    for tensor in _tensors(result):
        if any(tensor is other for other in protected) or _address(tensor) in kept_addresses:
            continue
        ttnn.deallocate(tensor)


def _launch(dispatch, device):
    before = _op_id()
    result = dispatch()
    ttnn.synchronize_device(device)
    return result, before, _op_id()


def _host_times(fn, device):
    for _ in range(3):
        fn()
    ttnn.synchronize_device(device)
    pipelined, to_done = [], []
    for _ in range(HOST_REPS):
        t0 = time.perf_counter()
        for _ in range(11):
            out = fn()
        ttnn.synchronize_device(device)
        pipelined.append((time.perf_counter() - t0) / 11 * 1e6)
        del out
        for _ in range(11):
            t0 = time.perf_counter()
            out = fn()
            ttnn.synchronize_device(device)
            to_done.append((time.perf_counter() - t0) * 1e6)
        del out
    return statistics.median(pipelined), statistics.median(to_done)


def _bench_call(case_id, impl, fn, args, kwargs, device):
    """Launch 1 (kept for the check), launches 2..N with a synchronize after each, then the host clocks."""
    given = _tensors(args) + _tensors(kwargs)
    _signpost(f"B_{case_id}_{impl}")
    kept, first_op, after = _launch(lambda: fn(*args, **kwargs), device)
    per_launch = None if None in (first_op, after) else after - first_op
    for number in range(2, LAUNCHES + 1):
        try:
            result, _, after = _launch(lambda: fn(*args, **kwargs), device)
            _release(result, given + _tensors(kept))
        except Exception as err:
            pytest.fail(
                f"launch {number} of {LAUNCHES} failed after launch 1 ran: {type(err).__name__}: {err}", pytrace=False
            )
    _signpost(f"E_{case_id}_{impl}")
    last_op = None if after is None else after - 1
    print(
        f"BENCH_LAUNCHES case={case_id} impl={impl} launches={LAUNCHES} programs_per_launch={per_launch} "
        f"first_op={first_op} last_op={last_op}",
        flush=True,
    )
    if HOST:
        pipelined, to_done = _host_times(lambda: fn(*args, **kwargs), device)
        print(
            f"BENCH_HOST case={case_id} impl={impl} pipelined_us={pipelined:.1f} call_to_done_us={to_done:.1f} "
            f"reps={HOST_REPS}x11",
            flush=True,
        )
    return kept


def _run_form(case_id, device):
    import torch

    shape, dtype, layout, mem, kwargs, with_optional = FORMS[case_id]
    mem = mem(shape) if callable(mem) else mem
    x = ttnn.from_torch(torch.ones(shape), dtype=dtype, layout=layout, device=device, memory_config=mem)
    out_dtype = kwargs.get("dtype", dtype)
    print(
        f"BENCH_CASE case={case_id} form shape={shape} in_dtype={dtype} out_dtype={out_dtype} layout={layout} "
        f"mem={mem.memory_layout}/{mem.buffer_type} optional_tensor={with_optional}",
        flush=True,
    )
    outs = {}
    for impl in IMPLS:
        target = (
            ttnn.from_torch(torch.ones(shape), dtype=out_dtype, layout=layout, device=device, memory_config=mem)
            if with_optional
            else None
        )
        call_kwargs = dict(kwargs)
        if target is not None:
            call_kwargs["optional_tensor"] = target
        out = _bench_call(case_id, impl, IMPL_FN[impl], (x,), call_kwargs, device)
        if target is not None and out.buffer_address() != target.buffer_address():
            pytest.fail(f"{impl}: the result is not the optional_tensor", pytrace=False)
        values = ttnn.to_torch(out)
        if values.shape != torch.Size(shape) or bool((values != 0).any()):
            pytest.fail(f"{impl}: output is not all zeros of shape {shape}", pytrace=False)
        outs[impl] = out
    ref_name = "baseline" if "baseline" in outs else ("stock" if "stock" in outs else None)
    for impl, a in outs.items():
        if ref_name is None or impl == ref_name:
            continue
        b = outs[ref_name]
        for name in ("shape", "padded_shape", "dtype", "layout"):
            if getattr(a, name) != getattr(b, name):
                pytest.fail(f"{impl} {name} {getattr(a, name)} != {ref_name} {getattr(b, name)}", pytrace=False)
        if a.memory_config() != b.memory_config():
            pytest.fail(f"{impl} memory_config {a.memory_config()} != {ref_name} {b.memory_config()}", pytrace=False)
        if a.spec != b.spec:
            pytest.fail(f"{impl} spec != {ref_name} spec", pytrace=False)
        if impl != "stock" and ref_name != "stock" and str(a.tensor_topology()) != str(b.tensor_topology()):
            pytest.fail(f"{impl} topology {a.tensor_topology()} != {ref_name} {b.tensor_topology()}", pytrace=False)


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(TIMEOUT_S)]


@pytest.mark.parametrize("case_id,inputs,axes,extras", _selected_cases())
def test_bench(case_id, inputs, axes, extras, device, monkeypatch):
    import torch

    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    random.seed(seed)
    try:
        grid = device.compute_with_storage_grid_size()
        print(
            f"\nBENCH_DEVICE arch={device.arch()} worker_grid={grid.x}x{grid.y} impls={IMPLS} host={HOST}", flush=True
        )
    except Exception as err:
        print(f"\nBENCH_DEVICE unknown ({type(err).__name__}: {err})", flush=True)

    if case_id in FORMS:
        _run_form(case_id, device)
        print(f"BENCH_OK case={case_id} all-zero bytes; g6 attributes equal stock's", flush=True)
        return

    shown_axes = " ".join(f"{key}={axes[key]}" for key in sorted(axes))
    print(f"BENCH_CASE case={case_id} loose_index={CASES[case_id]} inputs={inputs} axes: {shown_axes}", flush=True)
    for impl in IMPLS:
        calls = []

        def repeated(*args, _impl=impl, **kwargs):
            calls.append(1)
            return _bench_call(case_id, _impl, IMPL_FN[_impl], args, kwargs, device)

        monkeypatch.setattr(HELPERS, OP_CALLABLE, repeated)
        getattr(HELPERS, RUNNER)(inputs, device=device, extras=extras, **axes)
        if not calls:
            pytest.fail(f"{RUNNER} never called helpers.{OP_CALLABLE}", pytrace=False)
    print(f"BENCH_OK case={case_id} the suite's check passed on launch 1 of {IMPLS}", flush=True)
