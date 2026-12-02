# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""measure_determinism / assert_deterministic on one chip, with steps whose behaviour is known: a pure op, an op that
increments a caller's buffer in place (negative control), two outputs of which only the second varies, a returned
caller buffer, and an output whose memory config changes after the first run."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure import determinism
from models.demos.deepseek_v3_d_p.tests.measure.determinism import (
    Determinism,
    Mismatch,
    assert_deterministic,
    measure_determinism,
)

pytestmark = pytest.mark.use_module_device({"l1_small_size": 24576})

_COMPARISONS = ("eager runs", "replays", "traced vs eager")


def _tile(device, value):
    return ttnn.from_torch(value, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def _dram_allocated(device):
    return ttnn.get_memory_view(device, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank


def test_result_lines():
    result = Determinism("op", (Mismatch("eager runs", "out", (0, 3), "chip 0: 1/4 elements differ", (11, 25)),))
    assert not result.ok
    # the DIDT runner (tests/didt/runner/checks.py) parses "<comparison> differ on chips [..] (device ids [..])"
    assert result.failures == (
        "op: eager runs differ on chips [0, 3] (device ids [11, 25]) in out: chip 0: 1/4 elements differ",
    )
    no_ids = Determinism("op", (Mismatch("replays", "out", (0,), "chip 0: 1/4 elements differ"),))
    assert no_ids.failures == ("op: replays differ on chips [0] in out: chip 0: 1/4 elements differ",)
    metadata = Determinism("op", (Mismatch("eager runs", "out", (), "run 1 has dtype X, run 0 Y"),))
    assert metadata.failures == ("op: eager runs differ in out: run 1 has dtype X, run 0 Y",)
    assert Determinism("op", ()).ok and Determinism("op", ()).failures == ()


def test_deterministic_op_passes_and_frees(device):
    x = _tile(device, torch.randn(64, 64))
    assert measure_determinism(device, lambda: ttnn.add(x, x), name="add") == Determinism("add", ())
    # The first call also compiles programs, whose binaries stay in DRAM; a second call must leave nothing allocated
    # (no output, snapshot or marker kept alive past the call).
    before = _dram_allocated(device)
    assert measure_determinism(device, lambda: ttnn.add(x, x), name="add").ok
    assert _dram_allocated(device) == before, "measure_determinism kept device memory after returning"
    assert_deterministic(device, lambda: [ttnn.add(x, x), ttnn.multiply(x, x)], name="add and multiply")


def _l1_allocated(device):
    return ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank


def test_l1_output_is_snapshotted_in_dram(device):
    x = _tile(device, torch.randn(64, 64))
    baseline = _l1_allocated(device)
    one_output = ttnn.add(x, x, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_bytes = _l1_allocated(device) - baseline
    del one_output
    l1_during = []

    def step():  # records L1 use at every call, including the captured one, after the replay snapshots exist
        out = ttnn.add(x, x, memory_config=ttnn.L1_MEMORY_CONFIG)
        l1_during.append(_l1_allocated(device) - baseline)
        return out

    assert measure_determinism(device, step, name="add in L1").ok
    # at most this run's and the previous run's outputs and the trace's: 21 snapshots in L1 would show
    assert max(l1_during) <= 3 * output_bytes, f"L1 grew by {max(l1_during)} B, one output is {output_bytes} B"
    assert _l1_allocated(device) == baseline


def test_an_exception_from_the_step_propagates_and_frees(device, expect_error):
    x = _tile(device, torch.randn(64, 64))
    assert measure_determinism(device, lambda: ttnn.add(x, x), name="add").ok  # compiles
    dram, l1 = _dram_allocated(device), _l1_allocated(device)
    calls = []

    def step():
        calls.append(None)
        if len(calls) == 4:
            raise RuntimeError("step failed on run 3")
        return ttnn.add(x, x)

    with expect_error(RuntimeError, "step failed on run 3"):
        measure_determinism(device, step, name="raises")
    assert (_dram_allocated(device), _l1_allocated(device)) == (dram, l1)


def test_in_place_increment_fails_every_comparison(device):
    acc, one = _tile(device, torch.zeros(32, 32)), _tile(device, torch.ones(32, 32))

    def step():  # a fresh copy of a buffer that grows every call
        ttnn.add(acc, one, output_tensor=acc)
        return ttnn.clone(acc)

    result = measure_determinism(device, step, name="increment", outputs=["out"])
    ids = tuple(device.get_device_ids())
    assert [(m.comparison, m.output, m.chips, m.device_ids) for m in result.mismatches] == [
        (c, "out", (0,), ids) for c in _COMPARISONS
    ]
    eager, replays, traced = result.failures  # the last eager run and the last replay are 9 increments ahead
    assert eager == (
        f"increment: eager runs differ on chips [0] (device ids {list(ids)}) in out: "
        "chip 0: 1024/1024 elements differ in run 9, max |diff| 9.0e+00"
    )
    assert replays.endswith("1024/1024 elements differ in replay 9, max |diff| 9.0e+00")
    assert "1024/1024 elements differ, max |diff|" in traced


def test_only_the_second_output_varies(device):
    x = _tile(device, torch.randn(32, 32))
    acc, one = _tile(device, torch.zeros(32, 32)), _tile(device, torch.ones(32, 32))

    def step():
        ttnn.add(acc, one, output_tensor=acc)
        return [ttnn.add(x, x), ttnn.clone(acc)]

    result = measure_determinism(device, step, name="pair", outputs=["a", "b"])
    assert {m.output for m in result.mismatches} == {"b"}
    assert len(result.mismatches) == 3
    assert all("elements differ" in m.detail for m in result.mismatches)


def test_returned_caller_buffer_is_compared_and_kept(device):
    x = _tile(device, torch.randn(32, 32))
    cache, one = _tile(device, torch.zeros(32, 32)), _tile(device, torch.ones(32, 32))

    def same():  # writes the caller's buffer with the same value every call, returns that very object
        ttnn.add(x, x, output_tensor=cache)
        return [ttnn.multiply(x, x), cache]

    assert_deterministic(device, same, name="same", outputs=["out", "cache"])
    assert cache.is_allocated()

    def growing():  # the caller's buffer drifts: a fresh-output-only check would miss it
        ttnn.add(cache, one, output_tensor=cache)
        return [ttnn.multiply(x, x), cache]

    result = measure_determinism(device, growing, name="growing", outputs=["out", "cache"])
    assert {m.output for m in result.mismatches} == {"cache"}
    assert {m.comparison for m in result.mismatches} == set(_COMPARISONS)
    assert cache.is_allocated()
    assert ttnn.to_torch(cache).float().abs().max() > 0


def _moving_step(device, eager_calls):
    """A step whose output moves from DRAM to L1 after `eager_calls` calls."""
    x = _tile(device, torch.randn(32, 32))
    calls = []

    def step():
        calls.append(None)
        memory = ttnn.DRAM_MEMORY_CONFIG if len(calls) <= eager_calls else ttnn.L1_MEMORY_CONFIG
        return ttnn.add(x, x, memory_config=memory)

    return step


def test_metadata_change_is_a_mismatch(device):
    result = measure_determinism(device, _moving_step(device, 1), name="moves", outputs=["sum"])
    # reported once, at the first run that changed; the output is not compared again
    assert [(m.comparison, m.output, m.chips) for m in result.mismatches] == [("eager runs", "sum", ())]
    assert result.failures[0].startswith("moves: eager runs differ in sum: run 1 has memory config ")


def test_output_count_change_is_a_mismatch_and_stops_the_comparisons(device):
    x = _tile(device, torch.randn(32, 32))
    calls = []

    def step():  # one output on run 0, two on every later call (the trace included)
        calls.append(None)
        return ttnn.add(x, x) if len(calls) == 1 else [ttnn.add(x, x), ttnn.multiply(x, x)]

    result = measure_determinism(device, step, name="grows", outputs=["sum"])
    assert [(m.comparison, m.output, m.chips, m.detail) for m in result.mismatches] == [
        ("eager runs", "outputs", (), "run 1 returned 2 tensors, run 0 1"),
        ("traced vs eager", "outputs", (), "the trace returned 2 tensors, run 0 1"),
    ]  # no value comparison of the trace: its outputs cannot be matched to run 0's
    assert len(calls) == 2 + 2  # run 0, run 1 (then the eager runs stop), TracedStep's compile run and capture


def test_metadata_change_under_trace_is_a_mismatch(device):
    result = measure_determinism(device, _moving_step(device, determinism._RUNS), name="moves", outputs=["sum"])
    assert [(m.comparison, m.output, m.chips) for m in result.mismatches] == [("traced vs eager", "sum", ())]
    assert result.mismatches[0].detail.startswith("the trace has memory config ")


def test_assert_deterministic_raises_with_every_failure(device, expect_error):
    acc, one = _tile(device, torch.zeros(32, 32)), _tile(device, torch.ones(32, 32))

    def step():
        ttnn.add(acc, one, output_tensor=acc)
        return ttnn.clone(acc)

    with expect_error(AssertionError, "increment is not deterministic") as error:
        assert_deterministic(device, step, name="increment", outputs=["out"])
    lines = str(error.value).splitlines()
    assert lines[0] == "increment is not deterministic (10 eager runs, 10 replays):"
    assert [line.split(" on chips")[0] for line in lines[1:]] == [f"increment: {c} differ" for c in _COMPARISONS]


def test_misuse_raises_value_error(device, expect_error):
    x = _tile(device, torch.randn(32, 32))
    with expect_error(ValueError, "outputs names 2 tensors, the step returned 1"):
        measure_determinism(device, lambda: ttnn.add(x, x), name="add", outputs=["a", "b"])
    with expect_error(ValueError, "step returned no tensors"):
        measure_determinism(device, lambda: [], name="nothing")
    calls = []
    with expect_error(ValueError, "eager_runs must be at least 2"):  # before the step runs
        measure_determinism(device, lambda: calls.append(None) or ttnn.add(x, x), name="add", eager_runs=1)
    assert calls == []


def test_eager_runs_sets_the_eager_count_and_memory_stays_flat(device):
    x = _tile(device, torch.randn(32, 32))
    dram_during = []

    def step():  # records DRAM use at every call, after the previous runs' markers were folded
        out = ttnn.add(x, x)
        dram_during.append(_dram_allocated(device))
        return out

    assert measure_determinism(device, step, name="add").ok  # compiles
    dram_during.clear()
    assert measure_determinism(device, step, name="add", eager_runs=12).ok
    assert len(dram_during) == 12 + 2  # 12 eager runs, then TracedStep's compile run and its captured call
    eager = dram_during[2:12]  # from run 2 on: the snapshot, one marker, the previous and this run's outputs
    assert min(eager) == max(eager), f"DRAM grew with the eager runs: {eager}"
