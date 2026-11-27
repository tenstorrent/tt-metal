# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from tests.plugins import precompile
from tests.ttnn.utils_for_testing import assert_with_pcc


def _dry(function, *args):
    ttnn._ttnn.device.BeginDryRun()
    try:
        return function(*args)
    finally:
        ttnn._ttnn.device.EndDryRun()


def test_dry_run_then_real_run(device):
    """An op launched in a dry run sends nothing to the device; the same op launched for real afterwards, on the same
    device, runs and gives the right result."""
    torch_input = torch.rand(1, 1, 64, 64)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    dry_output = _dry(ttnn.exp, tt_input)
    assert dry_output.shape == tt_input.shape

    assert_with_pcc(torch.exp(torch_input), ttnn.to_torch(ttnn.exp(tt_input)), 0.999)


def test_dry_run_queues_kernel_builds(device):
    """An op launched in a dry run has its kernel builds listed, and nothing is built until the queue is finished.
    Finishing it accounts for every listed build without the op being launched for real: built by the queue, or
    found built where an earlier run, or the dry pass of this run, built the kernel."""
    tt_input = ttnn.from_torch(torch.rand(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    # Forget which kernels this process has built already, so the builds are not skipped as known.
    ttnn.device.ClearKernelCache()
    ttnn._ttnn.device.FinishQueuedBuilds(drop_queued=False)
    before = ttnn._ttnn.device.QueuedBuildsReport()
    assert before["listed"] == 0

    _dry(ttnn.log, tt_input)

    listed = ttnn._ttnn.device.QueuedBuildsReport()["listed"]
    assert listed > 0
    ttnn._ttnn.device.FinishQueuedBuilds(drop_queued=False)
    after = ttnn._ttnn.device.QueuedBuildsReport()
    assert after["listed"] == 0
    assert (after["built"] + after["present"]) - (before["built"] + before["present"]) == listed
    assert (after["failed"], after["dropped"]) == (before["failed"], before["dropped"])


def test_auto_is_off_in_a_run_that_stops_at_a_failure(monkeypatch):
    """With -x or --maxfail the plugin decides off by itself and says why; PRECOMPILE=on still forces it on."""

    def session(maxfail):
        return SimpleNamespace(items=[], config=SimpleNamespace(option=SimpleNamespace(maxfail=maxfail)))

    monkeypatch.setattr(precompile, "_MODE", "auto")
    on, why = precompile._decide(session(1))
    assert not on and "--maxfail" in why
    assert "--maxfail" not in precompile._decide(session(0))[1]
    monkeypatch.setattr(precompile, "_MODE", "on")
    assert precompile._decide(session(1))[0]


def test_settings_a_body_left_changed_are_put_back(monkeypatch):
    """What a dry body that ended early left changed in the process is found and set back to what it was."""
    monkeypatch.setitem(precompile._STATE, "left_changed", [])
    monkeypatch.delenv("PRECOMPILE_TEST_VARIABLE", raising=False)
    unchanged = precompile._settings(ttnn)
    precompile._put_back(ttnn, unchanged, "nothing")
    assert precompile._STATE["left_changed"] == []

    was = os.environ.get("TT_LOGGER_LEVEL"), ttnn.graph.is_python_stack_trace_enabled(), torch.get_default_dtype()
    os.environ["TT_LOGGER_LEVEL"] = "Debug"
    os.environ["PRECOMPILE_TEST_VARIABLE"] = "1"
    (ttnn.graph.disable_python_stack_traces if was[1] else ttnn.graph.enable_python_stack_traces)()
    torch.set_default_dtype(torch.float64)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    precompile._put_back(ttnn, unchanged, "this test")

    assert (
        os.environ.get("TT_LOGGER_LEVEL"),
        ttnn.graph.is_python_stack_trace_enabled(),
        torch.get_default_dtype(),
    ) == was
    assert "PRECOMPILE_TEST_VARIABLE" not in os.environ and not ttnn.graph.is_graph_capture_active()
    noted = " ".join(precompile._STATE["left_changed"])
    for name in (
        "TT_LOGGER_LEVEL",
        "PRECOMPILE_TEST_VARIABLE",
        "python stack traces",
        "default dtype",
        "capture active",
    ):
        assert name in noted


def test_a_module_imported_during_the_dry_pass_gets_the_real_functions_back(monkeypatch):
    """The dry pass puts stand-ins in place of some functions in every loaded module (random data, shared checks).
    A module that is first imported while it runs takes its names from namespaces that hold stand-ins then. After
    the dry pass that module has the real functions, and a reference nothing can find behaves as the real one."""
    import sys
    import types

    real_rand, rng = torch.rand, torch.get_rng_state()
    monkeypatch.setitem(precompile._STATE, "dry", True)
    stand_ins = precompile._stand_ins()
    replaced = precompile._rebind(stand_ins)
    late = types.ModuleType("precompile_test_module_imported_late")
    try:
        # What a module imported now does: a name imported from torch, and a class body that keeps it.
        exec("from torch import rand\nclass Data:\n    make = rand\n", late.__dict__)
        sys.modules[late.__name__] = late
        kept = late.rand  # as a closure or a default argument would keep it
        assert kept is not real_rand
        assert kept(2, 3).shape == (2, 3)

        precompile._STATE["dry"] = False
        assert precompile._restore(replaced, stand_ins) == 2
        assert torch.rand is real_rand
        assert late.rand is real_rand
        assert vars(late.Data)["make"] is real_rand
        torch.manual_seed(7)
        from_kept = kept(5)
        torch.manual_seed(7)
        assert torch.equal(from_kept, real_rand(5))
        assert torch.equal(
            kept(5, generator=torch.Generator().manual_seed(3)),
            real_rand(5, generator=torch.Generator().manual_seed(3)),
        )
    finally:
        precompile._restore(replaced, stand_ins)
        sys.modules.pop(late.__name__, None)
        torch.set_rng_state(rng)


def test_memory_is_given_back_after_the_dry_pass():
    """Freed memory that the C library kept for the process is returned to the system."""
    blocks = [b"x" * 8192 for _ in range(30000)]  # about 240 MB on the C heap
    kept = blocks[::100]  # what stays alive keeps the heap from shrinking by itself
    del blocks
    before, after = precompile._release_memory()
    assert after < before - 100


def test_marked_read_back_ends_a_dry_body_where_it_is_compared(device):
    """Experiment (PRECOMPILE_DRY_DATA=1): data a dry body read back from the device can be moved and sent back to the
    device; the first comparison on it ends the body, a comparison on other data does not."""
    tt_input = ttnn.from_torch(torch.ones(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    undo, in_body = precompile._mark_read_backs(ttnn), precompile._STATE["in_body"]
    precompile._STATE["in_body"] = True
    try:
        read = ttnn.to_torch(tt_input)
        moved = (read.reshape(-1) * 2).float()
        ttnn.from_torch(moved.reshape(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        assert torch.allclose(torch.ones(4), torch.ones(4))
        for look in (lambda: torch.allclose(moved, torch.ones(1024)), lambda: bool(read.sum() > 0), read.max().item):
            with pytest.raises(precompile._BodyStop):
                look()
    finally:
        precompile._STATE["in_body"] = in_body
        undo()
    assert type(read) is torch.Tensor
