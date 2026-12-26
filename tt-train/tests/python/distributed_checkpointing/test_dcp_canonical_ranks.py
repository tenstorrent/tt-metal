# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free: ``ranks=`` of ``assign_canonical``, ``assign_canonical_stream`` and ``ttml.formats.hf.load`` through the
real ``current_group``, for a group of some ranks of a context while the other ranks take no part.

Threads play the ranks of one context (``thread_ranks.FakeWorld``): its communicators are made by their members only,
as MPI's are, and a rank left out of ``ranks=`` runs no thread at all, so an exchange that needed it (a duplicate of
the whole context, an all-gather over it) breaks instead of passing. The model and its devices are stubbed per thread;
each rank holds parameters ``a`` and ``b`` on a mesh of its own."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import ttnn
from dcp_test_helpers import stub_canonical_model
from safetensors.numpy import save_file
from thread_ranks import FakeWorld

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing import _canonical, _coordinator
from ttml.distributed_checkpointing._errors import CheckpointError
from ttml.distributed_checkpointing._state_dict import LOGICAL_DTYPES
from ttml.formats import WeightRule
from ttml.formats.hf import HfSpec, load

TIMEOUT = 10.0  # seconds a member waits for the others before the exchange counts as a hang
A = np.arange(8, dtype=np.float32).reshape(4, 2)
B = -np.arange(8, dtype=np.float32).reshape(4, 2)
ENTRY_POINTS = ["assign_canonical", "assign_canonical_stream", "hf.load"]

_tl = threading.local()  # one rank's view: its context rank, world, transports and what it placed


class _ThreadTransports(dict):
    """``_coordinator._TRANSPORTS`` is per process; here every thread is a process."""

    def __contains__(self, key):
        return key in _tl.transports

    def __getitem__(self, key):
        return _tl.transports[key]

    def __setitem__(self, key, value):
        _tl.transports[key] = value


@pytest.fixture
def threaded_context(monkeypatch):
    """``run(size, callers, call, fail_on=None)`` runs ``call()`` on the context ranks in ``callers``, each a thread;
    the other ranks of the context never call. ``fail_on`` maps a rank to the parameter whose device write fails."""
    for name, value in (  # as dcp_oracle.fake_context, but read per thread
        ("distributed_context_is_initialized", lambda: True),
        ("distributed_context_get_size", lambda: _tl.size),
        ("distributed_context_get_rank", lambda: _tl.rank),
        ("distributed_context_world_rank", lambda: _tl.rank),
    ):
        monkeypatch.setattr(ttnn, name, value, raising=False)
    monkeypatch.setattr(_coordinator, "current_world", lambda: _tl.world)
    monkeypatch.setattr(_coordinator, "_TRANSPORTS", _ThreadTransports())

    def place(live, shards, _device, _local):
        name = live.key[len("model/") :]
        if name == _tl.fail_on:
            raise RuntimeError(f"device write of {name} failed")
        _tl.placed[name] = next(iter(shards.values())).view(LOGICAL_DTYPES[live.info.dtype]).reshape(A.shape).copy()

    stub_canonical_model(
        monkeypatch, {"a": (1, 1, 4, 2), "b": (1, 1, 4, 2)}, mesh_shape=(1, 1), has_hf_spec=False, place_fn=place
    )
    monkeypatch.setattr(_canonical, "mesh_holding", lambda: (_tl.rank, 1, 1))  # a mesh of its own: a whole mesh

    def run(size, callers, call, fail_on=None):
        world = FakeWorld(size, TIMEOUT)
        errors, placed = {}, {}

        def go(rank):
            _tl.rank, _tl.size, _tl.world, _tl.transports = rank, size, world.view(rank), {}
            _tl.placed, _tl.fail_on = {}, (fail_on or {}).get(rank)
            try:
                call()
            except BaseException as err:  # noqa: BLE001
                errors[rank] = err
            placed[rank] = dict(_tl.placed)

        threads = [threading.Thread(target=go, args=(r,), daemon=True) for r in callers]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=4 * TIMEOUT)
        hung = [r for r, t in zip(callers, threads) if t.is_alive()]
        return SimpleNamespace(errors=errors, placed=placed, log=sorted(world.log), hung=hung)

    return run


@pytest.fixture
def call(tmp_path):
    """``call(entry, ranks)``: one entry point assigning ``a`` and ``b``; hf.load reads them from a safetensors file."""
    save_file({"a": A, "b": B}, str(tmp_path / "model.safetensors"))

    def run(entry, ranks):
        if entry == "assign_canonical":
            return dcp.assign_canonical(object(), {"a": A, "b": B}, ranks=ranks)
        if entry == "assign_canonical_stream":
            return dcp.assign_canonical_stream(
                object(),
                lambda _s: dcp.CanonicalAssignPlan(target_names=("a", "b"), stream=lambda: iter([("a", A), ("b", B)])),
                ranks=ranks,
            )
        spec = HfSpec(rules=(WeightRule.one_to_one("a", "a", (4, 2)), WeightRule.one_to_one("b", "b", (4, 2))))
        return load(object(), tmp_path, spec=spec, ranks=ranks)

    return run


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_pair_of_three_ranks_assigns_while_the_third_takes_no_part(threaded_context, call, entry):
    """Ranks 1 and 2 of a context of three list themselves; rank 0 never calls. They make one communicator between
    them, under DCP's tag, and nothing that needs rank 0 (a duplicate of the context, say) is attempted."""
    out = threaded_context(3, [1, 2], lambda: call(entry, [1, 2]))
    assert not out.hung and not out.errors, (out.hung, {r: repr(e) for r, e in out.errors.items()})
    assert out.log == [(1, ("sub", (1, 2), "ttml.dcp")), (2, ("sub", (1, 2), "ttml.dcp"))], out.log
    for rank in (1, 2):
        assert sorted(out.placed[rank]) == ["a", "b"], out.placed[rank]
        np.testing.assert_array_equal(out.placed[rank]["a"], A)
        np.testing.assert_array_equal(out.placed[rank]["b"], B)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_write_failing_on_one_member_of_the_pair_ends_both(threaded_context, call, entry):
    """The second member (position 1, context rank 2) fails writing ``b`` after placing ``a``: both members raise,
    naming the failing rank by its position in ``ranks=``, each saying how far it got, and the other member's note
    saying, by position, how far that member got."""
    done = "loaded" if entry == "hf.load" else "updated"
    out = threaded_context(3, [1, 2], lambda: call(entry, [1, 2]), fail_on={2: "b"})
    assert not out.hung and set(out.errors) == {1, 2}, (out.hung, {r: repr(e) for r, e in out.errors.items()})
    for err in out.errors.values():
        message = str(err)
        assert isinstance(err, CheckpointError), repr(err)
        assert "failed on rank(s) [1] of 2 (ranks numbered by position in ranks=[1, 2])" in message, message
        assert f"after 1 of 2 parameters were {done}" in message, message
        assert f"rank 0 had {done} 2 of 2 parameters, so the model is partly {done}" in message, message
    assert sorted(out.placed[1]) == ["a", "b"] and sorted(out.placed[2]) == ["a"], out.placed
