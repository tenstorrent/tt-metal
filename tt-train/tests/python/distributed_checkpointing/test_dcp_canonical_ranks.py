# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free: ``ranks=`` of ``assign_canonical``, ``assign_canonical_stream`` and ``ttml.formats.hf.load`` through the
real ``current_group``, for a group of some ranks of a context while the other ranks take no part.

Threads play the ranks of one context. A fake world hands out communicators whose making is a collective of their
members, as MPI's is, and a rank left out of ``ranks=`` runs no thread at all, so an exchange that needed it (a
duplicate of the whole context, an all-gather over it) breaks a barrier instead of passing. The model and its devices
are stubbed per thread; each rank holds parameters ``a`` and ``b`` on a mesh of its own."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing import _canonical, _coordinator, _ranks
from ttml.distributed_checkpointing._errors import CheckpointError
from ttml.distributed_checkpointing._state_dict import LOGICAL_DTYPES, LiveTensor

TIMEOUT = 10.0  # seconds a member waits for the others before the exchange counts as a hang
A = np.arange(8, dtype=np.float32).reshape(4, 2)
B = -np.arange(8, dtype=np.float32).reshape(4, 2)
ENTRY_POINTS = ["assign_canonical", "assign_canonical_stream", "hf.load"]

_tl = threading.local()  # one rank's view: its context rank, world, transports and stubbed model


class _Comm:
    """One communicator over ``members`` (context ranks), each member numbered by its position."""

    def __init__(self, members):
        self.members = tuple(members)
        self.values = [None] * len(self.members)
        self.barrier = threading.Barrier(len(self.members))
        self.made = threading.Barrier(len(self.members))  # making it is a collective of its members
        self.boxes = {(s, d): [] for s in range(len(self.members)) for d in range(len(self.members))}
        self.cv = threading.Condition()

    def join(self, ctx_rank):
        self.made.wait(timeout=TIMEOUT)
        comm, pos = self, self.members.index(ctx_rank)

        class View:
            def rank(self):
                return pos

            def size(self):
                return len(comm.members)

            def all_gather_int(self, value):
                comm.values[pos] = int(value)
                comm.barrier.wait(timeout=TIMEOUT)
                out = list(comm.values)
                comm.barrier.wait(timeout=TIMEOUT)
                return out

            def send(self, data, dest):
                with comm.cv:
                    comm.boxes[(pos, dest)].append(bytes(data))
                    comm.cv.notify_all()

            def recv(self, size, source):
                with comm.cv:
                    if not comm.cv.wait_for(lambda: comm.boxes[(source, pos)], timeout=TIMEOUT):
                        raise RuntimeError("recv timed out")
                    return comm.boxes[(source, pos)].pop(0)

        return View()


class _World:
    """This rank's handle on the context: what ``DistributedContext.get_current_world()`` gives DCP."""

    def __init__(self, registry, ctx_rank):
        self.registry, self.rank = registry, ctx_rank

    def supports_tagged_sub_context(self):
        return True

    def duplicate(self):
        return self.registry.comm(("dup",), tuple(range(self.registry.size)), self.rank, "duplicate")

    def create_sub_context(self, members, tag=None):
        return self.registry.comm(("sub", tuple(members), tag), tuple(members), self.rank, "sub", tag)


class _Registry:
    def __init__(self, size):
        self.size, self.lock, self.comms, self.log = size, threading.Lock(), {}, []

    def comm(self, key, members, ctx_rank, *what):
        with self.lock:
            self.log.append((ctx_rank, *what, *([key[1]] if what[0] == "sub" else [])))
            comm = self.comms.setdefault(key, _Comm(members))
        return comm.join(ctx_rank)


class _ThreadTransports(dict):
    """``_coordinator._TRANSPORTS`` is per process; here every thread is a process."""

    def _d(self):
        if not hasattr(_tl, "transports"):
            _tl.transports = {}
        return _tl.transports

    def __contains__(self, key):
        return key in self._d()

    def __getitem__(self, key):
        return self._d()[key]

    def __setitem__(self, key, value):
        self._d()[key] = value

    def get(self, key, default=None):
        return self._d().get(key, default)

    def clear(self):
        self._d().clear()


def _live(names, shape=(1, 1, 4, 2)):
    out = []
    for name in names:
        label = dcp.Label.normalized([dcp.Placement.replicate()] * 2, [1, 1], [(0, 0)], rank=len(shape))
        info = dcp.TensorInfo(
            key=f"model/{name}",
            role="param",
            dtype="F32",
            layout="TILE",
            label=label,
            local_shape=shape,
            transform=dcp.Identity(),
            tp_split=(1,) * len(shape),
            live_keys=(f"model/{name}",),
        )
        out.append(LiveTensor(key=f"model/{name}", tensor=None, info=info, fused_name=False))
    return out


@pytest.fixture
def threaded_context(monkeypatch):
    """``run(size, callers, call, fail_on=None)`` runs ``call()`` on the context ranks in ``callers``, each a thread;
    the other ranks of the context never call. Returns (results, errors, communicator log, ranks that hung)."""
    monkeypatch.setattr(_ranks, "context_rank_and_size", lambda: (_tl.rank, _tl.size))
    monkeypatch.setattr(_canonical, "context_rank_and_size", lambda: (_tl.rank, _tl.size))
    monkeypatch.setattr(_coordinator, "this_world_rank", lambda: _tl.rank)
    monkeypatch.setattr(_coordinator, "current_world", lambda: _tl.world)
    monkeypatch.setattr(_coordinator, "_TRANSPORTS", _ThreadTransports())
    monkeypatch.setattr(_coordinator, "_FATAL", None)

    def place(live, shards, _device, _local):
        name = live.key[len("model/") :]
        if name == _tl.fail_on:
            raise RuntimeError(f"device write of {name} failed")
        _tl.placed[name] = next(iter(shards.values())).view(LOGICAL_DTYPES[live.info.dtype]).reshape(A.shape).copy()

    def names(_model, include_buffers=False):
        primary = tuple(lt.key[len("model/") :] for lt in _tl.live)
        return primary, dcp.alias_map(
            [(lt.key, lt.info.live_keys, lt.key[len("model/") :]) for lt in _tl.live], "model/"
        )

    monkeypatch.setattr(_canonical, "reshard_fsdp_modules", lambda _model: [])
    monkeypatch.setattr(_canonical, "collect_model", lambda _model: _tl.live)
    monkeypatch.setattr(_canonical, "collect_model_names", names)
    monkeypatch.setattr(_canonical, "mesh_holding", lambda: (_tl.rank, 1, 1))  # a mesh of its own: a whole mesh
    monkeypatch.setattr(_canonical, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_canonical, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(_canonical, "_place", place)
    monkeypatch.setattr(_canonical, "check_label_unchanged", lambda live, when: None)

    def run(size, callers, call, fail_on=None):
        _coordinator._FATAL = None
        registry = _Registry(size)
        results, errors = {}, {}

        def go(rank):
            _tl.rank, _tl.size, _tl.world, _tl.transports = rank, size, _World(registry, rank), {}
            _tl.live, _tl.placed, _tl.fail_on = _live(["a", "b"]), {}, fail_on.get(rank) if fail_on else None
            try:
                results[rank] = call()
            except BaseException as err:  # noqa: BLE001
                errors[rank] = err
            results[("placed", rank)] = dict(_tl.placed)

        threads = [threading.Thread(target=go, args=(r,), daemon=True) for r in callers]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=4 * TIMEOUT)
        hung = [r for r, t in zip(callers, threads) if t.is_alive()]
        return results, errors, sorted(registry.log), hung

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
        from ttml.formats.hf import HfSpec, load
        from ttml.formats.hf._spec import WeightRule

        spec = HfSpec(rules=(WeightRule.one_to_one("a", "a", (4, 2)), WeightRule.one_to_one("b", "b", (4, 2))))
        return load(object(), tmp_path, spec=spec, ranks=ranks)

    return run


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_pair_of_three_ranks_assigns_while_the_third_takes_no_part(threaded_context, call, entry):
    """Ranks 1 and 2 of a context of three list themselves; rank 0 never calls. They make one communicator between
    them, under DCP's tag, and nothing that needs rank 0 (a duplicate of the context, say) is attempted."""
    results, errors, log, hung = threaded_context(3, [1, 2], lambda: call(entry, [1, 2]))
    assert not hung and not errors, (hung, {r: repr(e) for r, e in errors.items()})
    assert log == [(1, "sub", "ttml.dcp", (1, 2)), (2, "sub", "ttml.dcp", (1, 2))], log
    for rank in (1, 2):
        placed = results[("placed", rank)]
        assert sorted(placed) == ["a", "b"], placed
        np.testing.assert_array_equal(placed["a"], A)
        np.testing.assert_array_equal(placed["b"], B)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_write_failing_on_one_member_of_the_pair_ends_both(threaded_context, call, entry):
    """The second member (position 1, context rank 2) fails writing ``b`` after placing ``a``: both members raise,
    with the failing rank named by its position in ``ranks=`` and the model said to be partly updated."""
    _, errors, _, hung = threaded_context(3, [1, 2], lambda: call(entry, [1, 2]), fail_on={2: "b"})
    assert not hung and set(errors) == {1, 2}, (hung, {r: repr(e) for r, e in errors.items()})
    for err in errors.values():
        assert isinstance(err, CheckpointError), repr(err)
        assert "failed on rank(s) [1] of 2 (ranks numbered by position in ranks=[1, 2])" in str(err), str(err)
        assert "after 1 of 2" in str(err), str(err)
