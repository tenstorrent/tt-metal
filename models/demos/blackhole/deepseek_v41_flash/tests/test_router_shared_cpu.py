# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tt/router_shared.py with a fake gate, a fake SkinnyShared and a fake 4x8 mesh of two harvesting classes: the router cores stay
off every bank core, one merged program per class, and the gate's None falls back to the two programs."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_bank_place_cpu import A, B, FakeMesh
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS


class FakeGate:
    def __init__(self, applies=True):
        self.applies, self.cores = applies, None

    def fused2_s(self):
        return 5

    def fused2_program(self, h, cores, signal=None, outs=None):
        self.cores = [(c.x, c.y) for c in cores]
        self.signals = getattr(self, "signals", []) + [
            (None if signal is None else ([(p.x, p.y) for p in signal[0]], signal[1]), outs)
        ]
        return (ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[]), ["x"], ("w", "i")) if self.applies else None


class FakeSk:
    w01, w2 = "w01", "w2"

    def __init__(self, md):
        self.md, self.built = md, []

    def _program(self, cores, h, MT, out, wait=None):
        self.built.append((tuple((c.x, c.y) for c in cores), MT))
        self.waits = getattr(self, "waits", []) + [wait]
        return ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])


@pytest.fixture
def seen(monkeypatch):
    log = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: log.append((io, prog)))
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **k: "out")
    monkeypatch.setattr(BP, "front_cores", lambda md: [ttnn.CoreCoord(x, y) for x, y in A])
    BP._CHIPS.clear()
    return log


def test_router_cores_avoid_bank_cores():
    rc = {(c.x, c.y) for c in RS.router_cores(5)}
    assert len(rc) == 60 and not rc & (set(A) | set(B))
    assert all(0 <= x < 12 and 0 <= y < 10 for x, y in rc)


@pytest.mark.parametrize("place", ["0", "1"])
def test_merged_per_class(seen, monkeypatch, place):
    monkeypatch.setenv("DSV41_DENSE_PLACE", place)
    md = FakeMesh(lambda r, c: A if c < 3 else B)
    gate, sk = FakeGate(), FakeSk(md)
    part, routs = RS.run(gate, sk, "h", 8)
    assert part == "out" and routs == ("w", "i")
    assert len(seen) == 1 and seen[0][0] == ["x", "w01", "w2", "out"]
    assert sorted(sk.built) == ([(A, 1)] if place == "0" else sorted([(A, 1), (B, 1)]))
    assert isinstance(seen[0][1], ttnn.MeshProgramDescriptor if place == "1" else ttnn.ProgramDescriptor)


def test_two_row_tiles_and_fallback(seen, monkeypatch):
    monkeypatch.setenv("DSV41_DENSE_PLACE", "0")
    md = FakeMesh(lambda r, c: A)
    sk = FakeSk(md)
    RS.run(FakeGate(), sk, "h", 12)
    assert sk.built[-1][1] == 2
    assert RS.run(FakeGate(applies=False), FakeSk(md), "h", 4) is None
    assert RS.run(object(), FakeSk(md), "h", 4) is None


class PhysMesh(FakeMesh):
    def worker_core_from_logical_core(self, c):
        return ttnn.CoreCoord(c.x + 100, c.y + 200)


@pytest.mark.parametrize("place", ["0", "1"])
def test_seq_signals_own_bank_cores(seen, monkeypatch, place):
    monkeypatch.setenv("DSV41_DENSE_PLACE", place)
    monkeypatch.setenv("DSV41_ROUTER_SHARED_SEQ", "1")
    md = PhysMesh(lambda r, c: A if c < 3 else B)
    gate, sk = FakeGate(), FakeSk(md)
    part, routs = RS.run(gate, sk, "h", 8)
    assert routs == ("w", "i") and len(seen) == 1
    assert gate.signals[0] == (None, None)  # the first build allocates the outputs
    builds = gate.signals[1:]
    classes = [A] if place == "0" else [A, B]
    assert sorted(b[0][0] for b in builds) == sorted([[(x + 100, y + 200) for x, y in cl] for cl in classes])
    assert all(b[0][1] == RS.SEQ_SEM and b[1] == ("w", "i") for b in builds)
    assert sk.waits == [(RS.SEQ_SEM, 60)] * len(classes)
