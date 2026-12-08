# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tt/bank_place.py with a fake 4x8 mesh: the stock path, one class, and two harvesting classes."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP

WEST = [(0, 9), (0, 0), (0, 7), (0, 3)]
A = tuple(WEST + [(6, 9), (6, 1), (6, 6), (6, 4)])
B = tuple(WEST + [(7, 9), (7, 1), (7, 6), (7, 4)])


class FakeMesh:
    shape = (4, 8)

    def __init__(self, cls_of):
        self.cls_of = cls_of

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coord):
        cores = self.cls_of(int(coord[0]), int(coord[1]))
        return {b: ttnn.CoreCoord(x, y) for b, (x, y) in enumerate(cores)}


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: seen.append(prog))
    monkeypatch.setattr(BP, "front_cores", lambda md: [ttnn.CoreCoord(x, y) for x, y in A])
    BP._CHIPS.clear()
    return seen


def _builder(log):
    def build(cores):
        log.append(tuple((c.x, c.y) for c in cores))
        return ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])

    return build


def test_off_uses_front_cores(calls, monkeypatch):
    monkeypatch.setenv("DSV41_DENSE_PLACE", "0")
    log = []
    BP.generic_op(FakeMesh(lambda r, c: B), [], _builder(log))
    assert log == [A] and isinstance(calls[0], ttnn.ProgramDescriptor)


def test_one_class_is_spmd(calls, monkeypatch):
    monkeypatch.setenv("DSV41_DENSE_PLACE", "1")
    log = []
    BP.generic_op(FakeMesh(lambda r, c: B), [], _builder(log))
    assert log == [B] and isinstance(calls[0], ttnn.ProgramDescriptor)


def test_two_classes_cover_every_chip_once(calls, monkeypatch):
    monkeypatch.setenv("DSV41_DENSE_PLACE", "1")
    a_chips = {(0, 0), (0, 4), (1, 4), (2, 2), (2, 6), (3, 0), (3, 3), (3, 4), (3, 5), (3, 7)}
    md = FakeMesh(lambda r, c: A if (r, c) in a_chips else B)
    log = []
    BP.generic_op(md, [], _builder(log))
    assert sorted(log) == sorted([A, B])
    groups = dict(BP.classes(md))
    assert set(groups[A]) == a_chips and len(groups[B]) == 32 - len(a_chips)
    runs = [run for _, chips in BP.classes(md) for run in BP._runs(chips)]
    covered = [(r, c) for r, c0, c1 in runs for c in range(c0, c1 + 1)]
    assert sorted(covered) == [(r, c) for r in range(4) for c in range(8)]
    assert isinstance(calls[0], ttnn.MeshProgramDescriptor)


def test_spans_cover_columns_and_list_idle_cores():
    cores = [ttnn.CoreCoord(x, y) for x, y in A]
    rs, idle = BP.spans(cores)
    got = sorted((r.start.x, r.start.y, r.end.x, r.end.y) for r in rs.ranges())
    assert got == [(0, 0, 0, 9), (6, 1, 6, 9)]
    have = {(x, y) for x, y in A}
    assert sorted((c.x, c.y) for c in idle) == sorted(
        [(0, y) for y in range(10) if (0, y) not in have] + [(6, y) for y in range(1, 10) if (6, y) not in have]
    )


def test_rect_switch(monkeypatch):
    monkeypatch.delenv("DSV41_DENSE_RECT", raising=False)
    assert not BP.rect_enabled()
    monkeypatch.setenv("DSV41_DENSE_RECT", "1")
    assert BP.rect_enabled()
