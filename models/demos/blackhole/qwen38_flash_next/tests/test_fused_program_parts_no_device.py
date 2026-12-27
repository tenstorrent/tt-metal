# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``program.collect`` / ``join`` (independent programs as one) and ``gdn_in.lane_columns`` (a projection's split over the
boundary program's workers), without a device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def _program(*cores):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    kernel = fp.reader_kernel(fp.kernel_source("lane_ids", "embed.cpp"), grid, [], [])
    return fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.uint32, 64, 1, grid)])


def test_collected_programs_do_not_run_and_join(monkeypatch):
    ran = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, descriptor: ran.append((io, descriptor)))
    first, second, third = object(), object(), object()
    with fp.collect() as parts:
        assert fp.run_program([first, second], _program((0, 0), (1, 0))) is second
        assert fp.run_program([first, third], _program((2, 3))) is third
    assert not ran and [part.cores for part in parts] == [{(0, 0), (1, 0)}, {(2, 3)}]
    fp.run_together(parts)
    ((io, descriptor),) = ran
    assert io == [first, second, third] and len(descriptor.kernels) == 2 and len(descriptor.cbs) == 2


def test_collect_does_not_nest_and_ends_with_its_block():
    with pytest.raises(ZeroDivisionError):  # allow-pytest.raises: the block's own error
        with fp.collect():
            with pytest.raises(RuntimeError):  # allow-pytest.raises: a second list would take the first one's programs
                with fp.collect():
                    pass
            1 / 0
    with fp.collect() as parts:
        pass
    assert parts == []


def test_programs_that_share_a_core_do_not_join():
    with fp.collect() as parts:
        fp.run_program([object()], _program((0, 0)))
        fp.run_program([object()], _program((0, 1)))
    assert len(fp.join(parts, own=[(5, 5)])[0]) == 2
    for own, joined in (([(0, 1)], parts), ([], [*parts, parts[0]])):
        with pytest.raises(ValueError):  # allow-pytest.raises: two kernels of one kind on a core
            fp.join(joined, own=own)


def _columns(bank: int, tiles: int, ahead: bool):
    memory = SimpleNamespace(shard_spec=SimpleNamespace(shape=[2560, bank * 32]))
    weight = SimpleNamespace(memory_config=lambda: memory, shape=(1, 1, 2560, tiles * 32))
    return gdn_in.lane_columns(weight, SimpleNamespace(workers_per_bank=6), ahead)


@pytest.mark.parametrize("ahead", (True, False))
@pytest.mark.parametrize("bank", (18, 16, 12, 10, 8))
def test_every_column_has_a_worker_and_none_reads_past_its_bank(bank, ahead):
    columns = _columns(bank, 8 * bank, ahead)
    made = [set(range(columns.first(i), columns.first(i) + columns.per)) for i in range(columns.per_bank)]
    assert set().union(*made) == set(range(columns.bank))
    assert columns.per == columns.chunks * columns.nc and columns.nc <= 4 and columns.per_bank <= 6
    if ahead:
        assert all(own - set().union(*made[:i]) for i, own in enumerate(made)), "a worker without a column of its own"
    else:
        assert sum(map(len, made)) == columns.bank


def test_splits_of_the_two_attention_projections():
    """Read ahead, both have the workers and the 240 weight tiles each of the wider one; else a bank's columns are read
    once each."""

    spread = lambda c: (c.per_bank, c.chunks, c.nc)  # noqa: E731
    assert [spread(_columns(18, 130, ahead)) for ahead in (True, False)] == [(6, 1, 3), (6, 1, 3)]
    assert [spread(_columns(16, 120, ahead)) for ahead in (True, False)] == [(6, 1, 3), (4, 1, 4)]
