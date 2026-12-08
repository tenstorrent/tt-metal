# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tt/comb_defer.py: the switch, idle-core choice, the host wrapper (io order, one job per host) and flush."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD


class FakeMesh:
    def compute_with_storage_grid_size(self):
        return ttnn.CoreCoord(4, 3)


def _prog(cores):
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    k = ttnn.KernelDescriptor(
        kernel_source="x.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=[],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[],
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


@pytest.fixture
def md(monkeypatch):
    CD._PENDING.clear()
    yield FakeMesh()
    CD._PENDING.clear()


def test_enabled(monkeypatch):
    monkeypatch.delenv("DSV41_MHC_COMB_DEFER", raising=False)
    assert not CD.enabled(4)
    monkeypatch.setenv("DSV41_MHC_COMB_DEFER", "1")
    assert CD.enabled(4) and CD.enabled(12) and not CD.enabled(16)
    monkeypatch.setenv("DSV41_MHC_COMB_DEFER_MAX", "16")
    assert CD.enabled(16) and not CD.enabled(24)


def test_used_and_free(md):
    used = CD._used(_prog([(3, 0), (3, 1), (0, 2)]))
    assert used == {(3, 0), (3, 1), (0, 2)}
    got = [(c.x, c.y) for c in CD._free(md, used, 3)]
    assert len(got) == 3 and not set(got) & used
    assert all(x not in (0, 3) for x, _ in got)  # columns the host uses come last
    allc = CD._free(md, used, 9)  # every idle core of the 4 x 3 grid
    assert len({(c.x, c.y) for c in allc}) == 9 and not {(c.x, c.y) for c in allc} & used


def test_host_without_job(md):
    io = ["a", "b", "out"]
    build = lambda cores: "prog"
    io2, b2 = CD.host(md, io, build)
    assert io2 is io and b2 is build


def test_host_takes_job_once(md, monkeypatch):
    seen = []
    monkeypatch.setattr(CD, "attach", lambda m, prog, job: seen.append((prog, job)) or ("merged", prog))
    job = CD.Job("skin", "comb", [(0, 0, 4)], 4, 20, 0, None)
    CD._PENDING[id(md)] = job
    io2, b2 = CD.host(md, ["a", "out"], lambda cores: f"prog{cores}")
    assert io2 == ["a", "skin", "comb", "out"]
    assert CD.pending(md) is None
    assert b2(1) == ("merged", "prog1") and b2(2) == ("merged", "prog2")  # one attach per class build
    assert [j for _, j in seen] == [job, job]
    io3, b3 = CD.host(md, ["a", "out"], lambda cores: "p")
    assert io3 == ["a", "out"] and b3(0) == "p"


def test_post_flushes_older_job_and_flush(md, monkeypatch):
    ran = []
    monkeypatch.setattr(CD, "guest", lambda job, cores: ("guest", job.skin, len(cores)))
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: ran.append((tuple(io), prog)))
    j1 = CD.Job("s1", "c1", [(0, 0, 4), (1, 4, 2)], 4, 20, 0, None)
    j2 = CD.Job("s2", "c2", [(0, 0, 4)], 4, 20, 0, None)
    CD.post(md, j1)
    assert ran == []
    CD.post(md, j2)  # j1 was never hosted: it runs alone first
    assert ran == [(("s1", "c1"), ("guest", "s1", 2))]
    CD.flush(md)
    assert ran[-1] == (("s2", "c2"), ("guest", "s2", 1)) and CD.pending(md) is None
    CD.flush(md)
    assert len(ran) == 2
