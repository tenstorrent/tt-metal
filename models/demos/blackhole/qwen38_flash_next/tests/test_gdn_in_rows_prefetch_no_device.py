# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_in_rows on gdn_core's in-proj strips (QWEN38_GDN_IN_ROWS_PREFETCH=1): the program's workers are exactly
gdn_core's in-proj workers (the cells its prefetch fills), and every other cell of the grid is the exchange core or a
filler, once each (the exchange waits for ncores - 1 ready arrivals); the GR read in front carries the prefetch."""

import inspect
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import gr as gr_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in, gr_recip_last, halfprog


class _Grid:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _FakeMesh:
    def __init__(self, gx, gy, origins):
        self._grid, self._origins = _Grid(gx, gy), origins

    def compute_with_storage_grid_size(self):
        return self._grid

    def dram_grid_size(self):
        return _Grid(len(self._origins), 1)

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coordinate):
        return [_Grid(x, y) for x, y in self._origins]


# a GR read's footprint as gr_recip_last.merged_cells lays it out (front workers, norm cores, transports, gate cores)
def _gr_cells(gx):
    cells = {(x, y) for x in range(6) for y in range(2)} | {(6 + b, 1) for b in range(4)} | {(gx - 1, 0), (gx - 1, 1)}
    return cells | {(x, y) for x in range(5) for y in range(2, 6)} | {(x, 6) for x in range(4)}


GRIDS = {
    "11x10": (11, 10, [(0, 0), (10, 2), (0, 3), (10, 5), (0, 6), (10, 7), (0, 8), (10, 9)]),
    "12x10": (12, 10, [(0, 0), (11, 2), (0, 3), (11, 5), (0, 6), (11, 7), (0, 8), (11, 9)]),
}


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_rows_program_takes_gdn_cores_in_proj_strips_and_covers_every_cell_once(grid):
    gx, gy, origins = GRIDS[grid]
    mesh = _FakeMesh(gx, gy, origins)
    source = halfprog.Placement(mesh, 3, roles={"xchg": 1, "rs": 1}, strip_out=2, avoid=tuple(sorted(_gr_cells(gx))))
    core = SimpleNamespace(placement=source, in_wpb=3, in_workers=list(source.workers))
    pl = gdn_in._core_strips(mesh, core)
    workers = [c for c, _, _ in pl.workers]
    xchg = pl.role_cores["xchg"]
    assert pl.workers == core.in_workers and not pl.out_workers
    assert len(xchg) == 1 and xchg[0] not in workers
    every = workers + xchg + list(pl.fillers)
    assert len(every) == len(set(every)) == gx * gy == pl.ncores
    assert not set(workers) & _gr_cells(gx)
    # 3 readers per bank, 6 columns each in 2 chunks of the matmul's 3
    assert gdn_in.BANK_TILES // core.in_wpb == 6 and (gdn_in.BANK_TILES // core.in_wpb) % gdn_in.NC == 0


def test_rows_program_refuses_strips_other_than_gdn_cores(expect_error):
    gx, gy, origins = GRIDS["11x10"]
    mesh = _FakeMesh(gx, gy, origins)
    source = halfprog.Placement(mesh, 3, roles={"xchg": 1, "rs": 1}, strip_out=2, avoid=tuple(sorted(_gr_cells(gx))))
    core = SimpleNamespace(placement=source, in_wpb=3, in_workers=list(reversed(source.workers)))
    with expect_error(RuntimeError, match="differ from gdn_core"):
        gdn_in._core_strips(mesh, core)


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_wide_strips_take_six_readers_per_bank_beside_the_gr_read(grid, monkeypatch):
    gx, gy, origins = GRIDS[grid]
    mesh = _FakeMesh(gx, gy, origins)
    monkeypatch.setattr(gr_recip_last, "merged_cells", lambda _: _gr_cells(gx))
    monkeypatch.setattr(gdn_in.ttnn, "create_global_semaphore", lambda *args: object())
    wide = gdn_in.WideStrips(mesh)
    pl = wide.rows_placement
    workers = [c for c, _, _ in pl.workers]
    assert len(workers) == 8 * gdn_in.WORKERS_PER_BANK and not pl.out_workers and len(wide.tags) == 3
    assert not set(workers) & _gr_cells(gx) and wide.xchg not in workers
    every = workers + [wide.xchg] + list(pl.fillers)
    assert len(every) == len(set(every)) == gx * gy
    assert wide.in_per == 3 and wide.in_w_pages == gdn_in.K_TILES * 3 and 2 <= wide.in_read_depth <= 8


def test_the_verify_gdn_read_carries_the_rows_prefetch():
    layer = inspect.getsource(mtp_v2._forward_layer_verify)
    assert "layer.attention.verify_prefetch(layer_verify.attention)" in layer
    assert "selectors is None" in layer and "prefetch=prefetch" in layer
    assert "fused.gdn_in.rows_prefetch(self, rows_state)" in inspect.getsource(gdn_module.Qwen38TTNNGDN.verify_prefetch)
    read_rows = inspect.getsource(gr_module.Qwen38TTNNGatedResidual.read_rows)
    assert "prefetch=prefetch, valid_rows=valid_rows" in read_rows
    program = inspect.getsource(gdn_in._worker_parts)
    assert 'res.core.tag_defines("CONSUME")' in program and "gdn_core.expected_sequence(weight)" in program
