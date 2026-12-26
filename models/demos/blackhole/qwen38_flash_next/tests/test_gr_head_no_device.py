# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contract of ``gr_head`` (the GR read as one program with one in-kernel round): the per-rank descriptors
with every device call replaced by a recorder, against the kernels' argument layouts."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_head, gr_read, halfprog
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(TP_SIZE != 4, reason="gr_head runs at TP=4")

GRID = (11, 10)
KERNELS = Path(gr_head.__file__).parent / "kernels"


def _noc(x, y):
    return (x + 1, y + 2)


class _Tensor:
    _next = 0x1000

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.padded_shape = self.shape[:-2] + (fp.TILE, self.shape[-1]) if self.shape[-2] <= fp.TILE else self.shape
        self.dtype, self.layout = dtype, ttnn.TILE_LAYOUT
        _Tensor._next += 0x1000
        self._address = _Tensor._next

    def buffer_address(self):
        return self._address

    def device(self):
        return _MESH


_MESH = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=GRID[0], y=GRID[1]))


@pytest.fixture
def built(monkeypatch):
    def kernel(source, cores, ct, rt, *args, **kwargs):
        return SimpleNamespace(
            source=source,
            cores=frozenset(cores),
            ct=[int(a) for a in ct],
            rt={(c.x, c.y): [int(a) for a in v] for c, v in rt},
        )

    noc = {(x, y): _noc(x, y) for x in range(GRID[0]) for y in range(GRID[1])}
    monkeypatch.setattr(gr_read, "_core_set", lambda cores: frozenset((c.x, c.y) for c in cores))
    monkeypatch.setattr(gr_head, "_crs", lambda cores: frozenset(tuple(c) for c in cores))
    monkeypatch.setattr(gr_read, "noc_map", lambda mesh: noc)
    monkeypatch.setattr(fp, "_kernel", lambda source, cores, ct, rt, *a, **k: kernel(source, cores, ct, rt))
    monkeypatch.setattr(fp, "compute_kernel", lambda source, cores, ct, rt=(), *a, **k: kernel(source, cores, ct, rt))
    monkeypatch.setattr(fp, "accessor_args", lambda tensor: [0xACC])
    monkeypatch.setattr(
        fp,
        "cb_descriptor",
        lambda index, dtype, page, pages, cores: SimpleNamespace(index=index, page=page, pages=pages, cores=cores),
    )
    monkeypatch.setattr(fp, "semaphore_descriptor", lambda id, cores, initial=0: SimpleNamespace(id=id, cores=cores))
    monkeypatch.setattr(
        fp, "program_descriptor", lambda k, cbs=(), semaphores=(): SimpleNamespace(semaphores=semaphores)
    )

    def mesh_program(
        group, fixed, cbs, semaphores, *, exchange_core=None, exchange_kernels=None, link=0, exchanges=None
    ):
        return {
            rank: SimpleNamespace(
                kernels=list(fixed) + exchange_kernels(rank, [0xB0], [0xF0]), sems=semaphores, cbs=cbs
            )
            for rank in range(4)
        }

    monkeypatch.setattr(halfprog, "mesh_program", mesh_program)
    group = SimpleNamespace(devices=4, code=0, defines=lambda: [("HALFPROG_FABRIC", "1")])
    res = SimpleNamespace(group=group, round=SimpleNamespace(args=lambda: [0x5000, 4 * gr_head.SLOT, 0xA000]))
    residual = _Tensor((1, 4, 1, 640), ttnn.bfloat16)
    gamma = _Tensor((1, 4, 32, 640), ttnn.float32)
    down = _Tensor((1, 1, 2560, 384), ttnn.bfloat8_b)
    up = _Tensor((1, 1, 384, 2560), ttnn.bfloat8_b)
    block = _Tensor((1, 1, 1, 640), ttnn.bfloat16)
    injection = _Tensor((1, 1, 1, 4), ttnn.bfloat16)
    return gr_head.program(residual, gamma, down, up, block, injection, res), SimpleNamespace(
        block=block, injection=injection
    )


def _arg(source, name):
    return int(re.search(rf"constexpr uint32_t {name} = (\d+);", (KERNELS / source).read_text()).group(1))


LEADS = [(x, 2) for x in range(4)]
DOWN = [(x, y) for x in range(6) for y in range(2)]
GATES = [(x, y) for x in range(5) for y in range(3, 7)]
XCHG = gr_head.EXCHANGE_CORE


def _one(kernels, source, core=None):
    found = [k for k in kernels if k.source == source and (core is None or core in k.cores)]
    assert len(found) >= 1, source
    return found


def test_roles_cbs_and_semaphores_are_disjoint_per_core(built):
    mesh_program, _ = built
    assert sorted(mesh_program) == [0, 1, 2, 3]
    prog = mesh_program[2]
    cores = set().union(*(k.cores for k in prog.kernels))
    assert cores == set(LEADS + DOWN + GATES + [XCHG])
    for attr, key in (("cbs", "index"), ("sems", "id")):
        seen = set()
        for d in getattr(prog, attr):
            for core in d.cores:
                assert (core, getattr(d, key)) not in seen, (attr, core, getattr(d, key))
                seen.add((core, getattr(d, key)))
    shared = {
        d.index: d.cores
        for d in prog.cbs
        if d.index in (gr_head.S_U_IN0, gr_head.S_STAGING, gr_head.S_GATHERED) and set(d.cores) & set(LEADS)
    }
    assert shared[gr_head.S_U_IN0] == frozenset(LEADS + DOWN)
    assert shared[gr_head.S_STAGING] == frozenset(LEADS + DOWN + [XCHG])
    assert shared[gr_head.S_GATHERED] == frozenset(LEADS + [XCHG])


def test_exchange_and_producers_agree(built):
    mesh_program, _ = built
    for rank, prog in mesh_program.items():
        xchg = [k for k in prog.kernels if k.source == gr_head.KERNELS["gr_xchg"]]
        assert len(xchg) == 2
        for k in xchg:
            assert k.ct == (
                [4, 0, gr_head.SLOT, 2, gr_head.X_STAGED, 16, gr_head.X_PACKED, gr_head.X_READY, 4]
                + [gr_head.L_GATHERED, gr_head.S_STAGING, gr_head.S_GATHERED]
            )
            args = k.rt[XCHG]
            assert args[:4] == [rank, 0x5000, 4 * gr_head.SLOT, 0xA000]
            assert args[4:9] == [*_noc(*LEADS[0]), *_noc(*LEADS[-1]), 4] and args[9] in (0xB0, 0xF0)
        assert gr_head.SLOT % gr_head.PACKETS == 0 and (gr_head.SLOT // gr_head.PACKETS) % 16 == 0
    prog = mesh_program[0]
    # 12 down helpers ship their four partial pieces each; four leads their stats piece: 16 staged increments
    down_writer = _one(prog.kernels, gr_head.KERNELS["piece_writer"])[0]
    assert down_writer.ct == [gr_head.D_INTERM, 4, 64, 1024, gr_head.S_STAGING, gr_head.X_STAGED]
    offsets = sorted(down_writer.rt[c][2] for c in DOWN)
    assert offsets == [gr_head.PARTIALS_OFFSET + w * 4 * gr_head.PIECE for w in range(12)]
    assert gr_head.PARTIALS_OFFSET + 12 * 4 * gr_head.PIECE == gr_head.SLOT


def test_lead_kernels_match_their_sources(built):
    mesh_program, out = built
    prog = mesh_program[1]
    reader = _one(prog.kernels, gr_head.KERNELS["lead_reader"])[0]
    assert len(reader.ct) == 18 + 2
    assert reader.ct[11:18] == [20, 4, 4, 3, gr_head.SLOT, gr_head.PIECE, gr_head.PARTIALS_OFFSET]
    for c, core in enumerate(LEADS):
        assert reader.rt[core][2] == c * 20 and reader.rt[core][5] == c
    writers = _one(prog.kernels, gr_head.KERNELS["lead_writer"])
    assert len(writers) == 4
    base = _arg("lead_writer.cpp", "accessor_base")
    first_gate = _arg("lead_writer.cpp", "gates_first_arg")
    gate_noc = [v for g in GATES for v in _noc(*g)]
    for w in writers:
        (core,) = w.cores
        c = LEADS.index(core)
        assert len(w.ct) == base + 2
        assert w.ct[10] == (gr_head.L_INJ if c == gr_head.INJECT_LEAD else gr_read.NONE_CB)
        args = w.rt[core]
        assert len(args) == first_gate + 2 * 20 and args[first_gate:] == gate_noc
        assert args[3] == c * 20 and args[16] == c * 3
        assert args[16 + 9] == (1 if c == gr_head.INJECT_LEAD else 0)
    computes = _one(prog.kernels, gr_head.KERNELS["lead_compute"])
    assert sorted((list(k.cores)[0], k.ct[4]) for k in computes) == sorted(
        (core, gr_head.INJECT_LOCAL if c == gr_head.INJECT_LEAD else 3) for c, core in enumerate(LEADS)
    )
    assert all(len(k.ct) == 25 for k in computes)


def test_gate_helpers_stream_late_and_run_hifi2_layout(built):
    mesh_program, _ = built
    prog = mesh_program[3]
    reader = [
        k for k in prog.kernels if k.source.endswith("gr_recip_last/kernels/mcast_reader2.cpp") and (0, 3) in k.cores
    ]
    assert len(reader) == 1 and reader[0].ct[12] == 1
    assert reader[0].ct[:8] == (
        [gr_head.S_GATE_LR, 12, 4, gr_head.G_LR_LANDED, gr_head.S_GATE_NORM, 4, 4] + [gr_head.G_NORM_LANDED]
    )
    gate = [k for k in prog.kernels if k.source == gr_read.GATE]
    assert len(gate) == 1 and gate[0].ct[10] == 12 and gate[0].ct[2] == gr_head.S_GATE_LR


def test_registry_entry_is_opt_in():
    entry = fused.kernel(gr_head.NAME)
    assert not entry.default_on and entry.tolerance == fused.COMPONENT


FUSED = Path(fp.__file__).parent


def _named_in(source: str) -> set[str]:
    return set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', (FUSED / source).read_text()))


@pytest.mark.parametrize("role", ["off", "down", "gate"])
def test_gdn_core_worker_named_args_cover_the_kernels(role):
    named = gr_head.worker_named(role, flag_sem=10, staged_sem=11)
    for kind, source in (
        ("reader", "gdn_core/kernels/w2_reader.cpp"),
        ("compute", "gdn_core/kernels/w2_compute.cpp"),
        ("writer", "gdn_core/kernels/w2_writer.cpp"),
    ):
        missing = _named_in(source) - set(named[kind])
        assert not missing, (kind, missing)
    if role != "off":
        assert named["reader"]["gr_role"] == named["compute"]["gr_role"] == named["writer"]["gr_role"]


def test_xchg_named_args_cover_the_kernel():
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in

    needed = _named_in("gdn_in/kernels/xchg.cpp")
    assert not needed - set(gdn_in.NO_PROJ), needed - set(gdn_in.NO_PROJ)
    on = {"proj_semaphore": 4, "proj_count": 48, "proj_ready_semaphore": 5, **gr_head.xchg_named(11, 10)}
    assert not needed - set(on)
    assert set(gr_head.xchg_named(11, 10)) == set(gdn_in.GR_OFF)


def test_gdn_core_gr_regions_fit():
    assert gr_head.STG_BYTES % 64 == 0 and gr_head.CAST_BYTES % 32 == 0
    assert gr_head.STG_LN == gr_head.STG_U + 4 * 20 * 64 and gr_head.STG_BLOCK + 20 * 64 == gr_head.STG_BYTES
    assert gr_head.CAST_LN + 12 * 64 + 4 * 20 * 64 == gr_head.CAST_BYTES
    assert gr_head.worker_runtime("down", 11, SimpleNamespace(buffer_address=lambda: 7), 100, 200)[1][2] == (
        gr_head.PARTIALS_OFFSET + 11 * 4 * gr_head.PIECE
    )
    assert gr_head.PARTIALS_OFFSET + 12 * 4 * gr_head.PIECE == gr_head.SLOT
