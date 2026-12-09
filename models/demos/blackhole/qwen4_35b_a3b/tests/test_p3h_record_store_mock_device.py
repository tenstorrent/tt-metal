# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P3h-4b: ``DeviceRecordStore`` on the MOCK device: the real ``ttnn.copy`` / ``ttnn.zeros_like`` / ``ttnn.deallocate`` calls of ``prepare`` / ``snapshot`` / ``restore`` pass the op validation for the carries' real dtypes and
layouts (the GDN state fp32 TILE [1,8,128,128], the conv history bf16 ROW_MAJOR [1,3,2048], the PLE window bf16 [1,4,9,2048] in either layout), and ``prepare`` leaves the program cache FLAT for everything a request
does afterwards (the copy / fill programs compile at prepare, not under the first request after a trace capture).  No kernel EXECUTES on a mock device: the byte-level round trip is the CPU test's (torch twins) and the ttsim
rung's.  Run through ``p1/run_mock_built.sh`` with TB = this tree (the built tree's runtime: stock-op JIT needs matching headers)."""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.gdn_prefill import Carry
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.records import DeviceRecordStore

DRAM = ttnn.DRAM_MEMORY_CONFIG


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, shape, dtype, layout):
    return ttnn.from_torch(torch.zeros(*shape), dtype=dtype, layout=layout, device=mesh, memory_config=DRAM)


def backend(mesh, ple_layout):
    """One view: two GDN layers + a QSA layer (no carry) + the PLE window, the shapes ``gdn_prefill.new_carry`` / ``ple.zero_state`` allocate."""
    carries = [
        Carry(
            up(mesh, (1, 8, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT),
            up(mesh, (1, 3, 2048), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        )
        for _ in range(2)
    ] + [None]
    return SimpleNamespace(
        states=[SimpleNamespace(carries=carries, ple_carry=up(mesh, (1, 4, 9, 2048), ttnn.bfloat16, ple_layout))]
    )


@pytest.mark.parametrize("ple_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_prepare_snapshot_restore_validate_and_leave_the_program_cache_flat(mesh, ple_layout):
    be = backend(mesh, ple_layout)
    store = DeviceRecordStore(be, 3)
    mesh.enable_program_cache()
    store.prepare()
    n0 = mesh.num_program_cache_entries()
    assert n0 > 0  # the cache counts
    for slot in (1, 2, 0, 1):  # every request after this: other slots, same shapes
        store.snapshot(None, slot)
        store.restore(None, slot)
    assert mesh.num_program_cache_entries() == n0
    w = be.states[0].ple_carry
    assert (
        tuple(w.shape) == (1, 4, 9, 2048) and w.dtype == ttnn.bfloat16 and w.layout == ple_layout
    )  # the window a restore hands over is the shape the next chunk consumes
    s = be.states[0].carries[0]
    assert (
        tuple(s.state.shape) == (1, 8, 128, 128)
        and s.state.dtype == ttnn.float32
        and tuple(s.history.shape) == (1, 3, 2048)
    )  # restored IN PLACE: same tensors, same shapes
