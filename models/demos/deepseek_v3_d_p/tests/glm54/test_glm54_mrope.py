# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 image rotary tables on rotated SP chunks, including TP subshards under replay."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import Image, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import ChunkRotaryTables, ImageGrid, ImagePositions, chunk_tables
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, get_cos_sin_matrix, rope_inv_freq


def _case(start, size, sp, images):
    # Derive expectations from the independent full-prompt CPU model before slicing.
    full = [Image(g.start, g.end, g.height, g.width) for g in images]
    ids, _ = position_ids(max([start + size] + [g.end for g in full]), full)
    rows = torch.tensor(rotated_chunk_positions(start, sp, size // sp)).flatten()
    expected = ids[:, rows]
    current = ImagePositions(
        sum(g.offset for g in images if g.end <= start),
        tuple(g for g in images if g.start < start + size and g.end > start),
    )
    assert torch.equal(current.coordinates(rows).T, expected)
    return current, frequencies(expected)


@pytest.mark.parametrize("start", [0, 96, 5120, 5152, 10240, 1044480])
def test_host_rotated_tables(start):
    images = [ImageGrid(95, 2, 6), ImageGrid(5119, 3, 4), ImageGrid(6250, 10, 9)]
    current, phases = _case(start, 5120, 8, images)
    for table, want in zip(
        chunk_tables(start, 5120, 8, current, rope_inv_freq(glm_5_4_hf_config())), (phases.real, phases.imag)
    ):
        torch.testing.assert_close(table.view(5120, 64).float(), want.repeat_interleave(2, dim=1), rtol=0, atol=0.004)


@pytest.mark.parametrize("start", [0, 5216, 1044480])
def test_fresh_text_matches_original_indexed_tables(start):
    size, sp = 5120, 8
    cfg = glm_5_4_hf_config(start + size)
    physical = torch.tensor(rotated_chunk_positions(start, sp, size // sp)).flatten()
    for table, original in zip(
        chunk_tables(start, size, sp, ImagePositions(), rope_inv_freq(cfg)), get_cos_sin_matrix(cfg)
    ):
        assert torch.equal(table, original[:, :, physical].bfloat16())


@pytest.mark.parametrize(
    "positions",
    [
        ImagePositions(offset=-33),
        ImagePositions(offset=1),
        ImagePositions(offset=-32, grids=(ImageGrid(31, 2, 4),)),
        ImagePositions(grids=(ImageGrid(24, 2, 4),)),
        ImagePositions(grids=(ImageGrid(32, 2, 4), ImageGrid(39, 1, 2))),
    ],
    ids=["negative_text_position", "positive_shift", "negative_image_origin", "completed_grid", "overlap"],
)
def test_invalid_chunk_positions(positions, expect_error):
    with expect_error(ValueError, "Invalid incoming image offset|Overlapping, unordered or out-of-chunk"):
        positions.validate(32, 96)


@pytest.mark.parametrize(
    "slot, start, end, message",
    [
        (2, 0, 64, "Slot outside"),
        (0, None, None, "require host"),
        (0, 0, None, "require host"),
        (0, 1, 65, "Invalid MRoPE"),
        (0, 0, 65, "Invalid MRoPE"),
        (0, 96, 129, "exceeds"),
        (0, 0, 48, "out-of-chunk"),
    ],
)
def test_runtime_rejects_invalid_image_before_writing(slot, start, end, message, expect_error):
    runtime = object.__new__(TtGlm54Runtime)
    runtime.config = SimpleNamespace(num_users=2, chunk_size=64, forward_chunks=1, max_seq_len=128)
    runtime.model = SimpleNamespace(
        receives_loop_handoff=False,
        rope_setup=RotarySetup(glm_5_4_hf_config(128), SimpleNamespace(shape=(2, 1))),
        indexed_rope={},
    )
    runtime._image_tables = None
    positions = ImagePositions(grids=(ImageGrid(48, 4, 8),))
    with expect_error(ValueError, message):
        runtime.prefill_chunk(None, None, slot, start, end, image_positions=positions)
    assert runtime._image_tables is None


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((8, 4), torus_xy_device_params(trace_region_size=4 * 1024 * 1024), id="8x4"),
    ],
    indirect=True,
)
def test_glm54_mrope_eager_and_trace(mesh_device):
    sp, tp = mesh_device.shape
    size = 5120
    setup = RotarySetup(glm_5_4_hf_config(3 * size), mesh_device, sp_axis=0)
    tables = ChunkRotaryTables(setup, size, setup.get_rope_tensors_indexed(3 * size, size, tail_slack=True))
    offset = ttnn.from_torch(
        torch.zeros(1, 1, 1, 1, dtype=torch.int32),
        dtype=ttnn.uint32,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    metadata = (None, offset, None)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(2, None))
    x = torch.randn(1, 2, size, 128, generator=torch.Generator().manual_seed(45)).bfloat16()
    t = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    local = ttnn.mesh_partition(t, dim=2, cluster_axis=1)
    q = ttnn.slice(local, [0, 0, 0, 0], [1, 2, size // sp // tp, 64])
    mla = SimpleNamespace(sp_axis=0)
    idx = SimpleNamespace(
        sp_axis=0, _index_rope_dim=64, _rope_perm=None, index_args=SimpleNamespace(index_head_dim=128)
    )

    def run():
        return (
            ttMLA._apply_rope_padded(mla, q, tables.tables, None, metadata=metadata, seq_subshard_axis=1),
            TtIndexer._bc_rope_pe(idx, local, tables.tables, None, metadata=metadata, seq_subshard_axis=1),
        )

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 2), mesh_shape=mesh_device.shape)

    def read(tensor):
        rows = ttnn.to_torch(tensor, mesh_composer=composer)
        return rows.transpose(0, 1).reshape(1, 2, size, -1)

    warm = run()
    ttnn.synchronize_device(mesh_device)
    for tensor in warm:
        ttnn.deallocate(tensor)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    captured = run()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        entries = mesh_device.num_program_cache_entries()
        for start, images in [
            (96, [ImageGrid(620, 24, 16)]),
            (0, []),
            (5120, []),
            (5120, [ImageGrid(5119, 16, 24)]),
            (10240, [ImageGrid(5119, 16, 24)]),
            (15328, [ImageGrid(15329, 2, 4)]),
            (0, []),
        ]:
            current, phases = _case(start, size, sp, images)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[[[start]]]]), dtype=ttnn.uint32), offset)
            tables.stage(start, current)
            eager = [read(tensor) for tensor in run()]
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            expected = apply_rotary_emb(x[..., :64].transpose(1, 2), phases).transpose(1, 2)
            for i, actual in enumerate(eager):
                assert torch.equal(actual, read(captured[i]))
                torch.testing.assert_close(actual[..., :64].float(), expected.float(), rtol=0.02, atol=0.025)
                if i:
                    assert torch.equal(actual[..., 64:], x[..., 64:])
            assert mesh_device.num_program_cache_entries() == entries
    finally:
        ttnn.release_trace(mesh_device, tid)
        for tensor in captured:
            ttnn.deallocate(tensor)
        ttnn.deallocate(offset)
