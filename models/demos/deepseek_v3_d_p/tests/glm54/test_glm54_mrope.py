# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 media rotary tables on rotated SP chunks, including TP subshards under replay."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import MediaSpan, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import replicated_uint32_scalar
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import (
    ChunkRotaryTables,
    MediaGrid,
    MediaPositions,
    chunk_tables,
    pair_axes,
)
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, get_cos_sin_matrix, rope_inv_freq
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

SP = 8
CHUNK = 5120
TILE = ttnn.TILE_SIZE
ROPE_DIM = 64
LAST_1M_CHUNK = 204 * CHUNK  # start of the last chunk of a 1M-token request


def _case(start, media):
    # Derive expectations from the independent full-prompt CPU model before slicing.
    full = [MediaSpan(g.start, g.end, g.height, g.width) for g in media]
    ids, _ = position_ids(max([start + CHUNK] + [g.end for g in full]), full)
    rows = torch.tensor(rotated_chunk_positions(start, SP, CHUNK // SP)).flatten()
    expected = ids[:, rows]
    current = MediaPositions(
        sum(g.offset for g in media if g.end <= start),
        tuple(g for g in media if g.start < start + CHUNK and g.end > start),
    )
    assert torch.equal(current.coordinates(rows).T, expected)
    return current, frequencies(expected)


@pytest.mark.parametrize("start", [0, 3 * TILE, CHUNK, CHUNK + TILE, 2 * CHUNK, LAST_1M_CHUNK])
def test_host_rotated_tables(start):
    # The first item crosses a tile boundary, the second a chunk boundary. The third lies inside one chunk.
    media = [MediaGrid(3 * TILE - 1, 2, 6), MediaGrid(CHUNK - 1, 3, 4), MediaGrid(6250, 10, 9)]
    current, phases = _case(start, media)
    cfg = glm_5_4_hf_config()
    tables = chunk_tables(start, CHUNK, SP, current, rope_inv_freq(cfg), pair_axes(cfg.mrope_section))
    for table, want in zip(tables, (phases.real, phases.imag)):
        torch.testing.assert_close(
            table.view(CHUNK, ROPE_DIM).float(), want.repeat_interleave(2, dim=1), rtol=0, atol=0.004
        )


@pytest.mark.parametrize("start", [0, CHUNK + 3 * TILE, LAST_1M_CHUNK])
def test_fresh_text_matches_original_indexed_tables(start):
    cfg = glm_5_4_hf_config(start + CHUNK)
    physical = torch.tensor(rotated_chunk_positions(start, SP, CHUNK // SP)).flatten()
    tables = chunk_tables(start, CHUNK, SP, MediaPositions(), rope_inv_freq(cfg), pair_axes(cfg.mrope_section))
    for table, original in zip(tables, get_cos_sin_matrix(cfg)):
        assert torch.equal(table, original[:, :, physical].bfloat16())


_MEDIA = MediaPositions(grids=(MediaGrid(48, 4, 8),))


def _host_runtime():
    runtime = object.__new__(TtGlm54Runtime)
    runtime.config = SimpleNamespace(
        num_users=2, chunk_size=64, forward_chunks=1, max_seq_len=256, use_trace=True, is_last_rank=True
    )
    runtime.model = SimpleNamespace(receives_loop_handoff=False, sends_loop_handoff=False, traces_media=False)
    runtime._media_tables = runtime._loop_sender = None
    return runtime


@pytest.mark.parametrize(
    "slot, start, end, positions, message",
    [
        (2, 0, 64, _MEDIA, "out of range"),
        (0, None, None, _MEDIA, "require host"),
        (0, 0, None, _MEDIA, "require host"),
        (0, 1, 65, _MEDIA, "multiple of 32"),
        (0, -32, 32, _MEDIA, "nonnegative"),
        (0, 0, 65, _MEDIA, "not within one chunk"),
        (0, 224, 257, _MEDIA, "past the per-user cache"),
        (0, 0, 48, _MEDIA, "out-of-chunk"),
        (0, 32, 96, MediaPositions(-33), "Invalid incoming"),
        (0, 32, 96, MediaPositions(1), "Invalid incoming"),
        (0, 32, 96, MediaPositions(-32, (MediaGrid(31, 2, 4),)), "Invalid incoming"),
        (0, 32, 96, MediaPositions(grids=(MediaGrid(24, 2, 4),)), "out-of-chunk"),
        (0, 32, 96, MediaPositions(grids=(MediaGrid(32, 2, 4), MediaGrid(39, 1, 2))), "Overlapping"),
    ],
)
def test_runtime_rejects_invalid_media_before_writing(slot, start, end, positions, message, expect_error):
    runtime = _host_runtime()  # Any access to device tables must fail.
    with expect_error((ValueError, AssertionError), message):
        runtime.prefill_chunk(None, None, slot, start, end, media_positions=positions)
    assert runtime._media_tables is None


def test_text_restores_only_the_modified_rows_it_can_read(monkeypatch, expect_error):
    """Text after a media item: clean tables cost no writes and the accepted bounds do not depend on earlier media."""
    runtime = _host_runtime()
    forwards, writes = [], []
    monkeypatch.setattr(
        TtPrefillRuntime, "prefill_chunk", lambda self, x, caches, *bounds, **_: forwards.append(bounds)
    )
    tables = object.__new__(ChunkRotaryTables)
    tables.chunk_size, tables._dirty = 64, set()
    tables._write = lambda start, positions: writes.append((start, positions))

    def run(*bounds, media=None):
        writes.clear()
        runtime.prefill_chunk(None, None, *bounds, media_positions=media)
        assert forwards.pop() == bounds
        return list(writes)

    text = MediaPositions()
    empty = (0, 64, 64)
    assert run(*empty) == []  # before any media item
    runtime._media_tables = tables
    assert run(0, 32, 96, media=_MEDIA) == [(32, _MEDIA)]  # modifies slabs 0 and 64
    with expect_error(ValueError, "out-of-chunk"):
        run(0, 0, 48, media=_MEDIA)
    assert writes == []
    assert run(1, 128, 192) == []  # reads neither slab
    assert run(*empty) == [(64, text)]
    assert run(*empty) == []
    assert run(None, None, None) == [(0, text)]  # device-only replay
    assert run(None, None, None) == []
    # A media request's own unshifted text chunk restores like any other text.
    run(0, 0, 64, media=MediaPositions(grids=(MediaGrid(0, 2, 4),)))
    assert run(1, 0, 64, media=text) == [(0, text)]


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((8, 4), torus_xy_device_params(trace_region_size=4 * 1024 * 1024), id="8x4"),
    ],
    indirect=True,
)
def test_glm54_mrope_eager_and_trace(mesh_device):
    tp = mesh_device.shape[1]
    setup = RotarySetup(glm_5_4_hf_config(3 * CHUNK), mesh_device, sp_axis=0)
    tables = ChunkRotaryTables(setup, CHUNK, setup.get_rope_tensors_indexed(3 * CHUNK, CHUNK, tail_slack=True))
    offset = replicated_uint32_scalar(mesh_device, 0)
    metadata = (None, offset, None)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(2, None))
    x = torch.randn(1, 2, CHUNK, 2 * ROPE_DIM, generator=torch.Generator().manual_seed(45)).bfloat16()
    t = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    local = ttnn.mesh_partition(t, dim=2, cluster_axis=1)
    q = ttnn.slice(local, [0, 0, 0, 0], [1, 2, CHUNK // SP // tp, ROPE_DIM])
    mla = SimpleNamespace(sp_axis=0)
    idx = SimpleNamespace(
        sp_axis=0, _index_rope_dim=ROPE_DIM, _rope_perm=None, index_args=SimpleNamespace(index_head_dim=2 * ROPE_DIM)
    )

    def run():
        return (
            ttMLA._apply_rope_padded(mla, q, tables.tables, None, metadata=metadata, seq_subshard_axis=1),
            TtIndexer._bc_rope_pe(idx, local, tables.tables, None, metadata=metadata, seq_subshard_axis=1),
        )

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 2), mesh_shape=mesh_device.shape)

    def read(tensor):
        rows = ttnn.to_torch(tensor, mesh_composer=composer)
        return rows.transpose(0, 1).reshape(1, 2, CHUNK, -1)

    with TracedStep(mesh_device, run) as trace:
        trace.capture()
        entries = mesh_device.num_program_cache_entries()
        for start, media in [
            (3 * TILE, [MediaGrid(620, 24, 16)]),
            (0, [MediaGrid(620, 24, 16), MediaGrid(2048, 16, 24)]),
            (CHUNK, [MediaGrid(620, 24, 16), MediaGrid(CHUNK + 620, 16, 24)]),
            (0, []),
            (CHUNK, []),
            (CHUNK, [MediaGrid(CHUNK - 1, 16, 24)]),
            (2 * CHUNK, [MediaGrid(CHUNK - 1, 16, 24)]),
            (3 * CHUNK - TILE, [MediaGrid(3 * CHUNK - TILE + 1, 2, 4)]),
            (0, []),
        ]:
            current, phases = _case(start, media)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[[[start]]]]), dtype=ttnn.uint32), offset)
            tables.stage(start, current)
            eager = [read(tensor) for tensor in run()]
            trace.replay()
            expected = apply_rotary_emb(x[..., :ROPE_DIM].transpose(1, 2), phases).transpose(1, 2)
            for i, actual in enumerate(eager):
                assert torch.equal(actual, read(trace.output[i]))
                torch.testing.assert_close(actual[..., :ROPE_DIM].float(), expected.float(), rtol=0.02, atol=0.025)
                if i:
                    assert torch.equal(actual[..., ROPE_DIM:], x[..., ROPE_DIM:])
            assert mesh_device.num_program_cache_entries() == entries
    ttnn.deallocate(offset)
