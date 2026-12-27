# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Flash residual must round once, including ties, on both widths and under trace."""

import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from models.demos.nemochonk_flash_422b_a24b_preview.tt.wide import TtWideRead, WideMix
from tt_py_test_utils_common.measure.trace import TracedStep


@stage_mesh(trace_region_size=16 << 20)
def test_wide_mix(mesh_device, device_params):
    mesh = mesh_device
    gen = torch.Generator().manual_seed(17)

    def sample(rows, n):
        x = torch.randn(1, 1, rows, 1408 * n, generator=gen).bfloat16()
        return x, ttnn.from_torch(
            x,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def check(y, expected):
        assert y.dtype == ttnn.bfloat16
        for shard in ttnn.get_device_tensors(y):
            torch.testing.assert_close(ttnn.to_torch(shard), expected, rtol=0, atol=0)

    for rows in (640, 2560):
        # The second call changes both tensor addresses and scalars on a program-cache hit.
        for variant in range(2):
            f = torch.sigmoid(torch.randn(3, generator=gen)).bfloat16().tolist()
            r = (1.0 - 0.5 * torch.sigmoid(torch.randn(3, generator=gen))).tolist()
            w = (2.0 * torch.sigmoid(torch.randn(3, generator=gen))).tolist()
            read, write = WideMix(mesh, f), WideMix(mesh, r, w)
            host, h = sample(rows, 3)
            update, u = sample(rows, 1)
            streams = host.float().chunk(3, dim=-1)
            want_read = sum(a * s for a, s in zip(f, streams)).bfloat16()
            want_write = torch.cat([a * s + b * update.float() for a, b, s in zip(r, w, streams)], dim=-1).bfloat16()
            check(read(h), want_read)
            check(write(h, u), want_write)
            if rows == 640:
                # Distinct coefficients on the same tensor, including a hit
                # on the cached two-output program with runtime coefficients.
                for factors in (f[::-1], r):
                    second = WideMix(mesh, factors)
                    a, b = read(h, shortcut=second)
                    assert a.buffer_address() != b.buffer_address()
                    assert a.memory_config() == b.memory_config() == ttnn.L1_MEMORY_CONFIG
                    check(a, want_read)
                    check(b, sum(v * s for v, s in zip(factors, streams)).bfloat16())
                    ttnn.deallocate(a)
                    ttnn.deallocate(b)
            if variant:
                with TracedStep(mesh, lambda: (read(h), write(h, u)), compile_runs=0) as trace:
                    trace.capture()
                    for _ in range(10):
                        trace.replay(sync=False)
                    ttnn.synchronize_device(mesh)
                    check(trace.output[0], want_read)
                    check(trace.output[1], want_write)


@stage_mesh(trace_region_size=16 << 20)
@pytest.mark.parametrize("capacity", [1, 4])
def test_wide_norm_staging(mesh_device, device_params, capacity):
    """Compare direct L1 reads and the packed shortcut trace with two independent DRAM reads."""
    mesh = mesh_device
    gen = torch.Generator().manual_seed(23)
    logits, gamma = torch.randn(3, generator=gen), torch.randn(5632, generator=gen)
    rows = CHUNK // mesh.shape[0]
    limit = rows * capacity if capacity > 1 else None
    reader = TtWideRead(mesh, logits, gamma, 1e-5, row_capacity=limit)
    fixed = TtWideRead(mesh, logits, gamma, 1e-5) if limit else reader
    shortcut = TtWideRead(
        mesh, torch.randn(3, generator=gen), torch.randn(5632, generator=gen), 1e-5, row_capacity=limit
    )
    heights = (4, 1, 3, 2) if limit else (1,)
    # F4 varies the live height on each chip. F1 also checks a distinct input on each SP row.
    length, dims = (rows, (None, 3)) if limit else (CHUNK, (2, 3))
    inputs = [
        chunk_to_device(mesh, torch.randn(1, 1, n * length, 3 * 5632, generator=gen).bfloat16(), dims) for n in heights
    ]

    def dram_read(r, x):
        mixture = r.mix(x)
        assert mixture.memory_config() == ttnn.L1_MEMORY_CONFIG
        return r._normalize_shard(ttnn.to_memory_config(mixture, ttnn.DRAM_MEMORY_CONFIG))

    def reads():
        return [out for x in inputs for out in (reader(x), *reader.read_with_shortcut(x, shortcut))]

    expected = []
    for x in inputs:
        target = dram_read(fixed, x)
        expected.extend((target, target, dram_read(shortcut, x)))

    def compare(outputs):
        for actual, reference in zip(outputs, expected, strict=True):
            assert actual.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            assert actual.shape == reference.shape and actual.dtype == reference.dtype == ttnn.bfloat16
            if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
                for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(reference), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), rtol=0, atol=0)

    compare(reads())
    if not limit:
        assert len(reader.mix.programs) == 2
    programs = mesh.num_program_cache_entries()
    with TracedStep(mesh, reads, compile_runs=0) as trace:
        trace.capture()
        assert mesh.num_program_cache_entries() == programs
        for _ in range(10):
            trace.replay(sync=False)
        ttnn.synchronize_device(mesh)
        compare(trace.output)
