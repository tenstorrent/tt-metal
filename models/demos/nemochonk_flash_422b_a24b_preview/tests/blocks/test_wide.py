# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Flash residual must round once, including ties, on both widths and under trace."""

import os

import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import TtWideRead, mix_memory_config
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from models.demos.nemochonk_flash_422b_a24b_preview.tt.wide import WideMix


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
                    a, b = read(h, shortcut=second, read_memory_config=ttnn.L1_MEMORY_CONFIG)
                    assert a.buffer_address() != b.buffer_address()
                    assert a.memory_config() == b.memory_config() == ttnn.L1_MEMORY_CONFIG
                    check(a, want_read)
                    check(b, sum(v * s for v, s in zip(factors, streams)).bfloat16())
                    ttnn.deallocate(a)
                    ttnn.deallocate(b)
            if variant:
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                y, z = read(h), write(h, u)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                try:
                    for _ in range(10):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    check(y, want_read)
                    check(z, want_write)
                finally:
                    ttnn.release_trace(mesh, tid)


@stage_mesh(trace_region_size=16 << 20)
def test_wide_norm_staging(mesh_device, device_params):
    """Stage one mixture locally. Require exact parity with the DRAM path through RMS under replay."""
    mesh = mesh_device
    gen = torch.Generator().manual_seed(23)
    read = TtWideRead(mesh, torch.randn(3, generator=gen), torch.randn(5632, generator=gen), 1e-5, sharded=True)
    mix = read.mix
    assert mix_memory_config(640, 1408) == ttnn.L1_MEMORY_CONFIG
    assert mix_memory_config(2560, 1408) == ttnn.L1_MEMORY_CONFIG
    assert mix_memory_config(2592, 1408) == ttnn.DRAM_MEMORY_CONFIG
    h = ttnn.from_torch(
        torch.randn(1, 1, 2560, 3 * 5632, generator=gen).bfloat16(),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
    )

    def collect(y):
        assert y.memory_config() == ttnn.DRAM_MEMORY_CONFIG and y.dtype == ttnn.bfloat16
        return ttnn.to_torch(
            y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3))
        )

    expected = collect(read.distributed(mix(h)))
    torch.testing.assert_close(collect(read(h)), expected, rtol=0, atol=0)
    # Same input shape and dtype. A cached writer for DRAM cannot address L1.
    assert len(mix.programs) == 2
    shortcut = TtWideRead(mesh, torch.randn(3, generator=gen), torch.randn(5632, generator=gen), 1e-5, sharded=True)
    expected_shortcut = collect(shortcut(h))
    assert not torch.equal(expected, expected_shortcut)
    first, second = read.read_with_shortcut(h, shortcut)
    torch.testing.assert_close(collect(first), expected, rtol=0, atol=0)
    torch.testing.assert_close(collect(second), expected_shortcut, rtol=0, atol=0)
    assert len(mix.programs) == 3
    ttnn.deallocate(first)
    ttnn.deallocate(second)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = read(h)
    pair = read.read_with_shortcut(h, shortcut)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        for _ in range(10):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        torch.testing.assert_close(collect(out), expected, rtol=0, atol=0)
        torch.testing.assert_close(collect(pair[0]), expected, rtol=0, atol=0)
        torch.testing.assert_close(collect(pair[1]), expected_shortcut, rtol=0, atol=0)
    finally:
        ttnn.release_trace(mesh, tid)


@stage_mesh(trace_region_size=16 << 20)
def test_packed_wide_norm(mesh_device, device_params):
    """Trace both mixtures at every live height and compare with two separate DRAM reads."""
    mesh = mesh_device
    gen = torch.Generator().manual_seed(29)
    logits, gamma = torch.randn(3, generator=gen), torch.randn(5632, generator=gen)
    rows = CHUNK // mesh.shape[0]
    fixed = TtWideRead(mesh, logits, gamma, 1e-5, sharded=True)
    packed = TtWideRead(mesh, logits, gamma, 1e-5, sharded=True, row_capacity=4 * rows)
    shortcut = TtWideRead(mesh, torch.randn(3, generator=gen), gamma, 1e-5, sharded=True, row_capacity=4 * rows)
    inputs = [
        ttnn.from_torch(
            torch.randn(1, 1, live * rows, 3 * 5632, generator=gen).bfloat16(),
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 3)),
        )
        for live in (4, 1, 3, 2)
    ]

    def dram_read(reader, x):
        mix = reader.mix
        return reader._normalize_shard(mix(x, read_memory_config=ttnn.DRAM_MEMORY_CONFIG))

    def packed_reads(x):
        return packed(x), *packed.read_with_shortcut(x, shortcut)

    expected = []
    for x in inputs:
        target = dram_read(fixed, x)
        expected.extend((target, target, dram_read(shortcut, x)))
    for x in inputs:
        for out in packed_reads(x):
            ttnn.deallocate(out)
    programs = mesh.num_program_cache_entries()
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    outputs = [out for x in inputs for out in packed_reads(x)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        assert mesh.num_program_cache_entries() == programs
        for _ in range(10):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        for actual, reference in zip(outputs, expected, strict=True):
            assert actual.shape == reference.shape and actual.dtype == reference.dtype == ttnn.bfloat16
            if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
                for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(reference), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), rtol=0, atol=0)
    finally:
        ttnn.release_trace(mesh, tid)
