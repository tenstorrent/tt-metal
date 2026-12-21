# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Read TTNN Flash publication through the serving address table after cache hits and trace replay."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK, INDEX_ALIASES
from models.demos.deepseek_v3_d_p.tests.flash41.records import RecordReader, decode_record
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.serving import ServedCache
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import DEPTH


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash_publication(mesh_device, tmp_path, expect_error):
    mesh = mesh_device
    capacity = 2 * CHUNK

    def record(slot, start, end):
        return ttnn.from_torch(
            torch.tensor([slot, start, end]).reshape(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def make_case(sign):
        cache = ServedCache(mesh, 2, capacity)
        reader = RecordReader(cache, tmp_path)
        meta = ttnn.to_device(record(0, 0, 64), mesh)

        def values(rows, width):
            # Distinct row markers and an exactly representable E4M3 scale for every index row.
            i = torch.arange(rows)[:, None]
            j = torch.arange(width)
            if width == 128:
                x = (1 << (i % 4)) * torch.where((i + j) % 13 == 0, 448, -224)
            else:
                x = (i + j) % 251
            host = (sign * x).bfloat16()
            return host, ttnn.from_torch(host.view(1, 1, rows, width), device=mesh)

        ring, ring_device = values(2 * DEPTH, 512)
        kv = {1: values(CHUNK, 512), 2: values(capacity // 2, 512)}
        keys = {r: values(CHUNK // r, 128) for r in (1, 2)}

        def publish():
            cache.window(19, meta, ring_device)
            cache.history(8, meta, kv[2][1], keys[2][1])
            cache.history(20, meta, kv[1][1], keys[1][1])

        def check(slot, start, end):
            stop = end // 64 * 64

            def read(cid, layer, lo, hi):
                raw = b"".join(reader.read(cid, layer, slot, lo, hi))
                return decode_record(raw, cid in (2, 4))

            positions = torch.arange(stop - 128, stop)
            expected = torch.zeros(128, 512)
            active = positions[positions >= 0]
            expected[active % 128] = ring[slot * DEPTH + active % DEPTH].float()
            assert torch.equal(read(0, 19, 0, 128), expected)
            for cid, layer, ratio in ((1, 8, 2), (3, 20, 1)):
                a, b = start // ratio, stop // ratio
                source = 0 if layer == 20 else a
                assert torch.equal(read(cid, layer, start, stop), kv[ratio][0][source : source + b - a].float())
                index = read(cid + 1, layer, start, stop)
                torch.testing.assert_close(index, keys[ratio][0][: b - a].float(), rtol=1e-5, atol=0)
                if layer == 20:
                    for alias in INDEX_ALIASES:
                        assert torch.equal(index, read(cid + 1, alias, start, stop))

        def terminal(slot, lo, hi):
            return tuple(b"".join(reader.read(cid, 20, slot, lo, hi)) for cid in (3, 4))

        with expect_error(RuntimeError, "Invalid encoder export"):
            ttnn.experimental.deepseek_prefill.publish_flash_cache(
                meta, ring_device, cache.buffers[0], capacity, 20, True
            )
        with expect_error(RuntimeError, "Expected unpadded"):
            ttnn.experimental.deepseek_prefill.publish_flash_cache(
                meta, ring_device, cache.buffers[3], capacity, 0, False
            )
        return meta, publish, check, terminal

    # Keep both allocations live. The second invocation must rebind the source,
    # destination and request addresses without corrupting the first cache.
    _, first, check_first, _ = make_case(1)
    meta, second, check_second, terminal = make_case(-1)
    first()
    entries = mesh.num_program_cache_entries()
    second()
    assert entries > 0 and mesh.num_program_cache_entries() == entries
    ttnn.synchronize_device(mesh)
    check_first(0, 0, 64)
    check_second(0, 0, 64)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        second()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:

        def replay(slot, start, end):
            ttnn.copy_host_to_device_tensor(record(slot, start, end), meta)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            check_second(slot, start, end)

        # Cross both 160-token chip stripes and the end of the 5248-row ring.
        replay(1, 5056, 5379)
        other = terminal(1, 5056, 5376)
        check_second(0, 0, 64)
        # Resume on a half-block boundary without overwriting the preceding page.
        prefix = terminal(0, 0, 32)
        replay(0, 32, 193)
        resumed = terminal(0, 32, 192)
        assert terminal(0, 0, 32) == prefix
        replay(0, 0, 64)
        replay(0, 32, 193)
        assert terminal(0, 32, 192) == resumed
        assert terminal(1, 5056, 5376) == other
        check_first(0, 0, 64)
    finally:
        ttnn.release_trace(mesh, trace)
