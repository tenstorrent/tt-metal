# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check packed token staging under trace without loading model weights."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import SlotState
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import runtime as R


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(trace_region_size=8 << 20)], indirect=True)
def test_packed_token_slices(mesh_device, monkeypatch):
    monkeypatch.delenv("TT_SPARSE_MLA_OVERLAP_PROFILE", raising=False)
    mesh = mesh_device
    mapper = ttnn.create_mesh_mapper(
        mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
    )
    outputs = [
        ttnn.from_torch(torch.zeros(8, 1, 640, dtype=torch.int32), dtype=ttnn.uint32, device=mesh, mesh_mapper=mapper)
        for _ in range(2)
    ]
    runtime = R.FlashRuntime(
        mesh, None, SimpleNamespace(use_trace=True, forward_chunks=2, num_links=2, weight_cache_path=".")
    )
    cache = SimpleNamespace(state=SlotState(2, 61440))

    class CopyStage:
        served = cache

        def __call__(self, ids, record, on_ready):
            ttnn.copy(ids, outputs[int(record is runtime.records[1])])

    monkeypatch.setattr(R, "FlashStage", lambda *args, **kwargs: CopyStage())
    runtime.compile(cache)
    runtime.capture_trace(cache)
    try:
        expected = [None, None]
        for step, chunks in enumerate(
            [
                [PrefillChunk(1, 0, 544), PrefillChunk(0, 0, 1280)],
                [PrefillChunk(0, 1280, 1801), EMPTY_CHUNK],
                [PrefillChunk(0, 1792, 2048), PrefillChunk(1, 544, 5664)],
            ]
        ):
            rows = torch.arange(10240, dtype=torch.int32).view(8, 1, 1280) + 10240 * step
            payload = ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=mapper)
            runtime.prefill_forward(payload, cache, chunks)
            for i, chunk in enumerate(chunks):
                if not chunk.is_empty:
                    expected[i] = rows[:, :, 640 * i : 640 * (i + 1)]
                replicas = ttnn.get_device_tensors(ttnn.from_device(outputs[i]))
                assert len(replicas) == 32
                for chip, replica in enumerate(replicas):
                    assert torch.equal(ttnn.to_torch(replica).int().flatten(), expected[i][chip // 4].flatten())
    finally:
        runtime.release_trace()
