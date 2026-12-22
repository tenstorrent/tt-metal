# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device: kimi_k3_1_media.json's H2D metadata crosses the first rank's socket. With 160 refs the metadata is
7,100 B of the 10,240 B page of a 2,560-id row. Send the densest served-video forward (148 refs), then a
transport-boundary case with all 160 slots populated. Every SP chip must read back the same refs and its own ids.

Runs on a 2x4 mesh with SP on the axis of four chips: the same per-chip row, page and metadata as the manifest's
4x4 stage.

    pytest models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_refs_h2d.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import (
    decode_media_refs,
    metadata_size_bytes,
    pack_forward_metadata,
    validate_media_refs,
)
from models.demos.common.prefill.runners.runner_utils import axis_mapper_config, build_h2d_service, make_h2d_spec
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import forward_of_fullest_chunks
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import MAX_FRAMES_PER_VIDEO

MANIFEST = Path(__file__).resolve().parents[2] / "tt" / "runners" / "manifests" / "kimi_k3_1_media.json"
SP_AXIS = 1
SERVED_MIN_SEGMENT_TOKENS = 64


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_media_manifest_refs_cross_the_h2d_socket(mesh_device, silicon_arch_blackhole):
    env = json.loads(MANIFEST.read_text())["env"]
    chunk, budget, sp = (int(env[k]) for k in ("PREFILL_CHUNK_SIZE", "PREFILL_FORWARD_TOKENS_BUDGET", "PREFILL_SP"))
    forward_chunks, max_refs = budget // chunk, int(env["PREFILL_MEDIA_MAX_REFS"])
    mesh = tuple(mesh_device.shape)
    assert mesh[SP_AXIS] == sp

    size = metadata_size_bytes(forward_chunks, max_refs)
    assert size == 7100

    spec = make_h2d_spec(mesh, budget, 0, SP_AXIS, forward_chunks)
    row = int(spec.shape[-1])
    assert row * 4 == 10240
    service = build_h2d_service(
        mesh_device,
        global_spec=spec,
        mapper_config=axis_mapper_config(ttnn.PlacementShard(0), ttnn.PlacementReplicate(), SP_AXIS),
        worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
        metadata_size_bytes=size,
    )
    try:
        # 40 smaller segments of 56 pads + 7 timestamp tokens fit one chunk. These are valid MoonViT segments
        # below the serving frontend's floor, used here to exercise the very last non-padding reference.
        cases = [(SERVED_MIN_SEGMENT_TOKENS, MAX_FRAMES_PER_VIDEO // 4, 148), (56, 40, max_refs)]
        for seed, (pads, blocks, expected_refs) in enumerate(cases):
            chunks, refs = forward_of_fullest_chunks(pads, blocks, chunk, forward_chunks)
            assert len(refs) == expected_refs
            validate_media_refs(refs, chunks)
            raw = pack_forward_metadata(chunks, forward_chunks, refs, max_refs)
            assert len(raw) == size
            ids = np.random.default_rng(seed).integers(0, 1 << 17, (sp, 1, row), dtype=np.int32)
            service.forward_to_tensor_bytes(ids, metadata=raw)
            tokens, metadata = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                service, metadata_size_bytes=size
            )
            for shard in ttnn.get_device_tensors(metadata):
                got = ttnn.to_torch(shard).view(torch.int32).flatten().numpy().tobytes()
                assert got[:size] == raw
                assert decode_media_refs(got, forward_chunks, max_refs) == refs
            shards = ttnn.get_device_tensors(tokens)
            assert len(shards) == mesh[0] * mesh[1]
            for index, shard in enumerate(shards):
                coord = (index // mesh[1], index % mesh[1])
                got = ttnn.to_torch(shard).view(torch.int32).flatten().numpy()
                np.testing.assert_array_equal(got, ids[coord[SP_AXIS], 0])
        service.barrier()
    finally:
        del service
