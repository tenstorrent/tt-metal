# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Replay a complete 5120-token Flash input against independent layer dumps."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.tests.flash41.payload import CHUNK, build_payload, gather_rows, read_shards
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.front import FlashFront
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import SlotStorage


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash_front(mesh_device):
    if not os.getenv("SC1_CACHE"):
        pytest.skip("Requires prepared SC1_CACHE, DSV41_HF and DSV41_GOLDEN_CHUNK")
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    tokens = torch.tensor(json.loads((chunk.parent / "metadata.json").read_text())["token_ids"])
    assert len(tokens) == 11 * CHUNK and chunk.name == "chunk_10"
    mesh = mesh_device
    front = FlashFront(mesh, FlashCheckpoint(root), Path(os.environ["SC1_CACHE"]), SlotStorage(mesh, 2, len(tokens)))

    def request(slot, start, end):
        return build_payload(mesh, PrefillChunk(slot, start, end), 0, prompt=tokens, capacity=len(tokens))[:2]

    first = request(0, 0, CHUNK)
    ids, meta = [ttnn.to_device(t, mesh) for t in first]

    def replace(slot, start, end):
        for host, device in zip(request(slot, start, end), (ids, meta), strict=True):
            ttnn.copy_host_to_device_tensor(host, device)

    for i in range(10):
        replace(0, i * CHUNK, (i + 1) * CHUNK)
        front.input(ids, meta)
    replace(0, 10 * CHUNK, len(tokens))
    for _ in range(2):
        front(ids, meta)
    with recorded_call(mesh, front, ids, meta) as (trace, (streams, pre, positions, rows)):
        for end in (31, 2536):
            replace(1, 0, end)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            cap = end // 64 * 64
            assert (read_shards(positions) != 2**32 - 1).sum() == cap
            for t in rows.values():
                assert not torch.count_nonzero(gather_rows(t)[cap:])
        replace(0, 10 * CHUNK, len(tokens))
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)

        def verify():
            assert streams.dtype == ttnn.bfloat16 and pre.dtype == ttnn.float32
            assert torch.equal(read_shards(positions).flatten(), torch.arange(10 * CHUNK, len(tokens)))
            with safe_open(chunk / "layer_00.safetensors", framework="pt") as f:
                x = f.get_tensor("in")
                assert torch.equal(gather_rows(streams), x[:, :-4])
                assert torch.equal(gather_rows(pre), x[:, -4:])
            for layer, tensor in rows.items():
                with safe_open(chunk / f"layer_{layer:02d}.safetensors", framework="pt") as f:
                    expected = ttnn.from_torch(
                        f.get_tensor("engram_rows").float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT
                    )
                    torch.testing.assert_close(gather_rows(tensor), ttnn.to_torch(expected), rtol=0, atol=0)

        verify()
        # Check the same buffers again after back-to-back asynchronous replays.
        for _ in range(2):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        verify()
