# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Replay a complete 5120-token Flash input against independent layer dumps."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.flash41_checkpoint import check_flash_reference
from models.demos.deepseek_v3_d_p.tests.test_flash41_input import CHUNK, _read, _request
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.front import FlashFront


def _host(tensor):
    return torch.cat([ttnn.to_torch(x).reshape(160, -1) for x in ttnn.get_device_tensors(ttnn.from_device(tensor))])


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
    check_flash_reference(root)
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    tokens = torch.tensor(json.loads((chunk.parent / "metadata.json").read_text())["token_ids"])
    assert len(tokens) == 11 * CHUNK and chunk.name == "chunk_10"
    mesh = mesh_device
    front = FlashFront(mesh, root, Path(os.environ["SC1_CACHE"]), num_users=2, max_seq_len=len(tokens))
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(f"DRAM after FlashFront load {view.total_bytes_allocated_per_bank*view.num_banks} bytes/chip", flush=True)

    def request(slot, start, end):
        return _request(mesh, PrefillChunk(slot, start, end), 0, prompt=tokens, capacity=len(tokens))[:2]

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
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        streams, pre, positions, rows = front(ids, meta)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)

    try:
        for end in (31, 2536):
            replace(1, 0, end)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            cap = end // 64 * 64
            assert (_read(positions) != 2**32 - 1).sum() == cap
            for t in rows.values():
                assert not torch.count_nonzero(_host(t)[cap:])
        replace(0, 10 * CHUNK, len(tokens))
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)

        def verify():
            assert not _read(front.lookup.status).any()
            assert torch.equal(_read(positions).flatten(), torch.arange(10 * CHUNK, len(tokens)))
            with safe_open(chunk / "layer_00.safetensors", framework="pt") as f:
                x = f.get_tensor("in")
                assert torch.equal(_host(streams), x[:, :-4])
                assert torch.equal(_host(pre), x[:, -4:])
            for layer, tensor in rows.items():
                with safe_open(chunk / f"layer_{layer:02d}.safetensors", framework="pt") as f:
                    expected = ttnn.from_torch(
                        f.get_tensor("engram_rows").float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT
                    )
                    torch.testing.assert_close(_host(tensor), ttnn.to_torch(expected), rtol=0, atol=0)

        verify()
        # Measure fixed-buffer replay on the resident last chunk. Exclude host copies,
        # allocation, capture and all transformer blocks. Keep the output live.
        for _ in range(5):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times = []
        for _ in range(10):
            start_ns = perf_counter_ns()
            for _ in range(20):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((perf_counter_ns() - start_ns) / 20000)
        print(f"[SC1] FlashFront resident replay us/chunk, 20 calls per group {times}", flush=True)

        verify()
    finally:
        ttnn.release_trace(mesh, trace)
