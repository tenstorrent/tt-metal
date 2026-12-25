# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time Flash MoE at F1 and F4, with an additional F1 payload and precision sweep."""

import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn, release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import combine_roofline
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_moe import measure_moe, moe_payload_sizes
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE


@pytest.mark.parametrize(
    "mesh_device,device_params,routed_bf8,width",
    [
        pytest.param(
            (4, 4),
            torus_x_device_params(
                fabric_payload_size=size, l1_small_size=FlashConfig.L1_SMALL_SIZE, trace_region_size=64 << 20
            ),
            routed_bf8,
            width,
            id=f"4x4-line-ring-{size}-bf{8 if routed_bf8 else 4}-F{width}",
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        )
        for size in moe_payload_sizes()
        for routed_bf8 in (False, True)
        for width in ((1, 4) if size == model_fabric_payload("mistral_5_flash") else (1,))
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(1800)
def test_packet_size(mesh_device, device_params, routed_bf8, width):
    mesh = mesh_device
    size = device_params["fabric_router_config"].max_packet_payload_size_bytes
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[5]
    )
    try:
        op = FlashMoE(mesh, 5, ref.w[5], routed_bf8=routed_bf8)
        seed = torch.Generator().manual_seed(59)
        rows = 2560 * width
        metadata = {}
        block = op._block(rows, width)
        if width > 1:
            words = forward_words([(slot, 0, 2560) for slot in range(width)], width)
            metadata = dict(forward_metadata=block._meta_tensor(words), forward_chunks=width)

        def batch():
            return ttnn.from_torch(
                torch.randn(1, 1, rows, 5632, generator=seed).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
            )

        x, y = batch(), batch()

        def run():
            return op(x, y, **metadata)

        def read(t):
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))

        # Each original single-input invocation supplies one independent reference.
        # The head's buffers are persistent, so snapshot each before the next call.
        def snapshot(name):
            return [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(getattr(block.last_head, name))]

        if size == model_fabric_payload("mistral_5_flash"):
            ttnn.deallocate(TtMoEBlockFfn.__call__(op, y, **metadata))
            shared = snapshot("shared_expert_output")
            ttnn.deallocate(TtMoEBlockFfn.__call__(op, x, **metadata))
            reference = dict(shared_expert_output=shared, routing_rows=snapshot("routing_rows"))
        else:
            reference = {}

        warm = run()
        for name, shards in reference.items():
            for actual, target in zip(snapshot(name), shards, strict=True):
                torch.testing.assert_close(actual, target, rtol=0, atol=0)
        expected = read(warm)
        assert expected.isfinite().all() and expected.count_nonzero()
        ttnn.deallocate(warm)
        eager, timings, other, replay = measure_moe(run, mesh)
        torch.testing.assert_close(read(replay), expected, rtol=0, atol=0)
        print("Flash MoE eager ms", width, eager)
        print(
            "Flash useful work",
            combine_roofline(timings["routed_experts_combine"], live_tokens=rows, routed_bf8=routed_bf8),
        )
        print("Flash trace", size, timings, "other_us_per_replay", other)
    finally:
        release_blocks(mesh)
        ref.ckpt.close()
