# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Local Flash compressed KV and index outputs at both compression ratios."""

import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.compression import HistoryProjection
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.residual import FlashResidual, TerminalKV
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles


def test_stage_history_bounds(expect_error):
    """Shape validation precedes device dispatch. Terminal rows go directly to publication."""
    stage = ttnn.experimental.deepseek_prefill.stage_flash_history
    record = ttnn.from_torch(torch.tensor([0, 0, 5120]).view(1, 1, 1, 3), dtype=ttnn.uint32)

    def rows(n):
        return ttnn.from_torch(torch.zeros(1, 1, n, 128, dtype=torch.bfloat16))

    full = rows(5120)
    prefix = ttnn.from_torch(torch.zeros(1, 1, 1, 1), dtype=ttnn.uint32)
    with expect_error(RuntimeError, "Expected 2560 paired history rows"):
        stage(record, full, full, full, prefix, 2560)
    # BF16 KV remains a publication format only. Private rows must be packed.
    bf16_kv = ttnn.from_torch(torch.zeros(1, 1, 2560, 512, dtype=torch.bfloat16))
    bf16_shard = ttnn.from_torch(torch.zeros(1, 1, 96, 512, dtype=torch.bfloat16))
    with expect_error(RuntimeError, "Expected 128 BF16 keys or 320 packed KV bytes"):
        stage(record, bf16_kv, bf16_shard, bf16_shard, prefix, 2560)

    # The 320-byte page format is UINT8 throughout, including destinations.
    packed = ttnn.from_torch(torch.zeros(1, 1, 2560, 320, dtype=torch.uint8))
    shard = ttnn.from_torch(torch.zeros(1, 1, 96, 320, dtype=torch.uint8))
    wrong = ttnn.from_torch(torch.zeros(1, 1, 96, 320, dtype=torch.bfloat16))
    with expect_error(RuntimeError, "Expected unpadded"):
        stage(record, packed, wrong, shard, prefix, 2560)
    with expect_error(RuntimeError, "Expected unpadded"):
        stage(record, packed, shard, wrong, prefix, 2560)
    with expect_error(RuntimeError, "Invalid window slot count"):
        ttnn.experimental.deepseek_prefill.attach_flash_window(record, full, full, 0)
    with expect_error(RuntimeError, "Expected unpadded"):
        ttnn.experimental.deepseek_prefill.attach_flash_window(record, full, full, 2)
    with expect_error(RuntimeError, "whole 1024-pair slabs"):
        ttnn.experimental.deepseek_prefill.compose_flash_indices(
            record, ttnn.from_torch(torch.zeros(1, 1, 160, 2560, dtype=torch.bfloat16)), full, full, 2, striped=True
        )


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_history_projection(mesh_device):
    """Screen unencoded outputs against the quantized reference for both compression ratios."""
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires Flash checkpoint and native last chunk")
    weights = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    weights.verify_revision()
    d = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    assert d.name == "chunk_10"
    config = weights.text
    mesh = mesh_device
    angles = FlashAngles(mesh, 56320, theta=config["compress_rope_theta"], scaling=config["rope_scaling"])
    mapper = ttnn.ShardTensorToMesh(mesh, dim=2)

    def position(start):
        return ttnn.from_torch(
            torch.arange(start, start + 5120).reshape(1, 5120),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1),
        )

    positions = ttnn.to_device(position(0), mesh)
    for layer in (2, 20):
        role = weights.roles[layer]
        op = (TerminalKV if role.kv_only else HistoryProjection)(mesh, weights, role, config)
        with safe_open(d / f"layer_{layer:02d}.safetensors", framework="pt") as f:
            inputs = (
                f.get_tensor("in").split([20480, 4], dim=-1)
                if role.kv_only
                else (f.get_tensor("attn_norm").bfloat16(),)
            )
            args = tuple(
                ttnn.from_torch(
                    t.contiguous().reshape(1, 1, 5120, -1), layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper, device=mesh
                )
                for t in inputs
            )
            expected = f.get_tensor("compressed").split([512, 128], dim=1)
        ttnn.copy_host_to_device_tensor(position(0), positions)
        for _ in range(2):
            op(*args, angles, positions)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            outputs = op(*args, angles, positions)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        try:
            ttnn.copy_host_to_device_tensor(position(51200), positions)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            for tensor, target in zip(outputs, expected, strict=True):
                width = target.shape[-1]
                got = torch.cat(
                    [ttnn.to_torch(t).reshape(-1, width) for t in ttnn.get_device_tensors(ttnn.from_device(tensor))]
                ).float()
                assert got.shape == target.shape
                pcc = torch.corrcoef(torch.stack((got.flatten(), target.flatten())))[0, 1]
                error = (got - target).norm() / target.norm()
                print(f"[SC1] layer {layer} width {width} PCC {pcc.item()} relative L2 {error.item()}", flush=True)
                assert pcc >= 0.97 and error <= 0.25
        finally:
            ttnn.release_trace(mesh, trace)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
@pytest.mark.parametrize("layers", [(0, 1, 2), (14,)], ids=["first-and-next", "second"])
def test_engram_residual(mesh_device, layers):
    """Exercise both Engram barriers and the fused path into ordinary attention."""
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires Flash checkpoint and native last chunk")
    weights = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    weights.verify_revision()
    d = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    config = weights.text
    mesh = mesh_device
    roles = weights.roles

    def put(t, dtype=ttnn.float32):
        return ttnn.from_torch(
            t.contiguous().reshape(1, 1, 5120, -1),
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
            device=mesh,
        )

    def norm(layer, step):
        key = f"layers.{layer}.{step}_norm.weight"
        return TtLocalRmsNorm(mesh, weight=weights.load(key)[key].bfloat16(), norm_eps=config["rms_norm_eps"])

    inputs = []
    expected = []
    for layer in layers:
        op = FlashResidual(
            mesh, weights, roles[layer], config, attn_norm=norm(layer, "attn"), ffn_norm=norm(layer, "ffn")
        )
        with safe_open(d / f"layer_{layer:02}.safetensors", framework="pt") as f:
            if not inputs:
                initial = [put(t) for t in f.get_tensor("in").split([20480, 4], dim=-1)]
            rows = put(f.get_tensor("engram_rows"), ttnn.bfloat8_b) if roles[layer].engram else None
            inputs.append(
                (op, rows, put(f.get_tensor("attn_out"), ttnn.bfloat16), put(f.get_tensor("mlp_out"), ttnn.bfloat16))
            )
            expected.extend(f.get_tensor(name) for name in ("attn_norm", "ffn_norm"))
            expected.extend(f.get_tensor("out").split([20480, 4], dim=-1))

    def forward():
        observed = []

        def substitute(x, output):
            assert x.dtype == ttnn.bfloat16
            observed.append(x)
            return output

        streams, pre = initial
        prepared = None
        for i, (op, rows, attn, mlp) in enumerate(inputs):
            following = inputs[i + 1][0] if i + 1 < len(inputs) else None
            streams, pre, prepared = op(
                streams,
                pre,
                rows=rows,
                attention=lambda x, a=attn: substitute(x, a),
                ffn=lambda x, m=mlp: substitute(x, m),
                prepared=prepared,
                following=following,
            )
            assert (prepared is not None) == (layers[i] == 1)
            assert streams.dtype == pre.dtype == ttnn.float32
            observed.extend((streams, pre))
        return observed

    for _ in range(2):
        forward()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        outputs = forward()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        prior = []
        for iteration in range(2):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            for i, (tensor, target) in enumerate(zip(outputs, expected, strict=True)):
                got = torch.cat(
                    [ttnn.to_torch(t).reshape(160, -1) for t in ttnn.get_device_tensors(ttnn.from_device(tensor))]
                ).float()
                if iteration:
                    assert torch.equal(prior[i], got)
                    continue
                prior.append(got)
                relative = (got - target).norm() / target.norm()
                print(
                    f"[SC1] layer {layers[i // 4]} residual output {i % 4}, relative L2 {relative.item()}", flush=True
                )
                assert relative <= 0.05
    finally:
        ttnn.release_trace(mesh, trace)
