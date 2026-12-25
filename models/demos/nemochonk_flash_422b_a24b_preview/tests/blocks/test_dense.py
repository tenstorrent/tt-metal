# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash 4x4 stage. Compare each TT block with independent PyTorch inputs."""

import os

import pytest
import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.mlp import TtDenseMlp
from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import TtWideRead
from models.demos.nemochonk_flash_422b_a24b_preview.tt.residual import TtWideWrite


def check(name, actual, expected):
    assert actual.shape == expected.shape
    a, b = actual.float().flatten(), expected.float().flatten()
    pcc = torch.corrcoef(torch.stack((a, b)))[0, 1]
    error = torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b)
    print(f"{name} PCC={pcc.item():.7f} NRMSE={error.item():.7f}")
    assert torch.isfinite(a).all() and pcc >= 0.99 and error <= 0.10


@stage_mesh
@pytest.mark.parametrize("chunks", [1, 4])
def test_dense_stage(mesh_device, device_params, chunks):
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[0]
    )
    w = ref.w[0]
    rows = 2560 * chunks
    h = torch.randn((rows, 3, ref.H), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(31))

    # Pack all three local stream slices next to one another within each TP column.
    def pack(x):
        return x.view(rows, 3, 4, -1).transpose(1, 2).reshape(1, 1, rows, -1)

    def upload(x, dims, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            x,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            dtype=dtype,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims),
        )

    def read(x, dim=3):
        assert x.dtype == ttnn.bfloat16
        return ttnn.to_torch(
            x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, dim))
        )

    stream = upload(pack(h), (2, 3))
    logit = w["ffn_connection.reader.read_logit"]
    gamma = w["ffn_norm.weight"]
    read_norm = TtWideRead(mesh, logit, gamma, ref.eps)
    x = ref._read(h.reshape(-1, ref.H), logit, gamma).bfloat16()
    check("read", read(read_norm(stream), 0), x.view(1, 1, rows, -1).expand(4, -1, -1, -1))
    local_read = TtWideRead(mesh, logit, gamma, ref.eps, sharded=True)
    check("sharded norm", read(local_read(stream)), x.view(1, 1, rows, -1))
    w1, w2 = w["ffn.ffn.w1.weight"], w["ffn.ffn.w2.weight"]
    mlp = TtDenseMlp(mesh, w1, w2, ref.clamp)
    assert mlp.mm_cfg.math_fidelity == ttnn.MathFidelity.HiFi4 and mlp.mm_cfg.fp32_dest_acc_en
    assert mlp.w1.dtype == mlp.w2.dtype == ttnn.bfloat8_b
    # Check rounding before W2 can hide a change in the activation.
    if chunks == 1:
        h_fp32 = upload(torch.linspace(-40, 40, 128 * 512).reshape(1, 1, 128, 512), (2, 3), ttnn.float32)
        op, unary = ttnn.UnaryOpType, ttnn.UnaryWithParam
        cap = [
            unary(op.MUL_UNARY_SFPU, 1.0 / ref.clamp),
            unary(op.TANH, 0.0),
            unary(op.MUL_UNARY_SFPU, ref.clamp),
        ]
        rounded = ttnn.typecast(ttnn.unary_chain(h_fp32, cap), ttnn.bfloat16)
        separate = ttnn.unary_chain(rounded, [unary(op.RELU), unary(op.SQUARE)])
        fused = ttnn.unary_chain(h_fp32, mlp.activation)
        torch.testing.assert_close(read(fused), read(separate), atol=0, rtol=0)
        ttnn.deallocate(h_fp32)
        ttnn.deallocate(rounded)
        ttnn.deallocate(separate)
        ttnn.deallocate(fused)
    y = ref._mlp(x.float(), w1, w2).bfloat16().view(1, 1, rows, -1)
    inputs = x.view(1, 1, rows, -1)
    actual = read(mlp(upload(inputs, (2, 3))))
    check("dense", actual, y)
    if chunks == 4:
        # Each SP row holds 640 tokens from each lane, in lane order. Use
        # distinct inputs so a lane permutation cannot pass this comparison.
        def lanes(tensor):
            return tensor.view(4, chunks, 640, -1).unbind(1)

        for lane_x, lane_y in zip(lanes(inputs), lanes(actual), strict=True):
            serial = read(mlp(upload(lane_x.reshape(1, 1, 2560, -1), (2, 3))))
            torch.testing.assert_close(lane_y, serial.view_as(lane_y), atol=0, rtol=0)
    write = TtWideWrite(
        mesh,
        w["ffn_connection.writer.write_logit"],
        w["ffn_connection.writer.discount.retention_logit"],
        ref.max_forget,
    )
    expected = ref._write(h.reshape(-1, ref.H), y.reshape(rows, -1), "ffn_connection", w)
    check("write", read(write(stream, upload(y, (2, 3)))), pack(expected))
