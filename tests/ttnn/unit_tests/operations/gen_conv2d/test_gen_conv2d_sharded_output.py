# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sharded output memory_config (Refinement 11): BLOCK / WIDTH / HEIGHT sharded outputs, ROW_MAJOR and TILE.

Found by the bench (cases 021, 039): a ROW_MAJOR output sharded along channels (BLOCK with more than one
channel shard, WIDTH) came back wrong (PCC ~0). Checked against torch, every output pixel.
"""

import pytest
import torch

import ttnn
from ttnn.operations.gen_conv2d import gen_conv2d

pytestmark = pytest.mark.use_module_device({"l1_small_size": 16384})


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _mem(layout, grid, shape):
    tml = {
        "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    }[layout]
    return ttnn.MemoryConfig(tml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


def _run(device, *, N, H, W, Ci, Co, out_mem, out_layout, in_mem=None, relu=False, w_dtype=None, fidelity=None):
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci).bfloat16()
    w = torch.randn(Co, Ci, 3, 3)
    b = torch.randn(1, 1, 1, Co)
    ref = torch.nn.functional.conv2d(x.float().permute(0, 3, 1, 2), w, b.reshape(-1), padding=1).permute(0, 2, 3, 1)
    if relu:
        ref = torch.relu(ref)
    t = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, Ci),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if in_mem is not None:
        t = ttnn.to_memory_config(t, in_mem)
    compute = None
    if fidelity is not None:
        compute = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=False
        )
    out = gen_conv2d(
        input_tensor=t,
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(b, ttnn.bfloat16),
        device=device,
        in_channels=Ci,
        out_channels=Co,
        batch_size=N,
        input_height=H,
        input_width=W,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=w_dtype,
            output_layout=out_layout,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None,
        ),
        compute_config=compute,
        memory_config=out_mem,
    )
    mc = out.memory_config()
    assert mc.memory_layout == out_mem.memory_layout and mc.buffer_type == ttnn.BufferType.L1
    assert list(mc.shard_spec.shape) == list(out_mem.shard_spec.shape)
    assert out.layout == out_layout
    got = ttnn.to_torch(out).float().reshape(N, H, W, -1)[..., :Co]
    bar = 0.98 if w_dtype == ttnn.bfloat8_b else 0.99
    assert _pcc(got, ref) >= bar, _pcc(got, ref)
    # every output pixel: a misplaced shard row or column shows here
    d = (got - ref).reshape(-1, Co).norm(dim=1)
    rn = ref.reshape(-1, Co).norm(dim=1) + 1e-3 * ref.norm() / (N * H * W) ** 0.5
    worst = (d / rn).max().item()
    assert worst < 0.1, f"pixel {(d / rn).argmax().item()} rel err {worst}"


# (id, Co, out layout, grid (x0, y0, x1, y1), shard shape); 16x16 output = 256 rows
_OUT = [
    ("block_2col", 64, "block", (0, 0, 1, 7), [32, 32]),
    ("block_2col_grid_oversize", 64, "block", (0, 0, 1, 9), [32, 32]),  # 10 grid rows, 8 shards used (bench 039)
    ("block_4col", 128, "block", (0, 0, 3, 7), [32, 32]),
    ("block_1col", 64, "block", (0, 0, 0, 7), [32, 64]),
    ("block_2col_64", 128, "block", (0, 0, 1, 3), [64, 64]),
    ("width_2", 64, "width", (0, 0, 1, 0), [256, 32]),
    ("width_4", 128, "width", (0, 0, 3, 0), [256, 32]),
    ("height_8", 64, "height", (0, 0, 7, 0), [32, 64]),
]


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
@pytest.mark.parametrize("oid, Co, layout, grid, shape", _OUT, ids=[o[0] for o in _OUT])
def test_sharded_output_dram_input(device, oid, Co, layout, grid, shape, out_layout):
    _run(device, N=1, H=16, W=16, Ci=64, Co=Co, out_mem=_mem(layout, _grid(*grid), shape), out_layout=out_layout)


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
def test_block_input_block_output(device, out_layout):
    in_mem = _mem("block", _grid(0, 0, 1, 7), [32, 32])
    _run(
        device,
        N=1,
        H=16,
        W=16,
        Ci=64,
        Co=64,
        in_mem=in_mem,
        out_mem=_mem("block", _grid(0, 0, 1, 7), [32, 32]),
        out_layout=out_layout,
    )


def test_bench_039(device):
    # diffusion-drive conv2d-039 as the bench calls it: block input [26, 8] on 8 x 10, block output [32, 32] on 2 x 10
    _run(
        device,
        N=1,
        H=16,
        W=16,
        Ci=64,
        Co=64,
        in_mem=_mem("block", _grid(0, 0, 7, 9), [26, 8]),
        out_mem=_mem("block", _grid(0, 0, 1, 9), [32, 32]),
        out_layout=ttnn.ROW_MAJOR_LAYOUT,
        relu=True,
        fidelity=ttnn.MathFidelity.HiFi4,
    )


def test_bench_021(device):
    # stable-diffusion-v1.4 conv2d-021: N 2, 16x16, 1920 -> 1280, bf8 weights, block input [52, 176] on 11 x 10,
    # block output [64, 128] on 10 x 10 (8 row shards used)
    _run(
        device,
        N=2,
        H=16,
        W=16,
        Ci=1920,
        Co=1280,
        in_mem=_mem("block", _grid(0, 0, 10, 9), [52, 176]),
        out_mem=_mem("block", _grid(0, 0, 9, 9), [64, 128]),
        out_layout=ttnn.ROW_MAJOR_LAYOUT,
        w_dtype=ttnn.bfloat8_b,
        fidelity=ttnn.MathFidelity.HiFi2,
    )
