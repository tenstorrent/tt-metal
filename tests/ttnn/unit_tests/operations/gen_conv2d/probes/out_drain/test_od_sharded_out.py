"""out_drain: the sharded-output matrix of test_gen_conv2d_sharded_output.py with TILE input (so the plan reads
window fills on the writer and the out_drain rule moves the drain to the reader). Run with -p od_plugin."""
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


_OUT = [
    ("block_2col", 64, "block", (0, 0, 1, 7), [32, 32]),
    ("block_4col", 128, "block", (0, 0, 3, 7), [32, 32]),
    ("block_1col", 64, "block", (0, 0, 0, 7), [32, 64]),
    ("block_2col_64", 128, "block", (0, 0, 1, 3), [64, 64]),
    ("width_2", 64, "width", (0, 0, 1, 0), [256, 32]),
    ("width_4", 128, "width", (0, 0, 3, 0), [256, 32]),
    ("height_8", 64, "height", (0, 0, 7, 0), [32, 64]),
]


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
@pytest.mark.parametrize("oid, Co, layout, grid, shape", _OUT, ids=[o[0] for o in _OUT])
def test_tile_in_sharded_out(device, oid, Co, layout, grid, shape, out_layout):
    N, H, W, Ci = 1, 16, 16, 64
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci).bfloat16()
    w = torch.randn(Co, Ci, 3, 3)
    b = torch.randn(1, 1, 1, Co)
    ref = torch.nn.functional.conv2d(x.float().permute(0, 3, 1, 2), w, b.reshape(-1), padding=1).permute(0, 2, 3, 1)
    t = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, Ci),
        ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_mem = _mem(layout, _grid(*grid), shape)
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
        conv_config=ttnn.Conv2dConfig(output_layout=out_layout),
        memory_config=out_mem,
    )
    mc = out.memory_config()
    assert mc.memory_layout == out_mem.memory_layout and mc.buffer_type == ttnn.BufferType.L1
    got = ttnn.to_torch(out).float().reshape(N, H, W, -1)[..., :Co]
    assert _pcc(got, ref) >= 0.99, _pcc(got, ref)
    d = (got - ref).reshape(-1, Co).norm(dim=1)
    rn = ref.reshape(-1, Co).norm(dim=1) + 1e-3 * ref.norm() / (N * H * W) ** 0.5
    assert (d / rn).max().item() < 0.1
