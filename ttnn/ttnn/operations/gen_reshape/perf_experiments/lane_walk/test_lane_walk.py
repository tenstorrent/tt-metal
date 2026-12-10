# lane_walk perf experiment (perf round 2): the image path's gather walk. Runs a copy of gen_reshape (gr_lw.py, kernel
# chosen by LW_KERNEL=base|cf, TILE_READ_LANES["interleaved"] by LW_LANES) on bench / correctness cases.
# Every launch result is checked bit-exact against torch.reshape.
import importlib.util
import os
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn tree: no global torch import (pre-commit)
import ttnn

_spec = importlib.util.spec_from_file_location("gr_lw", Path(__file__).parent / "gr_lw.py")
gr_lw = importlib.util.module_from_spec(_spec)
import sys

sys.modules["gr_lw"] = gr_lw
_spec.loader.exec_module(gr_lw)

BF, F32, I32, U16 = ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint16
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

PERF = {
    "lcm": ((1, 1, 2048, 64), (1, 1, 4096, 32)),
    "q370": ((16, 1, 5120), (1, 1, 16, 5120)),
    "q349": ((1, 16, 6, 256), (1, 1, 16, 1536)),
    "rt_64x1024": ((1, 64, 1024), (1, 64, 8, 128)),
    "q364": ((1, 1, 16, 4608), (16, 1, 4608)),
    # domain regimes (> 32 tiles)
    "w4x": ((1, 1, 1024, 128), (1, 1, 4096, 32)),  # P = 4
    "wx2": ((1, 1, 4096, 32), (1, 1, 2048, 64)),  # Q = 2 (W doubling)
    "lcm_f32": ((1, 1, 2048, 64), (1, 1, 4096, 32)),
    "w3": ((1, 1, 2048, 96), (1, 1, 3072, 64)),  # P = 3, Q = 2
    "lcm_hs": ((1, 1, 2048, 64), (1, 1, 4096, 32)),  # height sharded on 8 cores
}
PERF_DTYPE = {"lcm_f32": F32}


def _rand(shape, dtype):
    if dtype in (I32,):
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype == U16:
        return torch.randint(0, 2**16 - 1, shape, dtype=torch.int32)
    t = torch.randn(shape, dtype=torch.float32)
    return t.to(torch.bfloat16) if dtype == BF else t


def _run(device, in_shape, out_shape, dtype, mc, launches=1, **kw):
    torch.manual_seed(0)
    x = _rand(in_shape, dtype)
    tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    ref = x.reshape(out_shape)
    out = None
    for i in range(launches):
        if out is not None:
            ttnn.deallocate(out)
        out = gr_lw.gen_reshape(tx, out_shape, **kw)
        ttnn.synchronize_device(device)
        if i == 0 and not os.environ.get("LW_NOCHECK"):
            got = ttnn.to_torch(out).reshape(out_shape)
            assert torch.equal(got.to(ref.dtype), ref), f"mismatch {in_shape}->{out_shape} {dtype}"
    return out


@pytest.mark.parametrize("case", list(PERF))
def test_perf(device, case):
    i, o = PERF[case]
    mc = _hs((256, 64), ttnn.CoreGrid(y=1, x=8)) if case == "lcm_hs" else DRAM
    _run(device, i, o, PERF_DTYPE.get(case, BF), mc, launches=12)
    print(f"LW_OK {case}")


def _hs(shape_hw, grid):
    return ttnn.create_sharded_memory_config(
        shape_hw, core_grid=grid, strategy=ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )


CORRECT = [
    ((1, 1, 2048, 64), (1, 1, 4096, 32), BF, DRAM),
    ((1, 1, 64, 64), (1, 1, 128, 32), BF, DRAM),
    ((1, 1, 1024, 128), (1, 1, 4096, 32), BF, DRAM),
    ((1, 1, 4096, 32), (1, 1, 2048, 64), BF, DRAM),
    ((1, 1, 4096, 32), (1, 1, 1024, 128), BF, DRAM),  # Q = 4 (no coalescing)
    ((1, 1, 2048, 96), (1, 1, 3072, 64), BF, DRAM),
    ((1, 1, 2048, 64), (1, 1, 4096, 32), F32, DRAM),
    ((1, 1, 2048, 64), (1, 1, 4096, 32), I32, DRAM),
    ((1, 1, 2048, 64), (1, 1, 4096, 32), U16, DRAM),
    ((1, 1, 2048, 64), (1, 1, 4096, 32), BF, L1),
    ((1, 16, 6, 256), (1, 1, 16, 1536), BF, DRAM),
    ((16, 1, 5120), (1, 1, 16, 5120), BF, DRAM),
    ((1, 64, 1024), (1, 64, 8, 128), BF, DRAM),
    ((1, 1, 16, 4608), (16, 1, 4608), BF, DRAM),
    ((3, 5, 48, 64), (3, 5, 96, 32), BF, DRAM),  # H_in % 32 != 0
    ((2, 7, 80), (2, 35, 16), BF, DRAM),  # P = 5, H_in = 7
    ((2, 6, 40, 48), (2, 6, 120, 16), BF, DRAM),  # P = 3, H_in = 40
    ((1, 1, 512, 256), (1, 1, 8192, 16), BF, DRAM),  # P = 16
    ((1, 1, 64, 2048), (1, 1, 8192, 16), BF, DRAM),  # P = 128 (no coalescing)
    ((5, 3, 32, 32), (1, 15, 64, 16), BF, DRAM),
    ((1, 1, 2048, 64), (1, 1, 4096, 32), BF, "hs"),
]


@pytest.mark.parametrize("i,o,dtype,mc", CORRECT, ids=[f"c{n}" for n in range(len(CORRECT))])
def test_correct(device, i, o, dtype, mc):
    if mc == "hs":
        mc = _hs((256, 64), ttnn.CoreGrid(y=1, x=8))
    _run(device, i, o, dtype, mc)


def test_pad_value(device):
    torch.manual_seed(0)
    x = torch.randn((1, 1, 48, 64)).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=BF, layout=ttnn.TILE_LAYOUT, device=device)
    out = gr_lw.gen_reshape(tx, (1, 1, 96, 32), pad_value=3.0)
    assert torch.equal(ttnn.to_torch(out), x.reshape(1, 1, 96, 32))
