"""Bitwise correctness of the shift_runs variants on geometries the production sweep does not reach:
full-tile row shifts (rv = 32), partial last tile rows, col_realign (c != 0), narrow last column with a
row shift, 32-bit dtypes, L1 interleaved. Variant comes from env (G6_SHIFT_MODE, G6_MERGE_GAP, ...)."""
import importlib

import pytest
import ttnn

torch = importlib.import_module("torch")  # not a global `import torch` (ttnn tree rule)

exp = importlib.import_module("ttnn.operations.g6_slice.perf_experiments.shift_runs.exp.g6_slice")

CASES = [
    # shape, starts, ends
    ((1, 1, 128, 128), (0, 0, 5, 0), (1, 1, 128, 128)),  # off 5, rv 32 + last partial
    ((1, 1, 128, 128), (0, 0, 17, 0), (1, 1, 100, 128)),  # off 17, partial last
    ((1, 1, 100, 96), (0, 0, 3, 0), (1, 1, 70, 96)),
    ((2, 3, 64, 64), (1, 1, 31, 0), (2, 3, 64, 64)),  # off 31
    ((1, 1, 64, 72), (0, 0, 3, 0), (1, 1, 40, 72)),  # narrow last col (8) + shift
    ((1, 1, 64, 72), (0, 0, 0, 0), (1, 1, 40, 72)),  # narrow last col, off 0, partial
    ((1, 1, 64, 128), (0, 0, 0, 5), (1, 1, 64, 128)),  # col_realign c 5
    ((1, 1, 64, 128), (0, 0, 7, 20), (1, 1, 50, 100)),  # col_realign c 20 + row shift
    ((1, 1, 64, 128), (0, 0, 9, 16), (1, 1, 10, 128)),  # col_realign c 16, rv 1
    ((1, 1, 64, 4096), (0, 0, 33, 0), (1, 1, 34, 4096)),  # rv 1 off 1, many pages
    ((1, 1, 64, 4096), (0, 0, 40, 0), (1, 1, 42, 4096)),  # rv 2
]


@pytest.fixture(scope="module")
def device():
    # Self-contained (run from a copy outside the repo tree: pytest under ttnn/ttnn double-imports ttnn).
    dev = ttnn.open_device(device_id=0)
    yield dev
    ttnn.close_device(dev)


DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.int32]
MEMS = [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]


@pytest.mark.parametrize("mem", MEMS, ids=["dram", "l1"])
@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp32", "int32"])
@pytest.mark.parametrize("case", CASES, ids=[str(i) for i in range(len(CASES))])
def test_shift(device, case, dtype, mem):
    shape, starts, ends = case
    torch.manual_seed(0)
    if dtype == ttnn.int32:
        x = torch.randint(-(2**30), 2**30, shape, dtype=torch.int32)
    else:
        x = torch.randn(shape, dtype=torch.float32)
        if dtype == ttnn.bfloat16:
            x = x.to(torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    ref = x[tuple(slice(b, e) for b, e in zip(starts, ends))]
    for _ in range(2):  # second call: plan-cache hit
        out = ttnn.to_torch(exp.g6_slice(xt, list(starts), list(ends)))
        assert out.shape == ref.shape
        assert torch.equal(
            out.view(-1).view(torch.int16 if out.dtype == torch.bfloat16 else torch.int32),
            ref.contiguous().view(-1).view(torch.int16 if ref.dtype == torch.bfloat16 else torch.int32),
        )
