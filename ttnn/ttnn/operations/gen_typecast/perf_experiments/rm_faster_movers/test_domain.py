"""rm_faster_movers domain check: R2 (ROW_MAJOR) arms x row sizes x blocks x buffers through the experiment kernels,
bit-exact against torch.Tensor.to. Variant = env (default RMF_PCOMPACT=3, RMF_PEXPAND=2)."""
import os

if os.environ.get("RMF_GRAD", "0") != "1":
    os.environ.setdefault("RMF_PCOMPACT", "3")
    os.environ.setdefault("RMF_PEXPAND", "2")
import rmf_patch  # noqa: E402,F401

import importlib  # noqa: E402
import pytest  # noqa: E402

torch = importlib.import_module("torch")  # noqa: E402  experiment bench, not ttnn package code
import ttnn  # noqa: E402

from ttnn.operations.gen_typecast import gen_typecast  # noqa: E402

pd = rmf_patch._pd  # the descriptor module in use (graduate copy under RMF_GRAD=1)
import importlib  # noqa: E402

op_mod = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
_T = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint8: torch.uint8,
    ttnn.uint16: torch.int32,
}


def make(shape, src):
    torch.manual_seed(11)
    if src == ttnn.bfloat16:
        return (torch.rand(shape) * 300 - 20).to(torch.bfloat16)
    if src == ttnn.float32:
        return torch.randn(shape) * 1000
    if src == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int64).to(torch.int32)
    return torch.randint(0, 2**16, shape, dtype=torch.int32)  # uint16 values


def check(device, shape, src, dst, mem=DRAM):
    x = make(shape, src)
    tt_x = ttnn.from_torch(x, dtype=src, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    out = gen_typecast(tt_x, dst)
    assert op_mod.last_plan["regime"] == "rm_pseudo_tile_stream"
    a = ttnn.to_torch(out)
    if dst == ttnn.uint8:
        e = x.float().to(torch.int64) & 0xFF
        assert torch.equal(a.to(torch.int64) & 0xFF, e)
    elif dst == ttnn.int32:
        e = x.to(torch.int32) if src != ttnn.uint16 else x
        assert torch.equal(a.to(torch.int32), e.to(torch.int32))
    else:
        e = x.to(_T[dst])
        assert torch.equal(
            a.view(-1).to(_T[dst]).view(torch.int32 if dst == ttnn.float32 else torch.int16),
            e.reshape(-1).view(torch.int32 if dst == ttnn.float32 else torch.int16),
        )
    return op_mod.last_plan


ARMS = [
    (ttnn.bfloat16, ttnn.uint8),
    (ttnn.bfloat16, ttnn.float32),
    (ttnn.bfloat16, ttnn.int32),
    (ttnn.float32, ttnn.bfloat16),
    (ttnn.int32, ttnn.bfloat16),
    (ttnn.uint16, ttnn.int32),
]
WIDTHS = [1, 2, 3, 5, 7, 8, 13, 31, 33, 100, 1000]


@pytest.mark.parametrize("w", WIDTHS)
@pytest.mark.parametrize("arm", ARMS, ids=lambda a: f"{a[0]}-{a[1]}".replace("DataType.", ""))
def test_widths(device, arm, w):
    rows = max(1, 60000 // w)
    check(device, (rows, w), *arm)


@pytest.mark.parametrize("cap", [1, 3])
@pytest.mark.parametrize("shape", [(1, 400, 300, 3), (7, 3333, 5), (2, 9999, 7)])
def test_multi_block_ragged(device, cap, shape, monkeypatch):
    monkeypatch.setattr(pd, "BLOCK_TILES_CAP", cap)
    plan = check(device, shape, ttnn.bfloat16, ttnn.uint8)
    if cap == 1:
        assert plan["core_rows_max"] > plan["rows_per_block"]


@pytest.mark.parametrize("shape", [(2, 50, 3), (1, 3000, 5), (64, 13)])
def test_l1(device, shape):
    check(device, shape, ttnn.bfloat16, ttnn.uint8, L1)


def test_tiny(device):
    check(device, (1, 3), ttnn.bfloat16, ttnn.uint8)
    check(device, (5, 1), ttnn.int32, ttnn.bfloat16)


def test_f317(device):
    check(device, (1, 1024, 1024, 3), ttnn.bfloat16, ttnn.uint8)
