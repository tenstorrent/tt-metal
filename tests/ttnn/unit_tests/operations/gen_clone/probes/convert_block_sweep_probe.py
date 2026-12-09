# Refinement 4: sweep CONVERT_BLOCKS_PER_CORE_KNOB on the dtype-conversion path (and stock ttnn.clone last).
# CSV rows group sequentially: for each case, LAUNCHES GenericOp rows per knob value in KNOBS order, then
# LAUNCHES CloneOperation rows.
import sys

import pytest
import torch
import ttnn

from ttnn.operations.gen_clone import gen_clone

LAUNCHES = 6
KNOBS = [1, 2, 4, 1000]
CASES = [
    ("f32_to_bf16", [1, 3, 320, 384], ttnn.float32, ttnn.bfloat16),
    ("bf16_to_f32", [1, 3, 320, 384], ttnn.bfloat16, ttnn.float32),
    ("f32_to_bf16_big", [8, 12, 128, 128], ttnn.float32, ttnn.bfloat16),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_sweep(device, case, monkeypatch):
    op_module = sys.modules["ttnn.operations.gen_clone.gen_clone"]
    pd = sys.modules["ttnn.operations.gen_clone.gen_clone_program_descriptor"]
    _, shape, in_dtype, out_dtype = case
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(shape), dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    want = ttnn.to_torch(ttnn.clone(x, dtype=out_dtype))
    for knob in KNOBS:
        monkeypatch.setattr(pd, "CONVERT_BLOCKS_PER_CORE_KNOB", knob)
        monkeypatch.setattr(op_module, "_DESCRIPTOR_CACHE", {})
        for _ in range(LAUNCHES):
            out = gen_clone(x, dtype=out_dtype)
            ttnn.synchronize_device(device)
        assert torch.equal(ttnn.to_torch(out), want)
    for _ in range(LAUNCHES):
        out = ttnn.clone(x, dtype=out_dtype)
        ttnn.synchronize_device(device)
