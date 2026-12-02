"""Refinement 6 A/B: the forms this refinement adds where native launches a program, native vs g6_reshape in one
profiler session. Run under `scripts/run_safe_pytest.sh --profile --no-py-zones`: each test makes two native calls then
two g6 calls (the second of each is the reading; the first absorbs per-program first-call costs), so the ops CSV holds
native, native, g6, g6 per case in parametrize order. Without the profiler it is a correctness pin (bit-exact vs native).
"""
import pytest
import torch
import ttnn

from ttnn.operations.g6_reshape import g6_reshape

from .test_model_call_forms import BF16, DRAM, I32, L1, RM, TILE, _bits, _input

PERF_FORMS = [
    ("l1-tile-facerow", (1, 16, 6, 256), BF16, TILE, L1, (1, 1, 16, 1536)),
    ("l1-tile-16x5120", (16, 1, 5120), BF16, TILE, L1, (1, 1, 16, 5120)),
    ("l1-tile-16x64", (16, 1, 64), BF16, TILE, L1, (1, 1, 16, 64)),
    ("l1-tile-elemrun-fp32", (1, 185), ttnn.float32, TILE, L1, (1, 1, 185, 1)),
    ("l1-rm-int32-4096", (1, 4096), I32, RM, L1, (4096, 1)),
    ("l1-rm-int32-1000", (1, 1000), I32, RM, L1, (1000, 1)),
    ("l1-rm-bf16-7x96", (7, 96), BF16, RM, L1, (14, 48)),
    ("dram-tile-facerow", (1, 16, 6, 256), BF16, TILE, DRAM, (1, 1, 16, 1536)),
    ("l1-rm-bf16-64x64", (64, 64), BF16, RM, L1, (32, 128)),
    ("l1-rm-int32-8x1", (8, 1), I32, RM, L1, (8,)),
    ("l1-rm-int32-16", (16,), I32, RM, L1, (4, 4)),
    ("l1-rm-int32-1x256", (1, 256), I32, RM, L1, (256, 1)),
    ("l1-rm-fp32-32x32", (32, 32), ttnn.float32, RM, L1, (16, 64)),
    ("l1-rm-bf16-128x512", (128, 512), BF16, RM, L1, (256, 256)),
    ("dram-rm-bf16-128x512", (128, 512), BF16, RM, DRAM, (256, 256)),
    ("l1-tile-bf16-64x128", (1, 64, 128), BF16, TILE, L1, (1, 128, 64)),
    ("l1-tile-bf16-1x8x64", (1, 1, 8, 64), BF16, TILE, L1, (8, 1, 64)),
    ("dram-rm-bf16-32x64", (32, 64), BF16, RM, DRAM, (64, 32)),
    ("dram-rm-bf16-7x96", (7, 96), BF16, RM, DRAM, (14, 48)),
    ("dram-rm-fp32-2x33x40", (2, 33, 40), ttnn.float32, RM, DRAM, (66, 40)),
]


@pytest.mark.parametrize("form", PERF_FORMS, ids=[f[0] for f in PERF_FORMS])
def test_ab_native_vs_g6(device, form):
    _, in_shape, dtype, layout, placement, shape = form
    x = _input(device, in_shape, dtype, layout, placement)
    refs = [ttnn.reshape(x, list(shape)) for _ in range(2)]
    gots = [g6_reshape(x, list(shape)) for _ in range(2)]
    for got in gots:
        assert torch.equal(_bits(got), _bits(refs[0]))
