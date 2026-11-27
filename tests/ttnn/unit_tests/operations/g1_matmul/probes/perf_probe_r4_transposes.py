# Refinement 4 perf probe (not collected by the unit suite: run by path under --profile).
# Device kernel time of the transposed page maps / transpose phase vs the untransposed walk, same logical shape.
import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_matmul import g1_matmul

SHAPES = [((1, 1024, 2048), (2048, 1024)), ((8, 512, 256), (8, 256, 512))]


@pytest.mark.parametrize("shapes", SHAPES, ids=["1024x2048x1024", "b8_512x256x512"])
@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
def test_probe(device, shapes, ta, tb):
    a_l, b_l = shapes
    a_s = a_l[:-2] + (a_l[-1], a_l[-2]) if ta else a_l
    b_s = b_l[:-2] + (b_l[-1], b_l[-2]) if tb else b_l
    A = ttnn.from_torch(torch.randn(a_s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    B = ttnn.from_torch(
        torch.randn(b_s) / math.sqrt(a_l[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    g1_matmul(A, B, transpose_a=ta, transpose_b=tb)
