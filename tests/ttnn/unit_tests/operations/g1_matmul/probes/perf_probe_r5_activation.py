# Refinement 5 perf probe (not collected by the unit suite: run by path under --profile).
# Device kernel time of the final-pack activations and of the cb_partials UnpackToDestFp32 tag vs the TF32 reload,
# and of a float32 B vs a bf16 B, on multi-K-block fp32-DEST walks (helper walk and raw walk).
import math

import pytest
import torch
import ttnn

import ttnn.operations.g1_matmul.g1_matmul_program_descriptor as pd
from ttnn.operations.g1_matmul import g1_matmul

SHAPES = [((1, 1024, 2048), (2048, 1024)), ((1, 64, 8192), (8192, 256)), ((1, 512, 4096), (4096, 2048))]
IDS = ["1024x2048x1024", "64x8192x256", "512x4096x2048"]


@pytest.mark.parametrize("shapes", SHAPES, ids=IDS)
@pytest.mark.parametrize(
    "activation,u2d,wdt",
    [
        (None, False, "bf16"),
        (None, True, "bf16"),
        ("relu", True, "bf16"),
        ("silu", True, "bf16"),
        ("gelu", True, "bf16"),
        (None, True, "fp32"),
    ],
    ids=["none-tf32reload", "none", "relu", "silu", "gelu", "none-fp32B"],
)
def test_probe(device, monkeypatch, shapes, activation, u2d, wdt):
    monkeypatch.setattr(pd, "PARTIALS_UNPACK_TO_DEST", u2d)
    a_l, b_l = shapes
    A = ttnn.from_torch(torch.randn(a_l), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    B = ttnn.from_torch(
        torch.randn(b_l) / math.sqrt(a_l[-1]),
        dtype=ttnn.float32 if wdt == "fp32" else ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    g1_matmul(A, B, activation=activation)
