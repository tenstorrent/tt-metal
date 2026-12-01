# Refinement 5 A/B bench: op launches then stock ttnn.to_layout launches of one production case,
# one process, one profiler session. R5_CASES (comma list of case ids), R5_LAUNCHES (default 4),
# R5_IMPL (op | stock | both, default both), R5_VARIANTS (JSON list of {knob: value} dicts of
# program-descriptor constants; each variant's launches run in order before stock). Read with
#   ops_csv.py summary <csv> --skip-first 1
import os

import pytest

torch = pytest.importorskip("torch")
import ttnn

import json

import sys

import ttnn.operations.g6_to_layout.g6_to_layout  # noqa: F401
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as op_pd
from ttnn.operations.g6_to_layout import g6_to_layout

op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
CASES = {
    "c2031": ((1, 4096, 2560), T, DRAM),
    "c1981": ((8, 4096, 2560), T, DRAM),
    "c1978": ((16, 4096, 2560), T, DRAM),
    "c1984": ((1, 3872, 2560), T, DRAM),
    "c2036": ((1, 1024, 2560), T, DRAM),
    "c2040": ((1, 128, 2560), T, DRAM),
    "c2025": ((1, 32, 512), T, DRAM),
    "c2022": ((8, 1, 1536), RM, DRAM),
    "c1989": ((16, 1, 1536), RM, DRAM),
    "c2024": ((8, 1, 512), RM, DRAM),
    "c283": ((1, 512, 1024, 64), T, DRAM),
    "c305": ((1, 1024, 2048, 64), T, DRAM),
    "c2017": ((1, 160, 2560), T, DRAM),
    "c2009": ((1, 256, 2560), T, DRAM),
    "c2006": ((1, 64, 2560), T, DRAM),
    "c2028": ((8, 128, 2560), T, DRAM),
    "c276": ((1, 128, 128, 256), T, DRAM),
    "c277": ((1, 64, 128, 256), RM, DRAM),
    "c301": ((1, 128, 256, 256), RM, DRAM),
    "c272": ((1, 64, 128, 32), RM, DRAM),
    "c296": ((1, 128, 256, 32), RM, DRAM),
    "c1991": ((16, 1, 512), RM, DRAM),
    "c270": ((1, 1, 1, 512), RM, DRAM),
    "c38": ((1, 128, 256, 256), RM, L1),
    "c30": ((1, 64, 128, 256), RM, L1),
    "c21": ((1, 32, 64, 256), RM, L1),
    "c49": ((1, 128, 256, 128), RM, L1),
    "c2003": ((1, 32, 2560), T, DRAM),
    "c1998": ((2, 128, 2560), T, DRAM),
    "c2012": ((1, 96, 2560), T, DRAM),
    "c1990": ((1, 64, 1536), T, DRAM),
    "c2023": ((1, 32, 1536), T, DRAM),
    "c1992": ((1, 64, 512), T, DRAM),
    "c287": ((1, 256, 128), T, DRAM),
    "c271": ((1, 2048, 128), T, DRAM),
    "c273": ((1, 64, 128, 32), T, DRAM),
    "c292": ((32, 5120), T, DRAM),
    "c2038": ((1, 32, 2560), T, L1),
    "c1993": ((16, 1, 2560), T, DRAM),
    "c2026": ((8, 1, 2560), T, DRAM),
    "c295": ((1, 8192, 128), T, DRAM),
    "c297": ((1, 128, 256, 32), T, DRAM),
    "c274": ((1, 64, 128, 256), T, DRAM),
    "c1995": ((16, 128, 2560), T, DRAM),
    "c1987": ((16, 1024, 2560), T, DRAM),
    "c279": ((1, 128, 256, 256), T, DRAM),
    "c280": ((1, 256, 512, 256), T, DRAM),
    "c2020": ((8, 1024, 2560), T, DRAM),
    "c294": ((1, 131072), T, DRAM),
    "c308": ((1, 2048, 2048, 3), T, DRAM),
    "c304": ((1, 1024, 2048, 128), T, DRAM),
    "c300": ((1, 256, 256, 256), T, DRAM),
    # bfloat8_b input (R3) / output (R6): (shape, layout, memory config, dtype, out dtype)
    "c29": ((1, 32, 64, 256), T, L1, "bf8b", None),
    "c43": ((1, 128, 256, 32), T, L1, "bf8b", None),
    "c16": ((1, 1, 1, 256), RM, DRAM, "bf16", "bf8b"),
}
SEL = [c for c in os.environ.get("R5_CASES", "c2031").split(",") if c]
N = int(os.environ.get("R5_LAUNCHES", "4"))
IMPL = os.environ.get("R5_IMPL", "both")
VARIANTS = json.loads(os.environ.get("R5_VARIANTS", "[{}]"))


@pytest.mark.parametrize("case", SEL)
def test_ab(case, device, monkeypatch):
    shape, layout, mc, *rest = CASES[case]
    in_dtype, out_dtype = rest if rest else ("bf16", None)
    dt = {"bf16": ttnn.bfloat16, "bf8b": ttnn.bfloat8_b}
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=dt[in_dtype], layout=layout, device=device, memory_config=mc)
    if in_dtype == "bf8b":
        x = ttnn.to_torch(tx).to(torch.bfloat16)
    kw = {} if out_dtype is None else {"dtype": dt[out_dtype]}
    target = RM if layout == T else T
    if IMPL in ("op", "both"):
        for variant in VARIANTS:
            for key, value in variant.items():
                assert hasattr(op_pd, key), key
                monkeypatch.setattr(op_pd, key, value)
            op_mod._PLAN_CACHE.clear()
            op_mod._PROGRAM_CACHE.clear()
            for _ in range(N):
                out = g6_to_layout(tx, target, **kw)
            ttnn.synchronize_device(device)
            got = ttnn.to_torch(out)
            assert out_dtype == "bf8b" or torch.equal(
                got.reshape(shape).view(torch.int16), x.view(torch.int16)
            ), variant
            monkeypatch.undo()
    if IMPL in ("stock", "both"):
        for _ in range(N):
            out = ttnn.to_layout(tx, target, **kw)
        ttnn.synchronize_device(device)
