# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu R3 ablation floors (profiling only; no correctness assert). Swaps the op's kernels for the
ablation_kernels/ pair at G6_ABL_MODE (see ablation_reader.cpp) on the real descriptor/plan, so the floor
is measured on the same grid, CBs and args. Run under `run_safe_pytest.sh --profile` and read DEVICE
KERNEL DURATION rows in test order."""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu
from ttnn.operations.g6_triu import g6_triu_program_descriptor as pd

ABL_DIR = os.path.join(os.path.dirname(__file__), "ablation_kernels")
SHAPES = {"c1": ((1, 1, 512, 512), 1), "c4": ((1, 1, 512, 512), 0), "c2": ((1, 1, 2048, 2048), 1)}
MODES = [int(m) for m in os.environ.get("G6_ABL_MODES", "0,1,2,3,4").split(",")]
CASES = os.environ.get("G6_ABL_CASES", "c1").split(",")
REPS = list(range(int(os.environ.get("G6_ABL_REP", "1"))))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("rep", REPS)
def test_ablation(rep, case, mode, device, monkeypatch):
    orig = pd._build_program_descriptor

    def build(plan, inp, out):
        desc = orig(plan, inp, out)
        for k, name in zip(desc.kernels, ("ablation_reader.cpp", "ablation_writer.cpp")):
            k.kernel_source = os.path.join(ABL_DIR, name)
            k.defines = [("G6_ABL_MODE", str(mode)), ("G6_NB", os.environ.get("G6_NB", "8"))]
        return desc

    monkeypatch.setattr(pd, "_build_program_descriptor", build)
    monkeypatch.setattr(pd, "_DESCRIPTOR_CACHE", {})
    shape, diagonal = SHAPES[case]
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(g6_triu(x_dev, diagonal))
