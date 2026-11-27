# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kwalk_issue_rate whole-op confirmation: the op with its compute kernel swapped for a variant (op_<name>/ dir holds a
copy of the compute kernel including the variant kwalk header; reader / writer are symlinks to the op's own).
One dispatch per variant, in OPV_ORDER order (for `run_safe_pytest.sh --profile --no-py-zones`: device kernel ns per
variant in the ops CSV, in order). Every variant's output is checked bit-identical to the first one's.

    OPV_ORDER=base,fold OPV_SHAPE=focus scripts/run_safe_pytest.sh --profile --no-py-zones <this file> --import-mode=prepend
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

HERE = Path(__file__).resolve().parent
ORDER = os.environ.get("OPV_ORDER", "base,fold").split(",")
ABL = os.environ.get("OPV_ABLATE", "")
# shape -> (A, B, chunks, kwargs, b_dtype, fidelity, fp32)
SHAPES = {
    "focus": ((1, 2304, 6144), (6144, 9216), 3, {}, "bf16", "HiFi2", True),
    "img2048": ((1, 2048, 6144), (6144, 9216), 3, {}, "bf16", "HiFi2", True),
    "prompt256": ((1, 256, 6144), (6144, 9216), 3, {}, "bf16", "HiFi2", True),
    "r1_4096x1536x5120": ((1, 4096, 1536), (1536, 5120), 1, {}, "bf16", "HiFi2", True),
    "mid_512x5120x3072": ((1, 512, 5120), (5120, 3072), 3, {}, "bf16", "HiFi2", True),
    "gelu": (
        (1, 2304, 6144),
        (6144, 9216),
        3,
        {"fused_activation": (ttnn.UnaryOpType.GELU, False)},
        "bf16",
        "HiFi2",
        True,
    ),
    "focus_bfp8_lofi16": ((1, 2304, 6144), (6144, 9216), 3, {}, "bfp8", "LoFi", False),
    "focus_hifi4": ((1, 2304, 6144), (6144, 9216), 3, {}, "bf16", "HiFi4", True),
    "mlp_512x5120x16384_bfp8": ((1, 512, 5120), (5120, 16384), 1, {}, "bfp8", "HiFi2", True),
}
SHAPE = os.environ.get("OPV_SHAPE", "focus")


def test_op_variants(device, monkeypatch):
    import torch  # lazy: no global torch import under ttnn/

    a_shape, b_shape, chunks, kw, bdt, fid, fp32 = SHAPES[SHAPE]
    if ABL:
        monkeypatch.setattr(pd, "ABLATE_DEFINES", ABL)
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    bdtype = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[bdt]
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=bdtype, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=fp32, math_approx_mode=True
    )
    tbq = ttnn.to_torch(b).float()
    y = ta.to(torch.bfloat16).float() @ tbq
    if "fused_activation" in kw:
        y = torch.nn.functional.gelu(y)
    ref = y.flatten().double()
    first = None
    real_dir = pd.KERNEL_DIR
    for v in ORDER:
        monkeypatch.setattr(pd, "KERNEL_DIR", real_dir if v == "base" else HERE / f"op_{v}")
        device.disable_and_clear_program_cache()
        outs = g1_minimal_matmul_split(a, b, chunks=chunks, compute_kernel_config=cfg, **kw)
        ttnn.synchronize_device(device)
        got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1).flatten()
        pcc = torch.corrcoef(torch.stack([got.double(), ref]))[0, 1].item()
        rms = ((got.double() - ref).pow(2).mean().sqrt() / ref.std()).item()
        bit = None if first is None else bool(torch.equal(got, first))
        if first is None:
            first = got
        print(f"OPV {SHAPE} {v}: PCC={pcc:.6f} relRMS={rms:.5f} bit_vs_first={bit}")
        if not ABL:
            assert bit is None or bit, f"{v} not bit-identical"
