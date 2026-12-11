# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: TT_LLK2_TRACE_DIR=<dir> [TT_LLK2=1] pytest tools/llk2_regen/tests/test_llk2_trace.py

Single-chip proof workload for the LLK 2.0 trace and detection hooks: a matmul, a softmax and an eltwise add, each
launched twice (the second launch is a program-cache hit, so the launch hook must count 2 while the compile hook sees
one program). With TT_LLK2_TRACE_DIR set the hooks log every compute kernel and launch; with TT_LLK2=1 the detection
hook prints LLK2_SWITCH_ACTIVE once and one LLK2_SWITCH_MISS per distinct 1.0 compute kernel.
"""
import pytest
import torch

import ttnn

REPEATS = 2


def _check(a, b, pcc=0.99):
    a = a.flatten().to(torch.float32)
    b = b.flatten().to(torch.float32)
    r = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    assert r >= pcc, f"pcc {r}"


def run_workload(device):
    """The traced ops. A module-level public function, so the llk2_trace_parts plugin can tag it with a part
    (e.g. TT_LLK2_TRACE_PARTS='proof=tools/llk2_regen/tests/test_llk2_trace.py')."""
    torch.manual_seed(0)
    a = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    b = torch.randn(1, 1, 128, 96, dtype=torch.bfloat16)
    c = torch.randn(1, 1, 64, 96, dtype=torch.bfloat16)
    ta = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, layout=ttnn.TILE_LAYOUT, device=device)
    tc = ttnn.from_torch(c, layout=ttnn.TILE_LAYOUT, device=device)
    for _ in range(REPEATS):
        mm = ttnn.matmul(ta, tb)
        sm = ttnn.softmax(mm, dim=-1)
        out = ttnn.add(sm, tc)
    ref_mm = a.float() @ b.float()
    ref = torch.softmax(ref_mm, dim=-1) + c.float()
    return ttnn.to_torch(mm), ref_mm, ttnn.to_torch(out), ref


def test_llk2_trace_ops(device):
    mm, ref_mm, out, ref = run_workload(device)
    _check(mm, ref_mm)
    _check(out, ref)
