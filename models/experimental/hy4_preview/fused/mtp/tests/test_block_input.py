# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's block input in the device's form (fused/mtp/block_input.py).

test_host_form     T[t] + r (h H'^T) is reference/mtp.py's project (the checkpoint's tensors, random rows).
test_hidden_chip   rung 1 of the hidden half on the device: ONE chip's share (its 192 input columns of h, 48 units of
                   fused/projections, the rows' scalars in the parameter page; its partial of all 6,144 output
                   columns) as a stand-alone program, on rows of a recorded final normed hidden, against exact
                   arithmetic on the stored weights and against the fp32 share. Mock: compiled.

    HY4_BI_CHIPS (0,13,31: whose share; each runs on the one device the fixture opens)   HY4_BI_FMT (bfp8)
    HY4_PROJ_FIDELITY (the projections' tests' switch; "recommended" is what the model's groups run)
Lines start with HY4_G50D.
"""

import os

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.mtp import block_input as BI
from models.experimental.hy4_preview.fused.mtp import weights as W

CHIPS = [int(v) for v in os.environ.get("HY4_BI_CHIPS", "0,13,31").split(",")]
FMT = os.environ.get("HY4_BI_FMT", "bfp8")
REF = os.environ.get("HY4_MTP_REF", "/mnt/data/zni/hy4/kernel/goal50/draft/ref")
REC = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")


@pytest.fixture(scope="module")
def parts():
    if not os.environ.get("HY4_HF_MODEL"):
        pytest.skip("HY4_HF_MODEL is not set")
    return BI.Parts()


def recorded_rows(n=8, name="C"):
    path = f"{REC}/{name}/seq0_greedy.pt"
    if not os.path.isfile(path):
        pytest.skip(f"no recording {path}")
    seq = torch.load(path, weights_only=False)
    N = int(seq["prompt_len"])
    return seq["hidden"][N : N + n].float()  # (BF16 values: the recording's dtype)


def test_host_form(parts):
    from models.experimental.hy4_preview.reference import mtp as M

    g = torch.Generator().manual_seed(3)
    hidden = recorded_rows()
    emb = torch.randn(8, BI.HIDDEN, generator=g) * 0.02
    layer = M.Hy4MTP.__new__(M.Hy4MTP)  # (project needs the four tensors only)
    torch.nn.Module.__init__(layer)
    layer.cfg = M.MTPConfig()
    layer.enorm, layer.hnorm = torch.nn.Parameter(parts.enorm), torch.nn.Parameter(parts.hnorm)
    layer.eh_proj = torch.nn.Parameter(torch.cat((parts.E, parts.H), dim=1))
    with torch.no_grad():
        want = layer.project(hidden, emb, torch.arange(1, 9))
    exact = parts.table_rows(emb) + parts.scale(hidden)[:, None] * (hidden @ parts.Hf.t())
    by_chip = sum(
        hidden[:, c * BI.COLUMNS : (c + 1) * BI.COLUMNS] @ parts.hidden_weights(c) for c in range(BI.CHIPS)
    )
    assert torch.allclose(by_chip, hidden @ parts.Hf.t(), rtol=1e-4, atol=1e-4)
    assert torch.allclose(exact, want, rtol=1e-4, atol=1e-5), float((exact - want).abs().max())
    dev = parts.host_x(hidden, emb)
    err = float((dev - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())
    logger.info(f"HY4_G50D block input, host: the table form is project() (max difference {float((exact - want).abs().max()):.2e}); with BF16 parts relative rms {err:.2e}")
    assert err < 5e-3


@pytest.mark.parametrize("chip", CHIPS)
def test_hidden_chip(device, parts, chip):
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P
    from models.experimental.hy4_preview.fused.projections.tests.harness import FID_KW, FID_TAG, PRE_ROUNDED, check

    fmt, terms = {"bfp8": ("bfp8", 1), "bfp4x2": ("bfp4", 2), "bfp4": ("bfp4", 1)}[FMT]
    weights = parts.hidden_weights(chip)
    hidden = recorded_rows()
    scale = parts.scale(hidden)
    op = BI.hidden_program(device, weights, fmt=fmt, terms=terms, **FID_KW)
    mine = hidden[:, chip * BI.COLUMNS : (chip + 1) * BI.COLUMNS]
    op.set_x(mine)
    op.set_params(scale=scale)
    op()
    label = f"block input, hidden half, chip {chip}'s share [{FMT}{FID_TAG}]"
    if P.MOCK:
        logger.info(f"HY4_G50D {label}: compiled on the mock: {len(op.units)} units")
        return
    out, _, status = op.read()
    op.check_status(status)
    done, units = op.out_units_done()
    assert done == units, (done, units)
    stored = L.stored_stream(weights.contiguous(), fmt, terms, PRE_ROUNDED)
    exact = scale[:, None] * (mine @ weights)
    rounded = scale[:, None] * (mine @ stored)
    a = check(f"{label} vs exact arithmetic on the stored weights", rounded, out, prefix="HY4_G50D")
    b = check(f"{label} vs the fp32 share", exact, out, 0.999, prefix="HY4_G50D")
    logger.info(f"HY4_G50D {label}: (pcc, relative rms, gain) against the stored weights {a}, against fp32 {b}; {len(op.units)} units")
