# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The projection units as a layer program builds them (fused/layer_attn): every unit's weight ring holds its whole
stream (ProjProgram(ring="all")) and its constant page is built before the release with a row scale of 1
(kernels/proj_writer.cpp HY4_UNIT_SCALE_ONE). One chip, each group twice on the same inputs with a row scale of 1:
the default program, then the layer form; the outputs (and the pre group's statistic tile) must be equal bit for bit.

    pytest <this file> -x          (HY4_PROJ_FIDELITY=recommended: the units through hifi_mm, as the layer runs them)

On the mock Galaxy (HY4_MOCK=1) both forms are compiled and their buffers checked; nothing runs. Log lines start with
HY4_MK7."""

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import program as P
from models.experimental.hy4_preview.fused.projections.tests.harness import (
    FID_KW,
    FID_TAG,
    random_input,
    random_reference,
    tables,
)
from models.experimental.hy4_preview.fused.projections.tests.test_post import run_post
from models.experimental.hy4_preview.fused.projections.tests.test_query import run_query

LAYER_FORM = dict(ring="all", defines=[("HY4_UNIT_SCALE_ONE", "1")])


def run_pre_one(device, chip, full, **kw):
    """The pre group on x as the layer gives it: normalised, row scales 1."""
    ref, gamma, indexer = random_reference(0, full)
    lw = L.layer_weights(ref.weights(), None, indexer.weights() if full else None)
    w = L.chip_weights(lw, chip)
    y, scale = random_input()
    x = (y * scale[:, None]).to(torch.bfloat16).float()
    op = P.pre_program(device, w, fmt="bfp8", terms=1, **kw)
    _, _, d_cos, d_sin = tables()
    op.set_x(torch.cat((x, L.rope_tile(d_cos), L.rope_tile(d_sin)), dim=1))
    op.set_params()
    op()
    return op


def _compare(label, default, layer):
    out_a, stat_a, status_a = default.read()
    out_b, stat_b, status_b = layer.read()
    default.check_status(status_a)
    layer.check_status(status_b)
    done, units = layer.out_units_done()
    differ = int((out_a != out_b).sum())
    stat_differ = int((stat_a != stat_b).sum())
    logger.info(
        f"HY4_MK7 layer form {label}{FID_TAG}: output units counted {done} of {units}; elements differing from the "
        f"default program's: output {differ} of {out_a.numel()}, statistic tile {stat_differ} of {stat_a.numel()}; "
        f"output max abs {float(out_b.abs().max()):.3e}"
    )
    assert done == units
    assert float(out_b.abs().max()) > 0, "the layer form left zeros"
    assert differ == 0 and stat_differ == 0, f"{label}: the layer form differs from the default program"


@pytest.mark.parametrize("chip,full", [(0, False), (20, True)], ids=["chip0", "chip20full"])
def test_pre(device, chip, full):
    default = run_pre_one(device, chip, full, **FID_KW)
    layer = run_pre_one(device, chip, full, **FID_KW, **LAYER_FORM)
    if P.MOCK:
        return
    _compare(f"pre chip {chip} {'full' if full else 'shared'}", default, layer)


def test_query(device):
    default = run_query(device, 13, "bfp8", 1, **FID_KW)[0]
    layer = run_query(device, 13, "bfp8", 1, **FID_KW, **LAYER_FORM)[0]
    if P.MOCK:
        return
    _compare("query chip 13", default, layer)


def test_query_unicast(device):
    """The query group with the nope units' tiles handed to their head's absorption units by unicasts
    (ProjProgram(act_unicast=True)), against the default program."""
    default = run_query(device, 13, "bfp8", 1, **FID_KW)[0]
    layer = run_query(device, 13, "bfp8", 1, **FID_KW, **LAYER_FORM, act_unicast=True)[0]
    if P.MOCK:
        return
    _compare("query chip 13, unicast hand-over", default, layer)


def test_post(device):
    default = run_post(device, 13, "bfp8", 1, **FID_KW)[0]
    layer = run_post(device, 13, "bfp8", 1, **FID_KW, **LAYER_FORM)[0]
    if P.MOCK:
        return
    _compare("post chip 13", default, layer)


def test_post_unicast(device):
    """The post group with the value units' tiles handed to the o_proj units by unicasts, against the default."""
    default = run_post(device, 13, "bfp8", 1, **FID_KW)[0]
    layer = run_post(device, 13, "bfp8", 1, **FID_KW, **LAYER_FORM, act_unicast=True)[0]
    if P.MOCK:
        return
    _compare("post chip 13, unicast hand-over", default, layer)
