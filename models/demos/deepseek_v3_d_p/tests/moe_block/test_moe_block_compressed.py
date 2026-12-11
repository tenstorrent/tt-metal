# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The MoE block with compressed routed experts (MoEBlockFfnOptions.compressed_experts / $MOE_BLOCK_COMPRESSED:
each weight tile bfp4, bfp2 or zero, multiplied with compressed_custom_mm - tt/moe_block/compressed_flat_weights.py)
against the same block with the bfp4 weights, on test_moe_block_models' cases and machinery.

test_moe_block_compressed_bfp4: every tile bfp4 through the compressed path - the bfp4 weights, so the block's output
    must equal the bfp4 block's bit for bit (the combine's snap makes the sums order-independent).
test_moe_block_compressed_accuracy: GLM-5.3's archive shares at random ("random": a function of layer, expert and
    projection) - the block vs the host reference on the weights as the device holds them (each tile decoded from its
    format), at the model's floor.

Meshes as test_moe_block_models' (8x4 / 4x4 Galaxy stages)."""

import pytest
import torch
from loguru import logger

from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.moe_block import test_moe_block_models as tm
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MODELS
from models.demos.deepseek_v3_d_p.tt.moe_block import compressed_flat_weights as cfw
from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf
from tt_py_test_utils_common.utils_for_testing import comp_pcc

CASES = [
    tm.BlockCase("glm53", "8x4", 5120),
    tm.BlockCase("glm53", "4x4-y", 5120),
    tm.BlockCase("glm53", "4x4", 5120),
    tm.BlockCase("glm53", "4x4", 5120, pad=(1000, 3100)),
]
PARAMS = pytest.mark.parametrize(
    "case, mesh_device, device_params", tm._params(CASES), indirect=["mesh_device", "device_params"]
)


def _forward(case, mesh_device, compressed, monkeypatch, sd=None):
    """The block's output (host, [S, H] fp32) with these routed weights (compressed_experts; None: bfp4), its real rows
    mask, and the run."""
    if compressed is None:
        monkeypatch.delenv(mbf.MOE_BLOCK_COMPRESSED_ENV, raising=False)
    else:
        monkeypatch.setenv(mbf.MOE_BLOCK_COMPRESSED_ENV, compressed)
    run = tm._setup(case, mesh_device, sd=sd)
    assert run.ffn.options.compressed_experts == compressed
    m = MODELS[case.model]
    y = tm._to_host(run(eager=True), mesh_device, case.chunk, m.cfg.EMB_SIZE, case)
    real = tm._real_rows(case, tm._sp(case, mesh_device))
    mbf.release_blocks(mesh_device)
    return y, real, run


def _dequantized_sd(sd, layer):
    """The state dict with each routed expert's weights as the device holds them under compressed_experts="random"
    (random_expert_codes; the host weights' expert b is the block's expert b)."""
    out = dict(sd)
    rw = []
    for b, w in enumerate(sd["routed_expert_weights"]):
        e = {}
        for proj, name in (("gate_proj", "wg"), ("up_proj", "wu"), ("down_proj", "wd")):
            wt = w[proj].T  # ([in, out]: the flat op's orientation)
            codes = mbf.random_expert_codes(layer, b, name, wt.shape[0] // 32, wt.shape[1] // 32)
            e[proj] = cfw.compress_matrix(wt, codes).dequantized().T.contiguous()
        rw.append({**w, **e})
    out["routed_expert_weights"] = rw
    return out


@PARAMS
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_moe_block_compressed_bfp4(case, mesh_device, device_params, monkeypatch):
    m = MODELS[case.model]
    R, C = tuple(mesh_device.shape)
    sd = m.state_dict(R * C)
    y_bfp4, real, _ = _forward(case, mesh_device, None, monkeypatch, sd)
    y_comp, _, _ = _forward(case, mesh_device, "bfp4", monkeypatch, sd)
    diff = (y_bfp4[real] - y_comp[real]).abs().max().item()
    _, msg = comp_pcc(y_bfp4[real], y_comp[real], 0.0)
    logger.info(f"COMPRESSED-BFP4 {case.id}: max |diff| {diff:.3g}, {msg}")
    assert torch.equal(y_bfp4[real], y_comp[real]), f"{case.id}: compressed all-bfp4 differs from bfp4 ({diff})"


@PARAMS
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_moe_block_compressed_accuracy(case, mesh_device, device_params, monkeypatch):
    m = MODELS[case.model]
    R, C = tuple(mesh_device.shape)
    sd = m.state_dict(R * C)
    y, real, run = _forward(case, mesh_device, "random", monkeypatch, sd)
    assert torch.isfinite(y).all(), f"{case.id}: non-finite outputs"
    x = run.ffn._test_x
    want = m.reference(x[real], _dequantized_sd(sd, m.layer))
    ok, msg = comp_pcc(want.reshape(-1, m.cfg.EMB_SIZE), y[real], run.pcc)
    logger.info(f"COMPRESSED-ACCURACY {case.id}: {msg} over {int(real.sum())} real rows (floor {run.pcc})")
    assert ok, f"{case.id}: the compressed block vs the reference: {msg} (need {run.pcc})"
