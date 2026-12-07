# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview MoE (moe_magi2.py) on a 4x8 Blackhole Galaxy vs torch: the MoE layer (layer 2, seeded random
weights at trained-model scale) against the reference module on CPU (`reference_shim_magi2.py`; MAGI2_CODE = the
SandAI-org/MAGI-2-preview clone), at the 1 s test size. The router, routing index, experts and combine ops have their
own tests (tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/).

Run: MAGI2_CODE=<clone> pytest models/tt_dit/tests/models/magi2/test_moe_magi2.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout, modality_masks, padded_len
from models.tt_dit.models.transformers.magi2.moe_magi2 import HIDDEN, MultiHeadMoELayer
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.common import BF16_PCC, check, device_topk
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
# The routed experts at HiFi2 (the lossless default) put the MoE layer's RMSE/std at ~1.1 % (0.6 % with HiFi4
# experts): the layer's bar is 1.5 % instead of the bf16 modules' 1 %.
MOE_RMSE = 0.015
VIDEO_TOKENS, AUDIO_TOKENS, TEXT_TOKENS = 8 * 16 * 28, 250, 98  # the 1 s test size


def _layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of (head, token) whose top-k sets are equal."""
    return (a.sort(-1).values == b.sort(-1).values).all(-1).float().mean().item()


def _run_with_routing(core: torch.nn.Module, run, indices: torch.Tensor | None = None):
    """Runs `run()` with the reference CoreMultiHeadMoE `core` routing as the model does (indices None) or with the
    given expert choice [heads, tokens, k] and the reference's own probabilities for it. -> (output, indices used)."""
    orig, used = type(core)._route, {}

    def route(x_heads):
        if indices is None:
            probs, idx = orig(core, x_heads)
        else:
            h = x_heads.size(1)
            gate = core.gate.view(h, core.num_experts, core.d_head).float()
            scores = torch.sigmoid(torch.einsum("shd,hed->hse", x_heads.float(), gate))
            idx = indices
            probs = F.normalize(scores.gather(-1, idx), p=1, dim=-1, eps=1e-12) * core.config.route_scale
        used["idx"] = idx
        return probs, idx

    core._route = route
    try:
        with torch.no_grad():
            out = run()
    finally:
        del core._route
    return out, used["idx"]


class PreviewRows:
    """One preview sequence's rows (video, audio, text, then padding) and the reference's modality dispatcher."""

    def __init__(self, layout: MeshLayout):
        P, _ = shim.load()
        self.layout = layout
        self.modality = torch.tensor([0] * VIDEO_TOKENS + [1] * AUDIO_TOKENS + [2] * TEXT_TOKENS)
        self.n = len(self.modality)
        self.padded = padded_len(self.n, layout.sp)
        self.masks = modality_masks(torch.cat([self.modality, torch.full((self.padded - self.n,), -1)]), layout)
        self.dispatcher = P.ModalityDispatcher(self.modality, 3)
        self.perm, self.inv = self.dispatcher.permute_mapping, self.dispatcher.inv_permute_mapping

    def call_ref(self, fn, x: torch.Tensor) -> torch.Tensor:
        """`fn` on the dispatcher's permuted token order (as the reference transformer runs it), back in token order."""
        with torch.no_grad():
            return fn(x[self.perm])[self.inv].float()

    def to_device(self, x: torch.Tensor) -> ttnn.Tensor:
        x = F.pad(x.float(), (0, 0, 0, self.padded - self.n))
        return self.layout.rows(x.view(1, 1, self.padded, -1), dtype=ttnn.bfloat16)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        return self.layout.rows_to_torch(x).float().view(self.padded, -1)[: self.n]


@GALAXY
@pytest.mark.timeout(1800)
def test_moe_layer(mesh_device):
    """MoE layer 2: 12 heads x 256 experts, top-6, with the shared and per-modality shared experts.

    The router input is the split linear's bf16 output, whose rounding differs between device and CPU, so near-tied
    6th / 7th experts flip for a fraction of (head, token). Asserted: top-6 agreement >= 99 %, and the output against
    the reference fed the device's expert choice (its own probabilities). The independent comparison is recorded.
    Then the low-precision configuration of the routed experts (LoFi, bfloat8_b weights) on the same routing."""
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(30)
    torch_moe = P.TransformerLayer(shim.preview_config(), 2).mlp.eval()
    shim.randomize_(torch_moe, gen)
    layout = _layout(mesh_device)
    rows = PreviewRows(layout)
    x = torch.randn(rows.n, HIDDEN, generator=gen).bfloat16()
    moe = MultiHeadMoELayer(layout)
    moe.load_torch_state_dict(torch_moe.state_dict())
    out = rows.to_host(moe(rows.to_device(x), rows.masks))
    dev_idx = device_topk(moe.moe_mlp, rows.n)
    run = lambda: rows.call_ref(lambda h: torch_moe(h, rows.dispatcher), x)  # noqa: E731
    independent, ref_idx = _run_with_routing(torch_moe.moe_mlp, run)  # the reference routes in permuted order
    given, _ = _run_with_routing(torch_moe.moe_mlp, run, dev_idx[:, rows.perm])
    agreement = _agreement(dev_idx, ref_idx[:, rows.inv])
    logger.info(f"top-6 sets equal to the reference's for {agreement:.5f} of (head, token)")
    check("moe_layer_independent_routing", out, independent, pcc=BF16_PCC, rmse=MOE_RMSE, asserted=False,
          agreement=agreement)  # fmt: skip
    check("moe_layer", out, given, pcc=BF16_PCC, rmse=MOE_RMSE, tokens=rows.n, agreement=agreement)
    assert agreement >= 0.99, agreement

    moe.moe_mlp.set_low_precision()
    out_lp = rows.to_host(moe(rows.to_device(x), rows.masks))
    assert torch.equal(
        device_topk(moe.moe_mlp, rows.n), dev_idx
    ), "the routing must not depend on the experts' precision"
    check("moe_layer_lp_experts", out_lp, given, pcc=0.999, rmse=0.05, tokens=rows.n)
