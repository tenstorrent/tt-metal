# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview MoE (moe_magi2.py, ring2.py, router_kernel.py) on a 4x8 Blackhole Galaxy vs torch.

- the MoE layer (layer 2, seeded random weights at trained-model scale) against the reference module on CPU
  (`reference_shim_magi2.py`; MAGI2_CODE = the SandAI-org/MAGI-2-preview clone), at the 1 s test size;
- the router scores (matrix-unit route at fp32 accuracy) against fp64;
- the routing index (scan / gather, with the ring balance) and the combine against torch on a Zipf routing.

Run: MAGI2_CODE=<clone> pytest models/tt_dit/tests/models/magi2/test_moe_magi2.py
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import ring2
from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout, modality_masks, padded_len
from models.tt_dit.models.transformers.magi2.moe_magi2 import HIDDEN, MultiHeadMoELayer
from models.tt_dit.models.transformers.magi2.router_kernel import gate_pieces, router_scores
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.checks_magi2 import BF16_PCC, FP32_PCC, check
from models.tt_dit.utils import tensor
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
HEADS, EXPERTS, D_HEAD, TOP_K, ROUTE_SCALE = 12, 256, 256, 6, 4.9


def _layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of (head, token) whose top-k sets are equal."""
    return (a.sort(-1).values == b.sort(-1).values).all(-1).float().mean().item()


def _structured_hidden(n: int, width: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3) -> torch.Tensor:
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    return z @ torch.randn(rank, width, generator=gen) + noise * torch.randn(n, width, generator=gen)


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
    dev_idx = tensor.to_torch(moe.moe_mlp.last_indices, mesh_axes=[None, TP_AXIS, SP_AXIS, None])[0, :, : rows.n].long()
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
    lp_idx = tensor.to_torch(moe.moe_mlp.last_indices, mesh_axes=[None, TP_AXIS, SP_AXIS, None])[0, :, : rows.n]
    assert torch.equal(lp_idx.long(), dev_idx), "the routing must not depend on the experts' precision"
    check("moe_layer_lp_experts", out_lp, given, pcc=0.999, rmse=0.05, tokens=rows.n)


@GALAXY
@pytest.mark.timeout(900)
def test_moe_router(mesh_device):
    """Router scores sigmoid(x . g) and sigmoid(x . g) + bias on the matrix unit vs fp64, at the test size's 512 rows
    per device: x with per-row scales and an outlier channel, gate with per-channel scales. Asserted: score errors at
    fp32 level (within 1e-6 of sum |x g| / 4 plus 1e-5; a bf16-accumulated route is off by ~2^-9 of it), the biased
    scores the fp32 sum of the scores and the bias, and the top-6 sets (of the biased scores) equal to fp64's for
    >= 99.99 % of (head, token)."""
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(61)
    h, d, e = HEADS, D_HEAD, EXPERTS
    rows = 512 * layout.sp
    gate = torch.randn(h, d, e, generator=gen) / 16 * torch.exp(torch.randn(h, d, 1, generator=gen) * 0.5)
    bias = torch.randn(h, 1, e, generator=gen) * 0.01
    x = _structured_hidden(rows, h * d, gen).view(rows, h, d).permute(1, 0, 2)
    x = x * torch.exp(torch.randn(1, rows, 1, generator=gen))  # row scales
    x[:, :, 7] *= 20.0  # an outlier channel
    x = x.bfloat16()  # [h, rows, d]
    axes = [None, TP_AXIS, SP_AXIS, None]
    x_dev = tensor.from_torch(x.view(1, h, rows, d), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=axes)
    gate_dev = tensor.from_torch(gate, device=mesh_device, dtype=ttnn.float32, mesh_axes=[TP_AXIS, None, None])
    bias_dev = tensor.from_torch(bias.view(1, h, 1, e), device=mesh_device, dtype=ttnn.float32,
                                 mesh_axes=[None, TP_AXIS, None, None])  # fmt: skip
    scores, biased = router_scores(x_dev, gate_pieces(gate_dev), bias_dev)
    back = lambda t: tensor.to_torch(t, mesh_axes=axes)[0].double()  # noqa: E731
    scores, biased = back(scores), back(biased)

    ref = torch.sigmoid(torch.einsum("hsd,hde->hse", x.double(), gate.double()))
    sumabs = torch.einsum("hsd,hde->hse", x.double().abs(), gate.double().abs())
    err = ((scores - ref).abs() / (1e-6 * sumabs / 4 + 1e-5)).max().item()  # <= 1: within the fp32-level bound
    epi = (biased - (scores.float() + bias.float()).double()).abs().max().item()
    agreement = _agreement(torch.topk(biased, k=TOP_K, dim=-1).indices,
                           torch.topk(ref + bias.double(), k=TOP_K, dim=-1).indices)  # fmt: skip
    logger.info(f"router: max |scores - fp64| / bound {err:.3e}, max |biased - (scores + bias)| {epi:.3e}, "
                f"top-6 agreement with fp64 {agreement:.6f}")  # fmt: skip
    assert err <= 1.0, err
    assert epi <= 2.5e-7, epi
    assert agreement >= 0.9999, agreement


def _zipf_ids(heads: int, n: int, experts: int, k: int, s: float, gen: torch.Generator) -> torch.Tensor:
    """[heads, n, k] distinct expert ids per (head, token): top-k of Gumbel-perturbed log-popularity, the expert of
    popularity rank r drawn with weight (r + 1)^-s (ranks shuffled per head)."""
    out = torch.empty(heads, n, k, dtype=torch.long)
    for h in range(heads):
        logp = -s * torch.log(torch.randperm(experts, generator=gen).float() + 1.0)
        u = torch.rand(n, experts, generator=gen).clamp_min(1e-9)
        out[h] = (logp - torch.log(-torch.log(u))).topk(k, dim=-1).indices
    return out


@GALAXY
@pytest.mark.timeout(900)
def test_moe_routing_index_combine(mesh_device):
    """ring2.routing_index and ring2.combine on a Zipf routing of the test size's 4096 rows vs torch.

    Index: per device and local expert its rows and output offset; every routed (head, expert) runs on exactly one of
    its two devices (owner or helper) with all its tokens in row order, regions aligned and disjoint. Combine: with
    expert outputs y = x[token] * c[head, expert] (powers of two: exact), the devices' combined rows summed over SP
    against sum_k w_k c_k x in fp64."""
    layout = _layout(mesh_device)
    tp, sp = layout.tp, layout.sp
    hl, n, d, k = HEADS // tp, 4096, D_HEAD, TOP_K
    g2 = hl * ring2.SLOTS
    gen = torch.Generator().manual_seed(7)
    ids = _zipf_ids(HEADS, n, EXPERTS, k, 1.2, gen)  # [H, n, k]
    w = (0.1 + 0.9 * torch.rand(HEADS, n, k, generator=gen)).bfloat16().float()
    packed = torch.cat([ids.float(), w], dim=-1).view(1, HEADS, n, 2 * k)
    r2_all = tensor.from_torch(packed, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, TP_AXIS, None, None])
    index = ring2.routing_index(r2_all, ring2.device_info(layout), k, sp)

    per_dev = (
        lambda t: tensor.to_torch(t, mesh_axes=[TP_AXIS, SP_AXIS]).to(torch.int64).reshape(tp, sp, -1)
    )  # noqa: E731
    counts, offsets, xri = per_dev(index.counts), per_dev(index.offsets), per_dev(index.x_row_index)
    rows = ring2.y_rows(hl, n, k)
    assert xri.shape[-1] == rows

    def global_expert(s: int, j: int) -> int:  # local slot j of SP device s
        return (s * 32 + j) if j < 32 else (((s - 1) % sp) * 32 + j - 32)

    ran = torch.zeros(HEADS, EXPERTS, dtype=torch.long)  # devices that ran (head, expert)
    clean = torch.zeros(tp, sp, rows, dtype=torch.int64)  # x_row_index with only the routed rows (others 0)
    scale = torch.zeros(tp, sp, rows)  # c of each routed row's (head, expert)
    c = 2.0 ** torch.randint(-2, 3, (HEADS, EXPERTS), generator=gen).float()
    for t in range(tp):
        for s in range(sp):
            ends = []
            for g in range(g2):
                cnt, off = int(counts[t, s, g]), int(offsets[t, s, g])
                if cnt == 0:
                    continue
                hh, e = g // ring2.SLOTS, global_expert(s, g % ring2.SLOTS)
                head = t * hl + hh
                tokens = (ids[head] == e).any(-1).nonzero().flatten()
                assert off % ring2.REGION_ALIGN == 0 and off + cnt <= rows, (t, s, g, off, cnt)
                ends.append((off, off + cnt))
                got = xri[t, s, off : off + cnt]
                assert torch.equal(got, hh * n + tokens), f"x_row_index of device ({t}, {s}) expert {g}"
                ran[head, e] += 1
                clean[t, s, off : off + cnt] = got
                scale[t, s, off : off + cnt] = c[head, e]
            ends.sort()
            assert all(a[1] <= b[0] for a, b in zip(ends, ends[1:])), "overlapping expert regions"
    routed = torch.zeros(HEADS, EXPERTS, dtype=torch.long)
    routed.scatter_(1, ids.view(HEADS, -1), 1)
    assert torch.equal(ran, routed), "every routed (head, expert) must run on exactly one device"
    moved = sum(int(((counts[:, s, :].view(tp, hl, 64)[..., 32:]) > 0).sum()) for s in range(sp))
    logger.info(f"routing index: {int(routed.sum())} routed (head, expert), {moved} run on the helper device")

    # expert outputs on device: y[r] = x[x_row_index[r]] * c (row r's expert)
    x = torch.randn(HEADS, n, d, generator=gen).bfloat16()
    table = tensor.from_torch(x.view(1, HEADS, n, d), device=mesh_device, dtype=ttnn.bfloat16,
                              mesh_axes=[None, TP_AXIS, None, None], layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
    table = ttnn.reshape(table, [hl * n, d])
    idx_dev = tensor.from_torch(clean.view(tp, sp, 1, rows).to(torch.int32), device=mesh_device, dtype=ttnn.uint32,
                                mesh_axes=[TP_AXIS, SP_AXIS, None, None], layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
    scale_dev = tensor.from_torch(scale.view(tp, sp, rows, 1), device=mesh_device, dtype=ttnn.bfloat16,
                                  mesh_axes=[TP_AXIS, SP_AXIS, None, None])  # fmt: skip
    y = ttnn.embedding(ttnn.reshape(idx_dev, [1, rows]), table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    y = ttnn.multiply(ttnn.reshape(y, [1, 1, rows, d]), scale_dev)
    y = ttnn.reshape(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), [rows, d])
    combined = ring2.combine(y, r2_all, index, k, sp)  # [1, 1, hl * n, d] per device
    got = tensor.to_torch(combined, mesh_axes=[TP_AXIS, SP_AXIS, None, None]).float()  # [tp, sp * hl * n, d]
    got = got.view(tp, sp, hl, n, d).sum(1).reshape(HEADS, n, d)
    coef = (w.double() * c.double().gather(1, ids.view(HEADS, -1)).view(HEADS, n, k)).sum(-1)  # [H, n]
    expected = coef.unsqueeze(-1) * x.double()
    check("moe_routing_index_combine", got, expected.float(), pcc=FP32_PCC, rmse=0.005, tokens=n)
