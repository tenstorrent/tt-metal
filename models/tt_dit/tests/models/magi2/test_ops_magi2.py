# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 operations on device vs the CPU references of `reference_magi2.py`: the mHC Sinkhorn and the ring attention
with sinks. Inputs are synthetic at the model's scale; preview-size cases need MAGI2_FULL_SIZE=1.

Run: pytest models/tt_dit/tests/models/magi2/test_ops_magi2.py (Sinkhorn on one chip, attention on a 4x8 Galaxy).
"""

from __future__ import annotations

import math
import os

import pytest
import torch

import ttnn
from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref
from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_setup
from models.tt_dit.models.transformers.magi2.transformer_magi2 import FIXED_MAX_LIMIT, sdpa_fixed_offset
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.padding import get_padded_vision_seq_len
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

FP32_PCC, FP32_RMSE = 0.99999, 0.005
# Long-sequence bf16 attention on structured inputs: ttnn SDPA's measured floor (PCC 0.99984-0.99988, RMSE/std
# 1.7-1.8 %, the same at HiFi2 and HiFi4: the bf16 scores).
ATTN_PCC, ATTN_RMSE = 0.9998, 0.02
# i.i.d. inputs and sinks that take most of the softmax mass: the output is an average of unrelated vectors close to
# zero, so bf16 rounding is a larger share of it (measured PCC >= 0.99956, RMSE/std <= 3.4 %).
LOOSE_PCC, LOOSE_RMSE = 0.999, 0.04

PREVIEW_TOKENS = 57344 + 250 + 512  # video (32 x 32 x 56) + audio + text
HEAD_DIM = 128
# sand-ai/MAGI-2-preview, block.layers.0.attention.sinks (24 heads)
CHECKPOINT_SINKS = torch.tensor([
    -0.06590030, 0.1253242, 0.3061591, 0.01749577, -0.04655045, 0.8606202, 0.3219478, -0.3950484,
    -0.08864328, 0.4867969, 0.2643530, 0.1675264, 0.2405415, -0.01418168, 0.1901614, 0.8447623,
    0.01598095, 0.9814782, 1.550647, 0.1444187, 0.04791060, 0.03102668, -0.02251153, -0.06439154,
])  # fmt: skip

FULL_SIZE = pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="full size: MAGI2_FULL_SIZE=1")
ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2


@ONE_CHIP
@pytest.mark.parametrize(
    ("tokens", "spread"),
    [
        pytest.param(4096, 1.0, id="4096-unit"),
        pytest.param(4096, 6.0, id="4096-sharp"),
        pytest.param(2 * PREVIEW_TOKENS, 1.0, id="preview-cfg2", marks=FULL_SIZE),
    ],
)
def test_mhc_sinkhorn(mesh_device, tokens, spread):
    """20 Sinkhorn iterations on per-token 4x4 matrices; `spread` is the std of the affine logits."""
    gen = torch.Generator().manual_seed(1)
    alpha, matmul_scale = 0.8, 12288**-0.5
    x = torch.randn(tokens, 4, 4, generator=gen) * spread / (alpha * matmul_scale)
    bias = 0.5 * torch.randn(4, 4, generator=gen)
    expected = ref.sinkhorn_knopp_affine(x, alpha, bias, matmul_scale)

    op = ops.MHCSinkhorn(mesh_device, alpha, bias, matmul_scale)
    x_tt = tensor.from_torch(x.reshape(1, 1, tokens, 16), device=mesh_device, dtype=ttnn.float32)
    out = tensor.to_torch(op(x_tt)).reshape(tokens, 4, 4)
    assert_quality(expected, out, pcc=FP32_PCC, relative_rmse=FP32_RMSE)


def _attention_inputs(kind: str, heads: int, n: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3):
    """q, k, v [heads, n, D] bf16. "structured": tokens share low-rank features in q, k and v (peaked attention as in a
    trained model; q and k unit-RMS as after the q / k norm); "random": i.i.d."""
    if kind == "random":
        return tuple(torch.randn(heads, n, HEAD_DIM, generator=gen).bfloat16() for _ in range(3))
    rms = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    qs, ks, vs = [], [], []
    for _ in range(heads):
        base = z @ torch.randn(rank, HEAD_DIM, generator=gen)
        ks.append(rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)))
        vs.append(z @ torch.randn(rank, HEAD_DIM, generator=gen) + 0.5 * torch.randn(n, HEAD_DIM, generator=gen))
        qs.append(rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)))
    return tuple(torch.stack(t).bfloat16() for t in (qs, ks, vs))


def _reference_lse_attention(q, k, v, scale, chunk=256):
    """q [1, H, R, D] (sampled rows), k / v [1, H, N, D] -> (out [1, H, R, D], lse [1, H, R]), fp32, no sink."""
    outs, lses = [], []
    for i in range(0, q.shape[2], chunk):
        o, lse = ref.attention_with_sink(q[:, :, i : i + chunk], k, v, torch.full((q.shape[1],), -math.inf), scale)
        outs.append(o)
        lses.append(lse)
    return torch.cat(outs, 2), torch.cat(lses, 2)


@GALAXY
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("inputs", ["structured", "random"])
@pytest.mark.parametrize(
    "tokens", [pytest.param(8192, id="8k"), pytest.param(PREVIEW_TOKENS, id="preview", marks=FULL_SIZE)]
)
@pytest.mark.parametrize("softmax", ["online", "fixed_max"])
@pytest.mark.parametrize("kv_dtype", ["bf16", "bf8"])
@pytest.mark.parametrize("extra", [False, True], ids=["grid", "extra_cores"])
def test_ring_attention_sink(mesh_device, tokens, inputs, softmax, kv_dtype, extra):
    """The preview attention: 24 heads x 128, non-causal ring attention over SP 8, heads over TP 4, one sink logit per
    head, HiFi2. Softmax: online, or the fixed offset of the inputs' score bound (as the model's from its q / k norm
    weights). K / V in bf16 or bf8 (the reference then gets the same bf8 values). extra: the CCL row's free cores
    also run attention. Sinks: the checkpoint's, and stress sinks around each head's log-sum-exp (5 % to 95 % of the
    softmax mass, so a wrong sink correction cannot hide). Compared on 2048 sampled rows."""
    heads = 24
    sp = tuple(mesh_device.shape)[SP_AXIS]
    scale = HEAD_DIM**-0.5
    gen = torch.Generator().manual_seed(4)
    q, k, v = (t.unsqueeze(0) for t in _attention_inputs(inputs, heads, tokens, gen))
    rows = torch.randperm(tokens, generator=gen)[:2048].sort().values

    padded = get_padded_vision_seq_len(tokens, sp)
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, padded - tokens))  # noqa: E731
    axes = [None, TP_AXIS, SP_AXIS, None]
    tq, tk, tv = (tensor.from_torch(pad(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    if kv_dtype == "bf8":
        tk, tv = ttnn.typecast(tk, ttnn.bfloat8_b), ttnn.typecast(tv, ttnn.bfloat8_b)
        k, v = (tensor.to_torch(ttnn.typecast(t, ttnn.bfloat16), mesh_axes=axes)[:, :, :tokens] for t in (tk, tv))

    out_nosink, lse = _reference_lse_attention(q[:, :, rows], k, v, scale)
    with_sink = lambda s: out_nosink * torch.sigmoid(lse - s.view(1, -1, 1)).unsqueeze(-1)  # noqa: E731

    program_config, compute, offset = sdpa_setup(mesh_device, q_chunk=256, k_chunk=512, reserve="row", extra=extra,
                                                 ccl_cores=2 * NUM_LINKS)  # fmt: skip
    if softmax == "fixed_max":
        norm = lambda t: t[0].float().norm(dim=-1).amax(-1)  # noqa: E731  (per head)
        c = sdpa_fixed_offset((norm(q) * norm(k)).max().item() * scale)
        assert c <= FIXED_MAX_LIMIT, c
        program_config.fixed_max = c
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)

    def run(sinks):
        out = ops.ring_attention_with_sink(
            tq, tk, tv, ops.sink_tensor(sinks, scale, mesh_device, TP_AXIS), ccl_manager=ccl_manager, sp_axis=SP_AXIS,
            logical_n=tokens, scale=scale, program_config=program_config, compute_kernel_config=compute,
            ccl_core_grid_offset=offset,
        )  # fmt: skip
        return tensor.to_torch(out, mesh_axes=axes).float()[:, :heads, rows]

    bars = (ATTN_PCC, ATTN_RMSE) if inputs == "structured" else (LOOSE_PCC, LOOSE_RMSE)
    assert_quality(with_sink(CHECKPOINT_SINKS), run(CHECKPOINT_SINKS), pcc=bars[0], relative_rmse=bars[1])
    stress = lse.mean(dim=(0, 2)) + torch.linspace(-3, 3, heads)
    assert_quality(with_sink(stress), run(stress), pcc=LOOSE_PCC, relative_rmse=LOOSE_RMSE)
