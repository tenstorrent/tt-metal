# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""One Ming-Image DiT block with random weights on a 4x8 Blackhole Galaxy (SP 4 x TP 8), against PyTorch.

- modulated: a noise-refiner / main block over [image ; caption] on the ring;
- unmodulated: a context-refiner block over the caption, replicated on the SP axis, with an additive mask.

The width is the real one: 30 heads pad to 32, and head_dim 128 is the smallest for which dim / 8 is whole tiles. Only
the sequence is small. The caption is padded to its bucket with random rows that the reference never sees, so the
valid rows only match if the padding is masked.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import ttnn

from ....encoders.transformer import MASK_VALUE
from ....models.transformers.ming_image.transformer_ming_image import MingImageTransformerBlock
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor
from ....utils.check import assert_quality
from ....utils.padding import PaddingConfig
from .common import MESH_PARAMS

DIM, HEADS, HEAD_DIM, FFN_DIM, NORM_EPS = 3840, 30, 128, 10240, 1e-5
SP_AXIS, TP_AXIS = 0, 1
IMAGE_LEN, CAPTION_LEN, CAPTION_PADDED = 1024, 297, 384


class _ReferenceBlock(nn.Module):
    """Ming's block (`diffusion/transformer.py`, the Z-Image block) with the checkpoint's parameter names."""

    def __init__(self, *, modulation: bool) -> None:
        super().__init__()
        self.attention = nn.ModuleDict({f"to_{n}": nn.Linear(DIM, DIM, bias=False) for n in "qkv"})
        self.attention["to_out"] = nn.Sequential(nn.Linear(DIM, DIM, bias=False))
        self.attention["norm_q"] = nn.RMSNorm(HEAD_DIM, eps=1e-5)
        self.attention["norm_k"] = nn.RMSNorm(HEAD_DIM, eps=1e-5)
        self.feed_forward = nn.ModuleDict(
            {
                "w1": nn.Linear(DIM, FFN_DIM, bias=False),
                "w2": nn.Linear(FFN_DIM, DIM, bias=False),
                "w3": nn.Linear(DIM, FFN_DIM, bias=False),
            }
        )
        self.attention_norm1 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.attention_norm2 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.ffn_norm1 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.ffn_norm2 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.adaLN_modulation = nn.Sequential(nn.Linear(256, 4 * DIM)) if modulation else None
        for module in self.modules():
            if isinstance(module, nn.RMSNorm):  # the default, all ones, would hide a misplaced weight
                nn.init.uniform_(module.weight, 0.5, 1.5)

    def _attention(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        a = self.attention
        q, k, v = (a[f"to_{n}"](x).unflatten(-1, (HEADS, HEAD_DIM)).transpose(1, 2) for n in "qkv")
        rotation = torch.polar(torch.ones_like(angles), angles)
        q, k = (
            torch.view_as_real(torch.view_as_complex(t.unflatten(-1, (-1, 2))) * rotation).flatten(-2)
            for t in (a["norm_q"](q), a["norm_k"](k))
        )
        return a["to_out"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))

    def forward(self, x: torch.Tensor, angles: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """x [1, N, DIM]; angles [N, HEAD_DIM / 2]; t_emb [1, 1, 256]."""
        scale_msa = scale_mlp = gate_msa = gate_mlp = 1.0
        if self.adaLN_modulation is not None:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(4, dim=-1)
            scale_msa, scale_mlp = 1 + scale_msa, 1 + scale_mlp
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        h = self._attention(self.attention_norm1(x) * scale_msa, angles)
        x = x + gate_msa * self.attention_norm2(h)
        h = self.ffn_norm1(x) * scale_mlp
        ff = self.feed_forward
        h = ff["w2"](F.silu(ff["w1"](h)) * ff["w3"](h))
        return x + gate_mlp * self.ffn_norm2(h)


@MESH_PARAMS
@pytest.mark.parametrize("modulated", [True, False], ids=["modulated_ring", "context_refiner"])
def test_transformer_block(*, mesh_device: ttnn.MeshDevice, modulated: bool) -> None:
    torch.manual_seed(0)
    image_len = IMAGE_LEN if modulated else 0
    valid, padded = image_len + CAPTION_LEN, image_len + CAPTION_PADDED

    reference = _ReferenceBlock(modulation=modulated)
    x, t_emb = torch.randn(1, padded, DIM), torch.randn(1, 1, 256)
    angles = torch.outer(torch.arange(padded), 256.0 ** -(torch.arange(HEAD_DIM // 2) / (HEAD_DIM // 2)))
    with torch.no_grad():
        expected = reference(x[:, :valid], angles[:valid], t_emb)

    sp_factor, tp_factor = mesh_device.shape[SP_AXIS], mesh_device.shape[TP_AXIS]
    block = MingImageTransformerBlock(
        hidden_size=DIM,
        num_heads=HEADS,
        intermediate_size=FFN_DIM,
        norm_eps=NORM_EPS,
        adaln_dim=256,
        modulation=modulated,
        mesh_device=mesh_device,
        ccl_manager=CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring),
        parallel_config=DiTParallelConfig.from_tuples(cfg=(1, 0), tp=(tp_factor, TP_AXIS), sp=(sp_factor, SP_AXIS)),
        padding_config=PaddingConfig.from_tensor_parallel_factor(HEADS, HEAD_DIM, tp_factor),
    )
    block.load_torch_state_dict(reference.state_dict())

    seq_axis = SP_AXIS if modulated else None
    cos, sin = (
        tensor.from_torch(
            t.repeat_interleave(2, -1)[None, None], device=mesh_device, mesh_axes=[None, None, seq_axis, None]
        )
        for t in (angles.cos(), angles.sin())
    )
    if modulated:
        inputs = {
            "adaln_input": tensor.from_torch(t_emb, device=mesh_device),
            "spatial_sequence_length": tensor.logical_length_tensor(valid, device=mesh_device),  # as the pipeline
        }
    else:
        mask = torch.zeros(1, 1, padded, padded)
        mask[..., valid:] = MASK_VALUE
        inputs = {"attn_mask": tensor.from_torch(mask, device=mesh_device)}
    out = block(
        tensor.from_torch(x, device=mesh_device, mesh_axes=[None, seq_axis, TP_AXIS]), cos=cos, sin=sin, **inputs
    )

    actual = tensor.to_torch(out, mesh_axes=[None, seq_axis, TP_AXIS])[:, :valid]
    assert_quality(expected, actual, pcc=0.99, relative_rmse=0.05)
