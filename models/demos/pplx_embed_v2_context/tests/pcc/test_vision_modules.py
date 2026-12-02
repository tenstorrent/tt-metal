# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision sub-modules in isolation vs HF fp32 (real weights), each fed the HF input of that module.

patch embed, interpolated position embedding (block-0 input), 2D rotary cos/sin, LayerNorm,
attention (block-diagonal per image), MLP (blocks 0 and 11) and the patch merger. Image sets:
dog_512 (one image) and batch2 (two images of different sizes, padded segments).
"""

import pytest
import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import PCC_BAR, pcc, report
from models.demos.pplx_embed_v2_context.tests.vision_common import (
    VISION_SETS,
    format_token_metrics,
    from_device_patches,
    layer_norm_ref,
    to_device_patches,
    token_metrics,
)
from models.demos.pplx_embed_v2_context.tt.vision.vision_model import VisionModel

SETS = ["dog_512", "batch2"]


@pytest.fixture(scope="module")
def vision_model(pplx_device, vision_cfg, vision_state):
    model = VisionModel.from_state_dict(vision_state, vision_cfg, pplx_device)
    model.load_device_weights()
    return model


@pytest.fixture
def case(request, vision_model, vision_reference_for):
    ref = vision_reference_for(VISION_SETS[request.param])
    inputs = vision_model.prepare_inputs(ref.pixel_values, ref.grid_thw)
    yield request.param, ref, inputs
    inputs.deallocate()


@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_patch_and_pos_embed(case, vision_model):
    name, ref, inputs = case
    pe = from_device_patches(vision_model.patch_embed(inputs.pixel_values), inputs.segments)
    v_pe = pcc(pe, ref.patch_embed)
    emb = from_device_patches(vision_model.embed(inputs), inputs.segments)
    v_emb = pcc(emb, ref.block_in0)
    pos_tt = emb - pe
    pos_ref = ref.block_in0 - ref.patch_embed
    v_pos = pcc(pos_tt, pos_ref)
    report(
        f"vision/{name}/patch_embed", v_pe, ref.patches_per_image, f"max_abs={(pe - ref.patch_embed).abs().max():.3e}"
    )
    report(
        f"vision/{name}/pos_embed_interp", v_pos, ref.patches_per_image, f"max_abs={(pos_tt - pos_ref).abs().max():.3e}"
    )
    report(f"vision/{name}/embed(block0_in)", v_emb, ref.patches_per_image)
    assert min(v_pe, v_emb, v_pos) >= PCC_BAR


@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_rotary(case, vision_model):
    name, ref, inputs = case
    cos, sin = vision_model.rotary(inputs.rot_row, inputs.rot_col)
    c = from_device_patches(cos, inputs.segments)
    s = from_device_patches(sin, inputs.segments)
    err = max((c - ref.cos).abs().max().item(), (s - ref.sin).abs().max().item())
    report(
        f"vision/{name}/rotary_cos_sin",
        min(pcc(c, ref.cos), pcc(s, ref.sin)),
        ref.patches_per_image,
        f"max_abs={err:.3e}",
    )
    assert err < 1e-5


@pytest.mark.parametrize("block", [0, 11])
@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_layernorm(case, block, vision_model, vision_state, pplx_device):
    name, ref, inputs = case
    x = to_device_patches(ref.block_in(block), inputs.segments, pplx_device)
    y = from_device_patches(vision_model.blocks[block].norm1(x, out_dtype=ttnn.float32), inputs.segments)
    exp = layer_norm_ref(ref.block_in(block), vision_state, f"blocks.{block}.norm1")
    value = pcc(y, exp)
    report(f"vision/{name}/block{block}.norm1", value, ref.patches_per_image, f"max_abs={(y - exp).abs().max():.3e}")
    assert value >= PCC_BAR


@pytest.mark.parametrize("block", [0, 11])
@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_attention(case, block, vision_model, vision_state, pplx_device):
    """HF norm1 output -> TT attention (block-diagonal per image) vs HF attn output."""
    name, ref, inputs = case
    x = layer_norm_ref(ref.block_in(block), vision_state, f"blocks.{block}.norm1")
    cos, sin = vision_model.rotary(inputs.rot_row, inputs.rot_col)
    xt = to_device_patches(x, inputs.segments, pplx_device, dtype=vision_model.precision.attn_input_dtype)
    y = from_device_patches(vision_model.blocks[block].attn(xt, cos, sin, inputs), inputs.segments)
    exp = ref.attn_out[block]
    rows = [
        token_metrics(a, b)
        for a, b in zip(torch.split(y, ref.patches_per_image), torch.split(exp, ref.patches_per_image))
    ]
    value = pcc(y, exp)
    report(
        f"vision/{name}/block{block}.attn",
        value,
        ref.patches_per_image,
        " | ".join(format_token_metrics(m) for m in rows),
    )
    assert min(m["pcc"] for m in rows) >= PCC_BAR


@pytest.mark.parametrize("block", [0, 11])
@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_mlp(case, block, vision_model, vision_state, pplx_device):
    """HF norm2 output (of block_in + attn_out) -> TT MLP vs HF MLP output."""
    name, ref, inputs = case
    x = layer_norm_ref(ref.block_in(block) + ref.attn_out[block], vision_state, f"blocks.{block}.norm2")
    xt = to_device_patches(x, inputs.segments, pplx_device, dtype=vision_model.precision.activation_dtype)
    y = from_device_patches(vision_model.blocks[block].mlp(xt), inputs.segments)
    exp = ref.mlp_out[block]
    value = pcc(y, exp)
    report(f"vision/{name}/block{block}.mlp", value, ref.patches_per_image, f"max_abs={(y - exp).abs().max():.3e}")
    assert value >= PCC_BAR


@pytest.mark.parametrize("case", SETS, indirect=True)
def test_vision_merger(case, vision_model, pplx_device):
    """HF last-block output -> TT merger vs HF merged tokens (pooler_output), per image."""
    name, ref, inputs = case
    x = to_device_patches(ref.block_out[11], inputs.segments, pplx_device)
    out = VisionModel.to_torch(vision_model.merger(x), inputs)
    rows = [token_metrics(o, r) for o, r in zip(out, ref.split_merged(ref.merged))]
    report(
        f"vision/{name}/merger",
        min(m["pcc"] for m in rows),
        ref.patches_per_image,
        " | ".join(format_token_metrics(m) for m in rows),
    )
    assert min(m["pcc"] for m in rows) >= PCC_BAR
