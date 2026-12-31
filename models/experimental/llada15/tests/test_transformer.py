# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 1.5 modules on four chips against the model's own code on CPU, with the real weights, at 768 tokens.

Set LLADA_MODEL_DIR to the checkpoint folder. Module inputs are the reference's own activations (see reference.py).
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.llada15.tests import reference
from models.experimental.llada15.tt.transformer import (
    LLaDAAttention,
    LLaDABlock,
    LLaDAConfig,
    LLaDALMHead,
    LLaDAMLP,
    LLaDATransformer,
    padding_mask,
    rope_tables,
)
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import from_torch, to_torch

CONFIG = LLaDAConfig()
SEQUENCE = 768
GEN_LENGTH = 256
SPLIT = [None, None, None, 1]  # split by width over the mesh axis

MIN_PCC = 0.9999
MAX_RELATIVE_RMSE = 0.01
MIN_TOP1 = 0.99
# How far the mean logits PCC may fall below that of the reference's own bf16 run. An absolute bar would sit inside
# the noise: bf16 rounding alone, on CPU, gives 0.9976 to 0.9993 depending on the input.
MAX_PCC_LOSS = 0.0005

pytestmark = pytest.mark.parametrize(
    "mesh_device, device_params",
    [((1, 4), {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING})],
    ids=["1x4"],
    indirect=True,
)

layers = pytest.mark.parametrize("layer", [0, 15, 31])


@pytest.fixture
def parallel(mesh_device):
    ccl_manager = CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    return {"mesh_device": mesh_device, "ccl_manager": ccl_manager}


def compare(name, expected, actual):
    expected, actual = expected.double().flatten(), actual.double().flatten()
    assert expected.shape == actual.shape
    pcc = torch.corrcoef(torch.stack([expected, actual]))[0, 1].item()
    rmse = ((actual - expected).square().mean().sqrt() / expected.std()).item()
    logger.info(f"RESULT {name}: PCC {pcc:.7f}, RMSE/std {rmse:.4%}")
    return pcc, rmse


def check(name, expected, actual):
    pcc, rmse = compare(name, expected, actual)
    assert pcc >= MIN_PCC
    assert rmse <= MAX_RELATIVE_RMSE


def device_ids(ids, mesh_device):
    return from_torch(ids, device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


def attention_reference(block, x, keep=None):
    """The reference block's attention sub-layer, projections included, on an already normalized input."""
    bias = None
    if keep is not None:
        bias = torch.zeros(1, 1, SEQUENCE, SEQUENCE).masked_fill(~keep.bool(), torch.finfo(torch.float32).min)
    return block.attention(block.q_proj(x), block.k_proj(x), block.v_proj(x), bias)[0]


@pytest.mark.timeout(300)
def test_embedding(mesh_device, parallel):
    ids = reference.load_case("full").input_ids
    model = LLaDATransformer(LLaDAConfig(n_layers=0), **parallel)
    model.wte.load_torch_state_dict(reference.load_state("model.transformer.wte."))
    actual = to_torch(model.embed(device_ids(ids, mesh_device)), mesh_axes=SPLIT)
    # A lookup of bf16 rows: exact.
    assert torch.equal(actual[0, 0].float(), reference.run_reference("full")["hidden"][0])


@torch.no_grad()
@pytest.mark.timeout(300)
@pytest.mark.parametrize("case", ["full", "padded"])
@layers
def test_attention(mesh_device, parallel, layer, case):
    block = reference.build_block(layer)
    keep = reference.load_case(case).attention_mask
    keep = None if keep is None else keep[0]
    x = block.attn_norm(reference.run_reference(case)["hidden"][layer][None])
    x = x.bfloat16().float()
    expected = attention_reference(block, x, keep)

    attention = LLaDAAttention(CONFIG, **parallel)
    names = ("q_proj", "k_proj", "v_proj", "attn_out")
    attention.load_torch_state_dict({k: v for k, v in block.state_dict().items() if k.split(".")[0] in names})
    actual = attention(
        from_torch(x[None], device=mesh_device, mesh_axes=SPLIT),
        rope=rope_tables(CONFIG, SEQUENCE, device=mesh_device),
        mask=None if keep is None else padding_mask(keep, device=mesh_device),
    )
    # Real tokens only: the pads' activations are the largest and would hide errors elsewhere.
    real = slice(None) if keep is None else keep.bool()
    check(f"attention, layer {layer}, {case}", expected[0, real], to_torch(actual, mesh_axes=SPLIT)[0, 0, real])


@torch.no_grad()
@pytest.mark.timeout(300)
@layers
def test_mlp(mesh_device, parallel, layer):
    block = reference.build_block(layer)
    hidden = reference.run_reference("full")["hidden"][layer][None]
    x = block.ff_norm(hidden + attention_reference(block, block.attn_norm(hidden))).bfloat16().float()
    expected = block.ff_out(block.act(block.ff_proj(x)) * block.up_proj(x))

    mlp = LLaDAMLP(CONFIG, **parallel)
    names = ("ff_proj", "up_proj", "ff_out")
    mlp.load_torch_state_dict({k: v for k, v in block.state_dict().items() if k.split(".")[0] in names})
    actual = mlp(from_torch(x[None], device=mesh_device, mesh_axes=SPLIT))
    check(f"mlp, layer {layer}", expected, to_torch(actual, mesh_axes=SPLIT))


@torch.no_grad()
@pytest.mark.timeout(300)
@layers
def test_block(mesh_device, parallel, layer):
    """The block's output, and its update of the residual stream alone, which the input does not dominate."""
    hidden = reference.run_reference("full")["hidden"]
    x = hidden[layer]
    expected = reference.build_block(layer)(x[None])[0]

    block = LLaDABlock(CONFIG, **parallel)
    block.load_torch_state_dict(reference.load_state(f"model.transformer.blocks.{layer}."))
    actual = block(
        from_torch(x[None, None], device=mesh_device, dtype=ttnn.float32, mesh_axes=SPLIT),
        rope=rope_tables(CONFIG, SEQUENCE, device=mesh_device),
    )
    actual = to_torch(actual, mesh_axes=SPLIT)[0].float()
    check(f"block, layer {layer}", expected, actual)
    check(f"block, layer {layer}, update only", expected - x, actual - x)


@torch.no_grad()
@pytest.mark.timeout(300)
def test_lm_head(mesh_device, parallel):
    expected = reference.run_reference("full")
    head = LLaDALMHead(CONFIG, **parallel)
    state = {f"{n}.weight": reference.load_state(f"model.transformer.{n}.")["weight"] for n in ("ln_f", "ff_out")}
    head.load_torch_state_dict(state)
    x = from_torch(expected["hidden"][-1][None, None], device=mesh_device, dtype=ttnn.float32, mesh_axes=SPLIT)
    actual = head(x, rows=GEN_LENGTH)
    assert actual.dtype == ttnn.float32  # bf16 logits tie
    check("final norm and lm head", expected["logits"], to_torch(actual, mesh_axes=SPLIT))


@torch.no_grad()
@pytest.mark.timeout(840)
def test_full_forward(mesh_device, parallel):
    """All 32 layers from token ids, on the masked positions of eight inputs: what the sampler sees.

    A single input decides little: equivalent precision settings differ by up to 0.003 in PCC on one input.
    """
    model = LLaDATransformer(CONFIG, **parallel)
    model.load_torch_state_dict(reference.load_state("model.transformer."))
    rope = rope_tables(CONFIG, SEQUENCE, device=mesh_device)

    pccs, own_pccs, agree, confidence_errors = [], [], [], []
    for name in ("full", "padded"):
        runs = zip(reference.masked_logits(name), reference.masked_logits(name, torch.bfloat16))
        for i, ((case, expected), (_, expected_bf16)) in enumerate(runs):
            keep = case.attention_mask
            mask = None if keep is None else padding_mask(keep[0], device=mesh_device)
            actual = model(device_ids(case.input_ids, mesh_device), rope=rope, mask=mask, gen_length=GEN_LENGTH)
            actual = to_torch(actual, mesh_axes=SPLIT)[0, 0].float()[case.masked]
            pccs.append(compare(f"full forward, {name} {i}", expected, actual)[0])
            own_pccs.append(compare(f"reference bf16, {name} {i}", expected, expected_bf16)[0])
            agree.append(expected.argmax(-1) == actual.argmax(-1))
            confidence = [t.softmax(-1).max(-1).values for t in (expected, actual)]
            confidence_errors.append((confidence[1] - confidence[0]).mean().item())

    pcc, own_pcc = (sum(p) / len(p) for p in (pccs, own_pccs))
    top1 = torch.cat(agree).double().mean().item()
    bias = sum(confidence_errors) / len(confidence_errors)
    logger.info(
        f"RESULT full forward, pooled: PCC {pcc:.6f}, reference bf16 {own_pcc:.6f}, top-1 {top1:.4f}, "
        f"mean confidence error {bias:+.5f}"
    )
    assert top1 >= MIN_TOP1
    assert pcc >= own_pcc - MAX_PCC_LOSS
    assert abs(bias) <= 0.01  # the sampler ranks positions by confidence, which PCC does not constrain
