# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1's text model in ttml: its configuration from a checkpoint's, the checkpoint loader, and the decoder
layers against a reference.

The loader is checked on a small synthetic checkpoint with M3.1's layout and formats: MXFP8 attention and dense and
shared MLPs, NVFP4 routed experts, the router in fp32, scales in another shard than their weights. The decoder layers
are checked on the same checkpoint against a reference built from M3.1's own pieces (``reference/model.py``'s
``rms_norm``, ``ffn`` and the attention pieces) and our glue for the routing and the combine. The ops' numerics,
swigluoai's included, are tested in tests/ops. With ``MINIMAX_M31_CHECKPOINT`` pointing at a real checkpoint, real
layers' routers are checked against the fp32 routing rule.
"""

from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import ttnn
import ttml
from minimax_m3_helpers import device_grad, reference_attention
from tensor_helpers import assert_relative_error, to_bf16, to_device
from ttml.common.utils import build_rope_params_from_config
from ttml.models.minimax_m3 import (
    MiniMaxM3,
    MiniMaxM3Block,
    MiniMaxM3Config,
    checkpoint_reader,
    load_block,
    load_hf_checkpoint,
    load_router,
    weights_from_hf,
)
from ttml.parallel import TPStrategy

from models.common.quantized_checkpoint import dequant_mxfp8, dequant_nvfp4
from models.common.tests.quantized_checkpoint_encoders import quantize_mxfp8, quantize_nvfp4
from models.demos.minimax_m3.reference.model import ffn, rms_norm
from models.demos.minimax_m3.utils.model_variant import load_config

M31 = "MiniMax-M3.1"
SEED = 2026
PREFIX = "language_model."
ATTENTION = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight")
CHECKPOINT = os.environ.get("MINIMAX_M31_CHECKPOINT")
# Relative L2 error bar for the decoder layers against the reference: about 3 times the largest error measured on a
# Blackhole p150b (0.0095, the router gate's gradient; outputs and input gradients 0.0025).
LAYER_MAX_ERROR = 3e-2


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _tiny_hf_config() -> dict:
    """M3.1's text config shrunk to one dense and one MoE layer, small widths, and a vocab that pads to 128."""
    return {
        **load_config(M31),
        "hidden_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rotary_dim": 32,
        "vocab_size": 100,
        "num_hidden_layers": 2,
        "moe_layer_freq": [0, 1],
        "dense_intermediate_size": 128,
        "intermediate_size": 64,
        "shared_intermediate_size": 64,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
    }


def _write_checkpoint(directory, hf: dict) -> dict[str, np.ndarray]:
    """A two-shard checkpoint of ``hf``'s text model in M3.1's formats; returns each model-facing tensor, dequantized."""
    torch.manual_seed(SEED)
    shards, tensors = ({}, {}), {}
    h, d, nq, nkv = hf["hidden_size"], hf["head_dim"], hf["num_attention_heads"], hf["num_key_value_heads"]

    def plain(name, shape, std, dtype=torch.bfloat16, mean=0.0):
        value = (torch.randn(shape) * std + mean).to(dtype)
        shards[0][PREFIX + name] = value
        tensors[name] = value.float().numpy()

    def mxfp8(name, rows, cols):
        weight, scale_inv = quantize_mxfp8(torch.randn(rows, cols) * 0.02)
        shards[0][PREFIX + name] = weight
        shards[1][PREFIX + name + "_scale_inv"] = scale_inv
        tensors[name] = dequant_mxfp8(weight, scale_inv).float().numpy()

    def nvfp4(name, rows, cols):
        packed, scale, global_scale = quantize_nvfp4(torch.randn(rows, cols) * 0.02)
        base = PREFIX + name.removesuffix("weight")
        shards[0][base + "weight_packed"] = packed
        shards[1][base + "weight_scale"] = scale
        shards[0][base + "weight_global_scale"] = global_scale
        shards[1][base + "input_global_scale"] = torch.tensor(17.0)
        tensors[name] = dequant_nvfp4(packed, scale, global_scale).float().numpy()

    plain("model.embed_tokens.weight", (hf["vocab_size"], h), 0.02)
    plain("lm_head.weight", (hf["vocab_size"], h), 0.02)
    plain("model.norm.weight", (h,), 0.1)
    for layer, moe in enumerate(hf["moe_layer_freq"]):
        p = f"model.layers.{layer}."
        plain(p + "input_layernorm.weight", (h,), 0.1)
        plain(p + "post_attention_layernorm.weight", (h,), 0.1)
        mxfp8(p + "self_attn.q_proj.weight", nq * d, h)
        mxfp8(p + "self_attn.k_proj.weight", nkv * d, h)
        mxfp8(p + "self_attn.v_proj.weight", nkv * d, h)
        mxfp8(p + "self_attn.o_proj.weight", h, nq * d)
        plain(p + "self_attn.q_norm.weight", (d,), 0.1)
        plain(p + "self_attn.k_norm.weight", (d,), 0.1)
        plain(p + "self_attn.index_q_proj.weight", (d, h), 0.02)  # sparse attention's indexer: not loaded
        if moe:
            m = p + "block_sparse_moe."
            plain(m + "gate.weight", (hf["num_local_experts"], h), 0.02, torch.float32)
            plain(m + "e_score_correction_bias", (hf["num_local_experts"],), 0.05, torch.float32, mean=20.0)
            for e in range(hf["num_local_experts"]):
                nvfp4(f"{m}experts.{e}.w1.weight", hf["intermediate_size"], h)
                nvfp4(f"{m}experts.{e}.w3.weight", hf["intermediate_size"], h)
                nvfp4(f"{m}experts.{e}.w2.weight", h, hf["intermediate_size"])
            s = m + "shared_experts."
            mxfp8(s + "gate_proj.weight", hf["shared_intermediate_size"], h)
            mxfp8(s + "up_proj.weight", hf["shared_intermediate_size"], h)
            mxfp8(s + "down_proj.weight", h, hf["shared_intermediate_size"])
        else:
            mxfp8(p + "mlp.gate_proj.weight", hf["dense_intermediate_size"], h)
            mxfp8(p + "mlp.up_proj.weight", hf["dense_intermediate_size"], h)
            mxfp8(p + "mlp.down_proj.weight", h, hf["dense_intermediate_size"])
    shards[1]["vision_tower.blocks.0.weight"] = torch.zeros(4, 4)  # outside the text model: not loaded

    weight_map = {}
    for i, shard in enumerate(shards):
        save_file(shard, os.path.join(directory, f"model-{i}.safetensors"))
        weight_map.update({key: f"model-{i}.safetensors" for key in shard})
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": weight_map}, f)
    return tensors


def _expected_parameters(cfg: MiniMaxM3Config, t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The value each parameter of a ``MiniMaxM3`` built from ``cfg`` holds after loading checkpoint tensors ``t``."""
    embedding = t["model.embed_tokens.weight"]
    padded_vocab = (cfg.vocab_size + 31) // 32 * 32
    out = {
        "tok_emb.weight": np.pad(embedding, ((0, padded_vocab - embedding.shape[0]), (0, 0))),
        "fc.weight": t["lm_head.weight"],
        "ln_fc.weight": 1.0 + t["model.norm.weight"],
    }
    for block, moe in enumerate(cfg.moe_layer_freq):
        p, b = f"model.layers.{block}.", f"blocks.{block}."
        out[b + "input_layernorm.weight"] = 1.0 + t[p + "input_layernorm.weight"]
        out[b + "post_attention_layernorm.weight"] = 1.0 + t[p + "post_attention_layernorm.weight"]
        attention = weights_from_hf(cfg, {name: t[p + "self_attn." + name] for name in ATTENTION})
        out.update({b + "self_attn." + name: array for name, array in attention.items()})
        mlp, prefix = (b + "mlp.", p + "block_sparse_moe.shared_experts.") if moe else (b + "mlp.", p + "mlp.")
        if moe:
            out[mlp + "gate.weight"] = t[p + "block_sparse_moe.gate.weight"]
            for e in range(cfg.num_local_experts):
                experts = f"{p}block_sparse_moe.experts.{e}."
                out[f"{mlp}w_gate_{e}"] = t[experts + "w1.weight"]
                out[f"{mlp}w_up_{e}"] = t[experts + "w3.weight"]
                out[f"{mlp}w_down_{e}"] = t[experts + "w2.weight"]
            mlp += "shared_experts."
        for ours, theirs in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
            out[f"{mlp}{ours}.weight"] = t[f"{prefix}{theirs}.weight"]
    return out


def test_config_takes_the_layers_it_is_given():
    cfg = MiniMaxM3Config.from_hf_config(load_config(M31), layers=[2, 3])
    assert (cfg.num_hidden_layers, cfg.moe_layer_freq) == (2, (0, 1))


@pytest.mark.parametrize(
    "override, message",
    [
        ({"hidden_act": "silu"}, "hidden_act='silu'"),
        ({"scoring_func": "softmax"}, "scoring_func='softmax'"),
        ({"use_routing_bias": False}, "use_routing_bias false"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"shared_intermediate_size": 6144}, "shared expert width"),
    ],
)
def test_config_refuses_what_the_model_does_not_implement(override, message, expect_error):
    with expect_error(NotImplementedError, message):
        MiniMaxM3Config.from_hf_config({**load_config(M31), **override})


def test_config_refuses_a_shared_expert_width_the_model_would_ignore(expect_error):
    """Built directly, not only from a checkpoint's config."""
    with expect_error(NotImplementedError, "shared expert width"):
        MiniMaxM3Config(intermediate_size=32, shared_intermediate_size=64)


def test_layers_refuse_sequence_parallelism(expect_error):
    with expect_error(NotImplementedError, "TENSOR_SEQUENCE"):
        MiniMaxM3Block(MiniMaxM3Config(tp_strategy=TPStrategy.TENSOR_SEQUENCE), 0, None)


@pytest.mark.requires_device
def test_every_mlp_takes_the_configs_swigluoai_constants():
    """The dense MLP, the routed experts and the shared expert run swigluoai with the config's constants. The other
    tests use M3.1's, which are also the defaults, so they would not see a constant that doesn't arrive."""
    cfg = MiniMaxM3Config.from_hf_config(
        {**_tiny_hf_config(), "swiglu_alpha": 1.25, "swiglu_limit": 5.0}, max_position_embeddings=32
    )
    model = MiniMaxM3(cfg)
    dense, moe = model.blocks[0].mlp, model.blocks[1].mlp
    shared = moe.shared_experts
    assert (dense.activation, dense.alpha, dense.limit) == ("swigluoai", 1.25, 5.0)
    assert (moe.expert_activation, moe.swiglu_alpha, moe.swiglu_limit) == ("swigluoai", 1.25, 5.0)
    assert (shared.activation, shared.alpha, shared.limit) == ("swigluoai", 1.25, 5.0)


@pytest.mark.requires_device
def test_loader_fills_every_parameter(tmp_path):
    hf = _tiny_hf_config()
    tensors = _write_checkpoint(tmp_path, hf)
    cfg = MiniMaxM3Config.from_hf_config(hf, max_position_embeddings=64)
    model = MiniMaxM3(cfg)
    load_hf_checkpoint(model, tmp_path)

    expected = _expected_parameters(cfg, tensors)
    params = dict(model.named_parameters())
    assert set(params) == set(expected)
    for name, want in expected.items():
        got = params[name].to_numpy(ttnn.DataType.FLOAT32)
        np.testing.assert_array_equal(got.reshape(want.shape), to_bf16(want), err_msg=name)

    bias = tensors["model.layers.1.block_sparse_moe.e_score_correction_bias"].astype(np.float64)
    got = model.blocks[1].mlp._expert_bias.tensor.to_numpy(ttnn.DataType.FLOAT32).reshape(bias.shape)
    np.testing.assert_array_equal(got, to_bf16(bias - bias.mean()))


@pytest.mark.requires_device
def test_loader_keeps_fp32_master_weights(tmp_path):
    """With fp32 master weights, loaded values keep their fp32 bits: the norms' ``1 + w`` isn't rounded to bf16."""
    hf = _tiny_hf_config()
    tensors = _write_checkpoint(tmp_path, hf)
    cfg = MiniMaxM3Config.from_hf_config(hf, max_position_embeddings=64)
    model = MiniMaxM3(cfg)
    ttml.core.store_trainable_parameters_as(model.parameters(), ttnn.DataType.FLOAT32)
    load_hf_checkpoint(model, tmp_path)

    expected = _expected_parameters(cfg, tensors)
    params = dict(model.named_parameters())
    for name, want in expected.items():
        got = params[name].to_numpy(ttnn.DataType.FLOAT32)
        np.testing.assert_array_equal(got.reshape(want.shape), want.astype(np.float32), err_msg=name)
    # So the check can fail: bf16 would round the final norm's 1 + w.
    norm = expected["ln_fc.weight"].astype(np.float32)
    assert np.any(to_bf16(norm) != norm)


@pytest.mark.requires_device
def test_loader_refuses_a_tensor_of_the_wrong_shape(tmp_path, expect_error):
    """A checkpoint tensor with the parameter's element count but another shape, a transposed router gate here, is
    refused instead of reshaped."""
    hf = _tiny_hf_config()
    tensors = _write_checkpoint(tmp_path, hf)
    model = MiniMaxM3(MiniMaxM3Config.from_hf_config(hf, max_position_embeddings=32))
    prefix = "model.layers.1.block_sparse_moe."

    def read(name):
        return tensors[name].T if name == prefix + "gate.weight" else tensors[name]

    with expect_error(ValueError, f"{prefix}gate.weight: checkpoint tensor"):
        load_router(model.blocks[1].mlp, read, prefix)


def _as_held(tensors: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """One layer's checkpoint tensors without ``prefix``, as the device holds them: a norm weight ``w`` as
    ``bf16(1 + w) - 1`` (the loader folds the 1 in and stores bf16), the router gate in bf16. The correction bias stays
    as read: the loader centers it before rounding."""
    out = {}
    for name, array in tensors.items():
        if not name.startswith(prefix):
            continue
        short = name.removeprefix(prefix)
        if short.endswith("norm.weight"):
            array = to_bf16(1.0 + array) - 1.0
        elif short.endswith("gate.weight"):
            array = to_bf16(array)
        out[short] = array.astype(np.float32)
    return out


def _reference_moe(cfg: MiniMaxM3Config, w: dict[str, torch.Tensor], x: torch.Tensor, picks: np.ndarray):
    """M3.1's mixture of experts on torch tensors, routed to ``picks`` [tokens, k]: the picked sigmoid scores, normalized
    and scaled by routed_scaling_factor, weight the picked experts' MLPs; the shared expert is added."""
    flat = x.reshape(-1, cfg.hidden_size)
    swiglu = (cfg.swiglu_alpha, cfg.swiglu_limit)
    m = "block_sparse_moe."
    scores = torch.sigmoid(flat @ w[m + "gate.weight"].T)
    picked = torch.from_numpy(picks)
    weights = scores.gather(1, picked)
    weights = weights / weights.sum(-1, keepdim=True) * cfg.routed_scaling_factor
    out = torch.zeros_like(flat)
    for e in range(cfg.num_local_experts):
        rows, slots = (picked == e).nonzero(as_tuple=True)
        if rows.numel():
            p = f"{m}experts.{e}."
            y = ffn(flat[rows], w[p + "w1.weight"], w[p + "w3.weight"], w[p + "w2.weight"], *swiglu)
            out = out.index_add(0, rows, weights[rows, slots].unsqueeze(-1) * y)
    s = m + "shared_experts."
    out = out + ffn(flat, w[s + "gate_proj.weight"], w[s + "up_proj.weight"], w[s + "down_proj.weight"], *swiglu)
    return out.reshape(x.shape)


def _reference_layer(hf: dict, cfg: MiniMaxM3Config, held: dict, x: np.ndarray, upstream: np.ndarray, picks=None):
    """Output, input gradient and weight gradients of ``mean(layer(x) * upstream)`` in fp32 (the reference's rms_norm
    computes in fp32): pre-norm attention and a pre-norm MLP, each added to the residual."""
    w = {name: torch.from_numpy(array).requires_grad_() for name, array in held.items()}
    x_t = torch.from_numpy(x.astype(np.float32)).requires_grad_()
    eps = cfg.rms_norm_eps
    attention = {name: w["self_attn." + name] for name in ATTENTION}
    h = x_t + reference_attention(hf, attention, rms_norm(x_t, w["input_layernorm.weight"], eps, gemma=True))
    normed = rms_norm(h, w["post_attention_layernorm.weight"], eps, gemma=True)
    if picks is None:
        dense = (w["mlp.gate_proj.weight"], w["mlp.up_proj.weight"], w["mlp.down_proj.weight"])
        mlp = ffn(normed, *dense, cfg.swiglu_alpha, cfg.swiglu_limit)
    else:
        mlp = _reference_moe(cfg, w, normed, picks)
    out = h + mlp
    (out * torch.from_numpy(upstream.astype(np.float32))).mean().backward()
    grads = {name: tensor.grad.numpy() for name, tensor in w.items() if tensor.grad is not None}
    return out.detach().numpy(), x_t.grad.numpy(), grads


@pytest.mark.requires_device
@pytest.mark.parametrize("layer", [0, 1], ids=["dense", "moe"])
def test_decoder_layer_matches_the_reference(tmp_path, layer):
    """A dense and an MoE decoder layer, loaded from the synthetic checkpoint: output, input gradient and the MLP's,
    norms' and o_proj's weight gradients match the reference. The MoE reference routes the tokens to the experts the
    device picked, so near-ties between experts can't flip a token; the picks themselves must agree with the fp32
    routing rule wherever its choice is clear."""
    hf = _tiny_hf_config()
    tensors = _write_checkpoint(tmp_path, hf)
    batch, seq_len = 2, 32
    cfg = MiniMaxM3Config.from_hf_config(hf, max_position_embeddings=seq_len)
    model = MiniMaxM3(cfg)
    load_hf_checkpoint(model, tmp_path)
    block, moe = model.blocks[layer], bool(cfg.moe_layer_freq[layer])

    rng = np.random.default_rng(SEED + layer)
    x = to_bf16(rng.standard_normal((batch, seq_len, cfg.hidden_size)))
    upstream = to_bf16(rng.standard_normal(x.shape))
    shape = (batch, 1, seq_len, cfg.hidden_size)

    picks = None
    held = _as_held(tensors, f"model.layers.{layer}.")
    if moe:
        k, tokens = cfg.num_experts_per_tok, batch * seq_len
        x_tt = to_device(x.reshape(shape))
        h = ttml.ops.binary.add(x_tt, block.self_attn(block.input_layernorm(x_tt), None))
        normed = block.post_attention_layernorm(h)
        _, _, topk = block.mlp.compute_routing(normed)
        picks = ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).numpy().reshape(tokens, k).astype(np.int64)
        # The fp32 rule on the device's own router input: sigmoid scores plus the centered bias pick the top k.
        n = normed.to_numpy(ttnn.DataType.FLOAT32).reshape(tokens, -1).astype(np.float64)
        bias = held["block_sparse_moe.e_score_correction_bias"].astype(np.float64)
        centered = to_bf16(bias - bias.mean()).astype(np.float64)
        biased = 1.0 / (1.0 + np.exp(-(n @ held["block_sparse_moe.gate.weight"].T.astype(np.float64)))) + centered
        rule = np.sort(np.argsort(-biased, axis=-1, kind="stable")[:, :k], axis=-1)
        ranked = -np.sort(-biased, axis=-1)
        clear = ranked[:, k - 1] - ranked[:, k] > 0.02
        assert clear.any(), "no token has a clear choice"
        np.testing.assert_array_equal(np.sort(picks, axis=-1)[clear], rule[clear])
        ttml.autograd.AutoContext.get_instance().reset_graph()

    ref_out, ref_dx, ref_grads = _reference_layer(hf, cfg, held, x, upstream, picks)

    x_tt = to_device(x.reshape(shape), requires_grad=True)
    out = block(x_tt, None)
    ttml.ops.unary.mean(ttml.ops.binary.mul(out, to_device(upstream.reshape(shape)))).backward(False)
    assert_relative_error(out.to_numpy().reshape(ref_out.shape), ref_out, LAYER_MAX_ERROR, "layer output")
    assert_relative_error(device_grad(x_tt).reshape(ref_dx.shape), ref_dx, LAYER_MAX_ERROR, "layer input grad")

    params = dict(block.named_parameters())
    pairs = {
        "input_layernorm.weight": "input_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
        "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    }
    if moe:
        pairs["mlp.gate.weight"] = "block_sparse_moe.gate.weight"
        for ours, theirs in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
            pairs[f"mlp.shared_experts.{ours}.weight"] = f"block_sparse_moe.shared_experts.{theirs}.weight"
        for e in sorted(set(picks.reshape(-1).tolist())):
            for ours, theirs in (("w_gate", "w1"), ("w_up", "w3"), ("w_down", "w2")):
                pairs[f"mlp.{ours}_{e}"] = f"block_sparse_moe.experts.{e}.{theirs}.weight"
    else:
        for ours, theirs in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
            pairs[f"mlp.{ours}.weight"] = f"mlp.{theirs}.weight"
    for ours, theirs in pairs.items():
        want = ref_grads[theirs]
        assert_relative_error(device_grad(params[ours]).reshape(want.shape), want, LAYER_MAX_ERROR, f"{ours} grad")


def _real_config(layers) -> MiniMaxM3Config:
    with open(os.path.join(CHECKPOINT, "config.json")) as f:
        text = json.load(f)
    return MiniMaxM3Config.from_hf_config(text.get("text_config", text), layers=layers)


@pytest.mark.requires_device
@pytest.mark.skipif(not CHECKPOINT, reason="MINIMAX_M31_CHECKPOINT is not set")
@pytest.mark.parametrize("layer", [0, 3], ids=["dense", "moe"])
def test_real_layer_loads(layer):
    """A real layer loads whole: spot checks against the checkpoint, read directly."""
    cfg = _real_config([layer])
    block = MiniMaxM3Block(cfg, 0, build_rope_params_from_config(cfg, cfg.head_dim))
    read, prefix = checkpoint_reader(CHECKPOINT), f"model.layers.{layer}."
    load_block(block, cfg, read, layer)

    def check(tensor, want):
        np.testing.assert_array_equal(tensor.to_numpy(ttnn.DataType.FLOAT32).reshape(want.shape), to_bf16(want))

    check(block.input_layernorm.weight.tensor, 1.0 + read(prefix + "input_layernorm.weight"))
    attention = weights_from_hf(cfg, {name: read(prefix + "self_attn." + name) for name in ATTENTION})
    check(block.self_attn.o_proj.weight.tensor, attention["o_proj.weight"])
    if cfg.moe_layer_freq[0]:
        moe = prefix + "block_sparse_moe."
        check(block.mlp.w_gate[0].tensor, read(moe + "experts.0.w1.weight"))
        check(block.mlp.w_down[-1].tensor, read(f"{moe}experts.{cfg.num_local_experts - 1}.w2.weight"))
        check(block.mlp.shared_experts.w3.weight.tensor, read(moe + "shared_experts.up_proj.weight"))
    else:
        check(block.mlp.w2.weight.tensor, read(prefix + "mlp.down_proj.weight"))


@pytest.mark.requires_device
@pytest.mark.skipif(not CHECKPOINT, reason="MINIMAX_M31_CHECKPOINT is not set")
@pytest.mark.parametrize("layer", [3, 31, 59])
def test_real_router_picks_the_fp32_rules_experts(layer):
    """Where the fp32 routing rule's choice is clear, the device picks the same experts with the correction bias
    centered, as the loader stores it. The agreement with the bias as the checkpoint stores it is printed next to it.

    The router's inputs are random hidden states through the layer's real post-attention norm. A choice is clear when the
    rule's 4th and 5th biased scores differ by more than 0.01, about three bf16 steps near 1; closer ones are ties at the
    device's precision, which it breaks its own way."""
    # Only the router is loaded, so the experts can be thin.
    cfg = dataclasses.replace(_real_config([layer]), intermediate_size=32, shared_intermediate_size=32)
    block = MiniMaxM3Block(cfg, 0, build_rope_params_from_config(cfg, cfg.head_dim))
    read, prefix = checkpoint_reader(CHECKPOINT), f"model.layers.{layer}."
    load_router(block.mlp, read, prefix + "block_sparse_moe.")

    tokens, k = 1024, cfg.num_experts_per_tok
    hidden = np.random.default_rng(SEED).standard_normal((tokens, cfg.hidden_size))
    norm = 1.0 + read(prefix + "post_attention_layernorm.weight")
    x = to_bf16(hidden / np.sqrt((hidden**2).mean(-1, keepdims=True) + cfg.rms_norm_eps) * norm)

    gate = read(prefix + "block_sparse_moe.gate.weight").astype(np.float64)
    bias = read(prefix + "block_sparse_moe.e_score_correction_bias").astype(np.float64)
    biased = 1.0 / (1.0 + np.exp(-(x.astype(np.float64) @ gate.T))) + bias
    rule = np.sort(np.argsort(-biased, axis=-1, kind="stable")[:, :k], axis=-1)
    ranked = -np.sort(-biased, axis=-1)
    clear = ranked[:, k - 1] - ranked[:, k] > 0.01
    assert clear.mean() > 0.1, f"only {clear.mean():.0%} of the tokens have a clear choice"

    def agreement() -> float:
        _, _, topk = block.mlp.compute_routing(to_device(x.reshape(1, 1, tokens, -1)))
        picked = np.sort(ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).numpy().reshape(tokens, -1), axis=-1)
        return np.mean(np.all(picked == rule, axis=-1)[clear])

    centered = agreement()
    ttml.autograd.assign_numpy(block.mlp._expert_bias.tensor, bias.astype(np.float32).reshape(1, 1, 1, -1))
    stored = agreement()
    print(
        f"layer {layer}: {clear.mean():.0%} of tokens have a clear choice; the device agrees on {centered:.1%} of them"
    )
    print(f"layer {layer}: with the bias as stored, on {stored:.1%}")
    assert centered >= 0.99
