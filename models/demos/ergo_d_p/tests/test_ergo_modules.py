# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill modules on a 4x8 galaxy vs HF reference activations, PCC >= 0.99 each.

Inputs are HF trace activations; expected outputs are HF trace streams where the trace records them (embedding,
router choice, attention residual gate, K/V, logits) and the torch reference on the same checkpoint weights
otherwise (attention, MoE, shared expert, dense MLP). Attention runs on the 15,360-token document in three
production-size chunks, so the 512 sliding window crosses chips and chunks.
"""

import pytest
import torch

from models.demos.ergo_d_p.tests import reference
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    DEVICE_PARAMS,
    LONG_TRACE_DIR,
    MESH_SHAPE,
    MODEL_DIR,
    PCC_GATE,
    TRACE_DIR,
    Prefill,
    layer_input_name,
    num_tokens,
    pcc,
    trace_streams,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.expert_placement import owners
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import ErgoModel
from models.demos.ergo_d_p.tt.norm import tp_rms_norm

pytestmark = [
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
    pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True),
]


def _setup(mesh_device, trace_dir, layer_ids=(), with_embedding=False, with_head=False):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    checkpoint = ErgoCheckpoint(MODEL_DIR)
    n = num_tokens(trace_dir)
    prefill = Prefill(mesh_device, config, n, cache_layers=max(1, len(layer_ids)))
    model = ErgoModel(
        mesh_device,
        config,
        checkpoint,
        prefill.ccl,
        prefill.chunk_size,
        CACHE_ROOT,
        layer_ids=layer_ids,
        with_embedding=with_embedding,
        with_head=with_head,
    )
    return config, checkpoint, n, prefill, model


def _attention_state(checkpoint, layer_idx):
    names = ["attention.wqkv.weight", "attention.wo.weight", "attention.q_norm.weight", "attention.k_norm.weight"]
    state = checkpoint.tensors([f"layers.{layer_idx}.{k}" for k in names + ["attention_norm.weight"]])
    return {k.split(".", 2)[2]: v for k, v in state.items()}


def _run_chunks(prefill, n, x_host, fn, tp_sharded_input=False):
    """Apply ``fn(device_chunk)`` chunk by chunk, the chunk metadata written first; gather its TP-sharded outputs."""
    outs = []
    for start, end in prefill.chunks(n):
        prefill.write_metadata(start, end)
        y = fn(prefill.shard_rows(x_host, start, tp_sharded=tp_sharded_input))
        outs.append(prefill.gather_rows(y, tp_sharded=True))
        y.deallocate(True)
    return torch.cat(outs)[:n]


def test_embedding(mesh_device, device_params):
    config, _, n, prefill, model = _setup(mesh_device, TRACE_DIR, with_embedding=True)
    ref = trace_streams(TRACE_DIR, ["input_ids", "decoder_input_layer_0"])
    outs = []
    for start, _ in prefill.chunks(n):
        y = model.embed(prefill.shard_tokens(ref["input_ids"], start))
        outs.append(prefill.gather_rows(y, tp_sharded=True))
    out = torch.cat(outs)[:n]
    assert pcc("embedding", ref["decoder_input_layer_0"], out) >= PCC_GATE


def test_final_norm_lm_head(mesh_device, device_params):
    config, _, n, prefill, model = _setup(mesh_device, TRACE_DIR, with_head=True)
    ref = trace_streams(TRACE_DIR, ["decoder_output_layer_63", "logits"])
    logits = _run_chunks(prefill, n, ref["decoder_output_layer_63"], model.head, tp_sharded_input=True)
    logits = logits[:, : config.vocab_size]
    top1 = (logits.argmax(-1) == ref["logits"].argmax(-1)).float().mean().item()
    value = pcc(f"final norm + lm head (top-1 {top1:.4f})", ref["logits"], logits)
    assert value >= PCC_GATE


@pytest.mark.parametrize("layer_idx", [1, 3], ids=["local-L1", "global-L3"])
def test_attention(mesh_device, device_params, layer_idx):
    """Attention over the long document in three chunks: o_proj output vs the torch reference, K/V vs HF's cache."""
    config, checkpoint, n, prefill, model = _setup(mesh_device, LONG_TRACE_DIR, layer_ids=[layer_idx])
    layer = model.layers[0]
    names = [layer_input_name(layer_idx), f"k_cache_layer_{layer_idx}", f"v_cache_layer_{layer_idx}"]
    ref = trace_streams(LONG_TRACE_DIR, names)
    state = _attention_state(checkpoint, layer_idx)
    x = reference.rms_norm(ref[names[0]], state["attention_norm.weight"], config.rms_norm_eps).to(torch.bfloat16)
    expected, _, _ = reference.attention(x, state, config, layer_idx)
    out = _run_chunks(
        prefill,
        n,
        x,
        lambda xs: layer.attention(
            xs, prefill.rope, model.transformation_mat, prefill.kv, prefill.metadata, 0, prefill.slot_start
        ),
        tp_sharded_input=True,
    )
    k, v = read_layer_kv(mesh_device, prefill.kv, 0, 0, n, prefill.chunk_size)
    scores = [
        pcc(f"attention L{layer_idx} output", expected, out),
        pcc(f"attention L{layer_idx} k", ref[names[1]].transpose(0, 1), k),
        pcc(f"attention L{layer_idx} v", ref[names[2]].transpose(0, 1), v),
    ]
    assert min(scores) >= PCC_GATE


def _ffn_input(config, checkpoint, layer_idx):
    ref = trace_streams(TRACE_DIR, [f"attention_output_layer_{layer_idx}"])
    norm = checkpoint.tensors([f"layers.{layer_idx}.ffn_norm.weight"])[f"layers.{layer_idx}.ffn_norm.weight"]
    return reference.rms_norm(ref[f"attention_output_layer_{layer_idx}"], norm, config.rms_norm_eps).to(torch.bfloat16)


def test_router(mesh_device, device_params):
    """Router of layer 1: device top-8 experts, mapped from slot labels, and weights vs HF's recorded choice."""
    config, checkpoint, n, prefill, model = _setup(mesh_device, TRACE_DIR, layer_ids=[1])
    moe = model.layers[0].ffn
    x = _ffn_input(config, checkpoint, 1)
    ref = trace_streams(TRACE_DIR, ["router_topk_ids_layer_1", "router_topk_weights_layer_1"])
    ids, weights = [], []
    for start, end in prefill.chunks(n):
        prefill.write_metadata(start, end)
        w, i = moe.route(prefill.shard_rows(x, start), prefill.metadata)
        weights.append(prefill.gather_rows(w))
        ids.append(prefill.gather_rows(i))
    expert_of = owners(model.label_table, moe.num_labels)[0]
    ids, weights = expert_of[torch.cat(ids)[:n].long()], torch.cat(weights)[:n]
    ref_ids, ref_w = ref["router_topk_ids_layer_1"].long(), ref["router_topk_weights_layer_1"]
    same = sum(set(a.tolist()) == set(b.tolist()) for a, b in zip(ids, ref_ids)) / n
    dense = torch.zeros(n, config.num_experts).scatter(1, ids, weights)
    ref_dense = torch.zeros(n, config.num_experts).scatter(1, ref_ids, ref_w.float())
    assert pcc(f"router L1 routing matrix (top-8 set match {same:.4f})", ref_dense, dense) >= PCC_GATE


@pytest.mark.parametrize("layer_idx", [1, 3], ids=["L1", "L3"])
def test_moe(mesh_device, device_params, layer_idx):
    """Routed ReLU^2 experts (bfp4_b) with per-expert norms plus the shared expert vs the torch reference."""
    config, checkpoint, n, prefill, model = _setup(mesh_device, TRACE_DIR, layer_ids=[layer_idx])
    moe = model.layers[0].ffn
    x = _ffn_input(config, checkpoint, layer_idx)
    state = checkpoint.layer(layer_idx)
    expected = reference.moe(x, state, config)
    shared_expected = reference.shared_expert(x, state, config)
    del state
    out = _run_chunks(prefill, n, x, lambda xs: moe(xs, prefill.metadata))

    def shared(xs):
        moe.trace_controller.sub_device_load(moe.sub_device_manager)
        y = moe.shared(xs)
        moe.trace_controller.sub_device_clear()
        return tp_rms_norm(
            y, moe.shared_norm, moe.mesh_config, moe.ccl, config.rms_norm_eps, moe.norm_compute, gate=False
        )

    shared_out = _run_chunks(prefill, n, x, shared)
    scores = [
        pcc(f"moe L{layer_idx} output", expected, out),
        pcc(f"shared expert L{layer_idx}", shared_expected, shared_out),
    ]
    assert min(scores) >= PCC_GATE


def test_dense_mlp(mesh_device, device_params):
    config, checkpoint, n, prefill, model = _setup(mesh_device, TRACE_DIR, layer_ids=[0])
    x = _ffn_input(config, checkpoint, 0)
    state = checkpoint.tensors([f"layers.0.feed_forward.{p}.weight" for p in ("up", "down")])
    expected = reference.dense_mlp(x, {k.split(".", 2)[2]: v for k, v in state.items()})
    out = _run_chunks(prefill, n, x, model.layers[0].ffn)
    assert pcc("dense mlp L0", expected, out) >= PCC_GATE


def test_residual_gate(mesh_device, device_params):
    """Attention residual gate of layer 1: torch attention output gated on device vs HF's attention residual."""
    config, checkpoint, n, prefill, model = _setup(mesh_device, TRACE_DIR, layer_ids=[1])
    layer = model.layers[0]
    names = [layer_input_name(1), "attention_output_layer_1"]
    ref = trace_streams(TRACE_DIR, names)
    state = _attention_state(checkpoint, 1)
    x = reference.rms_norm(ref[names[0]], state["attention_norm.weight"], config.rms_norm_eps).to(torch.bfloat16)
    branch, _, _ = reference.attention(x, state, config, 1)
    outs = []
    for start, _ in prefill.chunks(n):
        y = layer._gate(
            prefill.shard_rows(branch, start, tp_sharded=True),
            layer.post_attention_norm,
            layer.attention_residual,
            prefill.shard_rows(ref[names[0]], start, tp_sharded=True),
        )
        outs.append(prefill.gather_rows(y, tp_sharded=True))
    out = torch.cat(outs)[:n]
    assert pcc("residual gate L1 (attention)", ref[names[1]], out) >= PCC_GATE
