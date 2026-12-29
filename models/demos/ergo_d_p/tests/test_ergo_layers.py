# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced Ergo decoder layers on a 4x8 galaxy: output PCC over all positions and K/V PCC per layer.

Each layer is fed the HF reference input for every position (not chained), prefilled in 512-token chunks
through the KV cache, and graded against the HF output. K and V are read back from the prefill cache,
converted to the bank-ordered bfloat8_b tiles Ergo decode loads, decoded back and graded against HF's cache.
The 218-token trace covers all 64 layers; the 15,360-token document covers dense, local and global layers
across three production-size chunks and the 512 window. ``run_layer`` with ``moe_chunks`` > 1 prefills through the
grouped forwards (``ErgoModel.prefill_forward_group``) of the ``group_chunks`` schedule, the rest one per forward.
"""

import gc
import json
import os

import pytest
from loguru import logger

import ttnn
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
    position_pccs,
    trace_streams,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.kv_export import (
    DECODE_BANKS,
    DECODE_CHUNK,
    decode_cache_tensor,
    from_decode_order,
    read_layer_kv,
)
from models.demos.ergo_d_p.tt.model import ErgoModel, group_chunks

LAYER_GROUPS = [list(range(start, start + 8)) for start in range(0, 64, 8)]
# The layers decode's teacher-forced run flagged, plus the two lowest here.
FLAGGED_LAYERS = [5, 9, 10, 13, 18, 57, 63]


def run_layer(mesh_device, config, checkpoint, trace_dir, layer_idx, moe_chunks=1):
    """Teacher-force one layer, up to ``moe_chunks`` chunks per forward; return (output PCC, K PCC, V PCC)."""
    n = num_tokens(trace_dir)
    ref = trace_streams(
        trace_dir,
        [
            layer_input_name(layer_idx),
            f"decoder_output_layer_{layer_idx}",
            f"k_cache_layer_{layer_idx}",
            f"v_cache_layer_{layer_idx}",
        ],
    )
    prefill = Prefill(mesh_device, config, n, cache_layers=1, moe_chunks=moe_chunks)
    model = ErgoModel(
        mesh_device,
        config,
        checkpoint,
        prefill.ccl,
        prefill.chunk_size,
        CACHE_ROOT,
        layer_ids=[layer_idx],
        with_embedding=False,
        with_head=False,
        moe_chunks=moe_chunks,
    )
    outputs = []
    inputs = ref[layer_input_name(layer_idx)]
    for chunks in group_chunks(prefill.chunks(n), moe_chunks, prefill.chunk_size):
        if len(chunks) > 1:
            model.write_group_padding(prefill.write_group(None, chunks))
            xs = [prefill.shard_rows(inputs, start, tp_sharded=True) for start, _ in chunks]
            size = len(chunks)
            outs = model.prefill_forward_group(
                xs, prefill.rope, prefill.kv, prefill.group_metadata[:size], prefill.group_slot_starts[:size]
            )
        else:
            ((start, end),) = chunks
            prefill.write_metadata(start, end)
            x = prefill.shard_rows(inputs, start, tp_sharded=True)
            outs = [model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)]
        for out in outs:
            outputs.append(prefill.gather_rows(out, tp_sharded=True))
            out.deallocate(True)
    import torch

    out = torch.cat(outputs)[:n]
    tag = f"{trace_dir.name} L{layer_idx}"
    out_pcc = pcc(f"{tag} output", ref[f"decoder_output_layer_{layer_idx}"], out)
    # Logged, not gated: bfloat4_b experts put a few positions of L5/13/57/63 below 0.99, on decode too.
    per_position = position_pccs(f"{tag} output", ref[f"decoder_output_layer_{layer_idx}"], out)
    if "ERGO_RESULTS_DIR" in os.environ:
        row = {
            "trace": trace_dir.name,
            "layer": layer_idx,
            "pcc": per_position.tolist(),
            "ref_norm": ref[f"decoder_output_layer_{layer_idx}"].float().norm(dim=-1).tolist(),
            "err_norm": (ref[f"decoder_output_layer_{layer_idx}"].float() - out).norm(dim=-1).tolist(),
        }
        with open(os.path.join(os.environ["ERGO_RESULTS_DIR"], "positions.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
    k, v = read_layer_kv(mesh_device, prefill.kv, 0, 0, n, prefill.chunk_size)
    kv_pcc = []
    for name, dev in (("k", k), ("v", v)):
        decoded = from_decode_order(
            ttnn.to_torch(
                decode_cache_tensor(dev, -(-n // (DECODE_CHUNK * DECODE_BANKS)) * DECODE_CHUNK * DECODE_BANKS)
            ).float()
        )[0, :, :n]
        kv_pcc.append(
            pcc(f"{tag} {name}_cache decode-layout", ref[f"{name}_cache_layer_{layer_idx}"].transpose(0, 1), decoded)
        )
    del model, prefill
    gc.collect()
    return out_pcc, *kv_pcc


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "trace_name, layers",
    [("trace", group) for group in LAYER_GROUPS] + [("long", [0, 1, 3]), ("trace", FLAGGED_LAYERS)],
    ids=[f"trace-L{g[0]}-{g[-1]}" for g in LAYER_GROUPS] + ["long-L0-1-3", "trace-flagged"],
)
@pytest.mark.timeout(1800)
def test_layer_teacher_forced(mesh_device, device_params, trace_name, layers):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    checkpoint = ErgoCheckpoint(MODEL_DIR)
    trace_dir = TRACE_DIR if trace_name == "trace" else LONG_TRACE_DIR
    failed = []
    for layer_idx in layers:
        scores = run_layer(mesh_device, config, checkpoint, trace_dir, layer_idx)
        if min(scores) < PCC_GATE:
            failed.append((layer_idx, scores))
    assert not failed, f"layers below PCC {PCC_GATE} (output, K, V): {failed}"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("expert_dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b], ids=["experts-bfp4", "experts-bfp8"])
@pytest.mark.timeout(2400)
def test_layer_halves(mesh_device, device_params, expert_dtype):
    """Per-position PCC of each half of the flagged layers, each half fed HF's input: the attention half against
    HF's attention residual, the FFN half (from HF's attention residual) against HF's layer output."""
    import torch

    config = ErgoConfig.from_model_dir(MODEL_DIR)
    checkpoint = ErgoCheckpoint(MODEL_DIR)
    n = num_tokens(TRACE_DIR)
    for layer_idx in FLAGGED_LAYERS:
        names = [
            layer_input_name(layer_idx),
            f"attention_output_layer_{layer_idx}",
            f"decoder_output_layer_{layer_idx}",
        ]
        ref = trace_streams(TRACE_DIR, names)
        prefill = Prefill(mesh_device, config, n, cache_layers=1)
        model = ErgoModel(
            mesh_device,
            config,
            checkpoint,
            prefill.ccl,
            prefill.chunk_size,
            CACHE_ROOT,
            [layer_idx],
            False,
            False,
            expert_dtype=expert_dtype,
        )
        layer = model.layers[0]
        attn_out, ffn_out, ids_hf_input, ids_dev_input = [], [], [], []
        for start, end in prefill.chunks(n):
            prefill.write_metadata(start, end)
            x = prefill.shard_rows(ref[names[0]], start, tp_sharded=True)
            h = layer._norm(x, layer.attention_norm)
            a = layer.attention(
                h, prefill.rope, model.transformation_mat, prefill.kv, prefill.metadata, 0, prefill.slot_start
            )
            y = layer._gate(a, layer.post_attention_norm, layer.attention_residual, x)
            attn_out.append(prefill.gather_rows(y, tp_sharded=True))
            if not config.is_dense(layer_idx):
                _, ids = layer.ffn.route(layer._gathered_norm(y, layer.ffn_norm), prefill.metadata)
                ids_dev_input.append(prefill.gather_rows(ids))
            r = prefill.shard_rows(ref[names[1]], start, tp_sharded=True)
            h = layer._gathered_norm(r, layer.ffn_norm)
            if not config.is_dense(layer_idx):
                _, ids = layer.ffn.route(h, prefill.metadata)
                ids_hf_input.append(prefill.gather_rows(ids))
            f = layer.ffn(h) if config.is_dense(layer_idx) else layer.ffn(h, prefill.metadata)
            z = layer._gate(f, layer.post_ffn_norm, layer.ffn_residual, r)
            ffn_out.append(prefill.gather_rows(z, tp_sharded=True))
        for half, out, ref_name in (("attention", attn_out, names[1]), ("ffn", ffn_out, names[2])):
            per_position = position_pccs(
                f"halves {expert_dtype.name} L{layer_idx} {half}", ref[ref_name], torch.cat(out)[:n]
            )
            if "ERGO_RESULTS_DIR" in os.environ:
                with open(os.path.join(os.environ["ERGO_RESULTS_DIR"], "halves.jsonl"), "a") as fh:
                    fh.write(
                        json.dumps(
                            {"dtype": expert_dtype.name, "layer": layer_idx, "half": half, "pcc": per_position.tolist()}
                        )
                        + "\n"
                    )
        if ids_hf_input:
            hf_ids = trace_streams(TRACE_DIR, [f"router_topk_ids_layer_{layer_idx}"])[
                f"router_topk_ids_layer_{layer_idx}"
            ]
            for label, ids in (("hf input", ids_hf_input), ("device attention input", ids_dev_input)):
                dev = torch.cat(ids)[:n].long()
                flips = [p for p in range(n) if set(dev[p].tolist()) != set(hf_ids[p].tolist())]
                logger.info(
                    f"[ergo-pf] halves {expert_dtype.name} L{layer_idx} router top-8 set differs from HF ({label}) at {flips}"
                )
        del model, prefill
        gc.collect()
