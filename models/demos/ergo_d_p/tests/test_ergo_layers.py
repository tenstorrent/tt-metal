# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced Ergo decoder layers on a 4x8 galaxy: output PCC over all positions and K/V PCC per layer.

Each layer is fed the HF reference input for every position (not chained), prefilled in 512-token chunks
through the KV cache, and graded against the HF output. K and V are read back from the prefill cache,
converted to the bank-ordered bfloat8_b tiles Ergo decode loads, decoded back and graded against HF's cache.
The 218-token trace covers all 64 layers; the 15,360-token document covers dense, local and global layers
across three production-size chunks and the 512 window.
"""

import gc

import pytest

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
from models.demos.ergo_d_p.tt.model import ErgoModel

LAYER_GROUPS = [list(range(start, start + 8)) for start in range(0, 64, 8)]


def run_layer(mesh_device, config, checkpoint, trace_dir, layer_idx):
    """Teacher-force one layer; return (output PCC, K PCC, V PCC)."""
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
    prefill = Prefill(mesh_device, config, n, cache_layers=1)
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
    )
    outputs = []
    for start, end in prefill.chunks(n):
        prefill.write_metadata(start, end)
        x = prefill.shard_rows(ref[layer_input_name(layer_idx)], start, tp_sharded=True)
        out = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)
        outputs.append(prefill.gather_rows(out, tp_sharded=True))
        out.deallocate(True)
    import torch

    out = torch.cat(outputs)[:n]
    tag = f"{trace_dir.name} L{layer_idx}"
    out_pcc = pcc(f"{tag} output", ref[f"decoder_output_layer_{layer_idx}"], out)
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
    [("trace", group) for group in LAYER_GROUPS] + [("long", [0, 1, 3])],
    ids=[f"trace-L{g[0]}-{g[-1]}" for g in LAYER_GROUPS] + ["long-L0-1-3"],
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
