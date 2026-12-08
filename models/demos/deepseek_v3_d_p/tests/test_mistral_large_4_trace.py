# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 decoder layers on a 4x4 stage against the vLLM golden trace, teacher-forced, one layer at a time.

The mechanism is GLM-5.3's ``test_glm_prefill_block_indexer_teacher_forced`` (test_prefill_block_chunked.py): the
trace's ``decoder_output_layer_{L-1}`` (``decoder_input_layer_0`` for layer 0) is the input of a ``TtPrefillBlock``
built from the TTNN weight cache, run as chunked prefill, and layer L's streams are compared with the trace's. The
trace is the adapter's (``test_prefill_trace_default``, PREFILL_TRACE_DIR overrides), read with its own
``ChunkedTraceReader``. Per layer:

* ``decoder_output_layer_L``: PCC of the layer's update (output minus input: the residual stream dominates the
  output and hides the layer), and of the output itself;
* ``kv_post_transform_layer_L`` (layers that own a cache): the latent (512, after kv_a_layernorm) and the rotated key
  (64; zero on a NoPE layer) from the layer's BF16 KVPE cache, TP-deduped as the model allocates it;
* ``dsa_topk_indices`` (full indexer layers): the fraction of the trace's selected (query, key) pairs the device also
  selected, over query rows ``>= index_topk`` only (an earlier row selects all its keys either way). A shared layer
  takes the trace's selection of the last full layer as its input indices, as a stage boundary passes them;
* ``expert_ids`` (MoE layers): the fraction of the trace's (token, expert) pairs the device's MoE block routed, from
  the block's routing rows. The trace recomputed its routing from the gate weight in fp32 (REPORT.md), so near-equal
  expert scores can differ.

Bars: the values below are regression bounds set under the device values the work notes record (.2.20), not
accuracy bars; the owner sets those. The reference self-noise beside them is the HF-pinned CPU oracle against the same
trace on the same rows (reference/mistral_large_4/tests/test_golden_trace.py): how close an fp32 implementation of the
model's semantics gets to vLLM's bf16 / fp8 numerics.

Rows: one layer per item, ``layer`` over all 72 layers so the sweep extends as the cache fills. A row skips when its
layer is not in the cache, and a layer that reads another layer's KV (39, 43, ..., 71) skips until KV sharing
(tt_metal_tracker-5nmd.2.7) lands.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.test_golden_trace import (
    expert_agreement,
    selection_overlap,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import (
    device_selection,
    moe_routing,
    sp_tp_rows,
    topk_rows,
)
from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_dense_lm_head import (
    _ML4_STAGE_4X4,
    ADAPTER,
    MESH_SHAPE,
    MOCK,
    NUM_LINKS,
    SP_AXIS,
    TP_AXIS,
    _pcc,
    _trace,
    needs_checkpoint,
    needs_trace,
)
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural, interleave_pe

CHUNK = 2560  # the 4x4 manifest's PREFILL_CHUNK_SIZE
# The cache window: a multiple of the chunk whose rows per chip (over the 16 TP-deduped stripes) start every slot on
# DRAM bank 0 (check_kv_bank_aligned: 256-row multiples), the smallest that holds the trace's 8193 rows.
MAX_SEQ_LEN = 20480
INDEX_TOPK = MistralLarge4Config.INDEX_TOPK

# Regression bounds, not accuracy bars (the owner sets those): each sits under the lowest device value of layers 0, 1,
# 3, 17, 35 over 7680 rows at 8cf3feac6c7 (.2.20 work notes); in brackets the HF-pinned oracle on the same rows
# (reference self-noise, test_golden_trace.py).
MIN_UPDATE_PCC = 0.995  # device 0.99681 (layer 17) .. 0.99988; oracle 0.99907 (35) .. 0.99999
MIN_OUTPUT_PCC = 0.9995  # device 0.99979 (layer 35) .. 0.999995
MIN_LATENT_PCC = 0.9999  # device 0.99993 (35) .. 0.99997; oracle 0.999997
MIN_ROPE_PCC = 0.9999  # device 0.99997 .. 0.99999 (interleaved basis; the half-split basis reads 0.001 .. 0.06)
MAX_NOPE_ROPE_ABS = 0.0  # a NoPE layer caches a zero rotated key, as the trace does (device: exactly 0 on 3, 35)
MIN_SELECTION_OVERLAP = 0.96  # device 0.96823 (layer 1) .. 0.98569; oracle 0.9777 (1) .. 0.9963
MIN_EXPERT_AGREEMENT = 0.975  # device 0.98206 (layer 35) .. 0.99596; oracle 0.9872 (35) .. 0.9971

CONFIG = mistral_large_4_hf_config(max_seq=MAX_SEQ_LEN)
DIMS = ML4Dims.from_hf_attr_config(CONFIG)


def _cache_path():
    """The prepared ML4 weight cache of a 4x4 SP-axis-0 stage, or a skip naming the variable to set."""
    root = os.environ.get(ADAPTER.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {ADAPTER.ttnn_cache_env} to the root of a prepared Mistral Large 4 cache")
    os.environ["PREFILL_TTNN_CACHE"] = root
    return ADAPTER.weight_cache_path(MESH_SHAPE, SP_AXIS)


def _to_mesh(mesh_device, rows: torch.Tensor):
    """Host rows ``[chunk, hidden]`` as the block's input: rows over SP, hidden over TP, bf16 tiles in DRAM."""
    dims = [None, None]
    dims[SP_AXIS], dims[TP_AXIS] = -2, -1
    return ttnn.from_torch(
        rows.to(torch.bfloat16).reshape(1, 1, *rows.shape),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
    )


def _indices_to_mesh(mesh_device, selection: torch.Tensor, shape: tuple):
    """A chunk's host selection ``[chunk, k]`` (key positions, -1 for none) as the indices a full layer of this stage
    returns (``ttMLA.indexer_indices_shape`` per chip, uint32 with the no-key sentinel 0xFFFFFFFF): SP position s
    holds the chunk's s-th row block; split over TP when a chip holds a 1/tp of it, else replicated (topk_rows'
    inverse)."""
    sp, tp = MESH_SHAPE[SP_AXIS], MESH_SHAPE[TP_AXIS]
    rows, k = shape[-2], shape[-1]
    assert selection.shape[-1] == k, f"selection width {selection.shape[-1]} != the layer's {k}"
    words = selection.to(torch.int64).to(torch.int32)  # -1 is 0xFFFFFFFF as uint32
    if rows * sp == selection.shape[0]:
        grid = words.reshape(sp, 1, rows, k).expand(sp, tp, rows, k)
    else:
        assert rows * sp * tp == selection.shape[0], f"{rows} rows a chip do not tile {selection.shape[0]}"
        grid = words.reshape(sp, tp, rows, k)
    dims = [None, None]
    dims[SP_AXIS], dims[TP_AXIS] = 0, 1
    return ttnn.from_torch(
        grid.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
    )


def _kv_rows(mesh_device, kvpe_cache, rows: int) -> torch.Tensor:
    """The layer's KVPE cache slot as float32 ``[rows, 576]`` in token order (latent || rotated key)."""
    gathered, stripes = gather_cache_natural(kvpe_cache, mesh_device, tp_shard_kv=True, sp_axis=SP_AXIS)
    positions = blockcyclic_positions(stripes, CHUNK, gathered.shape[1])
    held = positions < rows
    natural = torch.zeros(rows, gathered.shape[-1])
    natural[positions[held]] = gathered[0, held]
    return natural


def _trace_selection(reader, layer: int, rows: slice) -> torch.Tensor:
    """The trace's selection in force on ``layer``: the last full indexer layer's, ``[rows, index_topk]``."""
    full = max(i for i in range(layer + 1) if DIMS.runs_indexer[i])
    return reader.get_dsa_topk_indices(full, rows=rows).long()


def _run_layer(mesh_device, device_params, layer: int, chunks: int) -> dict:
    """Layer ``layer`` over the trace's first ``chunks`` chunks, teacher-forced; returns its streams vs the trace's."""
    tokens = chunks * CHUNK
    rows = slice(0, tokens)
    reader = _trace()
    cache = _cache_path()
    from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W

    if not W.layer_cache_complete(cache, layer, mesh_device, CONFIG):
        pytest.skip(f"layer {layer} is not in the weight cache {cache}")
    ADAPTER.set_lerope_alpha(CONFIG)
    runs_indexer, owns_kv, is_moe = DIMS.runs_indexer[layer], not DIMS.shares_kv(layer), DIMS.is_moe[layer]
    t0 = time.perf_counter()
    layer_input = reader.get_decoder_input(layer, rows=rows).float()
    expected = reader.get_decoder_output(layer, rows=rows).float()
    trace_selection = _trace_selection(reader, layer, rows)
    trace_kv = reader.get_kv(layer, rows=rows).float() if owns_kv else None
    trace_experts = reader.get_expert_ids(layer, rows=rows).long() if is_moe else None
    logger.info(f"layer {layer}: trace streams read in {time.perf_counter() - t0:.1f}s ({tokens} rows)")

    topology = per_axis_topology(device_params["fabric_config"])
    block = TtPrefillBlock(
        mesh_device=mesh_device,
        config=CONFIG,
        model_cfg=MistralLarge4Config,
        state_dict={},
        layer_idx=layer,
        seq_len=CHUNK,
        max_seq_len=MAX_SEQ_LEN,
        num_links=NUM_LINKS,
        topology=topology,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        is_balanced=False,
        gate_fallback_mode=GateComputeMode[ADAPTER.default_gate_mode],
        weight_cache_path=cache,
        is_chunked=True,
        slot_num=1,
        layer_num=1,
        first_layer_idx=layer,
        routing_use_l1_small_for_semaphores=ADAPTER.routing_use_l1_small_for_semaphores,
        tp_shard_kv=True,
        sparse_kv_cache_format=MlaKvCacheFormat.BF16_RM,
    )
    logger.info(f"layer {layer}: block built in {time.perf_counter() - t0:.1f}s")
    rope_tensors = RotarySetup(CONFIG, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=MAX_SEQ_LEN, chunk_size_global=CHUNK
    )
    mesh_shape = list(mesh_device.shape)
    kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BF16_RM,
        hf_config=CONFIG,
        mesh_device=mesh_device,
        seq_len=MAX_SEQ_LEN,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=1,
        tp_axis=TP_AXIS,
    )
    index_kv_cache = (
        init_kvpe_cache(
            kvpe_cache_head_dim=CONFIG.index_head_dim,
            mesh_device=mesh_device,
            seq_len=MAX_SEQ_LEN,
            mesh_shape=mesh_shape,
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=1,
            dtype=ttnn.bfloat8_b,
            tp_axis=TP_AXIS,
        )
        if runs_indexer
        else None
    )

    output = torch.zeros(tokens, CONFIG.hidden_size)
    selection = torch.full((tokens, INDEX_TOPK), -1, dtype=torch.long)
    experts = torch.full((tokens, CONFIG.num_experts_per_tok), -1, dtype=torch.long) if is_moe else None
    for c in range(chunks):
        start = c * CHUNK
        chunk_rows = slice(start, start + CHUNK)
        tt_x = _to_mesh(mesh_device, layer_input[chunk_rows])
        injected = (
            None
            if runs_indexer
            else _indices_to_mesh(mesh_device, trace_selection[chunk_rows], block.mla.indexer_indices_shape())
        )
        result = block.forward(
            tt_x,
            rope_tensors,
            kvpe_cache,
            cache_layer_idx=0,
            actual_start=start,
            actual_end=start + CHUNK,
            cache_user_id=0,
            index_kv_cache=index_kv_cache,
            indexer_indices=injected,
            return_indexer_indices=runs_indexer,
        )
        ttnn.deallocate(tt_x)
        out = result[0]
        if runs_indexer:
            selection[chunk_rows] = device_selection(topk_rows(mesh_device, result[2], CHUNK, SP_AXIS))
            ttnn.deallocate(result[2])
        if injected is not None:
            ttnn.deallocate(injected)
        if is_moe:
            experts[chunk_rows] = moe_routing(
                block.ffn,
                block.ffn._block(CHUNK),
                CHUNK,
                top_k=CONFIG.num_experts_per_tok,
                num_experts=CONFIG.n_routed_experts,
            )
        output[chunk_rows] = sp_tp_rows(mesh_device, out, SP_AXIS, CHUNK).float()
        ttnn.deallocate(out)
        logger.info(f"layer {layer}: chunk {c} done ({time.perf_counter() - t0:.1f}s)")
    ttnn.synchronize_device(mesh_device)

    measured = {
        "update_pcc": _pcc(output - layer_input, expected - layer_input),
        "output_pcc": _pcc(output, expected),
    }
    if owns_kv:
        kv = _kv_rows(mesh_device, kvpe_cache, tokens)
        lora = CONFIG.kv_lora_rank
        measured["latent_pcc"] = _pcc(kv[:, :lora], trace_kv[:, :lora])
        if DIMS.rope_dim(layer):
            # The trace's rotated key is in HF's half-split channel order, the device's in the interleaved one
            # (cache_half_pccs' convention); the other basis is logged to show which one the cache holds.
            measured["rope_pcc"] = _pcc(kv[:, lora:], interleave_pe(trace_kv[:, lora:]))
            measured["rope_pcc_half_split_basis"] = _pcc(kv[:, lora:], trace_kv[:, lora:])
        else:
            measured["nope_rope_max_abs"] = kv[:, lora:].abs().max().item()
    if runs_indexer:
        measured["selection_overlap"] = selection_overlap(selection, trace_selection, first_row=INDEX_TOPK)
    if is_moe:
        measured["expert_agreement"] = expert_agreement(experts, trace_experts)
    ttnn.deallocate(kvpe_cache.storage)
    if index_kv_cache is not None:
        ttnn.deallocate(index_kv_cache)
    logger.info(
        f"layer {layer} vs trace ({tokens} rows, teacher-forced): "
        + ", ".join(f"{k} {v:.6f}" for k, v in measured.items())
        + f" ({time.perf_counter() - t0:.1f}s)"
    )
    return measured


def _check(layer: int, measured: dict) -> None:
    message = f"layer {layer}: {measured}"
    assert measured["update_pcc"] >= MIN_UPDATE_PCC, message
    assert measured["output_pcc"] >= MIN_OUTPUT_PCC, message
    if "latent_pcc" in measured:
        assert measured["latent_pcc"] >= MIN_LATENT_PCC, message
    if "rope_pcc" in measured:
        assert measured["rope_pcc"] >= MIN_ROPE_PCC, message
    if "nope_rope_max_abs" in measured:
        assert measured["nope_rope_max_abs"] <= MAX_NOPE_ROPE_ABS, message
    if "selection_overlap" in measured:
        assert measured["selection_overlap"] >= MIN_SELECTION_OVERLAP, message
    if "expert_agreement" in measured:
        assert measured["expert_agreement"] >= MIN_EXPERT_AGREEMENT, message


@_ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.parametrize("chunks", [1, 3], ids=["chunks1", "chunks3"])
@pytest.mark.parametrize("layer", range(MistralLarge4Config.NUM_LAYERS), ids=lambda layer: f"L{layer}")
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(900)
def test_ml4_layer_vs_trace(mesh_device, device_params, layer, chunks):
    """One decoder layer from the weight cache, fed the trace's input for its first ``chunks`` 4x4 chunks: its output,
    KV, top-k selection and routing against the trace's."""
    if MOCK:
        pytest.skip("device test")
    if DIMS.shares_kv(layer):
        pytest.skip(
            f"layer {layer} reads layer {DIMS.kv_source_layers[layer]}'s KV: KV sharing (tt_metal_tracker-5nmd.2.7)"
        )
    _check(layer, _run_layer(mesh_device, device_params, layer, chunks))


@_ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(900)
def test_ml4_layer_vs_trace_detects_zero_lerope_alpha(mesh_device, device_params, monkeypatch):
    """Mutation control: layer 1 with LeRoPE alpha 0 (the plain YaRN tables) must fall below the rotated-key and
    selection-overlap bounds of test_ml4_layer_vs_trace (the oracle's selection overlap drops 0.978 -> 0.694 the
    same way, test_golden_trace.py)."""
    if MOCK:
        pytest.skip("device test")
    monkeypatch.setattr(CONFIG, "lerope_alpha", [0.0] * (CONFIG.qk_rope_head_dim // 2), raising=False)
    measured = _run_layer(mesh_device, device_params, 1, 3)
    assert measured["rope_pcc"] < MIN_ROPE_PCC, measured
    assert measured["selection_overlap"] < MIN_SELECTION_OVERLAP, measured
