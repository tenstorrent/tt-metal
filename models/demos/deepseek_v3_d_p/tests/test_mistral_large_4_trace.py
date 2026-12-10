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
  (64; zero on a NoPE layer) from the layer's BF16 KVPE cache, TP-deduped as the model allocates it. A layer that
  attends to another layer's KV (39, 43, ..., 71 read layer 35's) owns no KV stream in the trace: it is given the
  source's trace KV as its chunk's KV record (as a stage boundary relays it) and its slot must hold that record
  exactly;
* ``dsa_topk_indices`` (full indexer layers): the fraction of the trace's selected (query, key) pairs the device also
  selected, over query rows ``>= index_topk`` only (an earlier row selects all its keys either way). A shared layer
  takes the trace's selection of the last full layer as its input indices, as a stage boundary passes them;
* ``expert_ids`` (MoE layers): the fraction of the trace's (token, expert) pairs the device's MoE block routed, from
  the block's routing rows. The trace recomputed its routing from the gate weight in fp32 (REPORT.md), so near-equal
  expert scores can differ.

Bars: the values below are regression bounds set under the device values the work notes record (.2.20), not
accuracy bars; the owner sets those. The reference self-noise beside the global bounds is the CPU oracle
against the same trace on the same rows (measured in the .2.20 work notes): how close an fp32
implementation of the model's semantics gets to vLLM's bf16 / fp8 numerics. ``LAYER_BOUNDS`` lowers a bound for the
layers whose device value sits under it, each beside the stored-format oracle (weights as the cache stores them) it is
judged against. Beside PCC, the structural sanity gate, NRMSE and the fitted gain (the shared long-context
definitions, ``windowed_errors``) gate precision and scale on the update and the cache halves, which PCC cannot see.

Rows: one layer per item, ``layer`` over all 72 layers so the sweep extends as the cache fills. A row skips when its
layer is not in the cache.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.common.prefill.long_context_accuracy.windowed_errors import gain, nrmse, row_sums
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims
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
from models.demos.deepseek_v3_d_p.utils.test_utils import (
    cache_half_pccs,
    gather_cache_natural,
    interleave_pe,
    unrotate_cache_layer,
)


def selection_overlap(actual: torch.Tensor, expected: torch.Tensor, first_row: int) -> float:
    """Fraction of the trace's selected (query, key) pairs that ``actual`` ``[tokens, k]`` (key positions, -1 for
    none) also selected, over query rows ``>= first_row``. Pass the indexer's top-k: a query with no more causal keys
    than top-k slots selects all of them on both sides, which would only dilute the measure."""
    actual, expected = actual[first_row:], expected[first_row:]
    tokens = int(max(actual.max(), expected.max())) + 1
    selected = torch.zeros(2, actual.shape[0], tokens + 1, dtype=torch.bool)
    for side, topk in enumerate((actual, expected)):
        selected[side].scatter_(1, torch.where(topk >= 0, topk, tokens), True)
    selected = selected[:, :, :tokens]
    return ((selected[0] & selected[1]).sum() / selected[1].sum()).item()


def expert_agreement(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Fraction of the trace's (token, expert) routing pairs that ``actual`` ``[tokens, top_k]`` also routed."""
    hits = (actual[:, :, None] == expected[:, None, :]).any(dim=1)
    return hits.float().mean().item()


CHUNK = 2560  # the 4x4 manifest's PREFILL_CHUNK_SIZE
# The cache window: a multiple of the chunk whose rows per chip (over the 16 TP-deduped stripes) start every slot on
# DRAM bank 0 (check_kv_bank_aligned: 256-row multiples), the smallest that holds the trace's 8193 rows.
MAX_SEQ_LEN = 20480
INDEX_TOPK = MistralLarge4Config.INDEX_TOPK

# Regression bounds, not accuracy bars (the owner sets those): each sits under the lowest device value of layers 0, 1,
# 3, 17, 35, 39 over 7680 rows (.2.20 work notes); in brackets the CPU oracle on the same rows (reference
# self-noise, .2.20 work notes). A consumer's relayed KV slot must equal its source's record exactly.
MIN_UPDATE_PCC = 0.993  # device 0.99488 (layer 39) .. 0.99988; oracle 0.99850 (39) .. 0.99999
MIN_OUTPUT_PCC = 0.9995  # device 0.99979 (layer 35) .. 0.999995
MIN_LATENT_PCC = 0.9999  # device 0.99993 (35) .. 0.99997; oracle 0.999997
MIN_ROPE_PCC = 0.9999  # device 0.99997 .. 0.99999 (interleaved basis; the half-split basis read 0.001 .. 0.06)
MAX_NOPE_ROPE_ABS = 0.0  # a NoPE layer caches a zero rotated key, as the trace does (device: exactly 0 on 3, 35)
MIN_SELECTION_OVERLAP = 0.96  # device 0.96823 (layer 1) .. 0.98569; oracle 0.9777 (1) .. 0.9963 (39: 0.9775 / 0.9865)
MIN_EXPERT_AGREEMENT = 0.975  # device 0.98206 (layer 35) .. 0.99596; oracle 0.9872 (35) .. 0.9971

# Precision and scale regression bounds (5nmd.4.8), beside PCC, the structural sanity gate above: NRMSE and the fitted
# gain <device, trace> / <trace, trace> (the shared windowed_errors definitions). Their detection argument is the one
# PCC is blind to, a uniform scale: on layer 35's update, injected on device, x0.95 / x1.05 move the gain to 0.945 /
# 1.041 and fail UPDATE_GAIN_BAND while every PCC, overlap and expert bound passes; x0.97 / x1.03 pass every gate
# (the clean gain spread, 0.968 .. 1.019, limits the band). The faults measured so far (zero LeRoPE alpha, SSMax
# terms from chunk-local positions) also fail an existing PCC, overlap or expert bound.
# The update's NRMSE is bounded per layer, at its own clean value (bit-identical repeats on one host) times
# UPDATE_NRMSE_HEADROOM for other hosts: tighter against drift than one bar at the worst layer (0.120), at the cost of
# refreshing the table after any numerics change to a layer: a full sweep of all 72 rows (about 13 device minutes,
# 67 of them in the slow tier), each value read from the row's log line "layer L vs trace (...): ... update_nrmse V"
# and rounded to 4 decimals.
CLEAN_UPDATE_NRMSE = (
    0.0158, 0.0193, 0.0350, 0.0161, 0.0328, 0.0374, 0.0388, 0.0641,  # 0..7
    0.0824, 0.0980, 0.0850, 0.0657, 0.0608, 0.0653, 0.0855, 0.1046,  # 8..15
    0.0682, 0.0788, 0.0735, 0.0489, 0.0552, 0.0754, 0.0789, 0.0962,  # 16..23
    0.0831, 0.0757, 0.0616, 0.0746, 0.0687, 0.0838, 0.0880, 0.0781,  # 24..31
    0.0755, 0.0743, 0.0753, 0.0705, 0.0868, 0.0883, 0.0863, 0.1013,  # 32..39
    0.0990, 0.0987, 0.0948, 0.1034, 0.0988, 0.0985, 0.0979, 0.1121,  # 40..47
    0.1036, 0.1111, 0.1052, 0.1131, 0.1200, 0.1055, 0.1016, 0.1117,  # 48..55
    0.0944, 0.0950, 0.1020, 0.1069, 0.0928, 0.0972, 0.0955, 0.0937,  # 56..63
    0.1009, 0.1034, 0.1100, 0.1163, 0.1061, 0.1053, 0.0823, 0.0680,  # 64..71
)  # fmt: skip
UPDATE_NRMSE_HEADROOM = 1.25
UPDATE_GAIN_BAND = (0.95, 1.04)  # clean 0.968 (layer 26) .. 1.019 (layer 13)
MAX_LATENT_NRMSE = 0.017  # clean 0.007 .. 0.0136 (layer 10)
LATENT_GAIN_BAND = (0.988, 1.012)  # clean 0.9927 (layer 15) .. 1.0044 (layer 8)
MAX_ROPE_NRMSE = 0.010  # clean 0.0055 .. 0.0076
ROPE_GAIN_BAND = (0.995, 1.005)  # clean 0.9993 .. 1.0027

# Per-layer regression bounds where a layer's device value sits under the bound above: each is its device value
# (.2.20 / .2.23 sweeps, 7680 rows) floored to 4 decimals. They are snapshot regression bounds with effectively zero
# headroom by design: any value below the recorded one fails. Repeats were shown bit-identical on layers 8, 52 and 71
# only. Beside each: device; the stored-format reference; and the exact-weight oracle. On update and output the
# stored-format reference is the oracle with weights in the cache's stored formats (bfp4 routed experts, bf8 shared
# expert and attention / indexer weights, bf16 kv_a); update and output follow it (bfp4 experts, by design). On the
# overlap of 8 and 10 it is the .2.24 host indexer emulation with the stored weights and the device's activation
# formats; on the overlap of 71 it is the stored-format oracle. Selection overlap on 8, 10 and 71 stays under it: on 8
# and 10 the indexer score op's LoFi with a bf16 head sum (.2.24), on 71 not diagnosed (.2.25). Regression bounds
# only; the owner sets the accuracy bars.
LAYER_BOUNDS = {
    8: {"selection_overlap": 0.9533},  # 0.953374; stored 0.967553; exact 0.969755
    10: {"selection_overlap": 0.9387},  # 0.938797; stored 0.965663; exact 0.966802
    52: {"update_pcc": 0.9927},  # 0.992789; stored 0.993112; exact 0.999123
    65: {"output_pcc": 0.9994},  # 0.999470; stored 0.999545; exact 0.999895
    66: {"output_pcc": 0.9991},  # 0.999156; stored 0.999236; exact 0.999874
    67: {"output_pcc": 0.9993},  # 0.999317; stored 0.999336; exact 0.999917
    68: {"output_pcc": 0.9992},  # 0.999267; stored 0.999342; exact 0.999879
    69: {"output_pcc": 0.9988},  # 0.998845; stored 0.998928; exact 0.999845
    70: {"output_pcc": 0.9989},  # 0.998969; stored 0.999058; exact 0.999819
    71: {
        "output_pcc": 0.9990,  # 0.999049; stored 0.999096; exact 0.999779
        "selection_overlap": 0.9574,  # 0.957498; stored 0.979326; exact 0.979503
    },
}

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


def _kv_record_to_mesh(mesh_device, kv: torch.Tensor, rows_per_chip: int):
    """A chunk's trace KV ``[chunk, 576]`` (latent || rotated key in HF's half-split order) as the KV record a KV
    source's stem leaves for its consumers (TtPrefillTransformer.kv_record_spec, BF16 row-major cache format): the
    chunk's rows over SP, TP-replicated (the stem all-gathers over TP), the rotated key in the cache's interleaved
    order."""
    lora = CONFIG.kv_lora_rank
    record = torch.cat([kv[:, :lora], interleave_pe(kv[:, lora:])], dim=-1).to(torch.bfloat16)
    assert record.shape[0] == rows_per_chip * MESH_SHAPE[SP_AXIS], f"{record.shape[0]} rows, {rows_per_chip} a chip"
    dims = [None, None]
    dims[SP_AXIS] = -2
    return ttnn.from_torch(
        record.reshape(1, 1, *record.shape),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
    )


def _kv_rows(mesh_device, kvpe_cache, rows: int) -> torch.Tensor:
    """The layer's KVPE cache slot as float32 ``[rows, 576]`` in token order (latent || rotated key)."""
    gathered, stripes = gather_cache_natural(kvpe_cache, mesh_device, tp_shard_kv=True, sp_axis=SP_AXIS)
    return unrotate_cache_layer(gathered[0], blockcyclic_positions(stripes, CHUNK, gathered.shape[1]), rows)


def _precision(name: str, expected: torch.Tensor, actual: torch.Tensor) -> dict:
    """``name``'s NRMSE and fitted gain against the trace, the shared long-context definitions (windowed_errors):
    the scale-sensitive side PCC cannot see."""
    sums = row_sums(expected, actual)
    return {f"{name}_nrmse": nrmse(sums), f"{name}_gain": gain(sums)}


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
    # A consumer's slot is checked against its source's KV, which it is given.
    trace_kv = reader.get_kv(layer if owns_kv else DIMS.kv_source_layers[layer], rows=rows)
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
        record = (
            None if owns_kv else _kv_record_to_mesh(mesh_device, trace_kv[chunk_rows], block.mla.active_seq_len_local)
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
            kv_record=record,
        )
        ttnn.deallocate(tt_x)
        if record is not None:
            ttnn.deallocate(record)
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
        **_precision("update", expected - layer_input, output - layer_input),
    }
    kv = _kv_rows(mesh_device, kvpe_cache, tokens)
    lora = CONFIG.kv_lora_rank
    trace_kv = trace_kv.float()
    if not owns_kv:
        relayed = torch.cat([trace_kv[:, :lora], interleave_pe(trace_kv[:, lora:])], dim=-1)
        measured["relayed_kv_max_abs"] = (kv - relayed).abs().max().item()
    else:
        # The trace's rotated key is in HF's half-split order, the cache's interleaved (cache_half_pccs' convention).
        latent_pcc, rope_pcc = cache_half_pccs(trace_kv, kv, lora, pe_interleave=True)
        measured["latent_pcc"] = latent_pcc
        measured.update(_precision("latent", trace_kv[:, :lora], kv[:, :lora]))
        if DIMS.rope_dim(layer):
            measured["rope_pcc"] = rope_pcc
            measured.update(_precision("rope", interleave_pe(trace_kv[:, lora:]), kv[:, lora:]))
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
    bounds = {
        "update_pcc": MIN_UPDATE_PCC,
        "output_pcc": MIN_OUTPUT_PCC,
        "latent_pcc": MIN_LATENT_PCC,
        "rope_pcc": MIN_ROPE_PCC,
        "selection_overlap": MIN_SELECTION_OVERLAP,
        "expert_agreement": MIN_EXPERT_AGREEMENT,
        **LAYER_BOUNDS.get(layer, {}),
    }
    for name, bound in bounds.items():
        if name in measured:
            assert measured[name] >= bound, message
    assert measured["update_nrmse"] <= CLEAN_UPDATE_NRMSE[layer] * UPDATE_NRMSE_HEADROOM, message
    assert UPDATE_GAIN_BAND[0] <= measured["update_gain"] <= UPDATE_GAIN_BAND[1], message
    if "latent_nrmse" in measured:
        assert measured["latent_nrmse"] <= MAX_LATENT_NRMSE, message
        assert LATENT_GAIN_BAND[0] <= measured["latent_gain"] <= LATENT_GAIN_BAND[1], message
    if "rope_nrmse" in measured:
        assert measured["rope_nrmse"] <= MAX_ROPE_NRMSE, message
        assert ROPE_GAIN_BAND[0] <= measured["rope_gain"] <= ROPE_GAIN_BAND[1], message
    if "relayed_kv_max_abs" in measured:
        assert measured["relayed_kv_max_abs"] == 0.0, message  # the record is written as it is
    if "nope_rope_max_abs" in measured:
        assert measured["nope_rope_max_abs"] <= MAX_NOPE_ROPE_ABS, message


# Every layer over three chunks (the cross-chunk path through the caches).
_CHUNKS = 3
# The dev loop's layers (``-m "not slow"``): one layer per family, plus the last layer. Dense 0; MoE RoPE with its own
# indexer 1; MoE RoPE with the shared indexer 17; MoE NoPE with its own indexer 35, also the KV source; MoE NoPE KV
# consumer 71, also the last layer, whose output is what prefill hands to decode. Within a family the code path is the
# same and only the weights differ, so the other layers are ``slow`` and run when the work is promoted or closed.
_DEV_LOOP_LAYERS = (0, 1, 17, 35, 71)
_LAYERS = [
    pytest.param(layer, marks=() if layer in _DEV_LOOP_LAYERS else pytest.mark.slow, id=f"L{layer}-chunks{_CHUNKS}")
    for layer in range(MistralLarge4Config.NUM_LAYERS)
]


@_ML4_STAGE_4X4
@needs_checkpoint
@needs_trace
@pytest.mark.parametrize("layer", _LAYERS)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(900)
def test_ml4_layer_vs_trace(mesh_device, device_params, layer):
    """One decoder layer from the weight cache, fed the trace's input for its first three 4x4 chunks: its output, KV,
    top-k selection and routing against the trace's."""
    if MOCK:
        pytest.skip("device test")
    _check(layer, _run_layer(mesh_device, device_params, layer, _CHUNKS))
