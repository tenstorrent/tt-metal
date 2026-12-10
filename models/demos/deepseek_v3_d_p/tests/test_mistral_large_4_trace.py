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

Bars: one set per layer family (``FAMILY_BARS``, ``_family``) as the shared long-context ``AcceptanceBar``s: PCC,
overlap and agreement (structural), NRMSE (precision) and the fitted gain (scale), each from the family's worst clean
value with headroom. The owner sets the accuracy bars; these are regression bars.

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
from models.demos.common.prefill.long_context_accuracy.acceptance_bars import AcceptanceBar, check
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

# Acceptance bars per layer family (``_family``), checked with the shared long-context ``acceptance_bars.check`` (fail
# closed: a non-finite or unmeasured metric fails). PCC, selection overlap and expert agreement are the structural
# gates; NRMSE (precision) and the fitted gain <device, trace> / <trace, trace> (scale, which PCC cannot see) come from
# the shared ``windowed_errors`` definitions. Each bar is its family's worst clean value over 7680 rows (5nmd.4.8
# sweep of all 72 layers, bit-identical on repeat) with headroom: NRMSE x 1.1, PCC / overlap / agreement 10% of the
# remaining 1 - value, gain the clean band +- 0.01; the worst value and its layer are beside each bar. A KV consumer's
# relayed slot must equal its source's record exactly, and a NoPE layer caches a zero rotated key, as the trace does.
# Detection: a uniform scale of the update by x0.95 / x1.05 on layer 35 moves its gain to 0.945 / 1.041; PCC does not
# move. Reference self-noise (the CPU oracle against the same trace) is in the .2.20 work notes.
FAMILY_BARS = {
    "dense": (
        AcceptanceBar("update_pcc", "min", 0.9998),  # worst 0.999876 (L0)
        AcceptanceBar("output_pcc", "min", 0.9999),  # worst 0.999918 (L0)
        AcceptanceBar("update_nrmse", "max", 0.018),  # worst 0.0158 (L0)
        AcceptanceBar("update_gain", "min", 0.991),  # lowest 1.0010 (L0)
        AcceptanceBar("update_gain", "max", 1.012),  # highest 1.0010 (L0)
        AcceptanceBar("latent_pcc", "min", 0.9999),  # worst 0.999970 (L0)
        AcceptanceBar("latent_nrmse", "max", 0.009),  # worst 0.0081 (L0)
        AcceptanceBar("latent_gain", "min", 0.987),  # lowest 0.9975 (L0)
        AcceptanceBar("latent_gain", "max", 1.008),  # highest 0.9975 (L0)
        AcceptanceBar("rope_pcc", "min", 0.9999),  # worst 0.999985 (L0)
        AcceptanceBar("rope_nrmse", "max", 0.007),  # worst 0.0062 (L0)
        AcceptanceBar("rope_gain", "min", 0.992),  # lowest 1.0027 (L0)
        AcceptanceBar("rope_gain", "max", 1.013),  # highest 1.0027 (L0)
        AcceptanceBar("selection_overlap", "min", 0.9827),  # worst 0.984278 (L0)
    ),
    "moe-rope-own-idx": (
        AcceptanceBar("update_pcc", "min", 0.992),  # worst 0.992789 (L52)
        AcceptanceBar("output_pcc", "min", 0.9991),  # worst 0.999267 (L68)
        AcceptanceBar("update_nrmse", "max", 0.133),  # worst 0.1200 (L52)
        AcceptanceBar("update_gain", "min", 0.968),  # lowest 0.9785 (L10)
        AcceptanceBar("update_gain", "max", 1.029),  # highest 1.0186 (L13)
        AcceptanceBar("latent_pcc", "min", 0.9999),  # worst 0.999912 (L10)
        AcceptanceBar("latent_nrmse", "max", 0.015),  # worst 0.0136 (L10)
        AcceptanceBar("latent_gain", "min", 0.983),  # lowest 0.9935 (L1)
        AcceptanceBar("latent_gain", "max", 1.015),  # highest 1.0044 (L8)
        AcceptanceBar("rope_pcc", "min", 0.9999),  # worst 0.999973 (L28)
        AcceptanceBar("rope_nrmse", "max", 0.009),  # worst 0.0074 (L28)
        AcceptanceBar("rope_gain", "min", 0.989),  # lowest 0.9993 (L2)
        AcceptanceBar("rope_gain", "max", 1.013),  # highest 1.0022 (L52)
        AcceptanceBar("selection_overlap", "min", 0.9326),  # worst 0.938797 (L10)
        AcceptanceBar("expert_agreement", "min", 0.9836),  # worst 0.985091 (L44)
    ),
    "moe-nope-own-idx": (
        AcceptanceBar("update_pcc", "min", 0.9939),  # worst 0.994519 (L15)
        AcceptanceBar("output_pcc", "min", 0.9997),  # worst 0.999797 (L31)
        AcceptanceBar("update_nrmse", "max", 0.116),  # worst 0.1046 (L15)
        AcceptanceBar("update_gain", "min", 0.979),  # lowest 0.9894 (L15)
        AcceptanceBar("update_gain", "max", 1.02),  # highest 1.0094 (L11)
        AcceptanceBar("latent_pcc", "min", 0.9999),  # worst 0.999952 (L35)
        AcceptanceBar("latent_nrmse", "max", 0.012),  # worst 0.0106 (L15)
        AcceptanceBar("latent_gain", "min", 0.982),  # lowest 0.9927 (L15)
        AcceptanceBar("latent_gain", "max", 1.009),  # highest 0.9985 (L7)
        AcceptanceBar("nope_rope_max_abs", "max", 0.0),  # exactly 0 on every layer
        AcceptanceBar("selection_overlap", "min", 0.9675),  # worst 0.970520 (L27)
        AcceptanceBar("expert_agreement", "min", 0.9766),  # worst 0.978743 (L11)
    ),
    "moe-rope-shared-idx": (
        AcceptanceBar("update_pcc", "min", 0.9932),  # worst 0.993850 (L49)
        AcceptanceBar("output_pcc", "min", 0.9987),  # worst 0.998845 (L69)
        AcceptanceBar("update_nrmse", "max", 0.123),  # worst 0.1111 (L49)
        AcceptanceBar("update_gain", "min", 0.958),  # lowest 0.9681 (L26)
        AcceptanceBar("update_gain", "max", 1.015),  # highest 1.0045 (L29)
        AcceptanceBar("latent_pcc", "min", 0.9999),  # worst 0.999937 (L62)
        AcceptanceBar("latent_nrmse", "max", 0.014),  # worst 0.0120 (L61)
        AcceptanceBar("latent_gain", "min", 0.985),  # lowest 0.9960 (L61)
        AcceptanceBar("latent_gain", "max", 1.01),  # highest 0.9992 (L38)
        AcceptanceBar("rope_pcc", "min", 0.9999),  # worst 0.999972 (L22)
        AcceptanceBar("rope_nrmse", "max", 0.009),  # worst 0.0076 (L29)
        AcceptanceBar("rope_gain", "min", 0.991),  # lowest 1.0010 (L18)
        AcceptanceBar("rope_gain", "max", 1.013),  # highest 1.0024 (L58)
        AcceptanceBar("expert_agreement", "min", 0.9795),  # worst 0.981380 (L29)
    ),
    "kv-consumer": (
        AcceptanceBar("update_pcc", "min", 0.9925),  # worst 0.993235 (L67)
        AcceptanceBar("output_pcc", "min", 0.9989),  # worst 0.999049 (L71)
        AcceptanceBar("update_nrmse", "max", 0.128),  # worst 0.1163 (L67)
        AcceptanceBar("update_gain", "min", 0.971),  # lowest 0.9815 (L71)
        AcceptanceBar("update_gain", "max", 1.01),  # highest 0.9992 (L51)
        AcceptanceBar("relayed_kv_max_abs", "max", 0.0),  # exactly 0 on every layer
        AcceptanceBar("selection_overlap", "min", 0.9532),  # worst 0.957498 (L71)
        AcceptanceBar("expert_agreement", "min", 0.9869),  # worst 0.988118 (L39)
    ),
}


CONFIG = mistral_large_4_hf_config(max_seq=MAX_SEQ_LEN)
DIMS = ML4Dims.from_hf_attr_config(CONFIG)


def _family(layer: int) -> str:
    """``layer``'s family in FAMILY_BARS: the code path it runs (dense or MoE; RoPE or NoPE; its own indexer or the
    shared top-k; its own KV or a KV source's)."""
    if not DIMS.is_moe[layer]:
        return "dense"
    if DIMS.shares_kv(layer):
        return "kv-consumer"
    rope = "rope" if DIMS.rope_dim(layer) else "nope"
    return f"moe-{rope}-{'own' if DIMS.runs_indexer[layer] else 'shared'}-idx"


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
    failures = check([{"start": 0, "end": _CHUNKS * CHUNK, **measured}], FAMILY_BARS[_family(layer)])
    assert not failures, f"layer {layer} ({_family(layer)}): " + "; ".join(failures)


# Every layer over three chunks (the cross-chunk path through the caches).
_CHUNKS = 3
# The dev loop's layers (``-m "not slow"``): one layer per family of FAMILY_BARS, so every family's bars run. Dense 0; MoE RoPE with its own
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
