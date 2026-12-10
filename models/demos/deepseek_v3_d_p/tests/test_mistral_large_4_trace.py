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

Bars: one set per layer family (``FAMILY_BARS``, ``_family``), through the shared ``measure_accuracy`` (PCC, the
structural gate, and NRMSE, the precision gate) and the fitted gain <device, trace> / <trace, trace>, which sees a
uniform scale PCC cannot. Selection overlap and expert agreement are structural gates of their own. The
owner sets the accuracy bars; these are regression bars.

Rows: one layer per item, ``layer`` over all 72 layers so the sweep extends as the cache fills. A row skips when its
layer is not in the cache.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import (
    device_selection,
    moe_routing,
    sp_tp_rows,
    topk_rows,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal, measure_accuracy
from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_dense_lm_head import (
    _ML4_STAGE_4X4,
    ADAPTER,
    MESH_SHAPE,
    MOCK,
    NUM_LINKS,
    SP_AXIS,
    TP_AXIS,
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
    cache_halves,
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


@dataclass(frozen=True)
class StreamBar:
    """One stream's bars against the trace: PCC at least ``pcc``, NRMSE at most ``nrmse``, and the fitted gain in
    ``gain_band``. ``None`` leaves a metric ungated."""

    pcc: float
    nrmse: float | None = None
    gain_band: tuple[float, float] | None = None


# Bars per layer family (``_family``). Streams: the layer's update (output minus input), its output (PCC only: its
# error is the update's), and the cache's latent and rotated key on a layer that owns its KV (rope on a RoPE layer).
# Each bar is its family's worst clean value over 7680 rows, with the margin below, beside it. Every layer of a family
# runs the same code path and only its weights differ.
# Margin: the clean values are bit-identical on repeat, across heads and on both 4x4 tray halves, so the only margin is
# the log's rounding: each error quantity (1 - PCC, NRMSE, 1 - overlap / agreement) of the family's worst layer rounded
# up to two significant digits, and the gain band the family's clean gain range, each edge's distance from 1 rounded
# outward to two significant digits. NRMSE follows from PCC and gain on these near-zero-mean
# streams, NRMSE^2 ~ (g - 1)^2 + g^2 (1 / PCC^2 - 1), so each NRMSE bar is within 0.90 .. 1.09x of the NRMSE its PCC
# and gain bars already admit: a consistency bound with no fault of its own (5nmd.4.8 clean_fault_table.md).
# Detection: a uniform scale of L35's update by x0.97 / x1.03 leaves PCC and NRMSE inside the bars and moves the gain to
# 0.963 / 1.027, outside [0.989, 1.0094].
# A KV consumer's relayed slot must equal its source's record, and a NoPE layer caches a zero rotated key, as the trace
# does; both are exact.
FAMILY_BARS = {
    "dense": {
        "update": StreamBar(
            pcc=0.99987, nrmse=0.016, gain_band=(1.001, 1.0011)
        ),  # worst PCC 0.999876 (L0), NRMSE 0.0158 (L0), gain 1.0010 (L0) .. 1.0010 (L0)
        "latent": StreamBar(
            pcc=0.999969, nrmse=0.0081, gain_band=(0.9975, 0.9976)
        ),  # worst PCC 0.999970 (L0), NRMSE 0.0081 (L0), gain 0.9975 (L0) .. 0.9975 (L0)
        "rope": StreamBar(
            pcc=0.999984, nrmse=0.0062, gain_band=(1.0027, 1.0028)
        ),  # worst PCC 0.999985 (L0), NRMSE 0.0062 (L0), gain 1.0027 (L0) .. 1.0027 (L0)
        "output": StreamBar(pcc=0.999917),  # worst 0.999918 (L0)
        "selection_overlap": 0.984,  # worst 0.984278 (L0)
    },
    "moe-rope-own-idx": {
        "update": StreamBar(
            pcc=0.9927, nrmse=0.13, gain_band=(0.978, 1.019)
        ),  # worst PCC 0.992789 (L52), NRMSE 0.1200 (L52), gain 0.9785 (L10) .. 1.0186 (L13)
        "latent": StreamBar(
            pcc=0.999911, nrmse=0.014, gain_band=(0.9934, 1.0044)
        ),  # worst PCC 0.999912 (L10), NRMSE 0.0136 (L10), gain 0.9935 (L1) .. 1.0044 (L8)
        "rope": StreamBar(
            pcc=0.999972, nrmse=0.0074, gain_band=(0.99932, 1.0023)
        ),  # worst PCC 0.999973 (L28), NRMSE 0.0074 (L28), gain 0.9993 (L2) .. 1.0022 (L52)
        "output": StreamBar(pcc=0.99926),  # worst 0.999267 (L68)
        "selection_overlap": 0.938,  # worst 0.938797 (L10)
        "expert_agreement": 0.985,  # worst 0.985091 (L44)
    },
    "moe-nope-own-idx": {
        "update": StreamBar(
            pcc=0.9945, nrmse=0.11, gain_band=(0.989, 1.0094)
        ),  # worst PCC 0.994519 (L15), NRMSE 0.1046 (L15), gain 0.9894 (L15) .. 1.0094 (L11)
        "latent": StreamBar(
            pcc=0.999951, nrmse=0.011, gain_band=(0.9927, 0.9985)
        ),  # worst PCC 0.999952 (L35), NRMSE 0.0106 (L15), gain 0.9927 (L15) .. 0.9985 (L7)
        "output": StreamBar(pcc=0.99979),  # worst 0.999797 (L31)
        "selection_overlap": 0.97,  # worst 0.970520 (L27)
        "expert_agreement": 0.978,  # worst 0.978743 (L11)
    },
    "moe-rope-shared-idx": {
        "update": StreamBar(
            pcc=0.9938, nrmse=0.12, gain_band=(0.968, 1.0046)
        ),  # worst PCC 0.993850 (L49), NRMSE 0.1111 (L49), gain 0.9681 (L26) .. 1.0045 (L29)
        "latent": StreamBar(
            pcc=0.999936, nrmse=0.013, gain_band=(0.9959, 0.99923)
        ),  # worst PCC 0.999937 (L62), NRMSE 0.0120 (L61), gain 0.9960 (L61) .. 0.9992 (L38)
        "rope": StreamBar(
            pcc=0.999971, nrmse=0.0077, gain_band=(1.001, 1.0024)
        ),  # worst PCC 0.999972 (L22), NRMSE 0.0076 (L29), gain 1.0010 (L18) .. 1.0024 (L58)
        "output": StreamBar(pcc=0.9988),  # worst 0.998845 (L69)
        "expert_agreement": 0.981,  # worst 0.981380 (L29)
    },
    "kv-consumer": {
        "update": StreamBar(
            pcc=0.9932, nrmse=0.12, gain_band=(0.981, 0.9992)
        ),  # worst PCC 0.993235 (L67), NRMSE 0.1163 (L67), gain 0.9815 (L71) .. 0.9992 (L51)
        "output": StreamBar(pcc=0.99904),  # worst 0.999049 (L71)
        "selection_overlap": 0.957,  # worst 0.957498 (L71)
        "expert_agreement": 0.988,  # worst 0.988118 (L39)
    },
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


def _trace_selection(reader, layer: int, rows: slice) -> torch.Tensor:
    """The trace's selection in force on ``layer``: the last full indexer layer's, ``[rows, index_topk]``."""
    full = max(i for i in range(layer + 1) if DIMS.runs_indexer[i])
    return reader.get_dsa_topk_indices(full, rows=rows).long()


@dataclass
class Measured:
    """A layer's results against the trace: (trace, device) pairs gated by bars (``streams``) or exactly (``exact``),
    and its selection and routing agreement (``scores``)."""

    streams: dict[str, tuple[torch.Tensor, torch.Tensor]]
    scores: dict[str, float] = field(default_factory=dict)
    exact: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _run_layer(mesh_device, device_params, layer: int, chunks: int) -> Measured:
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
    layer_input = reader.get_decoder_input(layer, rows=rows).float()
    expected = reader.get_decoder_output(layer, rows=rows).float()
    trace_selection = _trace_selection(reader, layer, rows)
    # A consumer's slot is checked against its source's KV, which it is given.
    trace_kv = reader.get_kv(layer if owns_kv else DIMS.kv_source_layers[layer], rows=rows)
    trace_experts = reader.get_expert_ids(layer, rows=rows).long() if is_moe else None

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
    ttnn.synchronize_device(mesh_device)

    kv = _kv_rows(mesh_device, kvpe_cache, tokens).float()
    lora = CONFIG.kv_lora_rank
    trace_kv = trace_kv.float()
    measured = Measured(
        streams={"update": (expected - layer_input, output - layer_input), "output": (expected, output)}
    )
    # (trace, device) halves in the cache's basis: the trace's rotated key is HF half-split, the cache's interleaved.
    latent, rope = cache_halves(trace_kv, kv, lora, pe_interleave=True)
    if not owns_kv:
        measured.exact["relayed_kv"] = (torch.cat([latent[0], rope[0]], dim=-1), kv)
    else:
        measured.streams["latent"] = latent
        if DIMS.rope_dim(layer):
            measured.streams["rope"] = rope
        else:
            measured.exact["nope_rope"] = (torch.zeros_like(rope[1]), rope[1])
    if runs_indexer:
        measured.scores["selection_overlap"] = selection_overlap(selection, trace_selection, first_row=INDEX_TOPK)
    if is_moe:
        measured.scores["expert_agreement"] = expert_agreement(experts, trace_experts)
    ttnn.deallocate(kvpe_cache.storage)
    if index_kv_cache is not None:
        ttnn.deallocate(index_kv_cache)
    return measured


def _check(layer: int, measured: Measured) -> None:
    """Gate ``layer``'s results on its family's bars: every metric measured and logged first, then one failure listing
    every bar the layer breaks. A bar without a measurement, or a measurement without a bar, fails."""
    family = _family(layer)
    bars = FAMILY_BARS[family]
    failures = [f"{name}: no measurement" for name in bars.keys() - measured.streams.keys() - measured.scores.keys()]
    failures += [f"{name}: no bar" for name in (measured.streams.keys() | measured.scores.keys()) - bars.keys()]
    report = []
    for name, (want, got) in measured.streams.items():
        bar = bars.get(name)
        if bar is None:
            continue
        result = measure_accuracy(
            want, got, name=name, pcc_threshold=bar.pcc, nrmse_threshold=bar.nrmse, gain_band=bar.gain_band
        )
        failures += result.failures
        report.append(f"{name} PCC {result.pcc:.6f} NRMSE {result.nrmse:.6f} gain {result.gain:.6f}")
    for name, value in measured.scores.items():
        report.append(f"{name} {value:.6f}")
        if name in bars and not value >= bars[name]:
            failures.append(f"{name} {value:.6f} < {bars[name]}")
    for name, (want, got) in measured.exact.items():
        try:
            assert_equal(want, got, name=name)
        except AssertionError as error:
            failures.append(str(error))
    logger.info(f"layer {layer} ({family}) vs trace, {_CHUNKS * CHUNK} rows: " + ", ".join(report))
    assert not failures, f"layer {layer} ({family}): " + "; ".join(failures)


# Every layer over three chunks (the cross-chunk path through the caches).
_CHUNKS = 3
# The dev loop's layers (``-m "not slow"``): one layer per family of FAMILY_BARS, so every family's bars run. Dense 0;
# MoE RoPE with its own indexer 1; MoE RoPE with the shared indexer 17; MoE NoPE with its own indexer 35, also the KV
# source; MoE NoPE KV consumer 71, also the last layer, whose output is what prefill hands to decode. Within a family
# the code path is the same and only the weights differ: the other layers are ``slow``, an on-demand diagnostic that
# locates a layer (``-m slow`` or one layer id), not a gate.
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
