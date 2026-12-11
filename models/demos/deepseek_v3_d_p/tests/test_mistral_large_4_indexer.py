# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4's DSA indexer on a 4x4 stage against the CPU oracle (reference/mistral_large_4).

ttMLA builds a TtIndexer whose queries come from the hidden state (HF MistralLarge4TextIndexer): q =
wq_b(q_input_norm(hidden)), scaled per head by the indexer's own SSMax before RoPE, with no RoPE on a NoPE layer.
Layers are run as ttMLA runs them in the model, over two chunks (the second at a position offset, through the
index-key cache), and compared with ``ml4_attention`` per chunk:

* the selection: top-k recall against the oracle's on rows that have more causal keys than top-k slots;
* the scores: the device's indexer logits against the oracle's on every causal column (PCC and NRMSE), which also
  shows the logits' columns are natural key positions;
* the layer's attention output (PCC).

Layers: 0 (full, RoPE), 3 (full, NoPE), and 16 -> 17 (full, then a shared layer that reuses 16's top-k), from the
model's ``indexer_types``, ``no_rope_layers`` and ``kv_source_layers``. The 16 -> 17 window is also the ML4 MLA block's
determinism owner (``test_ml4_mla_full_shared_is_deterministic``: tests/measure/determinism.py's check_determinism).

Weights are synthetic, under HF names. The hidden state has a per-row scale and offset (bias of q_input_norm,
std 0.3): on plain randn rows a missing q_input_norm barely moves the selection (measured on the oracle, recall
0.93), with them it does (0.71). The mutation tests below each put one fault into the device's indexer and must
fail the recall or score gate.
"""

from __future__ import annotations

import copy
import time

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4 import attention as oracle
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import (
    device_selection,
    shard_grid,
    sp_tp_rows,
    topk_rows,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import measure_accuracy
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.test_mla import (
    _DIRECT_Q_CASES,
    _ML4_FABRIC_PAYLOAD,
    ssmax_lerope_config_weights,
)
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer, TtIndexerBase
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache

# case -> (ssmax_lerope_config_weights' case, which sets the hidden width and attention heads; index_topk). "ml4" is
# the model's top-k and 4x4-stage chunk; "reduced" keeps the model's 32 x 128 indexer heads.
_CASES = {"reduced": ("reduced-sparse", 256), "ml4": ("ml4", MistralLarge4Config.INDEX_TOPK)}
_CHUNKS = 2
_SP_AXIS, _TP_AXIS = 0, 1

# One 4x4 prefill stage as test_mla's _ML4_STAGE_4X4 opens it, with the model's L1_SMALL (the adapter's): a layer
# stack's sparse KV gather does not fit the 1152 B the single-layer dense tests reserve.
_ML4_STAGE_4X4 = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (4, 4),
            torus_x_device_params(
                fabric_payload_size=_ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)

# Gates per case: top-k recall, the main gate, and the scores' PCC (structural) and NRMSE (precision) against the
# oracle. The clean values are bit-identical on repeat and on both 4x4 tray halves, so each is the case's worst clean
# chunk with only the log's rounding as margin: its error (1 - recall, 1 - PCC, NRMSE) rounded up to two significant
# digits; the clean value is beside it. The scores' fitted gain is logged, not gated: it sits at
# 0.971 .. 0.973 on every clean row, top-k cannot see a uniform scale, and every fault below moves PCC first. The
# faults, on the oracle: recall 0.72 .. 0.89, score PCC 0.69 .. 0.94, score NRMSE 0.45 .. 1.42.
SCORE_BARS = {
    "reduced": {"pcc_threshold": 0.99949, "nrmse_threshold": 0.043},  # 0.99950, 0.04234
    "ml4": {"pcc_threshold": 0.99968, "nrmse_threshold": 0.038},  # 0.99969, 0.03714
}
RECALL_GATE = {"reduced": 0.977, "ml4": 0.989}  # 0.9778, 0.9899
# The attention output's structural gate; its precision is test_mla's SSMax/LeRoPE rows'.
OUTPUT_PCC_GATE = 0.98
_GATE_MESSAGE = "indexer"


def _layer_weights(config, layer, seed):
    """(oracle weights, device weights) of `layer`: ssmax_lerope_config_weights' attention, plus the indexer's
    tensors under HF names, seeded by `seed`. The device dict names k_norm's bias as ttMLA's cache does."""
    _, weights = ssmax_lerope_config_weights(_CASES[config.case][0], layer)
    weights = dict(weights)
    if config.indexer_types[layer] == "full":
        g = torch.Generator().manual_seed(seed)
        hidden, heads, width = config.hidden_size, config.index_n_heads, config.index_head_dim

        def linear(out_features, in_features):
            return (torch.randn(out_features, in_features, generator=g) * 0.02).to(torch.bfloat16)

        def around(n, centre, std):
            return (centre + std * torch.randn(n, generator=g)).to(torch.bfloat16)

        weights.update(
            {
                "indexer.q_input_norm.weight": around(hidden, 1.0, 0.1),
                "indexer.q_input_norm.bias": around(hidden, 0.0, 0.3),
                "indexer.wq_b.weight": linear(heads * width, hidden),
                "indexer.softmax_scaling.scale": torch.empty(heads).uniform_(-0.08, 0.17, generator=g).bfloat16(),
                "indexer.softmax_scaling.bias": torch.empty(heads).uniform_(0.9, 1.2, generator=g).bfloat16(),
                "indexer.wk.weight": linear(width, hidden),
                "indexer.k_norm.weight": around(width, 1.0, 0.1),
                "indexer.k_norm.bias": around(width, 0.0, 0.1),
                "indexer.weights_proj.weight": linear(heads, hidden),
            }
        )
    device = dict(weights)
    if "indexer.k_norm.bias" in device:
        device["indexer.k_norm_bias.weight"] = device.pop("indexer.k_norm.bias")
    return weights, device


def _hidden(rows, width, seed):
    """Layer input rows with a per-row scale U(0.5, 2) and offset N(0, 1), as a normalized residual's rows vary."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=g)
    x = x * torch.empty(rows, 1).uniform_(0.5, 2.0, generator=g) + torch.randn(rows, 1, generator=g)
    return x.to(torch.bfloat16)


def _config(case):
    weights_case, topk = _CASES[case]
    config, _ = ssmax_lerope_config_weights(weights_case)
    chunk = _DIRECT_Q_CASES[weights_case][2]
    config.case = case
    config.num_key_value_heads = config.num_attention_heads  # the oracle's MHA check; ttMLA does not read it
    config.index_topk = topk
    config.max_seq_len = _CHUNKS * chunk
    return config, chunk


def ml4_layer_config_weights(layer):
    """(config, device weights) of `layer` at the model's dimensions, as this test runs it (the ML4 case): for the
    sparse MLA perf gate's ML4 row (sparse_mla/perf_cases.py), which times the same layer."""
    config, _ = _config("ml4")
    return config, _layer_weights(config, layer, seed=100 + layer)[1]


def _oracle(config, dims, layers, weights, hidden, chunk):
    """{(chunk index, layer): (output [chunk, hidden], topk [chunk, k], scores [chunk, keys] or None)} in fp32: the
    oracle's attention, and on a full layer the indexer score its top-k ranks (index_scores)."""
    alpha = torch.as_tensor(config.lerope_alpha)
    states, result = {layer: None for layer in layers}, {}
    t0 = time.perf_counter()
    for c in range(_CHUNKS):
        start = c * chunk
        positions = torch.arange(start, start + chunk)
        topk = None
        for layer in layers:
            x = hidden[layer][None, start : start + chunk].float()
            runs = dims.runs_indexer[layer]
            r = oracle.ml4_attention(
                dims,
                layer,
                weights[layer],
                x,
                lerope_alpha=alpha,
                start_pos=start,
                state=states[layer],
                prev_topk=None if runs else topk[None],
            )
            states[layer] = r.state
            scores = None
            if runs:
                topk = r.topk[0]
                cos_sin = oracle._cos_sin(dims, layer, alpha, positions, x.dtype)
                scores = oracle.index_scores(dims, layer, weights[layer], x[0], positions, cos_sin, r.state.index_keys)
            result[(c, layer)] = (r.output[0], topk, scores)
        logger.info(f"oracle: chunk {c} of layers {layers} in {time.perf_counter() - t0:.1f}s")
    return result


def _full_rows(positions, k):
    """Rows with more causal keys than top-k slots: the only rows whose selection is a choice."""
    return (positions + 1 > k).nonzero(as_tuple=True)[0]


def _recall(device, expected, rows):
    hits = [
        len(set(device[t][device[t] >= 0].tolist()) & set(expected[t][expected[t] >= 0].tolist()))
        / int((expected[t] >= 0).sum())
        for t in rows.tolist()
    ]
    return sum(hits) / len(hits)


def _top_half_misses(device, expected, rows):
    """Of the oracle's selected keys the device missed, the share in the top half of the oracle's ranking."""
    top = missed = 0
    half = expected.shape[-1] // 2
    for t in rows.tolist():
        selected = set(device[t].tolist())
        for rank, key in enumerate(expected[t].tolist()):
            if key >= 0 and key not in selected:
                missed += 1
                top += rank < half
    return top / missed if missed else 0.0


def _chunk_rows(mesh, tensor, rows):
    """A per-chip [1, 1, rows/(sp*tp) or rows/sp, width] tensor as host [rows, width], in token order."""
    grid = [[t.reshape(t.shape[-2], t.shape[-1]).float() for t in row] for row in shard_grid(mesh, tensor, _SP_AXIS)]
    if grid[0][0].shape[0] * len(grid) == rows:
        return torch.cat([row[0] for row in grid])
    return torch.cat([t for row in grid for t in row])


def _check_chunk(case, label, positions, k, device_topk, device_logits, expected_topk, expected_scores):
    """The device's selection and scores against the oracle's: logged, then gated on ``case``'s bars (the score
    failures first)."""
    rows = _full_rows(positions, k)
    recall = _recall(device_topk, expected_topk, rows) if len(rows) else 1.0
    top_half = _top_half_misses(device_topk, expected_topk, rows) if len(rows) else 0.0
    causal = torch.isfinite(expected_scores)
    logits = device_logits[:, : expected_scores.shape[1]]
    scores = measure_accuracy(
        expected_scores[causal].float(), logits[causal].float(), name=f"{_GATE_MESSAGE} score", **SCORE_BARS[case]
    )
    logger.info(
        f"{label}: top-k recall {recall:.4f} over {len(rows)} rows (misses in the oracle's top half "
        f"{top_half:.2f}), score PCC {scores.pcc:.5f}, NRMSE {scores.nrmse:.5f}, gain {scores.gain:.5f} over "
        f"{int(causal.sum())} causal columns"
    )
    failures = list(scores.failures)
    if not recall >= RECALL_GATE[case]:
        failures.append(f"{_GATE_MESSAGE} top-k recall {recall:.4f} < {RECALL_GATE[case]}")
    assert not failures, "; ".join(failures) + f" (score gain {scores.gain:.5f}; {label})"


def _build_window(mesh_device, device_params, config, chunk, layers, device_weights, weight_cache_path=None):
    """The layers' ttMLA (from `device_weights`, or from a TTNN cache built at `weight_cache_path` and read alone),
    the indexed rope tables and the KVPE and index-key caches for _CHUNKS chunks of `chunk`, as the model runs them."""
    dims = ML4Dims.from_hf_attr_config(config)
    seq_len = _CHUNKS * chunk
    mesh_shape = list(mesh_device.shape)
    if weight_cache_path is not None:
        for layer in layers:
            ttMLA.build_ttnn_cache(device_weights[layer], weight_cache_path, mesh_device, config, layer, seq_len)
        init_checker(weight_cache_path)
        for layer in layers:
            prefix = f"layer_{layer}.mla"
            assert ttMLA.check_cache_complete(
                weight_cache_path,
                prefix,
                has_indexer=True,
                direct_q=True,
                ssmax=True,
                kv_a_proj_dtype=ttMLA.kv_a_proj_dtype(config),
            ), f"layer {layer}: the built cache is incomplete for the layer that reads it"
            # A q-latent indexer reads another wq_b stem (replicated) and no q_input_norm: this cache is not its.
            assert not TtIndexer.check_cache_complete(weight_cache_path, prefix), f"layer {layer}: q-latent check"
    mla = [
        ttMLA(
            config,
            {} if weight_cache_path is not None else device_weights[layer],
            mesh_device,
            layer_idx=layer,
            seq_len=seq_len,
            sp_axis=_SP_AXIS,
            tp_axis=_TP_AXIS,
            is_balanced=False,
            topology=per_axis_topology(device_params["fabric_config"]),
            is_chunked=True,
            active_seq_len=chunk,
            slot_num=1,
            layer_num=len(layers),
            first_layer_idx=layers[0],
            sparse_kv_cache_format=MlaKvCacheFormat.BF16_RM,
            weight_cache_path=weight_cache_path,
        )
        for layer in layers
    ]
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=_SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=seq_len, chunk_size_global=chunk
    )
    kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BF16_RM,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=_SP_AXIS,
        num_kvpe_cache_layers=len(layers),
        tp_axis=_TP_AXIS,
    )
    index_kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=_SP_AXIS,
        num_kvpe_cache_layers=sum(dims.runs_indexer[layer] for layer in layers),
        dtype=ttnn.bfloat8_b,
        tp_axis=_TP_AXIS,
    )
    return mla, rope_tensors, kvpe_cache, index_kv_cache


def _to_device(mesh_device, rows, chunk):
    """[chunk, hidden] rows sharded as a layer's input: sequence over SP, hidden over TP."""
    shard_dims = [None, None]
    shard_dims[_SP_AXIS], shard_dims[_TP_AXIS] = -2, -1
    return ttnn.from_torch(
        rows.reshape(1, 1, chunk, -1),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )


def _run(mesh_device, device_params, monkeypatch, case, layers, weight_cache_path=None):
    """The layers over _CHUNKS chunks against the oracle (_check_chunk and the output gate). With `weight_cache_path`
    each layer's TTNN cache is built there first (ttMLA.build_ttnn_cache) and the layers load from it alone."""
    config, chunk = _config(case)
    dims = ML4Dims.from_hf_attr_config(config)
    assert dims.runs_indexer[layers[0]], f"layer {layers[0]} reuses a top-k: start the window at a full layer"
    assert all(not dims.shares_kv(layer) for layer in layers), "KV sharing is not part of this test"
    seq_len = _CHUNKS * chunk
    weights = {layer: _layer_weights(config, layer, seed=100 + layer) for layer in layers}
    hidden = {layer: _hidden(seq_len, config.hidden_size, seed=200 + layer) for layer in layers}
    expected = _oracle(config, dims, layers, {l: w[0] for l, w in weights.items()}, hidden, chunk)

    mla, rope_tensors, kvpe_cache, index_kv_cache = _build_window(
        mesh_device, device_params, config, chunk, layers, {l: w[1] for l, w in weights.items()}, weight_cache_path
    )

    logits = []
    score = TtIndexerBase.score

    def capture_score(self, *args, **kwargs):
        state = score(self, *args, **kwargs)
        logits.append(_chunk_rows(mesh_device, state.logits, chunk))
        return state

    monkeypatch.setattr(TtIndexerBase, "score", capture_score)
    t0 = time.perf_counter()
    for c in range(_CHUNKS):
        start = c * chunk
        positions = torch.arange(start, start + chunk)
        indices = None
        for layer, layer_tt in zip(layers, mla):
            runs = dims.runs_indexer[layer]
            tt_h = _to_device(mesh_device, hidden[layer][start : start + chunk], chunk)
            out = layer_tt.forward(
                tt_h,
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=layers.index(layer),
                actual_start=start,
                index_kv_cache=index_kv_cache,
                indexer_indices=None if runs else indices,
                return_indexer_indices=runs,
            )
            ttnn.deallocate(tt_h)
            if runs:
                out, indices = out
            output = sp_tp_rows(mesh_device, out, _SP_AXIS, chunk).float()
            ttnn.deallocate(out)
            expected_output, expected_topk, expected_scores = expected[(c, layer)]
            label = f"{case} layer {layer} ({config.indexer_types[layer]}) chunk {c}"
            if runs:
                device_topk = device_selection(topk_rows(mesh_device, indices, chunk, _SP_AXIS))
                assert len(logits) == 1, f"{label}: {len(logits)} indexer scores captured, expected 1"
                _check_chunk(
                    case, label, positions, dims.index_topk, device_topk, logits.pop(), expected_topk, expected_scores
                )
            else:
                assert not logits, f"{label}: a shared layer ran an indexer"
            result = measure_accuracy(
                expected_output.float(),
                output,
                name="attention output",
                pcc_threshold=OUTPUT_PCC_GATE,
                nrmse_threshold=None,
            )
            logger.info(
                f"{label}: attention output PCC {result.pcc:.5f}, NRMSE {result.nrmse:.5f}, gain {result.gain:.5f} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            assert result.ok, "; ".join(result.failures) + f" ({label})"
        ttnn.deallocate(indices)
    ttnn.synchronize_device(mesh_device)


_NOPE_LAYER = 3
_SHARED_WINDOW = (16, 17)


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "case,layers",
    [
        # The RoPE and NoPE layouts at reduced dimensions (the fault tests' clean baselines), and the model's
        # dimensions on a full layer and the shared layer that reuses its top-k.
        ("reduced", (0,)),
        ("reduced", (_NOPE_LAYER,)),
        ("ml4", _SHARED_WINDOW),
    ],
    ids=["reduced-rope", "reduced-nope", "ml4-full-shared"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_ml4_indexer_chunked_prefill(mesh_device, device_params, monkeypatch, case, layers):
    """Mistral Large 4's indexer in ttMLA over two chunks against the oracle: each full layer's top-k recall and
    score PCC, and every layer's attention output (a shared layer's from the full layer's device top-k)."""
    config, _ = _config(case)
    assert [config.indexer_types[l] for l in _SHARED_WINDOW] == ["full", "shared"]
    assert config.no_rope_layers[0] and not config.no_rope_layers[_NOPE_LAYER]
    _run(mesh_device, device_params, monkeypatch, case, layers)


@_ML4_STAGE_4X4
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_ml4_mla_full_shared_is_deterministic(mesh_device, device_params):
    """The MLA block's determinism owner for Mistral Large 4 (SSMax, LeRoPE, direct Q and the indexer): the model's
    full -> shared window (16 -> 17, model dimensions, top-k 2048) over two chunks, the second at an offset through the
    caches. Per chunk, one step is both layers as the model runs them - the full layer's attention and top-k, then the
    shared layer's attention on that top-k - and check_determinism runs it RUNS times eager and RUNS times replayed from
    one trace, every output (both layers' attention outputs and the top-k) compared on device with the first eager
    run's."""
    config, chunk = _config("ml4")
    layers = _SHARED_WINDOW
    assert [config.indexer_types[l] for l in layers] == ["full", "shared"]
    weights = {layer: _layer_weights(config, layer, seed=100 + layer)[1] for layer in layers}
    mla, rope_tensors, kvpe_cache, index_kv_cache = _build_window(
        mesh_device, device_params, config, chunk, layers, weights
    )
    full, shared = mla
    failures = []
    for c in range(_CHUNKS):
        start = c * chunk
        inputs = [
            _to_device(mesh_device, _hidden(chunk, config.hidden_size, seed=300 + 10 * c + i), chunk) for i in (0, 1)
        ]

        def step():
            # (a repeat rewrites the same cache rows with the same values: the steps are idempotent)
            out, indices = full.forward(
                inputs[0],
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=0,
                actual_start=start,
                index_kv_cache=index_kv_cache,
                return_indexer_indices=True,
            )
            shared_out = shared.forward(
                inputs[1],
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=1,
                actual_start=start,
                index_kv_cache=index_kv_cache,
                indexer_indices=indices,
            )
            return out, indices, shared_out

        def attach(controller):
            for layer in mla:
                layer.set_trace_controller(controller)

        failure = check_determinism(
            mesh_device, step, lambda: TracedStep(mesh_device, step, attach=attach, detach=lambda: attach(None))
        )
        logger.info(f"ml4 layers {layers} chunk {c} (start {start}): determinism {'FAIL' if failure else 'PASS'}")
        if failure:
            failures.append(f"chunk {c}: {failure}")
        for t in inputs:
            ttnn.deallocate(t)
    assert not failures, "Mistral Large 4 full -> shared MLA is not deterministic:\n" + "\n".join(failures)


@_ML4_STAGE_4X4
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_ml4_indexer_from_weight_cache(mesh_device, device_params, monkeypatch, tmp_path):
    """The reduced RoPE row with the layer loaded from its TTNN weight cache alone: the hidden-state query's stems
    (K-sharded wq_b, q_input_norm, SSMax) are written by the cache build, found by the completeness check, and load
    the tensors the gates need."""
    _run(mesh_device, device_params, monkeypatch, "reduced", (0,), weight_cache_path=tmp_path)


def _no_ssmax(monkeypatch):
    def unscaled(self, q, position_terms, dtype):
        if q.dtype == dtype:
            return q
        cast = ttnn.typecast(q, dtype)
        ttnn.deallocate(q)
        return cast

    monkeypatch.setattr(TtIndexerBase, "_ssmax_scale_rows", unscaled)


def _unnormalized_queries(monkeypatch):
    def from_raw_hidden(self, hidden_states):
        return ttnn.experimental.matmul_reduce_scatter_prefill(
            hidden_states,
            self._idx_wq_b,
            cluster_axis=self.tp_axis,
            scatter_dim=-2,
            topology=self.tp_ccl_topology,
            num_links=self.ccl_num_links,
        )

    monkeypatch.setattr(TtIndexerBase, "_hidden_query_rows", from_raw_hidden)


def _rope_on_nope_indexer(monkeypatch):
    # In the indexer's own build: ttMLA refuses a NoPE layer config whose indexer rotates.
    init = TtIndexerBase.__init__

    def rotating_init(self, *args, config, **kwargs):
        if getattr(config, "index_rope_dim", None) == 0:
            config = copy.copy(config)
            config.index_rope_dim = config.qk_rope_head_dim
        init(self, *args, config=config, **kwargs)

    monkeypatch.setattr(TtIndexerBase, "__init__", rotating_init)


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "mutate,layer",
    [(_no_ssmax, 0), (_unnormalized_queries, 0), (_rope_on_nope_indexer, _NOPE_LAYER)],
    ids=["no-ssmax", "unnormalized-queries", "rope-on-nope"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_ml4_indexer_fault_fails_the_gate(mesh_device, device_params, monkeypatch, expect_error, mutate, layer):
    """Mutation controls for test_ml4_indexer_chunked_prefill's reduced rows, each a fault in the device's indexer:
    no SSMax on its queries, queries from the hidden state without q_input_norm, and RoPE on a NoPE layer's
    indexer. Each must fail the score or recall gate."""
    mutate(monkeypatch)
    with expect_error(AssertionError, rf"^{_GATE_MESSAGE} (score PCC|top-k recall)") as failure:
        _run(mesh_device, device_params, monkeypatch, "reduced", (layer,))
    logger.info(f"fault fails the gate: {failure.value}")
