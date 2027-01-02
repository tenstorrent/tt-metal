# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Layer replay against a recorded prefix and teacher-forced GLM-5.3 index selection.
"""

import os
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS, get_case
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import StreamBar, rows_to_mesh
from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank, num_full_indexer_layers, resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions, rotated_chip_positions
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.test_utils import (
    cache_half_pccs,
    gather_cache_tp0,
    read_sharded_rows,
    unrotate_cache_layer,
)
from tt_py_test_utils_common.measure.accuracy import assert_equal, measure_accuracy
from tt_py_test_utils_common.utils_for_testing import comp_pcc

CHUNK = PREFILL_CHUNK_TOKENS  # 5120 tokens per chunk
SEQ_CACHE = 55 * 1024  # 56320 KV cache length (1 user)


def _resolve_trace_dir(variant) -> Path:
    """Golden chunked-prefill trace dir for `variant`: the model-agnostic PREFILL_TRACE_DIR env
    overrides the variant's prefill_trace_default. A vllm trace nests metadata.json + kv_cache under
    one run-hash subdir, so if the dir itself has no metadata.json, descend into the sole subdir that
    does."""
    path = Path(os.environ.get("PREFILL_TRACE_DIR", variant.test_prefill_trace_default))
    if (path / "metadata.json").exists():
        return path
    subs = [d for d in sorted(path.iterdir()) if d.is_dir() and (d / "metadata.json").exists()]
    if len(subs) != 1:
        raise FileNotFoundError(f"no metadata.json in {path} or a unique subdir (found {len(subs)} candidates)")
    return subs[0]


# ---------------------------------------------------------------------------
# GLM DSA indexer-K teacher-forced check
# ---------------------------------------------------------------------------
# Feeds the golden decoder_output of layer_idx-1 as the block input (teacher-forced -> no cross-layer
# accumulation) and PCCs the device indexer-K cache + KVPE cache + block output against layer_idx's golden
# from the chunked_group_a_v1 indexer-kcache vLLM trace (PREFILL_TRACE_DIR). The PCC here (teacher-forced,
# expected ~1.0) isolates the per-layer op accuracy; contrast it with the chained transformer's per-layer
# PCC (which accumulates) to confirm the deep-layer sag is accumulation, not an indexer bug. The indexer_k
# golden is captured only for the DSA full-indexer layers (glm_5_3: 0-2 + every 4th).


def run_chunked_block_glm_indexer(
    variant, config, mesh_device, weight_cache_path, n_chunks, layer_idx, num_links, topology
):
    if weight_cache_path is None:
        pytest.skip(f"pretrained weights unavailable (set {variant.ttnn_cache_env} + {variant.env_var})")
    if not resolve_has_indexer(config):
        pytest.skip("indexer-K teacher-forced test is DSA-only (glm_5_3)")
    trace_dir = _resolve_trace_dir(variant)
    if not trace_dir.exists():
        pytest.skip(f"golden trace not found: {trace_dir}")
    idx_golden = trace_dir / "dsa" / f"indexer_k_layer_{layer_idx}"
    if not idx_golden.exists():
        pytest.skip(f"no indexer_k golden for layer {layer_idx} (not a captured full-indexer layer)")
    assert layer_idx >= 1, "teacher-forcing needs layer_idx-1's decoder output"

    sp_axis, tp_axis = 0, 1
    mesh_shape = list(mesh_device.shape)
    sp, tp = mesh_shape[sp_axis], mesh_shape[tp_axis]
    assert (sp, tp) == (8, 4), f"this test targets mesh-8x4, got {mesh_shape}"
    chunk_local = CHUNK // sp
    total_len = n_chunks * CHUNK
    assert total_len <= SEQ_CACHE, f"{n_chunks} chunks ({total_len}) exceed cache {SEQ_CACHE}"
    emb_dim = config.hidden_size
    kv_lora = config.kv_lora_rank
    idx_dim = config.index_head_dim
    idx_rope = idx_dim // 2  # [rope | nope]; both compare directly for GLM (natively interleaved)
    config.max_seq_len = SEQ_CACHE
    is_dense = layer_idx < variant.model_config.NUM_DENSE_LAYERS

    logger.info(f"glm indexer block (teacher-forced): layer={layer_idx} n_chunks={n_chunks} total_len={total_len}")
    io = trace_dir / "decoder_io"
    input_hidden = read_sharded_rows(
        io / f"decoder_output_layer_{layer_idx - 1}", f"decoder_output_layer_{layer_idx - 1}", 0, total_len
    )
    ref_out = read_sharded_rows(
        io / f"decoder_output_layer_{layer_idx}", f"decoder_output_layer_{layer_idx}", 0, total_len
    )
    g_idx = read_sharded_rows(idx_golden, f"indexer_k_layer_{layer_idx}", 0, total_len)
    g_post = read_sharded_rows(
        trace_dir / "kv_cache" / f"layer_{layer_idx}", f"kv_post_transform_layer_{layer_idx}", 0, total_len
    )

    effective_cache_path = weight_cache_path / f"{sp}x{tp}"
    init_checker(effective_cache_path)
    experts_per_chip = variant.model_config.NUM_ROUTED_EXPERTS // (sp * tp)
    assert TtPrefillBlock.check_cache_complete(
        effective_cache_path, layer_idx, is_dense=is_dense, experts_per_chip=experts_per_chip
    ), f"TTNN cache incomplete for layer {layer_idx} at {effective_cache_path}"

    block = TtPrefillBlock(
        moe_impl="ttmoe",  # (TtMoe: tt/moe_impl.py)
        mesh_device=mesh_device,
        config=config,
        model_cfg=variant.model_config,
        state_dict={},
        layer_idx=layer_idx,
        seq_len=CHUNK,
        max_seq_len=SEQ_CACHE,
        dispatch_buffer_capacity_factor=8,
        num_links=num_links,
        topology=topology,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        weight_cache_path=effective_cache_path,
        is_chunked=True,
        slot_num=1,
        layer_num=1,
        routing_use_l1_small_for_semaphores=True,
    )
    ttnn.synchronize_device(mesh_device)

    rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    indexed_rope = rope_setup.get_rope_tensors_indexed(cache_seq_len_global=SEQ_CACHE, chunk_size_global=CHUNK)
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BF16_RM,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=SEQ_CACHE,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=1,
    )
    tt_index_kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=idx_dim,
        mesh_device=mesh_device,
        seq_len=SEQ_CACHE,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_full_indexer_layers(config) or 1,
        num_users=1,
        dtype=ttnn.bfloat8_b,
    )

    hidden_shard_dims = [None, None]
    hidden_shard_dims[sp_axis] = -2
    hidden_shard_dims[tp_axis] = -1
    out_concat_dims = [None, None]
    out_concat_dims[sp_axis] = -2
    out_concat_dims[tp_axis] = -1
    out_accum = torch.zeros(total_len, emb_dim, dtype=torch.float32)

    mesh_device.enable_program_cache()
    for c in range(n_chunks):
        kv_actual = c * CHUNK
        positions = rotated_chip_positions(kv_actual, sp, chunk_local)
        flat = torch.tensor([positions[ch][r] for ch in range(sp) for r in range(chunk_local)], dtype=torch.long)
        chunk_in = input_hidden[flat].reshape(1, 1, CHUNK, emb_dim)
        tt_h = ttnn.from_torch(
            chunk_in,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_shape), dims=hidden_shard_dims),
        )
        tt_out, _ = block.forward(
            tt_h,
            indexed_rope,
            tt_kvpe_cache,
            cache_layer_idx=0,
            actual_start=kv_actual,
            actual_end=kv_actual + CHUNK,
            cache_user_id=0,
            return_kv_intermediates=True,
            index_kv_cache=tt_index_kv_cache,
        )
        out_accum[flat] = ttnn.to_torch(
            tt_out,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=out_concat_dims, mesh_shape=mesh_device.shape),
        ).to(torch.float32)[0, 0]
        ttnn.synchronize_device(mesh_device)
        logger.info(f"  chunk {c} done (kv_actual={kv_actual})")

    p = blockcyclic_positions(sp, CHUNK, SEQ_CACHE)
    # Index cache is compact (GLM-5.3 reuse): this full layer wrote its full-indexer rank slot.
    # KVPE is per-layer and the block owns one slot (0).
    dev_idx = unrotate_cache_layer(
        gather_cache_tp0(tt_index_kv_cache, mesh_device)[full_indexer_rank(config, layer_idx)], p, total_len
    )
    dev_kvpe = unrotate_cache_layer(gather_cache_tp0(tt_kvpe_cache.storage, mesh_device)[0], p, total_len)
    _, out_pcc = comp_pcc(ref_out, out_accum)
    idx_rope_pcc, idx_nope = cache_half_pccs(g_idx, dev_idx, idx_rope, pe_interleave=False)
    kv_nope, kv_pe = cache_half_pccs(g_post, dev_kvpe, kv_lora, pe_interleave=True)
    logger.info(f"[glm teacher-forced L{layer_idx}] block output PCC vs decoder_output: {out_pcc:.6f}")
    logger.info(f"[glm teacher-forced L{layer_idx}] indexer-K PCC: nope={idx_nope:.6f} rope={idx_rope_pcc:.6f}")
    logger.info(f"[glm teacher-forced L{layer_idx}] KVPE PCC: nope={kv_nope:.6f} pe(interleaved)={kv_pe:.6f}")
    # Teacher-forced single layer -> expect high PCC (op accuracy, no cross-layer accumulation).
    assert out_pcc >= 0.98, f"teacher-forced block output PCC {out_pcc:.6f} < 0.98"
    assert min(idx_nope, idx_rope_pcc) >= 0.98, f"teacher-forced indexer-K PCC {min(idx_nope, idx_rope_pcc):.6f} < 0.98"
    assert min(kv_nope, kv_pe) >= 0.98, f"teacher-forced KVPE PCC {min(kv_nope, kv_pe):.6f} < 0.98"
    logger.success(
        f"glm teacher-forced L{layer_idx}: output={out_pcc:.4f} "
        f"indexer-K min={min(idx_nope, idx_rope_pcc):.4f} KVPE min={min(kv_nope, kv_pe):.4f}"
    )


@pytest.mark.parametrize("n_chunks", [11], ids=["chunks11"])
@pytest.mark.parametrize("layer_idx", [2, 6, 30, 62, 74], ids=lambda l: f"L{l}")
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            # Routing consumes 512 B; leave 256 B for sparse-MLA high-bandwidth-gather semaphores.
            torus_xy_device_params(fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE, l1_small_size=768),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm53"])
@pytest.mark.skipif(not is_blackhole(), reason="GLM DSA (indexer) is Blackhole-only")
@pytest.mark.timeout(0)
def test_glm_prefill_block_indexer_teacher_forced(
    variant, config_only, mesh_device, device_params, weight_cache_path, n_chunks, layer_idx, num_links
):
    topology = per_axis_topology(device_params["fabric_config"])
    run_chunked_block_glm_indexer(
        variant, config_only, mesh_device, weight_cache_path, n_chunks, layer_idx, num_links, topology
    )


def _replay_layer(mesh_device, case, layer, slot, width, chunk, tokens):
    writes, streams = [], defaultdict(list)
    sequence = [PrefillChunk(slot, start, start + chunk) for start in range(0, tokens, chunk)]

    def on_write(index, lane, item):
        # The next packed lane can overwrite this same user's recurrent state.
        assert index == layer and item == sequence[len(writes)] and item == batch[lane]
        writes.append(item)
        for key, value in case.read_write(item).items():
            streams[f"{item.actual_start}/{key}"].append(value)

    for first in range(0, len(sequence), width):
        batch = pad_chunks(sequence[first : first + width], width)
        parts = []
        for item in batch:
            parts.append(
                ttnn.zeros_like(parts[0]) if item.is_empty else rows_to_mesh(mesh_device, case.rows(item), case.sp_axis)
            )
        hidden = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        del parts
        args, kwargs = case.inputs(batch, on_write if case.read_write else None)
        result = case.forward(hidden, *args, **kwargs)
        del hidden
        for key, value in case.read_output(result, batch).items():
            streams[key].append(value)
        del result, args, kwargs
    ttnn.synchronize_device(mesh_device)
    if case.read_write:
        assert writes == sequence
    if case.read_cache:
        for key, value in case.read_cache().items():
            streams[key].append(value)

    return {k: parts[0] if len(parts) == 1 else torch.cat(parts) for k, parts in streams.items()}


def _check_streams(layer, label, streams, reference, limits):
    assert streams and streams.keys() == reference.keys() == limits.keys()
    failures = []
    for name, bar in limits.items():
        want = reference[name]
        got = streams[name]
        assert want.shape == got.shape, (name, want.shape, got.shape)
        if isinstance(bar, StreamBar):
            measured = measure_accuracy(want, got, name=name, pcc_threshold=bar.pcc, nrmse_threshold=bar.nrmse)
            logger.info("L{} F{} {} PCC {:.7f} NRMSE {:.7f}", layer, label, name, measured.pcc, measured.nrmse)
            failures.extend(measured.failures)
        elif bar is None:
            try:
                assert_equal(want, got, name=name)
            except AssertionError as error:
                failures.append(str(error))
        else:
            metric, minimum = bar
            score = metric(got, want)
            logger.info("L{} F{} {} {:.7f}", layer, label, name, score)
            if not score >= minimum:
                failures.append(f"{name} {score:.7f} < {minimum}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    "mesh_device,device_params,build,layer,width",
    [param for name in TWO_STAGE_MODELS for param in get_case(name).reference_cases()],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 layer replay")
def test_layer_vs_trace(mesh_device, device_params, request, build, layer, width):
    """Teacher-force three chunks. The block retains its own cache across all forwards."""
    chunk = 2560
    tokens = 3 * chunk
    with build(mesh_device, device_params, request, layer, width, tokens) as case:
        result = _replay_layer(mesh_device, case, layer, case.slot, width, chunk, tokens)
        _check_streams(layer, width, result, case.reference, case.limits)
        if width > 1:
            # A checkpoint tolerance can hide a packing error. Reuse the same resident weights at F1.
            control, bar = case.serial_control
            assert control != case.slot
            serial = _replay_layer(mesh_device, case, layer, control, 1, chunk, tokens)
            _check_streams(layer, f"{width} vs F1", result, serial, dict.fromkeys(serial, bar))
            if case.read_write:
                last = PrefillChunk(case.slot, tokens - chunk, tokens)
                for key, value in case.read_write(last).items():
                    assert_equal(result[f"{last.actual_start}/{key}"], value, name=f"untouched {key}")
