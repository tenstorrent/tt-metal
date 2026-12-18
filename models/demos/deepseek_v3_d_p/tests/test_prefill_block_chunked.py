# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Chunked block checks for Mistral Small 4 and the GLM-5.3 indexer.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from loguru import logger
from safetensors import safe_open

import ttnn
from models.common.utility_functions import is_blackhole, profiler
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import MistralSmall4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    moe_fabric_payload,
    torus_xy_device_params,
)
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
    gather_cache_natural,
    gather_cache_tp0,
    interleave_pe,
    read_sharded_rows,
    unrotate_cache_layer,
)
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


@dataclass(frozen=True)
class ChunkedThresholds:
    # Pinned from the 8x4 calibration run (all stages observed >= 0.9997 across 1..11 chunks).
    output: float = 0.99
    kv_nope: float = 0.99
    kv_pe: float = 0.99


THRESHOLDS = ChunkedThresholds()


def _chunked_tensor_dir(trace_dir: Path, subdir: str, layer: int, key: str) -> Path:
    return trace_dir / "decoder_io" / key if subdir == "hidden_states" else trace_dir / "kv_cache" / f"layer_{layer}"


def _chunked_has_key(trace_dir: Path, subdir: str, layer: int, key: str) -> bool:
    shards = sorted(_chunked_tensor_dir(trace_dir, subdir, layer, key).glob("rows_*.safetensors"))
    if not shards:
        return False
    with safe_open(shards[0], framework="pt") as f:
        return key in f.keys()


def _load_trace_tensor(trace_dir: Path, layout: str, subdir: str, layer: int, key: str, total_len: int):
    """Load `key` for `layer`, sliced to [:total_len]. "single_file" packs a layer's tensors into one
    safetensors file; "chunked_group_a_v1" gives each a shard directory, with hidden_states/ as decoder_io/."""
    if layout == "chunked_group_a_v1":
        return read_sharded_rows(_chunked_tensor_dir(trace_dir, subdir, layer, key), key, 0, total_len)
    path = trace_dir / subdir / f"layer_{layer}.safetensors"
    with safe_open(path, framework="pt") as f:
        return f.get_tensor(key)[:total_len].to(torch.float32)


def _single_file_has_key(trace_dir: Path, subdir: str, layer: int, key: str) -> bool:
    with safe_open(trace_dir / subdir / f"layer_{layer}.safetensors", framework="pt") as f:
        return key in f.keys()


def _load_optional(trace_dir: Path, layout: str, subdir: str, layer: int, key: str, total_len: int):
    """None if the capture never recorded this MLA intermediate (e.g. the Mistral single_file golden
    stores only decoder_output and kv_post_transform)."""
    has_key = _chunked_has_key if layout == "chunked_group_a_v1" else _single_file_has_key
    if not has_key(trace_dir, subdir, layer, key):
        logger.warning(f"golden lacks {key} -- skipping its comparison(s)")
        return None
    return _load_trace_tensor(trace_dir, layout, subdir, layer, key, total_len)


def _pcc(label: str, ref: torch.Tensor, dev: torch.Tensor, thr: float) -> float:
    _, pcc = comp_pcc(ref.float(), dev.float())
    logger.info(f"  {label} PCC: {pcc:.6f} (threshold {thr})")
    assert pcc > thr, f"{label} PCC {pcc:.6f} below threshold {thr}"
    return pcc


def _pcc_pe(label: str, ref_pe: torch.Tensor, dev_pe: torch.Tensor, thr: float) -> float:
    """Compare a RoPE (pe) slice, trying both bases (the golden trace stores HF half-split, the
    device uses Meta interleave). Logs both and asserts on the better one."""
    _, direct = comp_pcc(ref_pe.float(), dev_pe.float())
    _, interleaved = comp_pcc(interleave_pe(ref_pe).float(), dev_pe.float())
    best = max(direct, interleaved)
    basis = "interleaved" if interleaved >= direct else "direct"
    logger.info(f"  {label} PCC: direct={direct:.6f} interleaved={interleaved:.6f} -> {best:.6f} [{basis}]")
    if direct <= thr:
        logger.warning(f"  {label} direct PCC {direct:.6f} below threshold {thr}")
    if interleaved <= thr:
        logger.warning(f"  {label} interleaved PCC {interleaved:.6f} below threshold {thr}")
    assert best > thr, f"{label} PCC {best:.6f} below threshold {thr}"
    return best


def _pcc_opt(fn, label: str, ref, dev: torch.Tensor, thr: float):
    """Run `fn` (_pcc or _pcc_pe) unless the golden lacks this stream."""
    return None if ref is None else fn(label, ref, dev, thr)


def _log_kvpe_position_breakdown(golden: torch.Tensor, dev: torch.Tensor, kv_lora: int, sp: int) -> None:
    """Per-band PCC over the KVPE cache. A single PCC over the whole tensor cannot say WHERE the error
    is, and the two failure shapes need different fixes: a uniform miss is precision/convention, a
    localised one is a boundary (last partial chunk, padding tail, final tile). The non-chunked test
    gates the equivalent block behind KVPE_POSITION_BREAKDOWN=1; here it runs on every accuracy run,
    so the bands are in the log whenever a PCC assert above fires. Diagnostic only -- asserts nothing."""
    ref_pe = interleave_pe(golden[:, kv_lora:].float())
    dev_pe = dev[:, kv_lora:].float()
    ref_kv = golden[:, :kv_lora].float()
    dev_kv = dev[:, :kv_lora].float()
    seq = ref_pe.shape[0]
    per_chip = seq // sp
    logger.info(f"KVPE position breakdown: seq={seq} sp={sp} per_chip={per_chip} tile=32")
    logger.info(f"{'band':>16} {'PE PCC':>10} {'KV PCC':>10} {'|ref|max':>10} {'|dev|max':>10}")
    bands = [(i * per_chip, (i + 1) * per_chip, f"chip{i} {i*per_chip}-{(i+1)*per_chip}") for i in range(sp)]
    last = seq - per_chip
    bands += [
        (last + k, min(last + k + 64, seq), f"  tail {last+k}-{min(last+k+64, seq)}") for k in range(0, per_chip, 128)
    ]
    chip_pe_pcc = []
    for idx, (lo, hi, label) in enumerate(bands):
        if hi <= lo:
            continue
        p = comp_pcc(ref_pe[lo:hi], dev_pe[lo:hi], 0.0)[1]
        k = comp_pcc(ref_kv[lo:hi], dev_kv[lo:hi], 0.0)[1]
        if idx < sp:  # the per-chip bands come first; the tail bands overlap the last one
            chip_pe_pcc.append((float(p), idx))
        logger.info(
            f"{label:>16} {float(p):>10.6f} {float(k):>10.6f} "
            f"{ref_pe[lo:hi].abs().max():>10.3f} {dev_pe[lo:hi].abs().max():>10.3f}"
        )
    worst = min(chip_pe_pcc)[1]
    logger.info(f"KVPE worst SP band: chip{worst} (rows {worst*per_chip}-{(worst+1)*per_chip})")


def _gather_kv(tt: ttnn.Tensor, mesh_device) -> torch.Tensor:
    """SP-sharded (dim 2), TP-replicated KV intermediate -> natural [chunk, D] block-cyclic order."""
    full = ttnn.to_torch(
        tt,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape),
    ).to(torch.float32)
    return full[:, :1][0, 0]  # TP replica 0 -> [chunk_size_global, D]


def run_chunked_block(
    variant,
    config,
    mesh_device,
    weight_cache_path,
    n_chunks,
    layer_idx,
    gate_fallback_mode,
    num_links,
    topology,
    kv_reduction_reference=None,
    determinism_check=False,
    num_iterations=1,
    tp_shard_kv=False,
):
    is_dense = layer_idx < variant.model_config.NUM_DENSE_LAYERS
    if weight_cache_path is None:
        pytest.skip(f"pretrained weights unavailable (set {variant.ttnn_cache_env} + {variant.env_var})")
    trace_dir = _resolve_trace_dir(variant)
    if not trace_dir.exists():
        pytest.skip(f"golden trace not found: {trace_dir}")
    layout = variant.prefill_trace_layout

    profiler.clear()
    profiler.start("total_test_time")

    sp_axis, tp_axis = 0, 1
    mesh_shape = list(mesh_device.shape)
    sp = mesh_shape[sp_axis]
    tp = mesh_shape[tp_axis]
    assert (sp, tp) == (8, 4), f"this test targets mesh-8x4, got {mesh_shape}"

    chunk_local = CHUNK // sp  # 640
    total_len = n_chunks * CHUNK
    assert total_len <= SEQ_CACHE, f"{n_chunks} chunks ({total_len}) exceed cache {SEQ_CACHE}"

    emb_dim = config.hidden_size
    kvpe_dim = config.qk_rope_head_dim + config.kv_lora_rank  # 576
    kv_lora = config.kv_lora_rank  # 512
    config.max_seq_len = SEQ_CACHE

    logger.info(
        f"chunked block: layer={layer_idx} ({'dense' if is_dense else 'moe'}) mesh={mesh_shape} "
        f"n_chunks={n_chunks} total_len={total_len} cache={SEQ_CACHE} chunk={CHUNK}"
    )

    # --- Golden trace: layer L input is layer L-1 decoder output; references for layer L. ---
    profiler.start("trace_loading")
    input_hidden = _load_trace_tensor(
        trace_dir, layout, "hidden_states", layer_idx - 1, f"decoder_output_layer_{layer_idx - 1}", total_len
    )
    ref_out = _load_trace_tensor(
        trace_dir, layout, "hidden_states", layer_idx, f"decoder_output_layer_{layer_idx}", total_len
    )
    ref_post_attn_norm = _load_optional(
        trace_dir, layout, "hidden_states", layer_idx, f"post_attn_norm_layer_{layer_idx}", total_len
    )
    ref_post_mla_residual = _load_optional(
        trace_dir, layout, "hidden_states", layer_idx, f"post_mla_residual_layer_{layer_idx}", total_len
    )
    g_compressed = _load_optional(
        trace_dir, layout, "kv_cache", layer_idx, f"compressed_kv_layer_{layer_idx}", total_len
    )
    g_nope = _load_optional(trace_dir, layout, "kv_cache", layer_idx, f"kv_latent_normed_layer_{layer_idx}", total_len)
    g_rope = _load_optional(trace_dir, layout, "kv_cache", layer_idx, f"kv_kpe_roped_layer_{layer_idx}", total_len)
    g_post = _load_trace_tensor(
        trace_dir, layout, "kv_cache", layer_idx, f"kv_post_transform_layer_{layer_idx}", total_len
    )
    profiler.end("trace_loading")
    logger.info(f"loaded trace: input {tuple(input_hidden.shape)}, ref_out {tuple(ref_out.shape)}")

    # --- Weights from the prebuilt TTNN cache (empty state_dict when complete). ---
    effective_cache_path = weight_cache_path / f"{sp}x{tp}"
    init_checker(effective_cache_path)
    experts_per_chip = variant.model_config.NUM_ROUTED_EXPERTS // (sp * tp)
    assert TtPrefillBlock.check_cache_complete(
        effective_cache_path, layer_idx, is_dense=is_dense, experts_per_chip=experts_per_chip
    ), f"TTNN cache incomplete for layer {layer_idx} at {effective_cache_path}"

    block_kwargs = dict(
        mesh_device=mesh_device,
        config=config,
        model_cfg=variant.model_config,
        state_dict={},
        layer_idx=layer_idx,
        seq_len=CHUNK,  # per-chunk size -> MoE/FFN dispatch buffers
        max_seq_len=SEQ_CACHE,  # KV ring buffer = full cache
        dispatch_buffer_capacity_factor=8,
        num_links=num_links,
        topology=topology,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        weight_cache_path=effective_cache_path,
        is_chunked=True,
        slot_num=1,
        layer_num=1,
        tp_shard_kv=tp_shard_kv or None,
    )
    if gate_fallback_mode is not None:
        block_kwargs["gate_fallback_mode"] = gate_fallback_mode

    profiler.start("tt_block_creation")
    block = TtPrefillBlock(**block_kwargs, moe_impl="ttmoe")  # (TtMoe: tt/moe_impl.py)
    ttnn.synchronize_device(mesh_device)
    profiler.end("tt_block_creation")

    rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    indexed_rope = rope_setup.get_rope_tensors_indexed(cache_seq_len_global=SEQ_CACHE, chunk_size_global=CHUNK)

    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BFP8_TILE,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=SEQ_CACHE,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=1,
        tp_axis=tp_axis if tp_shard_kv else None,
    )

    hidden_shard_dims = [None, None]
    hidden_shard_dims[sp_axis] = -2
    hidden_shard_dims[tp_axis] = -1
    out_concat_dims = [None, None]
    out_concat_dims[sp_axis] = -2
    out_concat_dims[tp_axis] = -1

    # natural-order accumulators
    out_accum = torch.zeros(total_len, emb_dim, dtype=torch.float32)
    hidden_accum = {
        "post_attn_norm": torch.zeros(total_len, emb_dim, dtype=torch.float32),
        "post_mla_residual": torch.zeros(total_len, emb_dim, dtype=torch.float32),
    }
    kv_accum = {
        "tt_kv": torch.zeros(total_len, kvpe_dim, dtype=torch.float32),
        "tt_kv_nope": torch.zeros(total_len, kv_lora, dtype=torch.float32),
        "tt_kv_rope": torch.zeros(total_len, kvpe_dim - kv_lora, dtype=torch.float32),
        "tt_kvpe": torch.zeros(total_len, kvpe_dim, dtype=torch.float32),
    }

    mesh_device.enable_program_cache()

    assert not determinism_check or num_iterations >= 2, "determinism_check needs num_iterations >= 2"
    passes = num_iterations
    log_every = 100 if passes > 100 else 1
    baseline, repeat_failures = None, []

    for it in range(passes):
        profiler.start("tt_forward")
        for c in range(n_chunks):
            kv_actual = c * CHUNK  # chunk-aligned -> rotation degenerates, no pad masking needed
            valid_end = kv_actual + CHUNK  # full chunk (all positions real)
            positions = rotated_chip_positions(kv_actual, sp, chunk_local)
            flat = torch.tensor([positions[ch][r] for ch in range(sp) for r in range(chunk_local)], dtype=torch.long)
            assert flat.min() >= kv_actual and flat.max() < kv_actual + CHUNK, "unexpected rotation for aligned chunk"

            chunk_in = input_hidden[flat].reshape(1, 1, CHUNK, emb_dim)
            tt_h = ttnn.from_torch(
                chunk_in,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_shape), dims=hidden_shard_dims),
            )

            tt_out, kvi = block.forward(
                tt_h,
                indexed_rope,
                tt_kvpe_cache,
                cache_layer_idx=0,
                actual_start=kv_actual,
                actual_end=valid_end,
                cache_user_id=0,
                return_kv_intermediates=True,
            )

            if kv_reduction_reference is not None:
                # Compare the model's debug concat with the original unsplit reduction,
                # before RMSNorm/RoPE, including shape and exact BF16 values.
                assert len(kv_reduction_reference) == 1
                torch.testing.assert_close(
                    _gather_kv(kvi["tt_kv"], mesh_device), kv_reduction_reference.pop(), rtol=0, atol=0
                )

            out_flat = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    mesh_device, dims=out_concat_dims, mesh_shape=mesh_device.shape
                ),
            ).to(torch.float32)[0, 0]
            out_accum[flat] = out_flat

            for name in kv_accum:
                kv_accum[name][flat] = _gather_kv(kvi[name], mesh_device)

            # hidden intermediates: SP-sharded seq + TP-sharded hidden (same layout as the output).
            for name in hidden_accum:
                hidden_accum[name][flat] = ttnn.to_torch(
                    kvi[name],
                    mesh_composer=ttnn.ConcatMesh2dToTensor(
                        mesh_device, dims=out_concat_dims, mesh_shape=mesh_device.shape
                    ),
                ).to(torch.float32)[0, 0]

            ttnn.synchronize_device(mesh_device)
            if it == 0:
                logger.info(f"  chunk {c} done (kv_actual={kv_actual})")
        profiler.end("tt_forward")

        if it % log_every == 0 or it == passes - 1:
            logger.info(f"  pass {it + 1}/{passes} done")

        if not determinism_check:
            continue
        if it == 0:
            for nm, t in (("output", out_accum), ("kvpe", kv_accum["tt_kvpe"])):
                # both accumulators start as zeros, so an all-zero gather would compare bit-identical
                # to itself on every pass and report determinism it never measured
                assert torch.isfinite(t).all() and t.any(), f"iter 0 {nm} is degenerate; bit-identity is vacuous"
            baseline = (out_accum.clone(), kv_accum["tt_kvpe"].clone())
        else:
            for name, base, cur in (
                ("output", baseline[0], out_accum),
                ("kvpe", baseline[1], kv_accum["tt_kvpe"]),
            ):
                if not torch.equal(base, cur):
                    repeat_failures.append(
                        f"iter {it} {name}: {int((base != cur).sum())} elements differ, "
                        f"PCC {comp_pcc(base, cur)[1]:.6f}"
                    )
        if len(repeat_failures) >= 10:
            break  # a 2000-pass run diverging every pass would otherwise stall in comp_pcc

    if repeat_failures:
        pytest.fail("determinism (baseline=iter0) failed: " + "; ".join(repeat_failures))

    # --- PCC comparisons over [:total_len] ---
    profiler.start("pcc_validation")
    logger.info("Comparing KV intermediates vs golden trace:")
    g_comp_nope = None if g_compressed is None else g_compressed[:, :kv_lora]
    g_comp_pe = None if g_compressed is None else g_compressed[:, kv_lora:]
    _pcc_opt(_pcc, "compressed_kv[nope]", g_comp_nope, kv_accum["tt_kv"][:, :kv_lora], THRESHOLDS.kv_nope)
    _pcc_opt(_pcc_pe, "compressed_kv[pe]", g_comp_pe, kv_accum["tt_kv"][:, kv_lora:], THRESHOLDS.kv_pe)
    _pcc_opt(_pcc, "kv_latent_normed", g_nope, kv_accum["tt_kv_nope"], THRESHOLDS.kv_nope)
    _pcc_opt(_pcc_pe, "kv_kpe_roped", g_rope, kv_accum["tt_kv_rope"], THRESHOLDS.kv_pe)
    _pcc("kv_post_transform[nope]", g_post[:, :kv_lora], kv_accum["tt_kvpe"][:, :kv_lora], THRESHOLDS.kv_nope)
    _pcc_pe("kv_post_transform[pe]", g_post[:, kv_lora:], kv_accum["tt_kvpe"][:, kv_lora:], THRESHOLDS.kv_pe)

    _log_kvpe_position_breakdown(g_post, kv_accum["tt_kvpe"], kv_lora, sp)

    logger.info("Comparing hidden intermediates vs golden trace:")
    _pcc_opt(_pcc, "post_attn_norm", ref_post_attn_norm, hidden_accum["post_attn_norm"], THRESHOLDS.output)
    _pcc_opt(_pcc, "post_mla_residual", ref_post_mla_residual, hidden_accum["post_mla_residual"], THRESHOLDS.output)

    logger.info("Comparing layer output vs golden decoder_output:")
    _pcc("layer_output", ref_out, out_accum, THRESHOLDS.output)

    # --- Independent sanity check: un-rotate the final device cache and compare to kv_post_transform. ---
    cache_sr, stripes = gather_cache_natural(tt_kvpe_cache.storage, mesh_device, tp_shard_kv)
    p = blockcyclic_positions(stripes, CHUNK, SEQ_CACHE)
    nat = torch.empty(SEQ_CACHE, kvpe_dim, dtype=torch.float32)
    nat[p] = cache_sr[0]
    dev_cache = nat[:total_len]
    logger.info("Device cache sanity vs kv_post_transform:")
    _pcc("cache[nope]", g_post[:, :kv_lora], dev_cache[:, :kv_lora], THRESHOLDS.kv_nope)
    _pcc_pe("cache[pe]", g_post[:, kv_lora:], dev_cache[:, kv_lora:], THRESHOLDS.kv_pe)
    profiler.end("pcc_validation")

    profiler.end("total_test_time")
    logger.success(f"Chunked prefill block test passed (n_chunks={n_chunks}, total_len={total_len})")
    for key in profiler.times:
        logger.info(f"  {key}: {profiler.get(key) * 1000:.2f} ms")


# ---------------------------------------------------------------------------
# Mistral Small 4 chunked block test
# ---------------------------------------------------------------------------
# All 36 layers are MoE (first_k_dense_replace = 0), so there is no dense row.
# GPT_DEVICE rather than DEVICE_FP32: moe_grouped_topk.cpp accepts only sigmoid and
# sqrtsoftplus; Mistral's softmax -> top-4 -> renormalize router cannot be expressed by
# sigmoid affinity, and DEVICE_FP32 would silently apply the wrong routing weights.
@pytest.mark.parametrize("n_chunks", [11], ids=["chunks11"])
@pytest.mark.parametrize(
    "layer_idx, gate_fallback_mode",
    [(1, GateComputeMode.GPT_DEVICE)],
    ids=["moe-gate_gpt"],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            fabric2d_device_params(fabric_payload_size=moe_fabric_payload(MistralSmall4Config)),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="fabric2d-mesh-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 targets the Blackhole galaxy")
@pytest.mark.timeout(1800)
def test_mistral4_prefill_block_chunked(
    variant,
    config_only,
    mesh_device,
    device_params,
    weight_cache_path,
    n_chunks,
    layer_idx,
    gate_fallback_mode,
    num_links,
):
    topology = per_axis_topology(device_params["fabric_config"])
    run_chunked_block(
        variant,
        config_only,
        mesh_device,
        weight_cache_path,
        n_chunks,
        layer_idx,
        gate_fallback_mode,
        num_links,
        topology,
    )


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
    kvpe_dim = config.qk_rope_head_dim + config.kv_lora_rank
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
            torus_xy_device_params(fabric_payload_size=moe_fabric_payload(GLM53Config), l1_small_size=768),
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
