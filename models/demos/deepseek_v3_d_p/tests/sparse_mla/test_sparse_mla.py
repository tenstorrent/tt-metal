# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MLA / DSA tests for GLM-5.3 and Kimi-K3.1.

These compare against a CPU reference cached under ``variant.mla_ref_cache_env``. GLM-5.3 can reuse a GLM-5.2
cache (CI points GLM53_MLA_REF_CACHE at it): the two are architecturally identical, these runs use random
weights, and cache file names don't carry the variant.

Dense MLA coverage lives in test_mla.py. This file keeps the sparse reference
path separate while reusing the same TT execution helper and the production mesh
/ fabric axes from the dense MLA tests.
"""

import os
from functools import partial

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import IndexerCacheDtype, IndexerPrecision
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    model_fabric_payload,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection, measure_index_keys
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import KVPE_MIN_TOKENS_PER_CHIP, detect_num_devices
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import (
    build_weights,
    cpu_ref_cache_dir,
    make_hidden,
    run_cpu_reference,
    run_cpu_reference_chunked,
    run_cpu_reference_ragged,
)
from models.demos.deepseek_v3_d_p.tests.test_mla import run_mla_inference
from models.demos.deepseek_v3_d_p.tt.mla import mla as mla_module
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import num_full_indexer_layers, rotate_index_keys
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, interleaved_to_halfsplit_perm
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions, rotated_chip_positions
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCacheFormat,
    init_kvpe_cache,
    init_mla_kv_cache,
    striped_cache_to_host,
)
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc

SPARSE_OUTPUT_PCC = 0.98
SPARSE_KVPE_PCC = 0.99
# Indexer key cache is stored bf8 on device vs the bf16 CPU reference, so it carries block-float
# quantization noise. Measured ~0.99991 on 2x4 BH (chunked + rotated), tracking the
# bf16 KVPE cache; 0.999 keeps ample bf8 headroom while still catching a real write regression.
SPARSE_INDEX_PCC = 0.999
# glm_5_3: GLM's DSA MLA with a multi-layer index-cache slab.
# kimi_k3_1: K3's gated NoPE MLA (96 heads) + a NoPE lightning indexer; its main KVPE cache is scaled FP8.
SPARSE_VARIANTS = ["glm_5_3", "kimi_k3_1"]
# Main KVPE cache format per variant; the other format runs at the real-pruning sequence only.
SPARSE_MAIN_KV_FORMAT = {
    "glm_5_3": MlaKvCacheFormat.BF16_RM,
    "kimi_k3_1": MlaKvCacheFormat.SCALED_FP8,
}
# Single-slot index caches (no multi-layer slab like GLM's) need >= KVPE_MIN_TOKENS_PER_CHIP rows per chip, so
# where seq 256 is too short they take the shortest of these inert-top-k (sparse == dense) lengths that fits.
SPARSE_INERT_FALLBACK_SEQS = (1024, 2048)
SINGLE_SLOT_INDEX_VARIANTS = ("kimi_k3_1",)


def _single_slot_seq_ok(seq_len, mesh):
    return _seq_ok_for_mesh(seq_len, mesh) and seq_len // (mesh[0] * mesh[1]) >= KVPE_MIN_TOKENS_PER_CHIP


def _collect_kvpe_cache(cache, mesh_device, sp_axis=0):
    # The sparse path always dedups: stripe order sp_coord*tp + tp_coord on either SP axis.
    flat = cache.unpack_host(striped_cache_to_host(cache.storage, mesh_device, sp_axis))  # [slots, seq_len_cache, kvpe]
    return flat.unsqueeze(1)


# ---------------------------------------------------------------------------
# TEST MATRIX — single source of truth (see _sparse_cases for how it expands)
# ---------------------------------------------------------------------------
# Box-adaptive candidate meshes (sp, tp), keyed by physical device count. Each box lists ONLY shapes
# that fit it, so off-box shapes are never generated (no "needs N devices" skips). Shapes must be
# TP>=2 (the dense 128-head epilogue overflows L1 at TP=1). Every variant runs every listed mesh.
# Coverage rationale:
#   QuietBox (4):  (1,4) TorusX and (2,2) Fabric2D.
#   LoudBox  (8):  (2,4) TP=4 and (4,2) TP=2 — every variant at both TP.
#   Galaxy   (32): (8,4) production TP=4 only.
# Mesh shape is NOT correctness-invariant, so accuracy sweeps the whole box set; chunked pins to each
# variant's anchor (highest supported TP) — see _sparse_cases(anchor_only=True). SP-on-axis-0 determinism is in
# test_sparse_mla_determinism.py, at production shapes; test_sparse_mla_4x4_stage keeps its own.
SPARSE_MESH_BY_DEVICES = {
    4: [(2, 2), (1, 4)],
    8: [(2, 4), (4, 2)],
    32: [(8, 4)],
}

# seq_len is a sparsity-regime axis (not a code path): accuracy keeps one inert-top-k point (256,
# where sparse == dense) and one real-pruning point (5120). chunked uses the single
# prod-closest length (5120). 2048 dropped (also inert, redundant with 256).
SPARSE_SEQS_ACCURACY = [256, 5120]
SPARSE_SEQS_ANCHOR = [5120]


def _sparse_meshes():
    """Current box's supported (sp, tp) meshes, or None for an unsupported device count."""
    return SPARSE_MESH_BY_DEVICES.get(detect_num_devices())


def _worker_l1_size():
    return ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE if is_blackhole() else WH_WORKER_L1_SIZE


def _device_params_for_mesh(mesh, variant_name=None):
    """Assign one fabric to each existing mesh; topology is not a separate test axis."""
    params = {"worker_l1_size": _worker_l1_size(), "fabric_payload_size": model_fabric_payload(variant_name)}
    if mesh == (1, 4):
        return torus_x_device_params(**params)
    if mesh == (8, 4):
        return torus_xy_device_params(**params)
    return fabric2d_device_params(**params)


def _seq_ok_for_mesh(seq_len, mesh):
    # kvpe ND-shard cache needs >= KVPE_MIN_TOKENS_PER_CHIP tokens per SP shard.
    return seq_len // mesh[0] >= KVPE_MIN_TOKENS_PER_CHIP


def _anchor_mesh(meshes):
    """Production-closest mesh: the highest-TP mesh among the box's meshes."""
    return max(meshes, key=lambda m: m[1])


def _sparse_cases(seqs, anchor_only, variants=None):
    """Generate (variant, mesh, seq_len, device_params) for the current box — only valid combos, so the
    collected matrix equals the run matrix (validity is enforced here, not via runtime skips)."""
    variants = SPARSE_VARIANTS if variants is None else variants
    meshes = _sparse_meshes()
    if meshes is None:
        num_devices = detect_num_devices()
        return [
            pytest.param(
                SPARSE_VARIANTS[0],
                (2, 2),
                seqs[-1],
                fabric2d_device_params(worker_l1_size=_worker_l1_size()),
                marks=pytest.mark.skip(reason=f"unsupported device count {num_devices}"),
                id="unsupported-fabric2d",
            )
        ]
    chosen = [_anchor_mesh(meshes)] if (anchor_only and meshes) else meshes
    cases = []
    for mesh in chosen:
        for seq_len in seqs:
            if not _seq_ok_for_mesh(seq_len, mesh):
                continue
            for variant_name in variants:
                topology_mark = pytest.mark.requires_mesh_topology(
                    mesh_shape=mesh, topology="ring" if mesh == (1, 4) else f"mesh-{mesh[0]}x{mesh[1]}"
                )
                cases.append(
                    pytest.param(
                        variant_name,
                        mesh,
                        seq_len,
                        _device_params_for_mesh(mesh, variant_name),
                        marks=topology_mark,
                        id=f"{variant_name}-shape-{mesh[0]}x{mesh[1]}-seq{seq_len}",
                    )
                )
    return cases


def _single_slot_seq_for_mesh(candidates, mesh):
    """The first candidate sequence that is valid for a single-slot index cache on this mesh, or None."""
    return next((seq for seq in candidates if _single_slot_seq_ok(seq, mesh)), None)


def _inert_fallback_cases():
    """Single-slot index-cache variants get the shortest valid inert-top-k point on meshes where seq 256 is invalid."""
    cases = []
    for mesh in _sparse_meshes() or []:
        if _single_slot_seq_ok(SPARSE_SEQS_ACCURACY[0], mesh):
            continue
        seq = _single_slot_seq_for_mesh(SPARSE_INERT_FALLBACK_SEQS, mesh)
        assert seq is not None, f"no single-slot inert-top-k sequence fits mesh {mesh}"
        variants = list(SINGLE_SLOT_INDEX_VARIANTS)
        cases += [c for c in _sparse_cases([seq], anchor_only=False, variants=variants) if c.values[1] == mesh]
    return cases


def _sparse_accuracy_cases():
    """Main KV format at both sparsity regimes, the other format at the pruning one only."""
    cases = []
    for case in _sparse_cases(SPARSE_SEQS_ACCURACY, anchor_only=False) + _inert_fallback_cases():
        variant, mesh, seq_len, device_params = case.values
        if variant in SINGLE_SLOT_INDEX_VARIANTS and not _single_slot_seq_ok(seq_len, mesh):
            continue  # replaced by the SPARSE_INERT_FALLBACK_SEQS case
        main = SPARSE_MAIN_KV_FORMAT[variant]
        other = MlaKvCacheFormat.SCALED_FP8 if main == MlaKvCacheFormat.BF16_RM else MlaKvCacheFormat.BF16_RM
        formats = [main, other] if seq_len == SPARSE_SEQS_ANCHOR[0] else [main]
        for cache_format in formats:
            cases.append(
                pytest.param(
                    variant,
                    mesh,
                    seq_len,
                    device_params,
                    cache_format,
                    marks=case.marks,
                    id=f"{case.id}-kv_{cache_format.value}",
                )
            )
    return cases


SPARSE_ACCURACY_CASES = _sparse_accuracy_cases()
SPARSE_ANCHOR_CASES = _sparse_cases(SPARSE_SEQS_ANCHOR, anchor_only=True)


def _only(cases, *variants):
    return [c for c in cases if c.values[0] in variants]


# Multi-chunk coverage on every mesh: the TP=2 early-Q path differs from TP=4.
SPARSE_CHUNKED_CASES = _sparse_cases(SPARSE_SEQS_ANCHOR, anchor_only=False)


def _init_index_kv_cache(
    config, mesh_device, seq_len, mesh_shape, sp_axis, slot_num=1, tp_axis=1, dtype=ttnn.bfloat8_b
):
    """Block-cyclic indexer key cache, allocated OUTSIDE ttMLA (mirrors tt_kvpe_cache) and passed into
    ttMLA.forward(index_kv_cache=...) every call.

    Layer-slot count mirrors the serving adapter (glm_5_3.py allocate_kv_cache): the indexer strides the
    folded user-major cache by num_full_indexer_layers (only ``full`` layers own an index slot), so the
    cache must carry that many layer slots for update_padded_kv_cache's cache_batch % num_layers check to
    hold. Falls back to 1 when the config has no ``indexer_types`` (every layer full,
    single-layer standalone MLA -> stride 1)."""
    return init_kvpe_cache(
        kvpe_cache_head_dim=getattr(config, "index_head_dim", 128),
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_full_indexer_layers(config) or 1,
        num_users=slot_num,
        dtype=dtype,
        tp_axis=tp_axis,  # KV dedup: stripe over TP as well as SP -- the only sparse layout
    )


def _cache_natural(tt_cache, mesh_device, chunk_size_global, batch_slot=0, sp_axis=0):
    """Read a block-cyclic KV/index cache back to a natural-order [S, D] tensor.

    The sparse path always dedups, so every tp-coord holds a DIFFERENT 1/tp slice rather than a replica.
    striped_cache_to_host returns them in stripe order (sp_coord*tp + tp_coord, the order
    update_padded_kv_cache(tp_axis=) writes and the full-mesh gather reconstructs) on either SP axis.
    blockcyclic_positions is generic in the stripe count, so the un-rotation is the same call with sp*tp.
    """
    n0, n1 = mesh_device.shape[0], mesh_device.shape[1]
    flat = striped_cache_to_host(tt_cache, mesh_device, sp_axis)[batch_slot].to(torch.bfloat16)
    p = blockcyclic_positions(n0 * n1, chunk_size_global, flat.shape[0])
    nat = torch.empty(flat.shape[0], flat.shape[-1], dtype=torch.bfloat16)
    nat[p] = flat
    return nat


def _collect_index_cache_natural(tt_index_kv_cache, mesh_device, config, chunk, cache_batch_idx=0, sp_axis=0):
    """Read the block-cyclic indexer key cache back to a natural-order [S, index_head_dim] tensor in the
    CPU reference's RoPE frame, so it can be PCC'd against SparseMLAReference.index_cache.

    Same SP-shard concat + block-cyclic un-rotation as the KVPE cache (blockcyclic_positions). Undo the
    indexer's key-basis rotation (rotate_index_keys) before comparing with the untransformed CPU reference. The device
    stores the RoPE half INTERLEAVED for both variants (the indexed RoPE op is interleaved-only; the DS
    path permutes half-split->interleaved before it). The CPU reference stores it interleaved for GLM
    (index_rope_interleave=True) but HALF-SPLIT for DS, so for DS we reindex the device's RoPE dims back
    to half-split (interleaved_to_halfsplit_perm) before comparing; the non-RoPE dims match directly."""
    nat = _cache_natural(tt_index_kv_cache, mesh_device, chunk, batch_slot=cache_batch_idx, sp_axis=sp_axis)
    # Before the DS RoPE-frame permutation: the rotation was applied while the key was still in the device's
    # interleaved frame.
    nat = rotate_index_keys(config, nat)
    if not getattr(config, "index_rope_interleave", False):  # DS: device interleaved -> reference half-split
        rope_dim = config.qk_rope_head_dim
        perm = interleaved_to_halfsplit_perm(rope_dim)
        nat = nat.clone()
        nat[:, :rope_dim] = nat[:, :rope_dim][:, perm]
    return nat


def run_sparse_mla_accuracy_case(
    variant,
    config,
    mesh_device,
    seq_len,
    topology,
    cache_format,
    ds_layer=None,
    ds_checkpoint=None,
    ds_repo=None,
    sp_axis=0,
):
    """Sparse-MLA accuracy: device output + KVPE cache vs MLACPU sparse reference."""
    # Validity (tp<=cap, seq/sp>=min tokens, off-box shapes) is enforced by _sparse_cases at
    # collection time, so there are no runtime skips here: collected == run.
    logger.info(
        f"[{variant.name}] sparse MLA accuracy start: seq_len={seq_len} "
        f"mesh={tuple(mesh_device.shape)} topology={topology}"
    )
    logger.debug(f"[{variant.name}] sparse MLA accuracy: building TT/CPU weights")
    weights, src_tag = build_weights(variant, config, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo)
    config.max_seq_len = seq_len
    logger.debug(f"[{variant.name}] sparse MLA accuracy: reference source tag={src_tag}")

    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis
    logger.debug(f"[{variant.name}] sparse MLA accuracy: initializing KVPE cache mesh_shape={mesh_shape}")
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        tp_axis=tp_axis,
    )

    logger.info(f"[{variant.name}] sparse MLA accuracy: running TT inference")
    # Sparse has no single-shot path: one chunk, spanning the whole sequence, at offset 0.
    tt_output, hidden_states, _, shard_dims = run_mla_inference(
        config=config,
        weights=weights,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=topology,
        tt_kvpe_cache=tt_kvpe_cache,
        is_chunked=True,
        active_seq_len=seq_len,
        actual_start=0,
    )

    cache_dir = cpu_ref_cache_dir(variant)
    logger.info(f"[{variant.name}] sparse MLA accuracy: running CPU reference")
    # ref_index (the indexer key-cache truth) is dropped: one full-sequence chunk fills a single
    # block-cyclic slab, so chunked/rotated are where that cache is asserted (SPARSE_INDEX_PCC).
    ref_output, ref_kvpe, _ = run_cpu_reference(
        config, weights, hidden_states, seq_len, cache_dir, cache_tag=f"{src_tag}_funcidx"
    )

    logger.debug(f"[{variant.name}] sparse MLA accuracy: collecting TT output shard_dims={shard_dims}")
    tt_output_cpu = ttnn.to_torch(
        tt_output,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape),
    ).to(torch.bfloat16)
    if seq_len > 2048:
        for name, sl in [("rows<2048", slice(0, 2048)), ("rows>=2048", slice(2048, seq_len))]:
            _, m = comp_pcc(ref_output[:, sl], tt_output_cpu[0, :, sl], 0)
            logger.info(f"[{variant.name}] band {name}: {m}")
    _, pcc_message = assert_with_pcc(ref_output.unsqueeze(0), tt_output_cpu, SPARSE_OUTPUT_PCC)
    logger.info(f"[{variant.name}] Output PCC: {pcc_message}")

    logger.debug(f"[{variant.name}] sparse MLA accuracy: collecting KVPE cache")
    tt_kvpe = _collect_kvpe_cache(tt_kvpe_cache, mesh_device, sp_axis)[:1, :1]
    kv = config.kv_lora_rank
    _, kv_pcc = assert_with_pcc(ref_kvpe[..., :kv], tt_kvpe[..., :kv], SPARSE_KVPE_PCC)
    _, pe_pcc = assert_with_pcc(ref_kvpe[..., kv:], tt_kvpe[..., kv:], SPARSE_KVPE_PCC)
    logger.info(f"[{variant.name}] KVPE cache PCC: kv={kv_pcc} pe={pe_pcc}")
    ttnn.synchronize_device(mesh_device)
    logger.info(f"[{variant.name}] sparse MLA accuracy complete")


def run_sparse_mla_determinism_case(
    variant, config, mesh_device, seq_len, n_runs, topology, ds_layer, ds_checkpoint, ds_repo, sp_axis=0
):
    """Run the same sparse MLA case repeatedly and compare outputs."""
    # Mesh is the per-variant anchor and seq fits SP — guaranteed by _sparse_cases (no runtime skips).
    logger.info(
        f"[{variant.name}] sparse MLA determinism start: seq_len={seq_len} "
        f"mesh={tuple(mesh_device.shape)} topology={topology} n_runs={n_runs}"
    )
    logger.debug(f"[{variant.name}] sparse MLA determinism: building TT weights")
    weights, _ = build_weights(variant, config, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo)
    config.max_seq_len = seq_len
    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis

    baseline = None
    for run_idx in range(n_runs):
        logger.info(f"[{variant.name}] sparse MLA determinism run {run_idx + 1}/{n_runs}: running TT inference")
        logger.debug(f"[{variant.name}] sparse MLA determinism run {run_idx + 1}: initializing KVPE cache")
        tt_kvpe_cache = init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.BF16_RM,
            hf_config=config,
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=1,
            tp_axis=tp_axis,
        )
        # Sparse has no single-shot path: one chunk, spanning the whole sequence, at offset 0.
        tt_output, _, _, shard_dims = run_mla_inference(
            config=config,
            weights=dict(weights),
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            is_balanced=False,
            topology=topology,
            tt_kvpe_cache=tt_kvpe_cache,
            is_chunked=True,
            active_seq_len=seq_len,
            actual_start=0,
        )
        logger.debug(f"[{variant.name}] sparse MLA determinism run {run_idx + 1}: collecting TT output")
        current = ttnn.to_torch(
            tt_output,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape),
        ).to(torch.bfloat16)
        ttnn.synchronize_device(mesh_device)

        if baseline is None:
            baseline = current
            logger.debug(f"[{variant.name}] sparse MLA determinism run {run_idx + 1}: stored baseline")
            continue

        logger.debug(f"[{variant.name}] sparse MLA determinism run {run_idx + 1}: comparing with baseline")
        exact = torch.equal(baseline, current)
        _, msg = assert_with_pcc(baseline.float(), current.float(), 0.9999)
        logger.info(f"[{variant.name}] determinism run0 vs run{run_idx}: exact={exact} pcc={msg}")
    logger.info(f"[{variant.name}] sparse MLA determinism complete")


# GLM 8x4, seed 42, 5 x 1024 rows. Key PCC floor, NRMSE ceiling and top-k recall floor.
# Device / CPU storage, FP32 CPU projections. Measured worst PCC / NRMSE over
# both 64-channel halves of each chunk
# and mean recall over 3072 competitive rows. Both BFP8 comparisons support the same limits.
# For BFP4 vs BF16 allow 25% more PCC loss, 12% more NRMSE and 31% more misses.
_GLM_INDEX_THRESHOLDS = {
    (IndexerCacheDtype.BFP8, IndexerCacheDtype.BF16): (0.9998, 0.020, 0.985),  # 0.999924 / 0.012601 / 0.991103
    (IndexerCacheDtype.BFP8, IndexerCacheDtype.BFP8): (0.9998, 0.020, 0.985),  # 0.999907 / 0.013809 / 0.991070
    (IndexerCacheDtype.BFP4, IndexerCacheDtype.BF16): (0.9800, 0.240, 0.930),  # 0.984074 / 0.214178 / 0.946527
    (IndexerCacheDtype.BFP4, IndexerCacheDtype.BFP4): (0.9965, 0.085, 0.970),  # 0.998280 / 0.058629 / 0.982463
}


def _assert_glm_accuracy(ref, output, index, selections, chunk, device_dtype, cpu_dtype):
    pcc, nrmse, recall = _GLM_INDEX_THRESHOLDS[device_dtype, cpu_dtype]
    label = f"GLM indexer device={device_dtype.name} CPU={cpu_dtype.name}"
    _, message = assert_with_pcc(ref.output.unsqueeze(0), output, SPARSE_OUTPUT_PCC)
    logger.info(f"{label} output PCC: {message}")
    failures = []
    for start in range(0, len(index), chunk):
        rows = slice(start, start + chunk)
        result = measure_index_keys(
            ref.index[0, rows],
            index[rows],
            name=f"{label} keys at {start}",
            pcc_threshold=pcc,
            nrmse_threshold=nrmse,
        )
        logger.info(f"{label} keys at {start}: min PCC={result.pcc:.6f}, max NRMSE={result.nrmse:.6f}")
        failures.extend(result.failures)
    assert_index_selection(ref.topk, selections, recall_threshold=recall)
    assert not failures, failures


def run_sparse_mla_chunked_case(
    variant,
    config,
    mesh_device,
    seq_len,
    chunk,
    cache_format,
    ds_layer,
    ds_checkpoint,
    ds_repo,
    ds_input,
    sp_axis=0,
    index_dtype: IndexerCacheDtype = IndexerCacheDtype.BFP8,
    compare_index_precision: bool = False,
):
    """Sparse chunked prefill on nonzero user slot: compare ttMLA against MLACPU sparse chunked truth."""
    # Anchor mesh (TP>=2) and seq/SP validity are guaranteed by _sparse_cases (no runtime skips).
    #
    # CACHE-QUANTIZATION NOTE: the canonical CPU reference keeps KVPE in BF16. The BF16 device case
    # therefore compares like-for-like, while the scaled-FP8 case intentionally measures the complete
    # device quantize/store/gather/reconstruct path against BF16 truth. Any PCC delta between the two
    # formats is expected quantization loss; the cache and final-output checks below keep it distinct from
    # a cache-layout, block-cyclic-remap, or sparse-attention regression.
    seed = 42
    logger.info(
        f"[{variant.name}] sparse MLA chunked start: seq_len={seq_len} chunk={chunk} "
        f"mesh={tuple(mesh_device.shape)} sp_axis={sp_axis} ds_input={bool(ds_input)}"
    )
    logger.debug(f"[{variant.name}] sparse MLA chunked: building TT/CPU weights")
    weights, src_tag = build_weights(
        variant, config, seed=seed, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo
    )
    config.max_seq_len = seq_len

    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis
    num_users, cache_user_id = 2, 1
    logger.debug(f"[{variant.name}] sparse MLA chunked: initializing KVPE cache mesh_shape={mesh_shape}")
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=num_users,
        tp_axis=tp_axis,
    )

    device_dtype = {IndexerCacheDtype.BFP8: ttnn.bfloat8_b, IndexerCacheDtype.BFP4: ttnn.bfloat4_b}[index_dtype]
    tt_index_kv_cache = _init_index_kv_cache(
        config, mesh_device, seq_len, mesh_shape, sp_axis, slot_num=num_users, tp_axis=tp_axis, dtype=device_dtype
    )
    logger.debug(f"[{variant.name}] sparse MLA chunked: constructing TT module and indexed RoPE tensors")
    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        slot_num=num_users,
        layer_num=1,
        sparse_kv_cache_format=cache_format,
    )
    assert (mla_tt._sparse_mla_overlap is not None) == (mesh_shape[sp_axis] > 1), "top-k must overlap the KV gather"
    rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    rope_tensors = rope.get_rope_tensors_indexed(seq_len, chunk)

    hidden = make_hidden(seq_len, config.hidden_size, seed, ds_input)
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2

    assert tt_index_kv_cache.dtype == device_dtype
    outs, selections = [], []
    num_chunks = (seq_len + chunk - 1) // chunk
    for chunk_idx, s in enumerate(range(0, seq_len, chunk)):
        logger.info(f"[{variant.name}] sparse MLA chunked TT chunk {chunk_idx + 1}/{num_chunks}: actual_start={s}")
        tt_x = ttnn.from_torch(
            hidden[:, s : s + chunk].unsqueeze(0),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )
        out = mla_tt.forward(
            tt_x,
            rope_tensors,
            tt_kvpe_cache,
            actual_start=s,
            cache_user_id=cache_user_id,
            index_kv_cache=tt_index_kv_cache,
            return_indexer_indices=compare_index_precision,
        )
        if compare_index_precision:
            from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import (
                device_selection,
                topk_rows,
            )

            out, indices = out
            selections.append(device_selection(topk_rows(mesh_device, indices, chunk, sp_axis)))
            ttnn.deallocate(indices)
        outs.append(
            ttnn.to_torch(
                out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
            ).to(torch.bfloat16)
        )
    tt_output = torch.cat(outs, dim=2)

    cache_dir = cpu_ref_cache_dir(variant)
    logger.info(f"[{variant.name}] sparse MLA chunked: running CPU reference")
    reference = partial(
        run_cpu_reference_chunked,
        config,
        weights,
        hidden,
        seq_len,
        chunk,
        cache_dir,
        cache_tag=f"{src_tag}_funcidx",
        collect_topk=compare_index_precision,
    )
    high_precision = IndexerPrecision(compute_dtype=torch.float32, cache_dtype=IndexerCacheDtype.BF16)
    ref = reference(indexer_precision=high_precision) if compare_index_precision else reference()

    for s in range(0, seq_len, chunk):
        _, m = comp_pcc(ref.output[:, s : s + chunk], tt_output[0, :, s : s + chunk], 0)
        logger.info(f"[{variant.name}] chunk@{s}: {m}")

    logger.debug(f"[{variant.name}] sparse MLA chunked: collecting KVPE cache")
    cache_all = _collect_kvpe_cache(tt_kvpe_cache, mesh_device, sp_axis)
    assert torch.count_nonzero(cache_all[0:1]) == 0, "sparse MLA wrote KVPE into unselected user slot 0"
    cache_sr = cache_all[cache_user_id : cache_user_id + 1, :1]
    p = blockcyclic_positions(mesh_device.get_num_devices(), chunk, cache_sr.shape[2])
    nat = torch.empty(cache_sr.shape[2], cache_sr.shape[-1], dtype=torch.bfloat16)
    nat[p] = cache_sr[0, 0]
    _, m = comp_pcc(ref.kvpe, nat[:seq_len].unsqueeze(0), 0)
    logger.info(f"[{variant.name}] kvpe prefix: {m}")

    logger.debug(f"[{variant.name}] sparse MLA chunked: collecting indexer key cache")
    index_cache_layers = num_full_indexer_layers(config) or 1
    index_cache_batch_idx = cache_user_id * index_cache_layers
    index_cache_host = ttnn.to_torch(
        tt_index_kv_cache,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape),
    )
    assert (
        torch.count_nonzero(index_cache_host[:index_cache_layers]) == 0
    ), "sparse MLA wrote index keys into unselected user slot 0"
    idx_nat = _collect_index_cache_natural(
        tt_index_kv_cache, mesh_device, config, chunk, cache_batch_idx=index_cache_batch_idx, sp_axis=sp_axis
    )
    # Keep the full-cache BFP8 regression check against BF16 keys on every mesh.
    if index_dtype is IndexerCacheDtype.BFP8:
        _, idx_pcc = assert_with_pcc(ref.index[0, :seq_len], idx_nat[:seq_len], SPARSE_INDEX_PCC)
        logger.info(f"[{variant.name}] Chunked indexer cache PCC: {idx_pcc}")

    if compare_index_precision:
        topk = torch.cat(selections)
        matched = reference(indexer_precision=IndexerPrecision(compute_dtype=torch.float32, cache_dtype=index_dtype))
        _assert_glm_accuracy(ref, tt_output, idx_nat[:seq_len], topk, chunk, index_dtype, IndexerCacheDtype.BF16)
        _assert_glm_accuracy(matched, tt_output, idx_nat[:seq_len], topk, chunk, index_dtype, index_dtype)
    else:
        _, pcc_message = assert_with_pcc(ref.output.unsqueeze(0), tt_output, SPARSE_OUTPUT_PCC)
        logger.info(f"[{variant.name}] Chunked output PCC: {pcc_message}")
    ttnn.synchronize_device(mesh_device)
    logger.info(f"[{variant.name}] sparse MLA chunked complete")


def pad_overflow_schedule(chunk, cache_len):
    """[(actual_start, actual_end)] whose LAST padded window overruns ``cache_len`` while its real tokens fit.

    A serving stream is ragged: chunks are a fixed width but carry fewer real tokens, so actual_start
    drifts off the chunk grid (one tile per chunk here) until a padded window ends past the cache while
    ceil32(actual_end) still fits. That drift is the only way to overrun -- a chunk-aligned start never can.
    """
    short = chunk - ttnn.TILE_SIZE
    bounds, s = [], 0
    for _ in range(cache_len // chunk):
        bounds.append((s, s + short))
        s += short
    bounds.append((s, s + ttnn.TILE_SIZE))  # tail: one tile of real tokens, chunk - 32 of pad
    return bounds


def run_sparse_mla_pad_overflow_case(
    variant, config, mesh_device, seq_len, chunk, cache_format, ds_layer, ds_checkpoint, ds_repo, ds_input, sp_axis=0
):
    """Chunked sparse prefill whose LAST chunk pads past the end of the cache.

    This is the case the fixed chunk size forces on a server and the one update_padded_kv_cache's
    valid_global clamp exists for: the tail chunk's padded window runs past the cache, only its real
    tokens are written, and the indexer/top-k/gather are bounded by that written prefix instead of by
    the window. Asserted three ways -- the output over the real rows, both caches over the real rows,
    and the cache tail past the last real token still being untouched.
    """
    seed = 42
    bounds = pad_overflow_schedule(chunk, seq_len)
    total_real = bounds[-1][1]
    tail_start, tail_end = bounds[-1]
    write_end = -(-total_real // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    assert tail_start + chunk > seq_len, "tail window must overrun the cache or this test proves nothing"
    assert write_end <= seq_len, "the tail's REAL tokens must still fit the cache"
    logger.info(
        f"[{variant.name}] pad-overflow: {len(bounds)} chunks of width {chunk}, {total_real} real tokens, "
        f"cache {seq_len}; tail [{tail_start}, {tail_end}) pads to {tail_start + chunk} "
        f"({tail_start + chunk - seq_len} past the cache)"
    )

    weights, src_tag = build_weights(
        variant, config, seed=seed, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo
    )
    config.max_seq_len = seq_len

    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis
    num_users, cache_user_id = 2, 1
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=num_users,
        tp_axis=tp_axis,
    )
    tt_index_kv_cache = _init_index_kv_cache(
        config, mesh_device, seq_len, mesh_shape, sp_axis, slot_num=num_users, tp_axis=tp_axis
    )
    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        slot_num=num_users,
        layer_num=1,
        sparse_kv_cache_format=cache_format,
    )
    rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    # tail_slack: the tail chunk ropes its whole padded slab, so the table needs one chunk of headroom.
    rope_tensors = rope.get_rope_tensors_indexed(seq_len, chunk, tail_slack=True)

    hidden = make_hidden(seq_len, config.hidden_size, seed, ds_input)
    if ds_input:
        src_tag = f"{src_tag}_in{abs(hash(ds_input)) % 10**8}"
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2

    # ROTATED input order. A mid-slab actual_start rotates which chip owns which block, so chunk row j is
    # NOT global position actual_start + j -- feeding natural order only happens to work when every start
    # is slab-aligned (what test_sparse_mla_chunked does). Every start here is drifted, so gather the
    # chunk in rotated chip-major order and scatter the output back by the same map, exactly as
    # test_sparse_mla_rotated_chunked does.
    sp = mesh_device.shape[sp_axis]
    chunk_local = chunk // sp
    hid = hidden[0]  # [seq, hidden]
    out_accum = None
    for chunk_idx, (a, b) in enumerate(bounds):
        positions = rotated_chip_positions(a, sp, chunk_local)
        flat = [positions[c][r] for c in range(sp) for r in range(chunk_local)]
        gather_idx = torch.tensor([min(gp, hid.shape[0] - 1) for gp in flat], dtype=torch.long)
        chunk_in = hid[gather_idx].clone()
        is_pad = torch.tensor([gp >= b for gp in flat])
        chunk_in[is_pad] = 0.0  # pad rows: scored and attended on device, KV not written, output dropped
        logger.info(
            f"[{variant.name}] pad-overflow TT chunk {chunk_idx + 1}/{len(bounds)}: "
            f"actual_start={a} actual_end={b} ({b - a} real, {int(is_pad.sum())} pad)"
        )
        tt_x = ttnn.from_torch(
            chunk_in.reshape(1, 1, chunk, config.hidden_size),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )
        out = mla_tt.forward(
            tt_x,
            rope_tensors,
            tt_kvpe_cache,
            actual_start=a,
            actual_end=b,
            cache_user_id=cache_user_id,
            index_kv_cache=tt_index_kv_cache,
        )
        out_flat = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
        ).to(torch.bfloat16)[0, 0]
        if out_accum is None:
            out_accum = torch.zeros(total_real, out_flat.shape[-1], dtype=torch.bfloat16)
        valid = [(row, gp) for row, gp in enumerate(flat) if gp < b]
        out_accum[torch.tensor([gp for _, gp in valid])] = out_flat[torch.tensor([row for row, _ in valid])]
    tt_output = out_accum.reshape(1, 1, total_real, out_accum.shape[-1])

    cache_dir = cpu_ref_cache_dir(variant)
    # seq_len (the CACHE length), not total_real: the reference's rope table is sized by max_seq_len and
    # the YaRN gate keys off it, so a reference built at a different length ropes different frequencies
    # than the device. Its caches are still returned sliced to what was actually filled (total_real).
    ref_output, ref_kvpe, ref_index = run_cpu_reference_ragged(
        config, weights, hidden, seq_len, bounds, cache_dir, cache_tag=f"{src_tag}_funcidx"
    )

    cache_all = _collect_kvpe_cache(tt_kvpe_cache, mesh_device, sp_axis)
    assert torch.count_nonzero(cache_all[0:1]) == 0, "sparse MLA wrote KVPE into unselected user slot 0"
    cache_sr = cache_all[cache_user_id : cache_user_id + 1, :1]
    p = blockcyclic_positions(mesh_device.get_num_devices(), chunk, cache_sr.shape[2])
    nat = torch.empty(cache_sr.shape[2], cache_sr.shape[-1], dtype=torch.bfloat16)
    nat[p] = cache_sr[0, 0]
    _, m = comp_pcc(ref_kvpe, nat[:total_real].unsqueeze(0), 0)
    logger.info(f"[{variant.name}] pad-overflow kvpe prefix: {m}")
    # The clamp's whole job: nothing was written past the last real token's 32-row block. The cache is
    # zero-filled at allocation, so an unwritten tail is still exactly zero.
    assert (
        torch.count_nonzero(nat[write_end:]) == 0
    ), f"clamped write spilled past the real tokens: KVPE rows [{write_end}, {nat.shape[0]}) are nonzero"

    index_cache_layers = num_full_indexer_layers(config) or 1
    index_cache_batch_idx = cache_user_id * index_cache_layers
    idx_nat = _collect_index_cache_natural(
        tt_index_kv_cache, mesh_device, config, chunk, cache_batch_idx=index_cache_batch_idx, sp_axis=sp_axis
    )
    _, idx_pcc = assert_with_pcc(ref_index[0, :total_real], idx_nat[:total_real], SPARSE_INDEX_PCC)
    logger.info(f"[{variant.name}] pad-overflow indexer cache PCC: {idx_pcc}")
    assert (
        torch.count_nonzero(idx_nat[write_end:]) == 0
    ), f"clamped write spilled past the real tokens: index rows [{write_end}, {idx_nat.shape[0]}) are nonzero"

    _, pcc_message = assert_with_pcc(ref_output.unsqueeze(0), tt_output, SPARSE_OUTPUT_PCC)
    logger.info(f"[{variant.name}] pad-overflow output PCC: {pcc_message}")
    ttnn.synchronize_device(mesh_device)
    logger.info(f"[{variant.name}] sparse MLA pad-overflow complete")


def run_sparse_mla_kv_only_case(
    variant, config, mesh_device, seq_len, chunk, cache_format, ds_layer, ds_checkpoint, ds_repo, sp_axis=0
):
    """Last-layer chunked fast path must populate KVPE and tiled index caches without an output."""
    seed = 42
    weights, src_tag = build_weights(
        variant, config, seed=seed, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo
    )
    config.max_seq_len = seq_len
    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        tp_axis=tp_axis,
    )
    tt_index_kv_cache = _init_index_kv_cache(config, mesh_device, seq_len, mesh_shape, sp_axis, tp_axis=tp_axis)
    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        layer_num=1,
        sparse_kv_cache_format=cache_format,
        kv_only=True,
    )
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(
        seq_len, chunk
    )
    hidden = make_hidden(chunk, config.hidden_size, seed)
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2
    tt_x = ttnn.from_torch(
        hidden.unsqueeze(0),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_shape), dims=shard_dims),
    )

    out = mla_tt.forward(
        tt_x,
        rope_tensors,
        tt_kvpe_cache,
        actual_start=0,
        index_kv_cache=tt_index_kv_cache,
    )
    assert out is None

    _, ref_kvpe, ref_index = run_cpu_reference(
        config,
        weights,
        hidden,
        chunk,
        cpu_ref_cache_dir(variant),
        cache_tag=f"{src_tag}_funcidx_kvonly",
    )
    cache_sr = _collect_kvpe_cache(tt_kvpe_cache, mesh_device, sp_axis)[:, :1]
    # sp*tp stripes -- see _collect_kvpe_cache.
    positions = blockcyclic_positions(mesh_shape[sp_axis] * mesh_shape[tp_axis], chunk, cache_sr.shape[2])
    cache_natural = torch.empty(cache_sr.shape[2], cache_sr.shape[-1], dtype=torch.bfloat16)
    cache_natural[positions] = cache_sr[0, 0]
    _, kv_msg = assert_with_pcc(ref_kvpe, cache_natural[:chunk].unsqueeze(0).unsqueeze(0), SPARSE_KVPE_PCC)

    index_natural = _collect_index_cache_natural(tt_index_kv_cache, mesh_device, config, chunk, sp_axis=sp_axis)
    _, index_msg = assert_with_pcc(ref_index[0, :chunk], index_natural[:chunk], SPARSE_INDEX_PCC)
    logger.info(f"[{variant.name}] kv_only cache PCC: kvpe={kv_msg} index={index_msg}")
    ttnn.synchronize_device(mesh_device)


def _rotated_chunks(mesh, hidden, lengths, chunk, forward, *, sp_axis=0, pad=0):
    """Run aligned and rotated chunks through the same SP/TP sharding and undo rotation on live rows."""
    sp = mesh.shape[sp_axis]
    dims = (-2, -1) if sp_axis == 0 else (-1, -2)
    composer = ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=mesh.shape)
    start = 0
    for length in lengths:
        end = start + length
        assert start % ttnn.TILE_SIZE == 0 and 0 < length <= chunk
        positions = torch.tensor(rotated_chip_positions(start, sp, chunk // sp)).flatten()
        x = hidden[positions.clamp_max(len(hidden) - 1)]
        x[positions >= end] = pad
        dev = chunk_to_device(mesh, x[None, None], dims)
        out, expected = forward(dev, x, start, end)
        rows = ttnn.to_torch(out, mesh_composer=composer)[0, 0]
        yield start, end, rows[positions.argsort()[:length]], expected
        start = end


def run_sparse_mla_rotated_case(
    variant, config, mesh_device, iters_isl, chunk_size_global, ds_layer, ds_checkpoint, ds_repo, sp_axis=0
):
    """Rotation/padding scenario (sparse analogue of test_mla._run_chunked_prefill): one DENSE sequence
    chunked VARIABLY by iters_isl (per-iter valid token counts). Each iter's real tokens are rotated to
    start at the previous iter's real end (actual_start=kv_actual, tile-aligned); the fixed-width chunk's
    non-valid rows are zeroed. This exercises: partial chunks, rotated (mid-slab) chunk_start, and — the
    thing under test — that a later iter never attends the pad a partial earlier iter left in the cache
    (the next iter's write overwrites it before scoring; causal masks the tail). Ground truth is the
    single-shot sparse reference over the whole dense sequence; we compare each iter's valid region."""
    seed = 42
    tp_axis = 1 - sp_axis
    mesh_shape = list(mesh_device.shape)
    sp = mesh_shape[sp_axis]
    tile = ttnn.TILE_SIZE
    # GLM-5.3 KV dedup: caches striped over ALL sp*tp chips instead of TP-replicated. The QUERY sharding
    # (and hence the rotation pattern fed to the model below) is unchanged -- only the cache layout and
    # its readback stride change, which is exactly the decoupling this case is meant to stress.
    kv_tp_axis = tp_axis  # the sparse path always dedups; there is no TP-replicated variant
    stripe = chunk_size_global // (sp * mesh_shape[tp_axis])
    assert stripe % tile == 0, (
        f"the deduped cache needs a tile-aligned per-chip stripe: chunk {chunk_size_global} / "
        f"(sp {sp} * tp {mesh_shape[tp_axis]}) = {stripe}"
    )
    for v in iters_isl:
        assert 0 < v <= chunk_size_global and v % tile == 0, f"iter isl {v}: tile-aligned, <= {chunk_size_global}"
    total_len = sum(iters_isl)

    weights, src_tag = build_weights(
        variant, config, seed=seed, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo
    )
    max_window = max(sum(iters_isl[:i]) + chunk_size_global for i in range(len(iters_isl)))
    seq_len_cache = ((max_window + chunk_size_global - 1) // chunk_size_global) * chunk_size_global
    config.max_seq_len = seq_len_cache
    kv_layout = f"SPxTP-deduped (stripe={stripe})"
    logger.info(
        f"[{variant.name}] rotated: iters={iters_isl} total={total_len} chunk={chunk_size_global} "
        f"cache={seq_len_cache} mesh={tuple(mesh_device.shape)} kv={kv_layout}"
    )

    hidden = make_hidden(total_len, config.hidden_size, seed)[0]  # [total_len, H]
    cache_dir = cpu_ref_cache_dir(variant)
    ref_output, ref_kvpe, ref_index = run_cpu_reference(
        config, weights, hidden.unsqueeze(0), total_len, cache_dir, cache_tag=f"{src_tag}_rot{total_len}_funcidx"
    )
    ref_output = ref_output[0]  # [total_len, out_dim]
    out_dim = ref_output.shape[-1]
    ref_kvpe = ref_kvpe.reshape(-1, ref_kvpe.shape[-1])  # [total_len, kvpe_dim]
    ref_index = ref_index[0]  # [total_len, index_head_dim]

    tt_index_kv_cache = _init_index_kv_cache(
        config, mesh_device, seq_len_cache, mesh_shape, sp_axis, slot_num=1, tp_axis=kv_tp_axis
    )
    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len_cache,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk_size_global,
        slot_num=1,
        layer_num=1,
    )
    rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    rope_tensors = rope.get_rope_tensors_indexed(
        cache_seq_len_global=seq_len_cache, chunk_size_global=chunk_size_global
    )
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BF16_RM,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len_cache,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        tp_axis=kv_tp_axis,
    )

    def forward(x, host, start, end):
        out = mla_tt.forward(
            x, rope_tensors, tt_kvpe_cache, actual_start=start, cache_user_id=0, index_kv_cache=tt_index_kv_cache
        )

        return out, ref_output[start:end]

    out_accum = torch.empty_like(ref_output, dtype=torch.bfloat16)
    for start, end, actual, expected in _rotated_chunks(
        mesh_device, hidden, iters_isl, chunk_size_global, forward, sp_axis=sp_axis
    ):
        out_accum[start:end] = actual
        _, msg = comp_pcc(expected, actual, 0)
        logger.info(f"[{variant.name}] rotated [{start}:{end}]: {msg}")

    # ISOLATION: is the block-cyclic WRITE correct under rotation? Un-rotate the final KVPE cache and
    # compare per-iter region + full to the reference. If cache matches but output above diverged, the
    # bug is in SCORING (indexer top-k / sparse_sdpa), not the write.
    nat = _cache_natural(tt_kvpe_cache.storage, mesh_device, chunk_size_global, sp_axis=sp_axis)
    for i, isl in enumerate(iters_isl):
        s = sum(iters_isl[:i])
        _, m = comp_pcc(ref_kvpe[s : s + isl], nat[s : s + isl], 0)
        logger.info(f"[{variant.name}] KVPE cache region iter {i} [{s}:{s + isl}]: {m}")
    _, mk = comp_pcc(ref_kvpe[:total_len], nat[:total_len], 0)
    logger.info(f"[{variant.name}] KVPE cache full PCC: {mk}")

    # Same isolation for the block-cyclic INDEXER key cache — the untested-on-main tensor. Per-iter region
    # PCCs are logged for diagnosis (they localize a rotated-write bug to the offending iter); the full-cache
    # PCC is the gate, so a silent indexer-cache write regression fails here, not just via the output.
    idx_nat = _collect_index_cache_natural(tt_index_kv_cache, mesh_device, config, chunk_size_global, sp_axis=sp_axis)
    for i, isl in enumerate(iters_isl):
        s = sum(iters_isl[:i])
        _, m = comp_pcc(ref_index[s : s + isl], idx_nat[s : s + isl], 0)
        logger.info(f"[{variant.name}] indexer cache region iter {i} [{s}:{s + isl}]: {m}")
    _, imsg = assert_with_pcc(ref_index[:total_len], idx_nat[:total_len], SPARSE_INDEX_PCC)
    logger.info(f"[{variant.name}] indexer cache full PCC: {imsg}")

    _, msg = assert_with_pcc(
        ref_output.reshape(1, 1, total_len, out_dim), out_accum.reshape(1, 1, total_len, out_dim), SPARSE_OUTPUT_PCC
    )
    logger.info(f"[{variant.name}] rotated full PCC: {msg}")
    ttnn.synchronize_device(mesh_device)


def _rotated_cases():
    for case in _only(SPARSE_ANCHOR_CASES, "glm_5_3"):
        yield pytest.param(*case.values, [2560, 1600, 5120], marks=case.marks, id=f"maxedge-{case.id}")
    # Flash uses the local checkpoint, with one 4x4 stage per process.
    if os.getenv("M5_CHECKPOINT"):
        from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

        yield pytest.param(
            "mistral_5_flash",
            (4, 4),
            2560,
            torus_x_device_params(
                fabric_payload_size=FlashConfig.FABRIC_PAYLOAD_SIZE, l1_small_size=FlashConfig.L1_SMALL_SIZE
            ),
            [672, 2560, 641],
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="mistral_5_flash-4x4",
        )


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params, iters_isl",
    _rotated_cases(),
    indirect=["variant", "mesh_device", "device_params"],
)
# KV dedup under ROTATION is the interesting case (test_sparse_mla_cache.py only starts slab-aligned):
# the writer rotates at sp*tp stripes while indexer_score's causal geometry rotates at sp, and the two
# only coincide for an aligned start. maxedge gives starts 0 / 2560 / 4160 -- aligned, mid-slab on an SP
# boundary, and a full chunk starting mid SP slab (4160 % 640 = 320) that straddles into the next slab.
# The last one is where query ownership (SP rotation + TP window) and a per-device stripe rotation
# disagree on a fused full-mesh ring (#58339).
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_rotated_chunked(
    mesh_device, seq_len, iters_isl, device_params, variant, request, ds_layer, ds_checkpoint, ds_repo
):
    if variant.name == "mistral_5_flash":
        from tt_py_test_utils_common.measure.accuracy import assert_accurate

        for hidden, lengths, forward in flash_chunks(mesh_device, request, iters_isl):
            for start, end, output, expected in _rotated_chunks(mesh_device, hidden, lengths, seq_len, forward, pad=1):
                assert_accurate(
                    expected.float(), output.float(), name=f"DSA at {start}", pcc_threshold=0.99, nrmse_threshold=0.10
                )
        return
    run_sparse_mla_rotated_case(
        variant,
        request.getfixturevalue("config_only"),
        mesh_device,
        iters_isl,
        seq_len,
        ds_layer,
        ds_checkpoint,
        ds_repo,
    )


# One combined parametrization instead of independent variant/mesh/sequence/format axes. BF16 retains
# both sparsity regimes; scaled FP8 is restricted to the real-pruning sequence to avoid redundant CI work.
@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params, cache_format",
    SPARSE_ACCURACY_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_accuracy_chunked(
    mesh_device,
    seq_len,
    device_params,
    cache_format,
    variant,
    config_only,
    ds_layer,
    ds_checkpoint,
    ds_repo,
    monkeypatch,
):
    original = ttnn.experimental.ring_indexer_score_dsa

    def check_indexer_q_format(q, *args, **kwargs):
        assert q.dtype == ttnn.bfloat8_b
        return original(q, *args, **kwargs)

    monkeypatch.setattr(ttnn.experimental, "ring_indexer_score_dsa", check_indexer_q_format)
    topology = per_axis_topology(device_params["fabric_config"])
    run_sparse_mla_accuracy_case(
        variant,
        config_only,
        mesh_device,
        seq_len,
        topology,
        cache_format,
        ds_layer,
        ds_checkpoint,
        ds_repo,
    )


def run_sparse_mla_indexer_reuse_case(
    variant, config_only, mesh_device, seq_len, device_params, ds_layer, ds_checkpoint, ds_repo, sp_axis=0
):
    """GLM-5.3 indexer reuse: a layer fed a prior layer's top-k indices (indexer_indices=...) must
    produce the SAME output as computing them itself — validates the MLA return + accept path. Same
    weights + input + selection -> identical sparse attention, so the two outputs match bit-for-bit.
    Where the dispatch runs (see sparse_kv_dispatch_supported) run B receives its KV rows through sparse_kv_dispatch
    (sparse_kv_dispatch.py) where run A gathers the whole prefix, so this also checks the dispatch against the gather,
    for one layer and one chunk.
    test_sparse_mla_dispatch_layers_chunked covers the dispatch across layers and chunks."""
    config = config_only
    config.max_seq_len = seq_len
    weights, _ = build_weights(variant, config, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo)
    mesh_shape = list(mesh_device.shape)
    tp_axis = 1 - sp_axis
    topology = per_axis_topology(device_params["fabric_config"])

    def _kvpe():
        return init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.BF16_RM,
            hf_config=config,
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=1,
            tp_axis=tp_axis,  # KV dedup: the sparse path stripes the cache over SP*TP, its only layout
        )

    # Sparse has no single-shot path: one chunk, spanning the whole sequence, at offset 0.
    common = dict(
        config=config,
        weights=weights,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=topology,
        is_chunked=True,
        active_seq_len=seq_len,
        actual_start=0,
    )
    # A: compute the indexer, capture its top-k selection + output.
    out_a, _, _, shard_dims, idx = run_mla_inference(tt_kvpe_cache=_kvpe(), return_indices=True, **common)
    # B: a shared layer (same weights + input) fed A's indices -> it has no indexer of its own.
    shared_idx = next(i for i, t in enumerate(config.indexer_types) if t == "shared")
    out_b, _, _, _ = run_mla_inference(tt_kvpe_cache=_kvpe(), inject_indices=idx, layer_idx=shared_idx, **common)

    def _to_torch(t):
        return ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
        ).to(torch.bfloat16)

    _, pcc_message = assert_with_pcc(_to_torch(out_a), _to_torch(out_b), 0.9999)
    logger.info(f"[{variant.name}] indexer-reuse compute-vs-inject PCC: {pcc_message}")
    ttnn.synchronize_device(mesh_device)


# GLM-5.3 indexer reuse, on every mesh.
SPARSE_REUSE_CASES = _only(SPARSE_CHUNKED_CASES, "glm_5_3")


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params",
    SPARSE_REUSE_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_indexer_reuse_chunked(
    mesh_device, seq_len, device_params, variant, config_only, ds_layer, ds_checkpoint, ds_repo
):
    run_sparse_mla_indexer_reuse_case(
        variant, config_only, mesh_device, seq_len, device_params, ds_layer, ds_checkpoint, ds_repo
    )


# The dispatch-off twin on LoudBox's SP2xTP4 mesh only: Galaxy runs it on the 4x4 stage (test_sparse_mla_4x4_stage).
SPARSE_REUSE_DISPATCH_OFF_CASES = [c for c in SPARSE_REUSE_CASES if c.values[1] == (2, 4)]


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params",
    SPARSE_REUSE_DISPATCH_OFF_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_indexer_reuse_dispatch_off_chunked(
    mesh_device, seq_len, device_params, variant, config_only, ds_layer, ds_checkpoint, ds_repo, monkeypatch
):
    """test_sparse_mla_indexer_reuse_chunked with shared layers gathering the whole prefix instead of receiving it
    through sparse_kv_dispatch, which isolates the dispatch on meshes that enable it."""
    monkeypatch.setattr(mla_module, "sparse_kv_dispatch_supported", lambda *_: False)
    run_sparse_mla_indexer_reuse_case(
        variant, config_only, mesh_device, seq_len, device_params, ds_layer, ds_checkpoint, ds_repo
    )


# Two production-size chunks (5120) on the production 8x4 TorusXY mesh (the dispatch runs on any 2D fabric).
SPARSE_DISPATCH_LAYERS_CASES = [
    c for c in _sparse_cases([10240], anchor_only=True) if "glm_5_3" in c.id and "shape-8x4" in c.id
]
DISPATCH_LAYERS_INDEXER_TYPES = ["full", "shared", "shared"]
DISPATCH_LAYERS_CHUNK = 5120


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params",
    SPARSE_DISPATCH_LAYERS_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_dispatch_layers_chunked(
    mesh_device, seq_len, device_params, variant, config_only, ds_layer, ds_checkpoint, ds_repo, monkeypatch
):
    """The sparse KV dispatch wired across layers and chunks, bit-for-bit against gathering the prefix.

    A full -> shared -> shared stack over two chunks, as TtPrefillTransformer runs it: the full layer computes the
    top-k and the shared layers reuse it, so the dispatch plan is cached across layers and dropped by the full layer of
    the next chunk; each layer sends its successor's prefix beside its own attention (empty in chunk 0, the first
    chunk's rows in chunk 1) and the successor sends the rest into the same buffer; and the shared layers alternate
    between the dense gather buffer and the compact buffer. Every layer has its own weights and input, so its KV slot
    differs from the others' and a dispatch from the wrong slot or buffer changes the output. The reference runs the
    same stack with the dispatch off, gathering the whole prefix in every layer."""
    config = config_only
    config.max_seq_len = seq_len
    monkeypatch.setattr(config, "indexer_types", DISPATCH_LAYERS_INDEXER_TYPES, raising=False)
    num_layers, chunk = len(DISPATCH_LAYERS_INDEXER_TYPES), DISPATCH_LAYERS_CHUNK
    mesh_shape = list(mesh_device.shape)
    sp_axis, tp_axis = 0, 1
    topology = per_axis_topology(device_params["fabric_config"])
    weights = [
        build_weights(variant, config, seed=42 + i, layer=ds_layer, checkpoint_path=ds_checkpoint, repo=ds_repo)[0]
        for i in range(num_layers)
    ]
    hidden = [make_hidden(seq_len, config.hidden_size, seed=100 + i) for i in range(num_layers)]
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(
        seq_len, chunk
    )
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2

    def to_device(t):
        return ttnn.from_torch(
            t.unsqueeze(0),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )

    def to_torch(t):
        return ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
        ).to(torch.bfloat16)

    def run(dispatch):
        with monkeypatch.context() as m:
            if not dispatch:
                m.setattr(mla_module, "sparse_kv_dispatch_supported", lambda *_: False)
            layers = [
                ttMLA(
                    config,
                    weights[i],
                    mesh_device,
                    layer_idx=i,
                    seq_len=seq_len,
                    sp_axis=sp_axis,
                    tp_axis=tp_axis,
                    topology=topology,
                    is_chunked=True,
                    active_seq_len=chunk,
                    layer_num=num_layers,
                    first_layer_idx=0,
                    sparse_kv_cache_format=MlaKvCacheFormat.BF16_RM,
                )
                for i in range(num_layers)
            ]
        # The dispatch is on for every layer and each layer prefetches its successor's prefix, or it is off everywhere.
        assert all((layer._dispatch is not None) == dispatch for layer in layers)
        assert [layer._dispatch_next_layer for layer in layers] == [dispatch, dispatch, False]
        if dispatch:
            # (the planner outlives this run: count this run's calls)
            calls_before = dict(layers[0]._dispatch.dispatches)
        kvpe_cache = init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.BF16_RM,
            hf_config=config,
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=num_layers,
            tp_axis=tp_axis,
        )
        index_kv_cache = _init_index_kv_cache(config, mesh_device, seq_len, mesh_shape, sp_axis, tp_axis=tp_axis)
        outs = {}
        for start in range(0, seq_len, chunk):
            indices = None
            for i, layer in enumerate(layers):
                out = layer.forward(
                    to_device(hidden[i][:, start : start + chunk]),
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    actual_start=start,
                    index_kv_cache=index_kv_cache,
                    indexer_indices=indices,
                    return_indexer_indices=indices is None,
                )
                if indices is None:
                    out, indices = out
                outs[(start, i)] = to_torch(out)
            if dispatch:
                # Every prefix sent beside an attention was read by the layer after it.
                assert not layers[0].tt_ccl.sparse_kv_dispatch_planner.prefetched
        if dispatch:  # the rows went through the dispatch: pre-sends and the rests after them
            calls = layers[0]._dispatch.dispatches
            for part in ("PREFIX", "REST"):
                assert calls[part] > calls_before.get(part, 0), f"no {part} dispatch in this run: {dict(calls)}"
        ttnn.synchronize_device(mesh_device)
        return outs

    sent, gathered = run(dispatch=True), run(dispatch=False)
    for key in gathered:
        start, i = key
        assert torch.equal(sent[key], gathered[key]), (
            f"layer {i} ({DISPATCH_LAYERS_INDEXER_TYPES[i]}), chunk at {start}: dispatched output differs from "
            "gathered; "
            f"{comp_pcc(gathered[key].float(), sent[key].float())[1]}"
        )
    logger.info(
        f"[{variant.name}] dispatch across {num_layers} layers x {seq_len // chunk} chunks: bit-exact vs gather"
    )


def _chunked_cases():
    """(case, chunk): every case at 1024, plus 1280 where it tiles the SP x TP stripe."""
    for case in SPARSE_CHUNKED_CASES:
        variant, (sp, tp) = case.values[:2]
        for chunk in (1024, 1280):
            if chunk != 1024 and chunk % (ttnn.TILE_SIZE * sp * tp):
                continue
            chunk_id = "c1k" if chunk == 1024 else f"c{chunk}"
            dual = variant == "glm_5_3" and (sp, tp) == (8, 4) and chunk == 1024
            args = (*case.values, chunk)
            bf16_id = f"kv_bf16-{chunk_id}-{case.id}"
            yield pytest.param(
                *args, MlaKvCacheFormat.BF16_RM, IndexerCacheDtype.BFP8, dual, marks=case.marks, id=bf16_id
            )
            if dual:
                yield pytest.param(
                    *args,
                    MlaKvCacheFormat.BF16_RM,
                    IndexerCacheDtype.BFP4,
                    True,
                    marks=case.marks,
                    id=f"{bf16_id}-index_bfp4",
                )
            yield pytest.param(
                *args,
                MlaKvCacheFormat.SCALED_FP8,
                IndexerCacheDtype.BFP8,
                False,
                marks=case.marks,
                id=f"kv_scaled_fp8-{chunk_id}-{case.id}",
            )


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params, chunk, cache_format, index_dtype, compare_index_precision",
    _chunked_cases(),
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_chunked(
    mesh_device,
    seq_len,
    chunk,
    cache_format,
    index_dtype,
    compare_index_precision,
    device_params,
    variant,
    config_only,
    ds_layer,
    ds_checkpoint,
    ds_repo,
    ds_input,
):
    run_sparse_mla_chunked_case(
        variant,
        config_only,
        mesh_device,
        seq_len,
        chunk,
        cache_format,
        ds_layer,
        ds_checkpoint,
        ds_repo,
        ds_input,
        index_dtype=index_dtype,
        compare_index_precision=compare_index_precision,
    )


SPARSE_4X4_STAGE_MESH_CASES = [
    # The 4x4 stage: one Galaxy tray half (run_4x4_stage_tests.sh), SP on the axis-0 line, TP on the axis-1
    # ring. GLM and K3.1 both run 4x4 stages. The last row is the single-Galaxy [RING, RING] carve
    # (run_subtorus_4x4_tests.sh).
    *[
        pytest.param(
            variant_name,
            (4, 4),
            torus_x_device_params(worker_l1_size=_worker_l1_size()),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id=f"{variant_name}-shape-4x4",
        )
        for variant_name in SPARSE_VARIANTS
    ],
    pytest.param(
        "glm_5_3",
        (4, 4),
        torus_xy_device_params(worker_l1_size=_worker_l1_size()),
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        id="glm_5_3-shape-xy4",
    ),
]


# The 4x4 prefill stage (SP on mesh axis 0, TP on the axis-1 ring). Each variant runs its main KVPE cache
# format (SPARSE_MAIN_KV_FORMAT), the one it serves with.
@pytest.mark.parametrize(
    "variant, mesh_device, device_params",
    SPARSE_4X4_STAGE_MESH_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.parametrize("seq_len", [5120], ids=["seq5120"])
@pytest.mark.parametrize("chunk", [1024], ids=["c1k"])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_chunked_4x4_stage(
    mesh_device,
    seq_len,
    chunk,
    device_params,
    variant,
    config_only,
    ds_layer,
    ds_checkpoint,
    ds_repo,
    ds_input,
):
    run_sparse_mla_chunked_case(
        variant,
        config_only,
        mesh_device,
        seq_len,
        chunk,
        SPARSE_MAIN_KV_FORMAT[variant.name],
        ds_layer,
        ds_checkpoint,
        ds_repo,
        ds_input,
    )


# The cases each variant runs on the full Galaxy, minus determinism for K3.1, which
# test_sparse_mla_determinism.py owns at production shapes (8x4 and the 4x4 stage). The rest are GLM's alone:
# indexer reuse needs a shared indexer layer, and kv_only and rotated run GLM only on the full Galaxy too.
SPARSE_4X4_STAGE_CASES = {
    "glm_5_3": (
        "accuracy",
        "determinism",
        "indexer_reuse",
        "indexer_reuse_dispatch_off",
        "kv_only",
        "pad_overflow",
        "rotated",
    ),
    "kimi_k3_1": ("accuracy", "pad_overflow"),
}


# The remaining sparse cases on the 4x4 stage, on the same meshes as test_sparse_mla_chunked_4x4_stage,
# with the arguments their full-Galaxy tests use, in the variant's main KVPE cache format.
@pytest.mark.parametrize(
    "variant, mesh_device, device_params",
    SPARSE_4X4_STAGE_MESH_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.parametrize("case", SPARSE_4X4_STAGE_CASES["glm_5_3"])
@pytest.mark.uncollect_if(pred=lambda variant, case, **_: case not in SPARSE_4X4_STAGE_CASES[variant])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_4x4_stage(
    mesh_device, device_params, case, variant, config_only, ds_layer, ds_checkpoint, ds_repo, ds_input, monkeypatch
):
    seq_len, chunk, fmt = 5120, 1024, SPARSE_MAIN_KV_FORMAT[variant.name]
    topology = per_axis_topology(device_params["fabric_config"])
    ds = (ds_layer, ds_checkpoint, ds_repo)
    if case == "accuracy":
        run_sparse_mla_accuracy_case(variant, config_only, mesh_device, seq_len, topology, fmt, *ds)
    elif case == "determinism":
        run_sparse_mla_determinism_case(variant, config_only, mesh_device, seq_len, 3, topology, *ds)
    elif case == "indexer_reuse":
        run_sparse_mla_indexer_reuse_case(variant, config_only, mesh_device, seq_len, device_params, *ds)
    elif case == "indexer_reuse_dispatch_off":
        # The same compute-vs-inject check with shared layers gathering the whole prefix instead of receiving it
        # through sparse_kv_dispatch, which isolates the dispatch on meshes that enable it.
        monkeypatch.setattr(mla_module, "sparse_kv_dispatch_supported", lambda *_: False)
        run_sparse_mla_indexer_reuse_case(variant, config_only, mesh_device, seq_len, device_params, *ds)
    elif case == "kv_only":
        run_sparse_mla_kv_only_case(variant, config_only, mesh_device, seq_len, chunk, fmt, *ds)
    elif case == "pad_overflow":
        run_sparse_mla_pad_overflow_case(variant, config_only, mesh_device, seq_len, chunk, fmt, *ds, ds_input)
    else:
        run_sparse_mla_rotated_case(variant, config_only, mesh_device, [2560, 1600, 5120], seq_len, *ds)


# Cache format is kept: it changes the page layout the clamp addresses.
SPARSE_PAD_OVERFLOW_CASES = _only(SPARSE_ANCHOR_CASES, "glm_5_3", "kimi_k3_1")


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params",
    SPARSE_PAD_OVERFLOW_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.parametrize("chunk", [1024], ids=["c1k"])
@pytest.mark.parametrize(
    "cache_format",
    [MlaKvCacheFormat.BF16_RM, MlaKvCacheFormat.SCALED_FP8],
    ids=["kv_bf16", "kv_scaled_fp8"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_pad_overflow_chunked(
    mesh_device,
    seq_len,
    chunk,
    cache_format,
    device_params,
    variant,
    config_only,
    ds_layer,
    ds_checkpoint,
    ds_repo,
    ds_input,
):
    """Ragged chunk stream whose tail chunk pads past the end of the cache (see pad_overflow_schedule)."""
    run_sparse_mla_pad_overflow_case(
        variant, config_only, mesh_device, seq_len, chunk, cache_format, ds_layer, ds_checkpoint, ds_repo, ds_input
    )


SPARSE_KV_ONLY_CASES = _only(SPARSE_ANCHOR_CASES, "glm_5_3")


@pytest.mark.parametrize(
    "variant, mesh_device, seq_len, device_params",
    SPARSE_KV_ONLY_CASES,
    indirect=["variant", "mesh_device", "device_params"],
)
@pytest.mark.parametrize("chunk", [1024], ids=["c1k"])
@pytest.mark.parametrize(
    "cache_format",
    [MlaKvCacheFormat.BF16_RM, MlaKvCacheFormat.SCALED_FP8],
    ids=["kv_bf16", "kv_scaled_fp8"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_kv_only_chunked(
    mesh_device, seq_len, chunk, cache_format, device_params, variant, config_only, ds_layer, ds_checkpoint, ds_repo
):
    run_sparse_mla_kv_only_case(
        variant, config_only, mesh_device, seq_len, chunk, cache_format, ds_layer, ds_checkpoint, ds_repo
    )


def flash_chunks(mesh, request, rotated_lengths):
    """Real Flash projections and two slots for the sparse MLA rotated-chunk suite."""
    from unittest.mock import patch

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import global_ids, selected_rows
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, FlashStage
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
    from tt_py_test_utils_common.measure.accuracy import assert_accurate

    layer, extent = FlashConfig.DSA_LAYERS[0], 2 * CHUNK
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage(KvLayout(ref.cfg, [layer], extent, slots=2), forward_chunks=1)
    block = stage.direct_mqa(mesh, ref.cfg, ref.w[layer], layer)
    request.addfinalizer(block.release_sparse_mla_overlap_manager)
    cache, control = [stage.allocate_caches(mesh, attention_only=True) for _ in range(2)]
    assert block.indexer._idx_wq_b.dtype == block.indexer._idx_wk.dtype == ttnn.bfloat16
    assert cache.kvpe.storage.dtype == ttnn.fp8_e4m3 and cache.kvpe.storage.layout == ttnn.ROW_MAJOR_LAYOUT
    assert cache.index.dtype == ttnn.bfloat8_b and cache.index.layout == ttnn.TILE_LAYOUT

    def pages(c, slot):
        kv, index = (striped_cache_to_host(t, mesh, sp_axis=0)[slot] for t in (c.kvpe.storage, c.index))
        return kv.contiguous().view(torch.uint8), index.float()

    def run(dev, ordered, start, end):
        if end - start == CHUNK and slot == 1 and start < CHUNK:
            # Before packing, each chip must hold its own 160 rows in SP-major, TP-minor order.
            composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1))
            q, kv = block._project(dev)
            query, vk = (ttnn.to_torch(t, mesh_composer=composer).reshape(16, 160, -1) for t in (q, kv))
            ttnn.deallocate(q)
            ttnn.deallocate(kv)
            for key, actual in zip(("wq", "wv", "wk"), (query, *vk.chunk(2, dim=-1)), strict=True):
                want = ordered.float() @ ref.w[layer][f"attention.{key}.weight"].T.float()
                assert_accurate(
                    want.view_as(actual).float(),
                    actual.float(),
                    name=key,
                    pcc_threshold=0.995,
                    nrmse_threshold=0.10,
                    slice_dim=0,
                )

        # Check the direct owner writes against the former TP gather on all 16 chips.
        full = end - start == CHUNK and start % CHUNK == 0
        with patch.object(block, "_direct_kv_write", False):
            ttnn.deallocate(block.write_kv(dev, control, slot, start, end))
        if full:
            with patch.object(block.indexer, "_sequence_sharded_keys", False):
                block.indexer.write_k(
                    dev, CHUNK // 4, start, cache_user_id=slot, index_kbuf=control.index, actual_end=end
                )
        with selected_rows(block if full else None) as picks:
            out = block(dev, cache, slot=slot, start=start, end=end)
        x = hidden[start:end].float()
        ctx = ref.chunk_context(layer, start, end - start, state)
        ids = ref.component(layer, "indexer")(ctx, x)
        expected = ref.component(layer, "attention")(ctx, x, ids)
        kv, index = pages(cache, slot)
        previous_kv, previous = pages(control, slot)
        assert torch.equal(kv, previous_kv)
        if picks:
            assert picks[0].dtype == ttnn.uint32
            recall = assert_index_selection(
                ids, global_ids(mesh, picks.pop()).reshape(CHUNK, -1), start_pos=start, recall_threshold=0.95
            )
            assert recall.min() >= 0.925
            rows = previous.norm(dim=-1)
            assert int((rows > 0).sum()) == end
            assert torch.equal(index[rows == 0], previous[rows == 0])
            assert ((index - previous).norm(dim=-1) / rows.clamp_min(1e-12)).max() <= 0.10
            assert torch.corrcoef(torch.stack([index.flatten(), previous.flatten()]))[0, 1] >= 0.99
        assert all(torch.equal(a, b) for a, b in zip(untouched, pages(cache, 1 - slot), strict=True))
        # On a recycled slot clear to the next 128-token boundary without erasing later rows.
        if end in (3232, 641):
            cut, stop = (192, 288) if end == 3232 else (1, 128)
            for tensor in (kv, index):
                stripe = tensor.chunk(16)[4]
                assert stripe[cut - 1].count_nonzero() and not stripe[cut:stop].count_nonzero()
                assert stripe[stop].count_nonzero()

        return out, expected

    for i, (slot, lengths) in enumerate([(1, [CHUNK, CHUNK]), (1, rotated_lengths), (0, [CHUNK]), (0, [641])]):
        hidden = make_hidden(sum(lengths), ref.H, seed=923 + i)[0]
        state = ref.new_state(extent)
        untouched = [t.clone() for t in pages(cache, 1 - slot)]
        yield hidden, lengths, run
