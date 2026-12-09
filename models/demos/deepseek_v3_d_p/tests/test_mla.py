# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
MLA device tests: chunked prefill against the CPU torch reference / a recorded GPU trace, plus the
chunked perf gate. ``run_mla_inference`` is the shared single-shot forward helper, also used by
tests/test_kv_cache_table.py and tests/sparse_mla/test_sparse_mla.py.
"""

import copy
import math
import os
import sys
from pathlib import Path

import pytest
import torch
from loguru import logger
from transformers.cache_utils import DynamicCache
from ttnn.device import is_blackhole

import ttnn
from models.common.utility_functions import hf_cache_layer_kv
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.reference.mla_reference import create_mla_reference
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    moe_fabric_payload,
    torus_x_device_params,
    torus_xy_device_params,
    torus_y_device_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.determinism import RUNS, check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, gate
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, measure_host
from models.demos.deepseek_v3_d_p.tests.reference_runners import run_reference_mla
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import num_full_indexer_layers, resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.mla.rope import (
    ChunkMetadata,
    RotarySetup,
    refresh_llama4_scale,
    write_chunk_metadata,
)
from models.demos.deepseek_v3_d_p.tt.mla.utils import (
    blockcyclic_cache_host,
    blockcyclic_positions,
    create_balanced_chunk_order,
    reorder_tensor_chunks,
    reverse_reorder_tensor_chunks,
    rotated_chip_positions,
)
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS, PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.chunked_prefill_utils import (
    cpu_mla_reference,
    load_trace,
    partition_iters,
    resolve_traces,
)
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural, preload_cache, tp_stripe_major_cache
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def run_mla_inference(
    config,
    weights,
    mesh_device,
    seq_len,
    mesh_shape,
    sp_axis,
    tp_axis,
    is_balanced,
    topology,
    tt_kvpe_cache,
    return_indices=False,
    inject_indices=None,
    is_chunked=False,
    active_seq_len=None,
    actual_start=None,
    layer_idx=0,
):
    """
    Utility function to run MLA inference without host comparison.

    Args:
        config: Model configuration
        weights: Model weights dictionary
        mesh_device: Mesh device for TT
        seq_len: Sequence length
        mesh_shape: Shape of mesh device
        sp_axis: Sequence parallel axis
        tp_axis: Tensor parallel axis
        is_balanced: Whether to use balanced chunk ordering
        topology: Topology (Linear or Ring)
        tt_kvpe_cache: Initialized KVPE cache on device
        layer_idx: model layer to build (a GLM-5.3 shared layer reuses injected indices).
        is_chunked / active_seq_len / actual_start: prefill mode, passed straight to ttMLA and
            forward(). No chunk loop here -- one forward over the whole sequence -- so only two
            triples fit: single-shot (False/None/None) or one chunk (True/seq_len/0). Sparse must chunk.

    Returns:
        Tuple of (tt_output, hidden_states, chunk_order, shard_dims)
    """
    # Create TT MLA
    logger.info("Creating TT MLA...")

    # The mode is the caller's, not derived: dense chunked prefill is real (test_mla_chunked_prefill,
    # tt_prefill_runtime.py), so sparsity cannot decide it -- it only decides what a sparse caller may
    # declare, since ttMLA binds _apply_rope_padded + _sparse_chunked_attn from _has_indexer alone.
    has_indexer = resolve_has_indexer(config)
    assert not has_indexer or is_chunked, (
        "sparse (DSA) MLA has no single-shot path -- it is block-cyclic by construction. Pass "
        "is_chunked=True: this helper's single forward is then declared as one full-length chunk at "
        "offset 0, which is what actually executes."
    )

    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=layer_idx,
        seq_len=seq_len,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=is_balanced,
        topology=topology,
        is_chunked=is_chunked,
        active_seq_len=active_seq_len,
        layer_num=1,
        sparse_kv_cache_format=tt_kvpe_cache.format,
    )
    rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=is_balanced)
    index_kv_cache = None
    if has_indexer:
        rope_tensors = rope_setup.get_rope_tensors_indexed(cache_seq_len_global=seq_len, chunk_size_global=seq_len)
        # Layer-slot count mirrors the serving adapter: the indexer strides the folded user-major cache by
        # num_full_indexer_layers (GLM-5.3 cross-layer reuse), so the cache must carry that many slots for
        # update_padded_kv_cache's cache_batch % num_layers check. Falls back to 1 (no indexer_types).
        index_kv_cache = init_kvpe_cache(
            kvpe_cache_head_dim=config.index_head_dim,
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=mesh_shape,
            sp_axis=sp_axis,
            num_kvpe_cache_layers=num_full_indexer_layers(config) or 1,
            num_users=1,
            dtype=ttnn.bfloat8_b,
            tp_axis=tp_axis,
        )
    else:
        rope_tensors = rope_setup.get_rope_tensors(seq_len)

    # Verify TT MLA exists
    assert mla_tt is not None, "TT MLA should exist"

    # Create test inputs
    batch_size = 1
    hidden_size = config.hidden_size

    logger.info(f"Creating test inputs: batch_size={batch_size}, seq_len={seq_len}, hidden_size={hidden_size}")

    # Create random input tensor (generate in float32, then convert to bfloat16)
    torch.manual_seed(42)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size).to(torch.bfloat16)

    # Reorder hidden_states for balanced ring attention
    sp_factor = mesh_shape[sp_axis]
    chunk_order = create_balanced_chunk_order(sp_factor) if is_balanced else None
    tt_input = hidden_states.unsqueeze(0)  # [1, batch, seq, hidden]
    if is_balanced:
        tt_input = reorder_tensor_chunks(tt_input, chunk_order, seq_dim=2)

    shard_dims = [None, None]
    shard_dims[tp_axis] = -1
    shard_dims[sp_axis] = -2
    tt_hidden_states = ttnn.from_torch(
        tt_input,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )
    # GLM-5.3 indexer reuse (return_indices / inject_indices): capture this layer's top-k selection, or
    # feed a prior layer's to skip the indexer. Defaults leave the forward unchanged.
    if inject_indices is not None:
        assert tuple(inject_indices.shape) == mla_tt.indexer_indices_shape(), "injected indices' shape"
    mla_out = mla_tt.forward(
        hidden_states=tt_hidden_states,
        rope_tensors=rope_tensors,
        kvpe_cache=tt_kvpe_cache,
        actual_start=actual_start,
        indexer_indices=inject_indices,
        return_indexer_indices=return_indices,
        index_kv_cache=index_kv_cache,
    )
    indices = None
    if return_indices:
        tt_output, indices = mla_out
    else:
        tt_output = mla_out

    ttnn.synchronize_device(mesh_device)
    ttnn.distributed_context_barrier()

    if return_indices:
        return tt_output, hidden_states, chunk_order, shard_dims, indices
    return tt_output, hidden_states, chunk_order, shard_dims


def run_model(
    variant,
    use_pretrained,
    request,
    mesh_device,
    seq_len,
    skip_host_comparison,
    scale_down_sl,
    is_balanced,
    is_ci_env,
    is_ci_v2_env,
    device_params,
):
    if use_pretrained and not variant.supports_pretrained:
        pytest.skip(f"{variant.name!r}: pretrained weights not available")

    weight_type = "Pretrained" if use_pretrained else "Random"
    logger.info("=" * 80)
    logger.info(f"Test: Reference vs TT Comparison ({weight_type} Weights, variant={variant.name})")
    logger.info("=" * 80)

    # Conditionally load fixtures - only load what we need!
    if use_pretrained:
        config, weights = request.getfixturevalue("pretrained_mla_layer_weights")
    else:
        config, weights = request.getfixturevalue("random_weights")

    topology = per_axis_topology(device_params["fabric_config"])

    sp_axis = 0
    tp_axis = 1

    mesh_shape = list(mesh_device.shape)

    # 640 tokens on every chip; the global length follows the mesh. max_sl keeps the literal seq_len.
    if scale_down_sl:
        seq_len = PREFILL_CHUNK_TOKENS_PER_CHIP * mesh_shape[sp_axis]

    # temp hack
    config.max_seq_len = seq_len

    # Create reference MLA
    if use_pretrained:
        logger.info("Creating reference MLA with pretrained weights...")
        mla_ref = create_mla_reference(
            config=config,
            state_dict={"model.layers.0.self_attn." + k: v for k, v in weights.items()},
            layer_idx=0,
            module_path="model.layers.0.self_attn",
        )
    else:
        logger.info("Creating reference MLA with random weights...")
        mla_ref = create_mla_reference(
            config=config,
            state_dict={"model.layers.0.self_attn." + k: v for k, v in weights.items()},
            layer_idx=0,
            module_path="model.layers.0.self_attn",
        )

    # Verify reference MLA exists
    assert mla_ref is not None, "Reference MLA should exist"

    # Test forward pass comparison
    logger.info("=" * 80)
    logger.info(f"Testing forward pass comparison (seq_len={seq_len})")
    logger.info("=" * 80)

    # Initialize KVPE cache
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BFP8_TILE,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
    )

    # Run MLA inference using utility function
    tt_output, hidden_states, chunk_order, shard_dims = run_mla_inference(
        config=config,
        weights=weights,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=is_balanced,
        topology=topology,
        tt_kvpe_cache=tt_kvpe_cache,
    )

    batch_size = 1

    # Host comparison: Run reference forward pass if needed
    if skip_host_comparison == False:
        # Check for cached reference results to avoid expensive host attention computation
        env = variant.mla_ref_cache_env or "DEEPSEEK_V3_MLA_REF_CACHE"
        cache_dir = Path(os.environ.get(env, f"/tmp/{variant.name}_mla_ref_cache"))
        cache_path = cache_dir / f"{weight_type.lower()}_seq{seq_len}.pt"

        if cache_path.exists():
            logger.info(f"Loading cached reference results from {cache_path}")
            cached = torch.load(cache_path, weights_only=True)
            ref_output = cached["ref_output"]
            ref_kvpe = cached["ref_kvpe"]
            logger.info(f"✓ Loaded cached reference results")
            logger.info(f"  Output shape: {ref_output.shape}")
        else:
            assert not (
                (is_ci_env or is_ci_v2_env) and not scale_down_sl
            ), "We should not execute CPU computation in the CI for max sl, output cache is missing"

            # Create position IDs
            position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, seq_len)

            # Run reference forward pass with cache to capture KVPE
            # Uses F.scaled_dot_product_attention with is_causal=True (no explicit mask needed)
            logger.info("Running reference CPU forward pass...")
            mla_ref = mla_ref.eval().to(torch.bfloat16)
            ref_cache = DynamicCache()
            with torch.no_grad():
                ref_output, _, ref_cache = mla_ref(
                    hidden_states=hidden_states,
                    position_ids=position_ids,
                    past_key_value=ref_cache,
                    use_cache=True,
                )

            ref_kvpe = hf_cache_layer_kv(ref_cache, 0)[0]  # layer 0

            if not (is_ci_env or is_ci_v2_env):
                # Save to cache for future runs
                cache_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"ref_output": ref_output, "ref_kvpe": ref_kvpe}, cache_path)
                logger.info(f"✓ Saved reference results to {cache_path}")

            logger.info(f"✓ Reference forward pass complete")
            logger.info(f"  Input shape:  {hidden_states.shape}")
            logger.info(f"  Output shape: {ref_output.shape}")
            logger.info(f"  Output dtype: {ref_output.dtype}")
            logger.info(f"  Output mean:  {ref_output.mean().item():.4f}")
            logger.info(f"  Output std:   {ref_output.std().item():.4f}")

        # Compare TT output with reference output
        tt_output_cpu = ttnn.to_torch(
            tt_output,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape),
        ).to(torch.bfloat16)

        if is_balanced:
            tt_output_cpu = reverse_reorder_tensor_chunks(tt_output_cpu, chunk_order, seq_dim=2)

        _, pcc_message = assert_with_pcc(ref_output.unsqueeze(0), tt_output_cpu, 0.98)
        logger.info(f"Output PCC is {pcc_message}")

        # Validate KVPE cache contents
        # Reference KVPE: [batch, 1, seq_len, kv_lora_rank + qk_rope_head_dim]
        # ref_kvpe is already available (loaded from cache or computed above)

        # Read back KVPE cache from device
        # Cache is replicated across TP, so concat TP replicas on dim 1 (unused) and discard extras
        tt_kvpe_cache_torch = ttnn.to_torch(
            tt_kvpe_cache.storage,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape),
        ).to(torch.bfloat16)
        tt_kvpe_cache_torch = tt_kvpe_cache_torch[:1, :1, :, :]

        logger.info("Starting synchronize call")
        ttnn.synchronize_device(mesh_device)
        logger.info("Synchronize call ended")

        logger.debug("  Distributed synchronization started")
        ttnn.distributed_context_barrier()
        logger.debug("✓ Distributed synchronization completed")

        if is_balanced:
            tt_kvpe_cache_torch = reverse_reorder_tensor_chunks(tt_kvpe_cache_torch, chunk_order, seq_dim=2)

        # Check PCC separately for KV (latent) and PE (rope) parts
        kv_lora_rank = config.kv_lora_rank
        _, kv_pcc_message = assert_with_pcc(
            ref_kvpe[:, :, :, :kv_lora_rank], tt_kvpe_cache_torch[:, :, :, :kv_lora_rank], 0.99
        )
        logger.info(f"KVPE cache KV part PCC is {kv_pcc_message}")
        _, pe_pcc_message = assert_with_pcc(
            ref_kvpe[:, :, :, kv_lora_rank:], tt_kvpe_cache_torch[:, :, :, kv_lora_rank:], 0.99
        )
        logger.info(f"KVPE cache PE part PCC is {pe_pcc_message}")

        # MLA reference check. Returns None when the variant has no reference.
        # Only run reference for shorter sequence lengths so we don't go OOM on host.
        if seq_len <= 5 * 1024:
            position_ids_ref = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
            logger.info(f"Running MLA reference (model={variant.name})")
            ref_out = run_reference_mla(
                variant,
                config=config,
                weights=weights,
                hidden_states=hidden_states,
                position_ids=position_ids_ref,
            )
            if ref_out is not None:
                _, ref_pcc_message = assert_with_pcc(ref_out.unsqueeze(0), tt_output_cpu, variant.mla_pcc_threshold)
                logger.info(f"[reference_output] PCC: {ref_pcc_message}")
                del ref_out
        else:
            logger.info(f"Skipping MLA reference comparison for seq_len={seq_len}")
    else:
        logger.info("Starting synchronize call")
        ttnn.synchronize_device(mesh_device)
        logger.info("Synchronize call ended")

        logger.debug("  Distributed synchronization started")
        ttnn.distributed_context_barrier()
        logger.debug("✓ Distributed synchronization completed")

    logger.success(f"✓ Reference and TT comparison with {weight_type} weights successful")


# sp x tp -- Mistral Small 4 bringup. Modelled on the DeepSeek single-shot MLA test (removed upstream in #55619) and deliberately narrowed;
# every axis that test sweeps is pinned here to ONE value unless it changes the number being measured.
#   mesh_device        (8, 4) only. Production SP-axis shape for this box; a (2, 4) PCC is not a
#                      production-shape result, and the TTNN weight cache is keyed on device count.
#   device_params      fabric2d only. FABRIC_1D is not in CI_ALLOWED_FABRICS for BH galaxy (8,4), so
#                      pinning it skips the row; TorusXY needs a certified cabling descriptor.
#   use_pretrained     random only. This row measures the MLA math, which the random-weight path
#                      exercises identically; the pretrained checkpoint is covered by the chunked
#                      rows below and by the transformer row.
#   seq_len            5k and 25k, as Kimi. 25k is the row that crosses position 8192, where the
#                      llama4 query temperature starts to apply (scale 1.139 at 25600, exactly 1.0
#                      at 5120), so it is the only case here that exercises it.
#   skip_host_comparison  check_pcc only. skip_check does the device work and computes NO PCC; the
#                      gate for this step IS the PCC, so that case would be a silent zero-signal run.
#   is_balanced        sequential only.
# scale_down_sl stays swept (2 cases per seq_len): it is the one axis that changes the seq_len
# actually run (max_sl 5120/25600 vs scaled_sl (sl//32)*8 = 1280/6400), which exercises different
# padding/rotation paths. Only the max_sl references are staged; the scaled ones recompute.
#
# NOT WIRED ON PURPOSE: reference_attention_cls. run_reference_mla returns None for a variant with
# no reference (reference_runners.py:63), so the [reference_output] PCC is skipped and the three
# gate PCCs below still come from create_mla_reference -- the vendored DeepSeek MLA, which is
# variant-independent. Whether that vendored reference is the right truth for Mistral is a separate
# question and is deliberately NOT settled by this test.
@pytest.mark.parametrize("mesh_device", [(8, 4)], ids=["8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D,
        },
    ],
    ids=["fabric2d"],
    indirect=True,
)
@pytest.mark.parametrize("use_pretrained", [False], ids=["random"])
@pytest.mark.parametrize("scale_down_sl", [False, True], ids=["max_sl", "scaled_sl"])
@pytest.mark.parametrize("seq_len", [PREFILL_CHUNK_TOKENS, 25 * 1024], ids=["seq5k", "seq25k"])
@pytest.mark.parametrize("skip_host_comparison", [False], ids=["check_pcc"])
@pytest.mark.parametrize("is_balanced", [False], ids=["sequential"])
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 bringup targets the Blackhole galaxy")
@pytest.mark.timeout(0)
def test_mistral_small4_mla(
    use_pretrained,
    request,
    mesh_device,
    seq_len,
    skip_host_comparison,
    scale_down_sl,
    is_balanced,
    is_ci_env,
    is_ci_v2_env,
    device_params,
    variant,
):
    run_model(
        variant,
        use_pretrained,
        request,
        mesh_device,
        seq_len,
        skip_host_comparison,
        scale_down_sl,
        is_balanced,
        is_ci_env,
        is_ci_v2_env,
        device_params,
    )


# ---------------------------------------------------------------------------------------------------
# Unified chunked-prefill driver. One loop (preload -> N iters of write+rope+ring_mla -> compare)
# parametrized by where the prefix/reference come from. See test_mla_chunked_prefill below.
# ---------------------------------------------------------------------------------------------------
# reference='trace' takes its trace dirs from variant.mla_trace_defaults. MLA_CHUNKED_TRACE_PATH
# overrides that with ONE specific trace dir (the leaf holding mla_io/ + kv_cache/), shared across all
# users -- for a trace that is not the variant's registered one.
MLA_CHUNKED_TRACE_PATH = os.environ.get("MLA_CHUNKED_TRACE_PATH")

# Per-iteration VALID token counts for the rotation/padding edge cases, tuned for the TARGET 8x4 mesh
# (sp=8, chunk_local=640, chunk=5120). Each cumulative kv_actual lands on a distinct rotation edge:
# which chip the boundary falls on (0..7), chip-aligned vs mid-chip straddle (offset != 0), single vs
# multi-slab, and how much of the chunk is pad. All values are tile-aligned (multiple of 32).
ROTATED_VALID_LISTS = [
    [640, 5120],  # aligned_min: iter0 = 1 chip valid (7 chips pad), then chip-1 rotated full
    [672, 5120],  # midchip_straddle: frontier 1 tile into chip 1, then rotated with offset=32 straddle
    [4480, 5120],  # lastchip: iter0 = 7 chips, rotation at the LAST chip (chip 7)
    [1280, 1920, 5120],  # rot_partial: iter1 is rotated AND partial (3-chip valid, 5-chip pad)
    [5120, 1280, 5120],  # multislab: rotation in slab 1 (multi-slab), partial then full
    [5120, 5120],  # allfull: sanity, two full chunks at slab boundaries (aligned, no rotation)
]
ROTATED_VALID_IDS = ["aligned_min", "midchip_straddle", "lastchip", "rot_partial", "multislab", "allfull"]

# Host-time targets (ms), untraced and traced (tests/measure): 3 runs on one Galaxy. The same layer and sizes as
# kimi_k3/test_mla_perf.py warm, through this file's chunked-prefill driver: a different set-up, with its own targets.
K3_CHUNKED_HOST_TARGETS_MS = {"untraced": 11.649, "traced": 10.006}
# The determinism check and the host-time gate replay a captured forward, so these meshes reserve a trace region.
_CHUNKED_DEVICE_PARAMS = {"l1_small_size": 1152, "trace_region_size": 16 * 1024 * 1024}


def _run_chunked_prefill(
    request,
    mesh_device,
    *,
    iters_isl,
    reference="cpu",
    chunk_size_global=5120,
    prefill_len=0,
    num_users=1,
    use_pretrained=False,
    topology=None,
    use_metadata_tensor=False,
    determinism_check=False,
    host_times=None,
    tight_cache=False,
    tp_shard_kv=False,
    sp_axis=0,
    config_weights=None,
    has_indexer=None,
    check_chunk=None,
    layer_idx=0,
):
    """Unified chunked-prefill scenario, decoupled from the reference.

    `config_weights` is a (config, weights) pair that replaces the variant fixtures', for a model with no
    registered variant weights; `has_indexer` is ttMLA's (None resolves it from the config); `check_chunk`
    is called as check_chunk(mla_tt, tt_h, chunk_in) before each forward, for a check on one step of it.
    `layer_idx` is the layer the device and the CPU reference build, for a config with per-layer schedules.

    `sp_axis` is the mesh axis the sequence is split over; TP takes the other one. 1 is the
    4x4-stage layout, where SP's ring is mesh axis 1.

    `reference` selects how inputs + ground truth are produced -- independent of prefill_len / env:
      * "cpu"   -> synthetic inputs + torch MLA reference (k_pe in Meta basis). Partial-chunk iters
                   (rotation) allowed; any prefix is preloaded from the CPU reference KV.
      * "trace" -> GPU-trace inputs + reference (k_pe re-interleaved for a roped trace, compared
                    directly under NoPE). TRACE ONLY: dirs come from variant.mla_trace_defaults (or
                    MLA_CHUNKED_TRACE_PATH); supports partial iters.
      * None    -> no reference (functional/perf): random inputs + random prefix, finite-output check.
    Multi-user partitions iters_isl across users (last gets the remainder); each user is independent in
    its own cache slot, so cross-user contamination surfaces as a per-user output PCC drop.
    """
    assert reference in ("cpu", "trace", None), f"reference must be 'cpu'|'trace'|None, got {reference!r}"
    # Mutually exclusive like determinism_check vs pcc_validation in test_prefill_block: a reference
    # comparison measures accuracy, the repeats measure device determinism. Pick one.
    if determinism_check and reference is not None:
        pytest.skip("determinism_check needs reference=None (func) -- accuracy is the cpu/trace path's job")
    # Same exclusion, same reason: a reference run pays a CPU torch pass this measurement does not want.
    if host_times is not None and reference is not None:
        pytest.skip("host_times needs reference=None (func) -- accuracy is the cpu/trace path's job")
    tp_axis = 1 - sp_axis
    if topology is None:
        topology = per_axis_topology(mesh_device=mesh_device)
    mesh_shape = list(mesh_device.shape)
    sp = mesh_shape[sp_axis]
    tp = mesh_shape[tp_axis]
    assert not tp_shard_kv or tp > 1, f"tp_shard_kv needs a TP axis to dedup across, got tp={tp}"
    tile = ttnn.TILE_SIZE
    chunk_local = chunk_size_global // sp

    assert chunk_size_global % (tile * sp) == 0, f"chunk_size_global {chunk_size_global} % (TILE*sp={tile * sp}) != 0"
    for v in iters_isl:
        assert 0 < v <= chunk_size_global and v % tile == 0, f"iter isl {v}: tile-aligned and <= {chunk_size_global}"
    assert prefill_len % tile == 0, f"prefill_len {prefill_len} must be tile-aligned"

    use_trace = reference == "trace"
    traces = None
    if use_trace:
        trace_variant = request.getfixturevalue("variant")
        trace_paths = [MLA_CHUNKED_TRACE_PATH] if MLA_CHUNKED_TRACE_PATH else trace_variant.mla_trace_defaults
        assert trace_paths, (
            f"reference='trace' is not supported for variant '{trace_variant.name}': no golden MLA "
            "trace was ever recorded for it (mla_trace_defaults is empty). Use reference='cpu' or "
            "reference='func', or point MLA_CHUNKED_TRACE_PATH at a trace."
        )
        traces = resolve_traces(trace_paths, num_users)
        # The trace is a DENSE token sequence; iters_isl just chunks it variably. Partial iters pad
        # the device's fixed-width chunk (masked by causality) -- they are not pad in the sequence --
        # so any iters_isl / prefill works exactly like the CPU ref. The only trace constraint is
        # total_len <= trace length, asserted per-user below.
        use_pretrained = True  # the GPU trace was generated with the real checkpoint

    groups = partition_iters(iters_isl, num_users)

    # Cache holds the max (kv_actual + chunk) window across all users/iters, slab-aligned, >= 2 slabs.
    max_window = chunk_size_global * 2
    max_real_end = 0
    for g in groups:
        ka = prefill_len
        for v in g:
            max_window = max(max_window, ka + chunk_size_global)
            ka += v
            max_real_end = max(max_real_end, ka)
    if tight_cache:
        # Cache sized to the REAL tokens, not the padded window, so a late iteration's window runs past
        # the end of it -- the server's tail chunk. update_padded_kv_cache clamps the write and ring_mla
        # caps logical_n at the cache.
        write_end = -(-max_real_end // tile) * tile
        max_window = max(chunk_size_global * 2, write_end)
    seq_len_cache = ((max_window + chunk_size_global - 1) // chunk_size_global) * chunk_size_global
    if tight_cache:
        overruns = [
            ka
            for g in groups
            for ka in [prefill_len + sum(g[:i]) for i in range(len(g))]
            if ka + chunk_size_global > seq_len_cache
        ]
        assert overruns, (
            f"tight_cache scenario does not actually overrun: cache {seq_len_cache}, chunk "
            f"{chunk_size_global}, real end {max_real_end} -- no iteration's padded window passes the cache"
        )
        logger.info(
            f"tight_cache: cache {seq_len_cache} for {max_real_end} real tokens; "
            f"{len(overruns)} iteration(s) pad past it, worst {max(overruns) + chunk_size_global}"
        )

    if config_weights is not None:
        config, weights = config_weights
    elif use_pretrained:
        # MLA-only fixture: this driver uses nothing but the attention weights, and the full-layer one
        # cannot load Kimi-K3's MXFP4 MoE side.
        config, weights = request.getfixturevalue("pretrained_mla_layer_weights")
    else:
        config, weights = request.getfixturevalue("random_weights")
    config.max_seq_len = seq_len_cache
    kvpe_dim = config.kv_lora_rank + config.qk_rope_head_dim
    hidden_size = config.hidden_size
    # A roped GPU trace stores k_pe HF half-split while the device cache is Meta interleaved; under NoPE
    # (Kimi-K3) neither side rotates, so there is no basis difference to correct.
    trace_pe_interleave = use_trace and not getattr(config, "mla_use_nope", False)

    logger.info(
        f"chunked prefill: mesh={tuple(mesh_device.shape)} chunk={chunk_size_global} prefill={prefill_len} "
        f"iters={iters_isl} users={num_users} reference={reference} "
        f"weights={'pretrained' if use_pretrained else 'random'} seq_len_cache={seq_len_cache}"
    )

    # ---- per-user inputs + references. Each source provides hidden + (ref_out, ref_kvpe); the prior
    #      prefix KV is carved from that same reference (random for the functional, ref-less mode). ----
    users = []  # each: {group, total_len, hidden, ref_out|None, kv_prior|None, kv_post|None}
    for u in range(num_users):
        g = groups[u]
        total_len = prefill_len + sum(g)
        if reference == "trace":
            mi, mo, kv = load_trace(traces[u])
            assert total_len <= mi.shape[0], f"user {u}: prefill+iters {total_len} > trace len {mi.shape[0]}"
            hidden, ref_out, ref_kvpe = mi[:total_len], mo[:total_len], kv[:total_len]
        elif reference == "cpu":
            torch.manual_seed(42 + u)
            hidden = torch.randn(total_len, hidden_size, dtype=torch.bfloat16)
            ref_out, ref_kvpe = cpu_mla_reference(config, weights, hidden, layer_idx)
        else:  # None -> functional / perf, no reference
            torch.manual_seed(100 + u)
            hidden = torch.randn(total_len, hidden_size, dtype=torch.bfloat16)
            ref_out, ref_kvpe = None, None

        if prefill_len == 0:
            kv_prior = None
        elif ref_kvpe is not None:
            kv_prior = ref_kvpe[:prefill_len]  # preload the reference's prior KV (cpu or trace)
        else:
            kv_prior = torch.randn(prefill_len, kvpe_dim, dtype=torch.bfloat16)  # functional: random prefix
        users.append(
            dict(group=g, total_len=total_len, hidden=hidden, ref_out=ref_out, kv_prior=kv_prior, kv_post=ref_kvpe)
        )

    # ---- device setup ----
    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=layer_idx,
        seq_len=seq_len_cache,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=topology,
        is_chunked=True,
        active_seq_len=chunk_size_global,
        slot_num=num_users,
        layer_num=1,
        first_layer_idx=layer_idx,
        # None, not False: False would turn off a sparse variant's dedup.
        tp_shard_kv=True if tp_shard_kv else None,
        has_indexer=has_indexer,
    )
    rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    indexed_rope = rope_setup.get_rope_tensors_indexed(
        # tail_slack: an overrunning iteration still ropes its whole padded slab, so the table needs one
        # chunk of headroom (as the production transformer passes).
        cache_seq_len_global=seq_len_cache,
        chunk_size_global=chunk_size_global,
        tail_slack=tight_cache,
    )
    # Persistent, refreshed per chunk; None for every variant without a query temperature.
    llama4_scale_buf = rope_setup.make_llama4_scale_buffer(chunk_size_global)
    tt_kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BFP8_TILE,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len_cache,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=num_users,
        tp_axis=tp_axis if tp_shard_kv else None,
    )

    hidden_shard_dims = [None, None]
    hidden_shard_dims[tp_axis] = -1
    hidden_shard_dims[sp_axis] = -2
    out_concat_dims = [None, None]
    out_concat_dims[tp_axis] = -1
    out_concat_dims[sp_axis] = -2
    cache_shard_dims = [None, None]
    cache_shard_dims[sp_axis] = 2
    if tp_shard_kv:
        # A mapper can't split dim 2 over both axes, so TP rides dim 1.
        cache_shard_dims[tp_axis] = 1

    # ---- preload the prior prefix (trace or random) into each slot, block-cyclic ----
    if prefill_len > 0:
        logger.info(f"Preloading {prefill_len}-token prefix into {num_users} slot(s) (block-cyclic host->device)...")
        cache_host = torch.zeros(
            num_users,
            tp if tp_shard_kv else 1,
            seq_len_cache // (tp if tp_shard_kv else 1),
            kvpe_dim,
            dtype=torch.bfloat16,
        )
        for u in range(num_users):
            kv_prior = users[u]["kv_prior"]
            if trace_pe_interleave:
                # Same transform the post-run cache comparison applies (k_nope is basis-agnostic);
                # without it the preloaded prefix attends in the wrong basis.
                kv_prior = kv_prior.clone()
                d = kvpe_dim - config.kv_lora_rank
                pe = kv_prior[:, config.kv_lora_rank :]
                kv_prior[:, config.kv_lora_rank :] = torch.stack([pe[:, : d // 2], pe[:, d // 2 :]], dim=-1).reshape(
                    pe.shape[0], d
                )
            stripes = sp * tp if tp_shard_kv else sp
            bc = blockcyclic_cache_host(kv_prior, stripes, chunk_size_global, seq_len_cache, kvpe_dim)[0, 0]
            cache_host[u] = tp_stripe_major_cache(bc, sp, tp) if tp_shard_kv else bc.unsqueeze(0)
        cache_host_tt = ttnn.from_torch(
            cache_host,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=cache_shard_dims),
        )
        preload_cache(cache_host_tt, tt_kvpe_cache.storage)
        ttnn.synchronize_device(mesh_device)

    mesh_device.enable_program_cache()
    # Accumulated natural-order output per user (only the measured region is filled).
    out_accum = [torch.zeros(1, 1, users[u]["total_len"], hidden_size, dtype=torch.bfloat16) for u in range(num_users)]

    # ---- iterate: interleave users by local iter index (exercises cross-user isolation) ----
    det_failures = []
    n_iters = max(len(u["group"]) for u in users)
    logger.info(f"Starting DEVICE chunked prefill: up to {n_iters} iters x {num_users} user(s)")
    for i in range(n_iters):
        for u in range(num_users):
            g = users[u]["group"]
            if i >= len(g):
                continue
            isl = g[i]
            kv_actual = prefill_len + sum(g[:i])
            valid_end = kv_actual + isl
            total_len = users[u]["total_len"]

            positions = rotated_chip_positions(kv_actual, sp, chunk_local)
            flat = [positions[c][r] for c in range(sp) for r in range(chunk_local)]
            gather_idx = torch.tensor([min(gp, total_len - 1) for gp in flat], dtype=torch.long)
            chunk_in = users[u]["hidden"][gather_idx].clone()
            chunk_in[torch.tensor([gp >= valid_end for gp in flat])] = 0.0

            tt_h = ttnn.from_torch(
                chunk_in.reshape(1, 1, chunk_size_global, hidden_size),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=hidden_shard_dims
                ),
            )
            # Trace-safe metadata variant: build the runner's canonical metadata and hand it to forward
            # verbatim -- ttMLA threads it to all chunked ops (update/rope/zero_pad/ring_mla), which read
            # their per-chunk scalars on-device. The contract is a 3-tuple of separate 1-element uint32
            # tensors indexed as metadata[0]=slot_id, [1]=actual_start, [2]=actual_end -- NOT one packed
            # tensor. slot_id = cache_user_id (layer_num=1, so it is also the flat cache slot).
            kv_pad_metadata = None
            if use_metadata_tensor:
                scalars = tuple(
                    ttnn.from_torch(
                        torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
                        device=mesh_device,
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                    )
                    for val in (u, kv_actual, valid_end)
                )
                # 4th field is Mistral's query-scale buffer (None elsewhere), refreshed here by
                # write_chunk_metadata so the scalars and the scale advance together.
                kv_pad_metadata = ChunkMetadata(*scalars, llama4_scale_buf)
                write_chunk_metadata(
                    kv_pad_metadata,
                    (u, kv_actual, valid_end),
                    hf_config=config,
                    mesh_device=mesh_device,
                    chunk_size_global=chunk_size_global,
                    sp_axis=sp_axis,
                )

            # Metadata path: pass ONLY the per-element metadata operands (the runtime's _trace_metadata
            # equivalent) -- actual_start/actual_end are read on-device, so leave them None to prove
            # forward needs no host per-chunk scalars. cache_user_id is unused on this path (slot comes
            # from metadata[0]).
            # Determinism and the host-time gate re-issue the SAME forward on the same device inputs. forward takes
            # actual_start/cache_user_id from the caller, so a repeat rewrites the same cache slots
            # with the same data -- idempotent, like the repeated block() in test_prefill_block.
            def _forward():
                return mla_tt.forward(
                    hidden_states=tt_h,
                    rope_tensors=indexed_rope,
                    kvpe_cache=tt_kvpe_cache,
                    actual_start=None if use_metadata_tensor else kv_actual,
                    # Scalar path needs actual_end only when the window overruns; None otherwise keeps
                    # the existing scenarios writing the whole padded slab. (Metadata always carries it.)
                    actual_end=valid_end if (tight_cache and not use_metadata_tensor) else None,
                    cache_user_id=u,
                    metadata=kv_pad_metadata,
                )

            if check_chunk is not None:
                check_chunk(mla_tt, tt_h, chunk_in)
            if determinism_check:
                # On device (tests/measure/determinism.py): RUNS eager forwards and RUNS replays of a captured one,
                # each against the first, and the first replay against the first eager run. Collect rather than
                # assert: one report listing every non-deterministic (user, iter).
                failure = check_determinism(
                    mesh_device,
                    _forward,
                    lambda: TracedStep(
                        mesh_device,
                        _forward,
                        attach=mla_tt.set_trace_controller,
                        detach=lambda: mla_tt.set_trace_controller(None),
                    ),
                )
                logger.info(f"  user {u} iter {i}: determinism {'FAIL' if failure else 'PASS'}")
                if failure:
                    det_failures.append((u, i, failure))
            if host_times is not None:
                host_times["untraced"], host_times["traced"], host_times["trace_pcc"] = measure_host(
                    mesh_device,
                    _forward,
                    attach=mla_tt.set_trace_controller,
                    detach=lambda: mla_tt.set_trace_controller(None),
                )
            tt_out = _forward()
            out_flat = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    mesh_device, dims=out_concat_dims, mesh_shape=mesh_device.shape
                ),
            ).to(torch.bfloat16)[0, 0]
            if kv_pad_metadata is not None:
                # .scalars: field 3 is a persistent buffer allocated outside this loop, so a
                # blanket deallocate would free it before the next chunk reads it.
                for meta_tensor in kv_pad_metadata.scalars:
                    ttnn.deallocate(meta_tensor)

            assert torch.isfinite(out_flat).all(), f"user {u} iter {i}: non-finite output"
            valid_pairs = [(row, gp) for row, gp in enumerate(flat) if gp < valid_end]
            src = torch.tensor([row for row, _ in valid_pairs], dtype=torch.long)
            dst = torch.tensor([gp for _, gp in valid_pairs], dtype=torch.long)
            out_accum[u][0, 0, dst, :] = out_flat[src, :]

            if users[u]["ref_out"] is not None:
                _, msg = assert_with_pcc(
                    users[u]["ref_out"][kv_actual:valid_end].reshape(1, 1, isl, hidden_size),
                    out_accum[u][:, :, kv_actual:valid_end, :],
                    0.98,
                )
                rot = "rotated" if kv_actual % chunk_size_global != 0 else "aligned"
                logger.info(f"  user {u} iter {i} (kv_actual={kv_actual} isl={isl} {rot}): out PCC {msg}")
        ttnn.synchronize_device(mesh_device)
        ttnn.distributed_context_barrier()

    if host_times is not None:
        return

    if determinism_check:
        if det_failures:
            msg = "\n".join(f"user {u} iter {i}: {failure}" for u, i, failure in det_failures)
            pytest.fail(f"Chunked prefill is not deterministic:\n{msg}")
        logger.success(
            f"✓ Chunked prefill determinism: {RUNS} eager runs, {RUNS} replays and traced vs eager identical "
            f"for every forward ({n_iters} iter(s) x {num_users} user(s))"
        )
        return

    if reference is None:
        logger.success(f"✓ Functional chunked prefill ran ({num_users} user(s), finite output)")
        return

    # ---- per-user full-measured-region output PCC ----
    for u in range(num_users):
        if users[u]["ref_out"] is None:
            continue
        meas = out_accum[u][:, :, prefill_len:, :]
        ref_meas = users[u]["ref_out"][prefill_len:].reshape(1, 1, -1, hidden_size)
        _, msg = assert_with_pcc(ref_meas, meas, 0.98)
        logger.info(f"  user {u} full measured output PCC: {msg}")

    # ---- check the measured KV cache vs the reference. The rotation accumulates into the canonical
    #      block-cyclic layout, so blockcyclic_positions un-rotates the final cache (incl. partial
    #      chunks). k_nope is compared directly; k_pe is direct for the CPU ref (mla_reference is
    #      Meta-style) and for NoPE, re-interleaved for a roped GPU trace -- see trace_pe_interleave. ----
    if any(users[u]["kv_post"] is not None for u in range(num_users)):
        cache_flat, stripes = gather_cache_natural(
            tt_kvpe_cache.storage, mesh_device, tp_shard_kv, sp_axis=sp_axis
        )  # [num_users, seq_cache, kvpe]
        p = blockcyclic_positions(stripes, chunk_size_global, seq_len_cache)
        kv_lora = config.kv_lora_rank
        d = kvpe_dim - kv_lora
        for u in range(num_users):
            if users[u]["kv_post"] is None:
                continue
            nat = torch.empty(seq_len_cache, kvpe_dim, dtype=torch.float32)
            nat[p] = cache_flat[u]
            dev = nat[prefill_len : users[u]["total_len"]]
            ref = users[u]["kv_post"][prefill_len:].to(torch.float32)
            ref_pe = ref[:, kv_lora:]
            if trace_pe_interleave:  # HF half-split -> device Meta basis
                ref_pe = torch.stack([ref_pe[:, : d // 2], ref_pe[:, d // 2 :]], dim=-1).reshape(-1, d)
            _, nope_msg = assert_with_pcc(ref[:, :kv_lora], dev[:, :kv_lora], 0.98)
            if ref_pe.shape[-1] == 0:
                # A per-layer NoPE layer: the reference latent has no rope part, and the device's record keeps
                # the rope columns as zeros.
                nonzero = int(dev[:, kv_lora:].count_nonzero())
                assert nonzero == 0, f"user {u}: {nonzero} nonzero rope-column values in a NoPE layer's KV cache"
                pe_msg = "no rope part, device columns all zero"
            else:
                _, pe_msg = assert_with_pcc(ref_pe, dev[:, kv_lora:], 0.98)
            basis = "Meta-aligned" if trace_pe_interleave else "direct"
            logger.info(f"  user {u} KV cache PCC -- k_nope: {nope_msg}  k_pe[{basis}]: {pe_msg}")

    logger.success(f"✓ Chunked prefill passed ({'trace' if use_trace else 'cpu'} ref, {num_users} user(s))")


# ---------------------------------------------------------------------------------------------------
# Direct checks on the llama4 query-scale tensor. These read the tensor back off-device and compare it
# to rotated_chip_positions ground truth, INSTEAD of inferring correctness from an output PCC.
#
# Why not an output-PCC test: the query temperature moves full-output PCC by ~0.002 against this file's
# 0.98 gate (measured by disabling the device side: rot-allfull 0.9918 -> 0.9910, deep-50k+5k
# 0.9994 -> 0.9972). So every chunked scenario passes with the term absent, AND passes with it applied
# to the WRONG ROWS -- which is the bug this was written after finding. The first implementation used
# arange(start, start + chunk), correct only when `start` is slab-aligned; both scenarios used to
# "confirm" it happened to be slab-aligned, so neither could see it.
#
# Offsets cover aligned (0, 5120, 51200) and rotated (640 chip-aligned, 672 mid-chip straddle, 4480
# last chip, 6400 multi-slab) starts, each either crossing 8192 or sitting past it, so the scale
# actually varies across chips rather than being uniform.
@pytest.mark.parametrize("mesh_device", [(8, 4)], ids=["8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    ids=["line"],
    indirect=True,
)
@pytest.mark.parametrize("kv_actual", [0, 640, 672, 4480, 5120, 6400, 7680, 8192, 51200])
@pytest.mark.parametrize("route", ["host", "buffer", "runtime"])
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 is validated on Blackhole only")
@pytest.mark.timeout(0)
def test_llama4_query_scale_matches_rotated_positions(request, mesh_device, kv_actual, route, variant, device_params):
    """The per-chip scale values must match the positions those chips actually carry.

    All three delivery routes, because nothing else covers them:
      * "host"    -> ttMLA builds the tensor from a host actual_start (single-shot / scalar path).
      * "buffer"  -> refresh_llama4_scale writes the persistent buffer the traced path reads.
      * "runtime" -> TtPrefillRuntime's own writer, so the arguments it passes are covered too.

    The chunked scenarios cannot check any of this: an unrefreshed buffer holds ones, which is just
    "no scale", and that is inside the PCC gate's noise.
    """
    chunk_size_global = 5120
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    chunk_local = chunk_size_global // sp
    seq_len_cache = ((kv_actual + 2 * chunk_size_global) // chunk_size_global) * chunk_size_global

    config, weights = request.getfixturevalue("random_weights")
    config.max_seq_len = seq_len_cache

    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len_cache,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=ttnn.Topology.Linear,
        is_chunked=True,
        active_seq_len=chunk_size_global,
        slot_num=1,
        layer_num=1,
    )
    assert mla_tt._llama4_beta is not None, "llama_4_scaling_beta is not reaching ttMLA"

    if route == "host":
        tt_scale = mla_tt._llama4_scale(kv_actual, chunk_local, None)
    else:
        setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
        buf = setup.make_llama4_scale_buffer(chunk_size_global)
        assert buf is not None, "RotarySetup did not allocate the persistent buffer"
        if route == "buffer":
            refresh_llama4_scale(buf, config, mesh_device, kv_actual, chunk_size_global, sp_axis=sp_axis)
        else:
            # Nothing in-tree constructs a TtPrefillRuntime (it needs the full model and a trace
            # region), so a stub carrying the four attributes the method touches stands in for one.
            meta = tuple(
                ttnn.from_torch(
                    torch.tensor([0], dtype=torch.int64).reshape(1, 1, 1, 1),
                    device=mesh_device,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                )
                for _ in range(3)
            )
            write_chunk_metadata(
                ChunkMetadata(*meta, buf),
                (0, kv_actual, kv_actual + chunk_size_global),
                hf_config=config,
                mesh_device=mesh_device,
                chunk_size_global=chunk_size_global,
                sp_axis=sp_axis,
            )
            start_back = ttnn.to_torch(meta[1], mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            assert int(start_back.flatten()[0]) == kv_actual, "metadata[1] was not written"
        tt_scale = buf

    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    shard_dims[tp_axis] = 1  # head dim is replicated; concat and read one slice
    got = ttnn.to_torch(
        tt_scale, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
    )

    beta = mla_tt._llama4_beta
    orig_max = mla_tt._llama4_orig_max
    positions = rotated_chip_positions(kv_actual, sp, chunk_local)
    flat = torch.tensor([positions[c][r] for c in range(sp) for r in range(chunk_local)], dtype=torch.float32)
    want = 1.0 + beta * torch.log(1.0 + torch.floor(flat / orig_max))

    actual = got[0, 0, :, 0].float()
    n_distinct = int(want.unique().numel())
    logger.info(
        f"kv_actual={kv_actual} route={route}: {n_distinct} distinct scale value(s), "
        f"range [{want.min():.6f}, {want.max():.6f}]"
    )
    torch.testing.assert_close(actual, want.to(actual.dtype), rtol=0, atol=4e-3)

    # A uniform chunk cannot distinguish a correct row map from a permuted one, so pin which cases are
    # supposed to vary. A chunk varies iff it straddles a multiple of orig_max; sitting entirely inside
    # one window (kv_actual=8192 -> positions 8192..13311) is uniform and correct.
    straddles = (kv_actual // orig_max) != ((kv_actual + chunk_size_global - 1) // orig_max)
    assert (n_distinct > 1) == straddles, (
        f"kv_actual={kv_actual}: expected {'varying' if straddles else 'uniform'} scale, "
        f"got {n_distinct} distinct value(s)"
    )


# The rows above check the scale tensor's VALUES. None of them checks that it reaches tt_q: the 27
# direct rows call _llama4_scale itself, and the trace-replay row multiplies a synthetic q of its own.
# Deleting the multiply in _q_stem leaves every one of them green. This row closes that gap by running
# _q_stem twice, scale active and scale suppressed, and asserting the ratio between the two outputs is
# the scale itself -- so the wiring is covered rather than inferred. Output PCC cannot do this job, for
# the same reason given above: the temperature moves full-output PCC by ~0.002 against a 0.98 gate.
@pytest.mark.parametrize("mesh_device", [(8, 4)], ids=["8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    ids=["line"],
    indirect=True,
)
# Past 8192, so the scale is not 1.0 and the assertion can actually fail. At 5120 the scale is exactly
# 1.0 and this test would pass with the multiply deleted.
@pytest.mark.parametrize("kv_actual", [25600], ids=["past_8192"])
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 is validated on Blackhole only")
@pytest.mark.timeout(0)
def test_llama4_query_scale_is_applied_in_q_stem(request, mesh_device, kv_actual, variant, device_params):
    """The query temperature must be applied to tt_q, not merely computed correctly."""
    chunk_size_global = 5120
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    chunk_local = chunk_size_global // sp
    seq_len_cache = ((kv_actual + 2 * chunk_size_global) // chunk_size_global) * chunk_size_global

    config, weights = request.getfixturevalue("random_weights")
    config.max_seq_len = seq_len_cache

    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len_cache,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=ttnn.Topology.Linear,
        is_chunked=True,
        active_seq_len=chunk_size_global,
        slot_num=1,
        layer_num=1,
    )
    assert mla_tt._llama4_beta is not None, "llama_4_scaling_beta is not reaching ttMLA"

    rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False)
    rope_tensors = rope_setup.get_rope_tensors_indexed(
        cache_seq_len_global=seq_len_cache, chunk_size_global=chunk_size_global
    )

    # _q_stem deallocates qr, so build one input per call from the same host tensor.
    torch.manual_seed(0)
    qr_host = torch.randn(1, 1, chunk_local, config.q_lora_rank, dtype=torch.float32)

    def _q_stem_output(apply_scale: bool):
        qr = ttnn.from_torch(
            qr_host,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        saved = mla_tt._llama4_beta
        if not apply_scale:
            mla_tt._llama4_beta = None  # skips the multiply in _q_stem
        try:
            out = mla_tt._q_stem(qr, rope_tensors, kv_actual, chunk_local, metadata=None)
        finally:
            mla_tt._llama4_beta = saved
        shard_dims = [None, None]
        shard_dims[sp_axis] = 2
        shard_dims[tp_axis] = 1
        return ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
        ).float()

    scaled = _q_stem_output(apply_scale=True)
    plain = _q_stem_output(apply_scale=False)

    beta, orig_max = mla_tt._llama4_beta, mla_tt._llama4_orig_max
    positions = rotated_chip_positions(kv_actual, sp, chunk_local)
    flat = torch.tensor([positions[c][r] for c in range(sp) for r in range(chunk_local)], dtype=torch.float32)
    want = 1.0 + beta * torch.log(1.0 + torch.floor(flat / orig_max))
    assert want.min() > 1.0, f"kv_actual={kv_actual} produced scale 1.0; the test cannot fail as written"

    # ttMLA applies the scale to the q_a latent, upstream of q_b_proj, wkv_b1 and RoPE, so each output
    # element is a long dot product of rounded scaled inputs. An element-wise scaled/plain ratio is
    # then noisy wherever that dot product nearly cancels. Compare per row (= per position, where the
    # scale is constant) with the least-squares ratio <scaled, plain> / <plain, plain> instead: it is
    # the scale when the multiply is wired, and 1.0 when it is not.
    ref = plain[0, :, :, :].permute(1, 0, 2).reshape(plain.shape[2], -1)  # [rows, heads * width]
    got = scaled[0, :, :, :].permute(1, 0, 2).reshape(scaled.shape[2], -1)
    ratio = (got * ref).sum(-1) / (ref * ref).sum(-1)
    logger.info(
        f"kv_actual={kv_actual}: expected scale range [{want.min():.6f}, {want.max():.6f}], "
        f"observed per-row ratio range [{ratio.min():.6f}, {ratio.max():.6f}]"
    )
    torch.testing.assert_close(ratio, want.to(ratio.dtype), rtol=1e-2, atol=0)


# ---------------------------------------------------------------------------------------------------
# Does a CAPTURED trace read the scale buffer's live contents, or a capture-time snapshot?
#
# That one ttnn semantic is why the traced path uses a persistent buffer refreshed per chunk instead of
# a host-built tensor. If a replay saw a snapshot, every chunk after the captured one would silently
# carry the captured chunk's temperature, and the chunked PCC gate could not see it.
#
# Deliberately a two-op trace, not a full MLA forward: attention at a 51200-token offset reads 51200
# tokens of prior KV, so a replay-vs-eager comparison there has to preload the cache identically before
# each measured run -- which tests cache bookkeeping on top of the thing actually in question.
#
# Offsets 0 (scale 1.0) and 51200 (1.194591) are 19% apart and each uniform across the chunk, so a
# snapshot and a live read are unmistakable and no rotation reasoning is needed to read the result.
@pytest.mark.parametrize("mesh_device", [(8, 4)], ids=["8x4"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 16 * 1024 * 1024}],
    ids=["line"],
    indirect=True,
)
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 is validated on Blackhole only")
@pytest.mark.timeout(0)
def test_llama4_scale_buffer_is_live_under_trace_replay(request, mesh_device, variant, device_params):
    """A replay must pick up a refreshed scale buffer, and must not change without one."""
    chunk_size_global = 5120
    sp_axis, tp_axis = 0, 1
    off_a, off_b = 0, 51200
    seq_len_cache = ((off_b + 2 * chunk_size_global) // chunk_size_global) * chunk_size_global

    config, _ = request.getfixturevalue("random_weights")
    config.max_seq_len = seq_len_cache
    scale_buf = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).make_llama4_scale_buffer(
        chunk_size_global
    )
    assert scale_buf is not None, "RotarySetup did not allocate the persistent buffer"

    rope_scaling = config.rope_scaling
    beta, orig_max = rope_scaling["llama_4_scaling_beta"], rope_scaling["original_max_position_embeddings"]
    expect = {off: 1.0 + beta * math.log(1.0 + off // orig_max) for off in (off_a, off_b)}
    assert expect[off_a] != expect[off_b], "offsets must differ in scale or this test proves nothing"

    # The operand stands in for what ttMLA scales: the normed q_a latent, [1, 1, S, q_lora_rank],
    # SP-sharded on the sequence and replicated across TP (see rope._llama4_scale_geometry). The read
    # back concatenates the replicated TP copies on dim 1 and keeps one.
    in_dims = [None, None]
    in_dims[sp_axis] = 2
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    shard_dims[tp_axis] = 1
    q = ttnn.from_torch(
        torch.ones(1, 1, chunk_size_global, config.q_lora_rank, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=in_dims),
    )

    refresh_llama4_scale(scale_buf, config, mesh_device, off_a, chunk_size_global, sp_axis=sp_axis)
    out = ttnn.multiply(q, scale_buf)  # warm/compile before recording
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = ttnn.multiply(q, scale_buf)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    def replayed():
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        got = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
        )
        return got[0, 0, :, 0].float()

    try:
        at_a = replayed()
        torch.testing.assert_close(
            at_a, torch.full_like(at_a, expect[off_a]), rtol=0, atol=4e-3, msg="replay at the captured offset is wrong"
        )

        refresh_llama4_scale(scale_buf, config, mesh_device, off_b, chunk_size_global, sp_axis=sp_axis)
        at_b = replayed()
        logger.info(f"trace replay: offset {off_a} -> {at_a[0]:.6f}, offset {off_b} -> {at_b[0]:.6f}")
        torch.testing.assert_close(
            at_b,
            torch.full_like(at_b, expect[off_b]),
            rtol=0,
            atol=4e-3,
            msg=(
                f"after refreshing to offset {off_b} a replay still produced {at_b[0]:.6f} (expected "
                f"{expect[off_b]:.6f}); the captured graph reads a capture-time SNAPSHOT, so the "
                "persistent-buffer design does not hold and the traced path needs the position math "
                "evaluated on-device instead"
            ),
        )

        torch.testing.assert_close(replayed(), at_b, rtol=0, atol=0, msg="replay is not deterministic")
    finally:
        ttnn.release_trace(mesh_device, tid)


# Functionality scenarios (id, kwargs) -- PURE FUNCTIONALITY: no mesh, no reference. Mesh and
# reference are SEPARATE pytest axes below (chunk=5120 is valid for sp in {2,4,8}), so the same
# scenario runs on any mesh and is validated against either ground truth (or run functional) without
# duplicating the case.
_CHUNKED_SCENARIOS = (
    [(f"rot-{rid}", dict(iters_isl=lst)) for rid, lst in zip(ROTATED_VALID_IDS, ROTATED_VALID_LISTS)]
    # One representative case packing the most sp=8 edges: iter0 aligned partial, iter1 rotated
    # chip-aligned (offset=0) partial, iter2 rotated mid-chip straddle (offset=32) + multi-slab + full.
    # NOTE: ids must not nest as substrings, else `-k <id>` can't isolate one (pytest -k is substring).
    # Convention: "-Nu" = N users. "maxedge"/"deep" are intentional families (single- + multi-user).
    + [("maxedge-1u", dict(iters_isl=[2560, 2592, 5120]))]
    # One aligned full chunk, no padding and no rotation -- the determinism baseline, where a repeat
    # diff can only come from the device, not from the pad/rotate bookkeeping maxedge exercises.
    + [("plain-5k", dict(iters_isl=[5120]))]
    + [
        ("production-50k+5k", dict(iters_isl=[5120] * 11)),
        ("fullchunk-2u", dict(iters_isl=[5120] * 4, num_users=2)),
        # Multi-user WITH padding/rotation: each user runs the full maxedge pattern in its own slot
        # (partition splits [..]*2 into one maxedge per user), exercising rotation + cross-user isolation.
        ("maxedge-2u", dict(iters_isl=[2560, 2592, 5120] * 2, num_users=2)),
        # Tail chunk padding PAST the cache end: each iter leaves a tile of pad, so kv_actual drifts and
        # the final 32-token iter's window ends 5056 past the 10240 cache while its real tokens fit. Only
        # a drifted start can overrun. See tight_cache in the driver.
        ("padoverflow-1u", dict(iters_isl=[5120 - 32] * 2 + [32], tight_cache=True)),
        ("deep-50k+5k", dict(iters_isl=[5120], prefill_len=50 * 1024)),
        ("deep-2u", dict(iters_isl=[5120, 5120], prefill_len=50 * 1024, num_users=2)),
    ]
)


@pytest.mark.parametrize(
    "mesh_device,device_params,sp_axis",
    [
        pytest.param((2, 2), fabric2d_device_params(**_CHUNKED_DEVICE_PARAMS), 0, id="fabric2d-2x2"),
        pytest.param((2, 4), fabric2d_device_params(**_CHUNKED_DEVICE_PARAMS), 0, id="fabric2d-2x4"),
        # high_bw_all_gather parks readiness/completion semaphores in L1_SMALL. On 8x4 the
        # fallback fragments general L1 enough that a later op's static circular buffers collide.
        #
        pytest.param((8, 4), torus_xy_device_params(**_CHUNKED_DEVICE_PARAMS), 0, id="torus-xy-8x4"),
        # One 4x4 prefill stage (a Galaxy tray half): SP=4 on the axis-1 ring, TP=4 on the axis-0 line.
        pytest.param(
            (4, 4),
            torus_x_device_params(**_CHUNKED_DEVICE_PARAMS),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp1",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(l1_small_size=1152),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4-sp1",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("reference", ["cpu", "trace", None], ids=["cpu", "trace", "func"])
@pytest.mark.parametrize("kwargs", [kw for _, kw in _CHUNKED_SCENARIOS], ids=[sid for sid, _ in _CHUNKED_SCENARIOS])
@pytest.mark.parametrize(
    "variant",
    ["kimi_k2_7", "kimi_k3", "mistral_small_4"],
    indirect=True,
    # Name the Kimi generation explicitly. pytest -k is substring-based, so the ids must stay
    # disjoint: "k2_7" and "k3" cannot cross-match, whereas a bare "kimi" id would match both
    # generations and silently widen every `-k` selector (CI yaml, tests/perf/test_mla_perf.py).
    # "mistral4" matches the transformer/block rows' id, so one `-k mistral4` selects this model
    # across all three; `-k mistral` still finds it, and no other variant here shares the prefix.
    ids=["k2_7", "k3", "mistral4"],
)
@pytest.mark.parametrize("use_metadata_tensor", [False, True], ids=["scalar", "metadata"])
@pytest.mark.parametrize("determinism_check", [False, True], ids=["no_determinism", "with_determinism"])
@pytest.mark.parametrize("tp_shard_kv", [False, True], ids=["sp_only", "tp_sharded"])
@pytest.mark.timeout(0)
def test_mla_chunked_prefill(
    request,
    mesh_device,
    sp_axis,
    kwargs,
    reference,
    device_params,
    variant,
    use_metadata_tensor,
    determinism_check,
    tp_shard_kv,
):
    """Unified chunked-prefill driver crossed with independent mesh and reference axes. Each
    functionality scenario (rotation edges, production depth, multi-user, deep prefix) runs on any mesh
    and is validated against the CPU torch reference ('cpu'), the GPU trace ('trace', asserts if the
    variant has no registered trace), or run with no reference ('func'). Select with e.g.
    -k 'maxedge-1u and trace and 8x4'. See _run_chunked_prefill.

    Real weights on the CPU-reference path: point the variant's HF env var (KIMI_K2_7_HF_MODEL /
    KIMI_K3_HF_MODEL) at a checkpoint to validate the chunked path against the CPU torch reference
    with pretrained weights instead of random. create_mla_reference is config-driven and
    architecture-agnostic (Kimi's YaRN/theta flow through, absorbed-MLA math matches the variant's own
    reference), so this works for both variants. It complements the GPU-trace path, which only
    replays full-chunk iters and so never exercises real weights across the rotation/partial-chunk edge
    scenarios that the cpu path covers. Without the env var, fall back to random. kimi_k2_7 has no
    registered golden MLA trace (https://github.com/tenstorrent/tt-metal/issues/54973), so selecting
    'trace' for it fails rather than silently passing; it runs the cpu and func paths, otherwise the
    same config-driven driver on any arch/mesh.

    kimi_k3 (NoPE + output gate, 96 heads) runs 'scalar' only -- 'metadata' is skipped explicitly
    below. Unlike kimi_k2_7 it runs 'trace', taking real weights from layer 3 via
    variant.pretrained_mla_layer. Its rotation scenarios still matter: rotation comes from the
    block-cyclic cache write and the causal offset, not from RoPE."""
    # Per-variant, not module-level: two CI selectors for this test are variant-unqualified, so
    # without this a kimi_k3 case would run on Wormhole T3K where it has never been validated.
    if variant.name == "kimi_k3" and not is_blackhole():
        pytest.skip("kimi_k3 is validated on Blackhole only")
    # The metadata contract serves the trace-safe runtime (inbound_socket_service_sync feeds forward
    # tt_metadata directly). K3 has no runtime -- build_runtime/allocate_kv_cache deliberately raise
    # -- so the path is unreachable for it and passes only via the shared arch-agnostic ttMLA.forward.
    # Incidental, not a K3 guarantee; re-enable when K3 has a runtime that actually feeds metadata.
    if variant.name == "kimi_k3" and use_metadata_tensor:
        pytest.skip("kimi_k3 has no runtime, so the metadata (device-scalar) path is unreachable for it")
    # Same reason as K3's: the variant-unqualified CI selectors for this test would otherwise run
    # Mistral on Wormhole T3K, where it has never been brought up.
    if variant.name == "mistral_small_4" and not is_blackhole():
        pytest.skip("mistral_small_4 is validated on Blackhole only")
    # Variant-agnostic, not a name check: mla_trace_defaults is the adapter's own declaration that
    # no golden was ever recorded ("Empty = ..." in adapter.py), which is exactly the condition the
    # assert in _run_chunked_prefill reports. Skipping up front reads as out of scope instead of as
    # a hard failure, and any future variant without a trace is covered without editing this file.
    # Mistral is the case that needs it today; 'cpu' and 'func' cover all 13 scenarios between them.
    if reference == "trace" and not variant.mla_trace_defaults:
        pytest.skip(f"no golden MLA trace recorded for {variant.name}; use reference='cpu' or 'func'")
    # Opt into real weights on the cpu path when the variant's checkpoint env var is set. The "trace"
    # path already forces pretrained; "func" is ref-less so weights don't matter. The pretrained
    # fixture skips the test if the env var is set but the checkpoint is incomplete.
    if reference == "cpu" and os.environ.get(variant.env_var) and not kwargs.get("use_pretrained"):
        kwargs = {**kwargs, "use_pretrained": True}
    topology = per_axis_topology(device_params["fabric_config"])
    _run_chunked_prefill(
        request,
        mesh_device,
        reference=reference,
        topology=topology,
        use_metadata_tensor=use_metadata_tensor,
        determinism_check=determinism_check,
        tp_shard_kv=tp_shard_kv,
        sp_axis=sp_axis,
        **kwargs,
    )


# ---------------------------------------------------------------------------------------------------
# Direct Q (config.q_lora_rank None, Mistral Large 4): q = q_proj(hidden), with no q latent.
#
# The layer under test is Mistral Large 4's attention with ONLY its direct-Q difference: dense (no
# indexer), RoPE on, own KV, no SSMax, no LeRoPE. The other differences are separate features that
# ttMLA refuses until they exist (ttMLA.check_supported), so the full model config cannot build a
# layer yet. The CPU side is MLAReference, whose q_lora_rank-None branch is the same q_proj -> heads
# -> [nope | rope] split as transformers' MistralLarge4TextAttention.
#
# Weights are synthetic (the checkpoint's reader is another work item), so this catches a wrong
# projection, head order or shard order, not numeric sensitivity to the real weights.
_ML4_FABRIC_PAYLOAD = moe_block_fabric_payload_size(MistralLarge4Config, moe_fabric_payload(MistralLarge4Config))
# (hidden_size, num_attention_heads, chunk, valid tokens per chunk). "reduced" runs a full and a
# half-padded chunk; "ml4" is the model's width, head count and 4x4-stage chunk (640 rows per chip
# group), with a second chunk that attends to the first through the cache.
_DIRECT_Q_CASES = {
    "reduced": (1536, 16, 640, [640, 320]),
    "ml4": (MistralLarge4Config.EMB_SIZE, MistralLarge4Config.NUM_ATTENTION_HEADS, 2560, [2560, 2560]),
    # A sparse (indexer) layer's reduced case: sparse attention holds every head on each chip, 32 at least.
    "reduced-sparse": (1536, 32, 1024, [1024, 1024]),
}


# Relative error norm allowed between _q_direct and hidden @ q_proj^T on the host's bf16 weights. Measured 0.0087
# at both cases (the device holds q_proj as bfloat8_b), so a scale error of 2% or more fails.
DIRECT_Q_PROJECTION_MAX_REL_ERROR = 0.02


def direct_q_config_weights(case, layer_idx=0):
    """(config, weights) for a direct-Q case: Mistral Large 4's attention config without SSMax and LeRoPE, and
    seeded random weights in the HF attention's key names and shapes for layer `layer_idx`. The config keeps the
    model's per-layer schedules: layer 0 is a RoPE layer, layer 3 a NoPE layer, whose q is nope only and whose
    latent has no rope part (HF MistralLarge4TextAttention)."""
    hidden_size, num_heads, _, _ = _DIRECT_Q_CASES[case]
    config = mistral_large_4_hf_config()
    config.hidden_size = hidden_size
    config.num_attention_heads = num_heads
    config.ssmax_scaling = False
    config.lerope = False
    config.attention_dropout = 0.0  # read by the reference attention only
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    uses_rope = config.no_rope_layers[layer_idx]
    rope_dim = config.qk_rope_head_dim if uses_rope else 0
    nope_dim = qk_head_dim - rope_dim
    generator = torch.Generator().manual_seed(4)

    def linear(out_features, in_features):
        return (torch.randn(out_features, in_features, generator=generator) * 0.02).to(torch.bfloat16)

    weights = {
        "q_proj.weight": linear(num_heads * qk_head_dim, hidden_size),
        "kv_a_proj_with_mqa.weight": linear(config.kv_lora_rank + rope_dim, hidden_size),
        "kv_a_layernorm.weight": torch.ones(config.kv_lora_rank, dtype=torch.bfloat16),
        "kv_b_proj.weight": linear(num_heads * (nope_dim + config.v_head_dim), config.kv_lora_rank),
        "o_proj.weight": linear(hidden_size, num_heads * config.v_head_dim),
    }
    return config, weights


def _check_direct_q_projection(mla_tt, tt_h, chunk_in, q_proj_weight):
    """_q_direct against hidden @ q_proj^T on the host: each TP rank must hold its own heads' columns, summed over
    every rank's slice of the hidden state. PCC alone would pass a scaled result, so the error norm is bounded too."""
    mesh_device = mla_tt.mesh_device
    concat_dims = [None, None]
    concat_dims[mla_tt.tp_axis] = -1
    concat_dims[mla_tt.sp_axis] = -2
    tt_q = mla_tt._q_direct(tt_h)
    q = ttnn.to_torch(
        tt_q, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=mesh_device.shape)
    ).to(torch.float32)[0, 0]
    ttnn.deallocate(tt_q)
    expected = chunk_in.to(torch.float32) @ q_proj_weight.to(torch.float32).T
    # A per-layer NoPE layer's device rows carry zero rope columns after each head's q (ttMLA.layer_config).
    rows, heads = q.shape[0], mla_tt.num_heads
    q = q.reshape(rows, heads, -1)
    width = expected.shape[-1] // heads
    nonzero = int(q[..., width:].count_nonzero())
    assert nonzero == 0, f"{nonzero} nonzero values in the padded rope columns of q"
    q = q[..., :width].reshape(rows, heads * width)
    assert q.shape == expected.shape, f"q {tuple(q.shape)} vs hidden @ q_proj^T {tuple(expected.shape)}"
    _, msg = assert_with_pcc(expected, q, 0.9999)
    rel = ((q - expected).norm() / expected.norm()).item()
    logger.info(f"  direct-Q projection: PCC {msg}, relative error {rel:.5f}")
    assert rel < DIRECT_Q_PROJECTION_MAX_REL_ERROR, f"direct-Q projection relative error {rel:.5f}"


# One 4x4 prefill stage (a Galaxy tray half) as Mistral Large 4 lays it out: SP=4 on the axis-0 line,
# TP=4 on the axis-1 ring, the fabric opened at the model's packet size.
_ML4_STAGE_4X4 = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (4, 4),
            torus_x_device_params(fabric_payload_size=_ML4_FABRIC_PAYLOAD, **_CHUNKED_DEVICE_PARAMS),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "case,check",
    [("reduced", "accuracy"), ("ml4", "accuracy"), ("ml4", "determinism")],
    ids=["reduced-accuracy", "ml4-accuracy", "ml4-determinism"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_direct_q_chunked_prefill(request, mesh_device, device_params, case, check):
    """Direct-Q ttMLA on device against the CPU MLA reference: the q_proj projection itself (first chunk), the
    attention output of every chunk and the KV cache; or, for `determinism`, repeated eager and replayed forwards."""
    _, _, chunk, iters_isl = _DIRECT_Q_CASES[case]
    config, weights = direct_q_config_weights(case)
    checked = []

    def check_first_chunk(mla_tt, tt_h, chunk_in):
        if not checked:
            _check_direct_q_projection(mla_tt, tt_h, chunk_in, weights["q_proj.weight"])
            checked.append(True)

    accuracy = check == "accuracy"
    _run_chunked_prefill(
        request,
        mesh_device,
        iters_isl=iters_isl,
        reference="cpu" if accuracy else None,
        chunk_size_global=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        determinism_check=not accuracy,
        sp_axis=0,
        config_weights=(config, weights),
        has_indexer=False,
        check_chunk=check_first_chunk if accuracy else None,
    )
    assert checked or not accuracy, "the direct-Q projection check did not run"


# ---------------------------------------------------------------------------------------------------
# Per-layer NoPE (config.no_rope_layers, Mistral Large 4: every 4th layer). The layer under test is the
# model's layer 3 from the same config as the direct-Q test above, whose layer 0 is the RoPE-layer row.
# Built from the model's config and the layer index alone: ttMLA and MLAReference each read the schedule.
# The reference builds HF's NoPE layer (no rope columns anywhere, a 512-wide latent); the device keeps
# zero rope columns (ttMLA.layer_config), so its cache record and query rows are as wide as a RoPE layer's.
_NOPE_LAYER = 3
_MLA_PCC_GATE = 0.98  # _run_chunked_prefill's output and KV gate


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "case,check",
    [("reduced", "accuracy"), ("ml4", "accuracy"), ("ml4", "determinism")],
    ids=["reduced-accuracy", "ml4-accuracy", "ml4-determinism"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_nope_layer_chunked_prefill(request, mesh_device, device_params, case, check):
    """A per-layer NoPE layer on device against the CPU MLA reference: what the layer was built as, its q
    projection (first chunk), the attention output of every chunk and the KV cache (latent against the
    reference, rope columns zero); or, for `determinism`, repeated eager and replayed forwards."""
    _, _, chunk, iters_isl = _DIRECT_Q_CASES[case]
    config, weights = direct_q_config_weights(case, _NOPE_LAYER)
    assert not config.no_rope_layers[_NOPE_LAYER] and config.kv_source_layers[_NOPE_LAYER] == _NOPE_LAYER
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    checked = []

    def check_first_chunk(mla_tt, tt_h, chunk_in):
        if checked:
            return
        # PCC cannot see a wrong softmax scale, so the scale is checked as a value: the model's qk width,
        # not the padded rows' (qk_head_dim + qk_rope_head_dim).
        assert mla_tt.scale == qk_head_dim**-0.5, f"softmax scale {mla_tt.scale} != {qk_head_dim}**-0.5"
        assert mla_tt._use_nope and mla_tt._apply_rope == mla_tt._apply_rope_none, "the layer was built with a rotation"
        assert (mla_tt.qk_nope_head_dim, mla_tt.qk_rope_head_dim) == (qk_head_dim, config.qk_rope_head_dim)
        _check_direct_q_projection(mla_tt, tt_h, chunk_in, weights["q_proj.weight"])
        checked.append(True)

    accuracy = check == "accuracy"
    _run_chunked_prefill(
        request,
        mesh_device,
        iters_isl=iters_isl,
        reference="cpu" if accuracy else None,
        chunk_size_global=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        determinism_check=not accuracy,
        sp_axis=0,
        config_weights=(config, weights),
        has_indexer=False,
        check_chunk=check_first_chunk,
        layer_idx=_NOPE_LAYER,
    )
    assert checked, "the NoPE layer checks did not run"


@_ML4_STAGE_4X4
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_rope_layer_built_without_rotation_fails_the_gate(
    request, mesh_device, device_params, monkeypatch, expect_error
):
    """Mutation control for the rows above and the direct-Q rows: the RoPE layer's weights on a device layer
    built without the rotation (same shapes, RoPE dropped) must fail the PCC gate against the RoPE reference.
    (The reverse, a NoPE layer's weights on a RoPE layer, does not load: the shapes differ.)"""
    _, _, chunk, iters_isl = _DIRECT_Q_CASES["reduced"]
    config, weights = direct_q_config_weights("reduced")
    unrotated = copy.copy(config)
    unrotated.no_rope_layers = None
    unrotated.mla_use_nope = True  # Kimi K3's flag: the rope columns stay, unrotated

    reference = cpu_mla_reference  # the driver's name for it is replaced below

    def rope_reference(device_config, weights, hidden, layer_idx):
        rotated = copy.copy(device_config)  # as the driver sized it (max_seq_len)
        rotated.mla_use_nope = False
        return reference(rotated, weights, hidden, layer_idx)

    monkeypatch.setattr(sys.modules[__name__], "cpu_mla_reference", rope_reference)
    # assert_with_pcc's message is the PCC itself, so any other assertion does not match.
    with expect_error(AssertionError, r"^-?\d\.\d+$") as failure:
        _run_chunked_prefill(
            request,
            mesh_device,
            iters_isl=iters_isl,
            reference="cpu",
            chunk_size_global=chunk,
            topology=per_axis_topology(device_params["fabric_config"]),
            sp_axis=0,
            config_weights=(unrotated, weights),
            has_indexer=False,
        )
    pcc = float(str(failure.value))
    logger.info(f"RoPE layer without rotation: PCC {pcc:.4f} against the RoPE reference (gate {_MLA_PCC_GATE})")
    assert pcc < _MLA_PCC_GATE


@_ML4_STAGE_4X4
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_single_shot_nope_and_rope_layers_share_ring_buffers(mesh_device, device_params):
    """Single-shot (not chunked) dense layers share one set of ring-attention K/V buffers (TT_CCL), a per-layer
    NoPE layer included: its wider q heads (qk_nope + 2 * qk_rope) change only the empty joint_q."""
    _, _, chunk, _ = _DIRECT_Q_CASES["reduced"]
    layers = {}
    for layer_idx in (0, _NOPE_LAYER):
        config, weights = direct_q_config_weights("reduced", layer_idx)
        config.max_seq_len = chunk
        layers[layer_idx] = ttMLA(
            config,
            weights,
            mesh_device,
            layer_idx=layer_idx,
            seq_len=chunk,
            sp_axis=0,
            tp_axis=1,
            topology=per_axis_topology(device_params["fabric_config"]),
            has_indexer=False,
        )
    rope, nope = layers[0], layers[_NOPE_LAYER]
    assert nope.qk_head_dim > rope.qk_head_dim, (nope.qk_head_dim, rope.qk_head_dim)
    for name in ("persistent_k_output_buffer", "persistent_v_output_buffer", "joint_kv", "joint_v"):
        assert getattr(nope, name) is getattr(rope, name), f"{name} is not shared"
    assert nope.joint_q.shape[-1] == nope.qk_head_dim and rope.joint_q.shape[-1] == rope.qk_head_dim


# ---------------------------------------------------------------------------------------------------
# SSMax query scaling and LeRoPE (Mistral Large 4). The CPU reference is MLAReference, checked against the HF
# classes at d57e2f176b7 (tt_metal_tracker-5nmd.4.5 record; that check is not in the tree).
#
# The output PCC gate alone does not certify SSMax: measured on the CPU reference at the reduced case,
# an SSMax factor built from chunk-local positions leaves the second chunk's output at PCC 0.9925
# against the true one, above the 0.98 gate. So the assembled query itself is compared as values, the
# device's (scaled, absorbed, rotated) rows against the same rows computed on the host from the chunk's
# input and its global positions; the mutation tests below must fail that comparison.
_SSMAX_LEROPE_Q_GATE = "SSMax/LeRoPE query"
# Worst head's relative error norm allowed, per part of the query. Clean device values are in the test's log.
SSMAX_LEROPE_QUERY_MAX_REL_ERROR = 0.03


def ssmax_lerope_config_weights(case, layer_idx=0):
    """direct_q_config_weights with the model's SSMax and LeRoPE on: a per-head scale and bias and the model's
    alpha, seeded over the ranges of the released checkpoint (scale -0.08..0.17, bias 0.9..1.2, exp(alpha)
    0.70..2.54), so the factor falls and rises with position across heads."""
    config, weights = direct_q_config_weights(case, layer_idx)
    config.ssmax_scaling = True
    config.lerope = True
    generator = torch.Generator().manual_seed(8)

    def uniform(n, low, high):
        return torch.empty(n).uniform_(low, high, generator=generator)

    config.lerope_alpha = uniform(config.qk_rope_head_dim // 2, math.log(0.70), math.log(2.54))
    weights["softmax_scaling.scale"] = uniform(config.num_attention_heads, -0.08, 0.17).to(torch.bfloat16)
    weights["softmax_scaling.bias"] = uniform(config.num_attention_heads, 0.9, 1.2).to(torch.bfloat16)
    return config, weights


def _lerope_rotate(config, x, positions):
    """x [rows, ..., rope] rotated as HF MistralLarge4TextRotaryEmbedding rotates it, in the device's interleaved
    pair order: pair i = columns (2i, 2i + 1) by the float32 angle position * (yarn inv_freq_i * exp(alpha_i))."""
    from models.demos.deepseek_v3.reference.modeling_deepseek import DeepseekV3YarnRotaryEmbedding

    rope_scaling = config.rope_scaling
    inv_freq = DeepseekV3YarnRotaryEmbedding(
        dim=config.qk_rope_head_dim,
        max_position_embeddings=1,
        base=config.rope_theta * 1.0,
        device="cpu",
        scaling_factor=rope_scaling["factor"],
        original_max_position_embeddings=rope_scaling["original_max_position_embeddings"],
        beta_fast=rope_scaling["beta_fast"],
        beta_slow=rope_scaling["beta_slow"],
    ).inv_freq.float()
    angle = positions.float()[:, None] * (inv_freq * config.lerope_alpha.float().exp())
    shape = (-1,) + (1,) * (x.dim() - 2) + (angle.shape[-1],)
    cos, sin = angle.cos().reshape(shape), angle.sin().reshape(shape)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def _expected_ssmax_lerope_query(config, weights, layer_idx, hidden, positions, ssmax=True):
    """HF MistralLarge4TextAttention's query for `hidden` [rows, hidden_size] at `positions` [rows], in the form
    ttMLA._q_heads returns it: [rows, heads, kv_lora_rank + qk_rope_head_dim] = each head's nope columns absorbed
    through its kv_b_proj rows, then its rotated rope columns (zeros on a NoPE layer), all times the head's SSMax
    factor scale_h * ln(pos + 1) + bias_h (`ssmax` False leaves the factor out). The factor's inputs are rounded
    to bf16 as HF's are; the arithmetic is float32."""
    heads = config.num_attention_heads
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    rope_dim = config.qk_rope_head_dim if config.no_rope_layers[layer_idx] else 0
    nope_dim = qk_head_dim - rope_dim
    rows = hidden.shape[0]
    q = (hidden.float() @ weights["q_proj.weight"].float().T).reshape(rows, heads, qk_head_dim)
    if ssmax:
        log_pos = (positions + 1).float().log().to(torch.bfloat16).float()
        scale, bias = weights["softmax_scaling.scale"].float(), weights["softmax_scaling.bias"].float()
        q = q * (scale[None, :] * log_pos[:, None] + bias[None, :])[..., None]
    kv_b = weights["kv_b_proj.weight"].float().reshape(heads, nope_dim + config.v_head_dim, config.kv_lora_rank)
    absorbed = torch.einsum("rhn,hnk->rhk", q[..., :nope_dim], kv_b[:, :nope_dim])
    if rope_dim:
        rotated = _lerope_rotate(config, q[..., nope_dim:], positions)
    else:
        rotated = torch.zeros(rows, heads, config.qk_rope_head_dim)
    return torch.cat((absorbed, rotated), dim=-1)


def _worst_head_rel_error(got, expected, unscaled):
    """Largest per-head error norm of got [rows, heads, width] against expected, relative to the larger of the
    head's norm in `expected` and in `unscaled`, the same query without the SSMax factor.

    Not relative to `expected` alone: the factor of a head with a negative scale passes through zero at
    ln(pos + 1) = bias / -scale, which the checkpoint's ranges put near position 1e6 (one head of
    ssmax_lerope_config_weights' 64 has a factor of 0.005 there). The query of such a head is the rounding of a
    cancelling sum, on which HF's own bf16 arithmetic differs from the exact sum of the same bf16 inputs by 61%
    (13% in the last chunk), so its error is measured against the size of what cancels."""
    error = (got - expected).norm(dim=(0, 2))
    return (error / torch.maximum(expected.norm(dim=(0, 2)), unscaled.norm(dim=(0, 2)))).max().item()


def _check_ssmax_lerope_query(mla_tt, tt_query, config, weights, hidden, positions, valid, label):
    """The device's assembled query (ttMLA._q_heads' output, not consumed) against the host's for the rows `valid`.
    Each part is bounded per head (_worst_head_rel_error): one head with a wrong factor moves the whole query's
    error norm by an eighth of its own at 64 heads."""
    mesh_device = mla_tt.mesh_device
    concat_dims = [None, None]
    concat_dims[mla_tt.tp_axis] = 1
    concat_dims[mla_tt.sp_axis] = 2
    query = ttnn.to_torch(
        tt_query, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=mesh_device.shape)
    ).to(torch.float32)[0]
    query = query.permute(1, 0, 2)[valid]  # [rows, heads, kv_lora_rank + rope]
    host = (config, weights, mla_tt.layer_idx, hidden[valid], positions[valid])
    expected = _expected_ssmax_lerope_query(*host)
    unscaled = _expected_ssmax_lerope_query(*host, ssmax=False)
    assert query.shape == expected.shape, f"query {tuple(query.shape)} vs host {tuple(expected.shape)}"
    kv_lora = config.kv_lora_rank
    absorbed = _worst_head_rel_error(query[..., :kv_lora], expected[..., :kv_lora], unscaled[..., :kv_lora])
    if config.no_rope_layers[mla_tt.layer_idx]:
        rotated = _worst_head_rel_error(query[..., kv_lora:], expected[..., kv_lora:], unscaled[..., kv_lora:])
    else:
        nonzero = int(query[..., kv_lora:].count_nonzero())
        assert nonzero == 0, f"{nonzero} nonzero values in a NoPE layer's rope columns of the query"
        rotated = 0.0
    logger.info(
        f"  {_SSMAX_LEROPE_Q_GATE} {label}: worst head relative error absorbed {absorbed:.5f}, rotated {rotated:.5f}"
    )
    for part, rel in (("absorbed", absorbed), ("rotated", rotated)):
        assert (
            rel < SSMAX_LEROPE_QUERY_MAX_REL_ERROR
        ), f"{_SSMAX_LEROPE_Q_GATE} {label}: {part} part, worst head relative error {rel:.5f}"


def _run_ssmax_lerope_chunked_prefill(
    request, mesh_device, device_params, monkeypatch, case, layer_idx, check, use_metadata_tensor=False
):
    """_run_chunked_prefill for an SSMax/LeRoPE layer. For `accuracy`, every forward's assembled query is also
    compared with the host's (_check_ssmax_lerope_query), read where the forward itself produces it."""
    _, _, chunk, iters_isl = _DIRECT_Q_CASES[case]
    config, weights = ssmax_lerope_config_weights(case, layer_idx)
    accuracy = check == "accuracy"
    chunk_inputs = []
    checked = []

    def remember_chunk(mla_tt, tt_h, chunk_in):
        assert mla_tt._ssmax and mla_tt.ssmax_weight is not None, "the layer was built without SSMax"
        chunk_inputs.append(chunk_in)

    q_heads = ttMLA._q_heads

    def q_heads_checked(self, *args, **kwargs):
        tt_query = q_heads(self, *args, **kwargs)
        index = len(checked)
        # The chunks start at multiples of the chunk here, so each chip group holds its rows in position order.
        start = sum(iters_isl[:index])
        assert start % chunk == 0
        positions = start + torch.arange(chunk)
        _check_ssmax_lerope_query(
            self,
            tt_query,
            config,
            weights,
            chunk_inputs[index],
            positions,
            positions < start + iters_isl[index],
            f"chunk {index} (positions {start}..{start + iters_isl[index] - 1})",
        )
        checked.append(index)
        return tt_query

    if accuracy:
        monkeypatch.setattr(ttMLA, "_q_heads", q_heads_checked)
    _run_chunked_prefill(
        request,
        mesh_device,
        iters_isl=iters_isl,
        reference="cpu" if accuracy else None,
        chunk_size_global=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        determinism_check=not accuracy,
        use_metadata_tensor=use_metadata_tensor,
        sp_axis=0,
        config_weights=(config, weights),
        has_indexer=False,
        check_chunk=remember_chunk,
        layer_idx=layer_idx,
    )
    assert not accuracy or checked == list(range(len(iters_isl))), f"query checked for chunks {checked}"


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "case,layer_idx,check,use_metadata_tensor",
    [
        ("reduced", 0, "accuracy", False),
        ("reduced", _NOPE_LAYER, "accuracy", False),
        ("reduced", 0, "accuracy", True),
        ("ml4", 0, "accuracy", False),
        ("ml4", 0, "determinism", False),
    ],
    ids=["reduced-accuracy", "reduced-nope-accuracy", "reduced-metadata-accuracy", "ml4-accuracy", "ml4-determinism"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_ssmax_lerope_chunked_prefill(
    request, mesh_device, device_params, monkeypatch, case, layer_idx, check, use_metadata_tensor
):
    """An SSMax/LeRoPE layer on device against the CPU MLA reference over two chunks, the second at a position
    offset: every chunk's assembled query as values, the attention output and the KV cache; or, for
    `determinism`, repeated eager and replayed forwards. `metadata` carries the chunk's SSMax position terms in
    the trace path's ChunkMetadata buffer instead of a host-built tensor; the NoPE row is a layer with SSMax and
    no rotation."""
    _run_ssmax_lerope_chunked_prefill(
        request, mesh_device, device_params, monkeypatch, case, layer_idx, check, use_metadata_tensor
    )


def _ssmax_without_ln_term(monkeypatch):
    # The attention's binding only: the indexer's SSMax weight comes from rope.ssmax_weight_host itself.
    mla_module = sys.modules[ttMLA.__module__]
    weight_host = mla_module.ssmax_weight_host
    monkeypatch.setattr(
        mla_module,
        "ssmax_weight_host",
        lambda scale, bias, head_dim: weight_host(torch.zeros_like(scale), bias, head_dim),
    )


def _ssmax_with_chunk_local_positions(monkeypatch):
    mla_module = sys.modules[ttMLA.__module__]
    terms_host = mla_module.ssmax_position_terms_host
    monkeypatch.setattr(
        mla_module, "ssmax_position_terms_host", lambda start, sp, chunk_local: terms_host(0, sp, chunk_local)
    )


def _lerope_alpha_ignored(monkeypatch):
    monkeypatch.setattr(sys.modules[RotarySetup.__module__], "lerope_alpha", lambda hf_config: None)


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "mutate,failing_chunk,failing_part",
    [
        (_ssmax_without_ln_term, 0, "absorbed"),
        (_ssmax_with_chunk_local_positions, 1, "absorbed"),
        (_lerope_alpha_ignored, 0, "rotated"),
    ],
    ids=["no-ln-term", "chunk-local-positions", "alpha-ignored"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_ssmax_lerope_fault_fails_the_query_gate(
    request, mesh_device, device_params, monkeypatch, expect_error, mutate, failing_chunk, failing_part
):
    """Mutation controls for test_mla_ssmax_lerope_chunked_prefill's reduced row, each a fault in the device's own
    build: the SSMax weight without its ln term (bias only), the position terms from chunk-local positions (right
    in the first chunk, wrong from the second), and tables built without alpha. Each must fail the query
    comparison, in the chunk and the part of the query the fault reaches first."""
    mutate(monkeypatch)
    with expect_error(
        AssertionError, rf"^{_SSMAX_LEROPE_Q_GATE} chunk {failing_chunk} .*: {failing_part} part"
    ) as failure:
        _run_ssmax_lerope_chunked_prefill(request, mesh_device, device_params, monkeypatch, "reduced", 0, "accuracy")
    logger.info(f"{request.node.callspec.id}: {failure.value}")


_ML4_MAX_POSITIONS = MistralLarge4Config.MAX_POSITION_EMBEDDINGS  # 2**20


@_ML4_STAGE_4X4
@pytest.mark.parametrize("start", [401 * 2560, 409 * 2560], ids=["ln-step", "last-chunk"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_ssmax_lerope_stems_near_one_million_positions(mesh_device, device_params, start):
    """The Q stem (q_proj, SSMax, absorption, LeRoPE) and the KV stem's rotated k_pe at the model's width and
    chunk, for a chunk near position 2**20, as values against the host. `ln-step` is the chunk in which the bf16
    ln(pos + 1) of the SSMax terms steps from 13.8125 to 13.875; `last-chunk` ends at the model's last position,
    1,048,575, where a float32 rotation angle is a multiple of 1/16 rad.

    Stems only: a block at these positions needs a million-token KV prefix and a CPU reference of it. The layer
    is built with a two-chunk KV cache; the rotation tables cover every position, as a full-length run's do."""
    case = "ml4"
    hidden_size, _, chunk, _ = _DIRECT_Q_CASES[case]
    config, weights = ssmax_lerope_config_weights(case)
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    chunk_local = chunk // sp
    table_positions = 410 * chunk  # the first whole number of chunks covering 2**20 positions
    assert table_positions >= _ML4_MAX_POSITIONS > start
    config.max_seq_len = table_positions

    mla_tt = ttMLA(
        config,
        weights,
        mesh_device,
        layer_idx=0,
        seq_len=2 * chunk,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_balanced=False,
        topology=per_axis_topology(device_params["fabric_config"]),
        is_chunked=True,
        active_seq_len=chunk,
        slot_num=1,
        layer_num=1,
        first_layer_idx=0,
        has_indexer=False,
    )
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=table_positions, chunk_size_global=chunk
    )
    kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BFP8_TILE,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=2 * chunk,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=1,
        num_users=1,
    )

    chip_positions = rotated_chip_positions(start, sp, chunk_local)
    positions = torch.tensor([chip_positions[c][r] for c in range(sp) for r in range(chunk_local)])
    assert positions.tolist() == list(range(start, start + chunk)), "a chunk-aligned start holds its rows in order"
    valid = positions < _ML4_MAX_POSITIONS
    terms = (positions[valid] + 1).float().log().to(torch.bfloat16).float()
    logger.info(
        f"positions {start}..{int(positions[valid].max())} ({int(valid.sum())} rows): bf16 ln(pos + 1) takes "
        f"{sorted(set(terms.tolist()))}"
    )
    if start == 401 * 2560:
        assert sorted(set(terms.tolist())) == [13.8125, 13.875], "the chunk does not hold the ln step it is named for"
    else:
        assert int(positions[valid].max()) == _ML4_MAX_POSITIONS - 1

    torch.manual_seed(42)
    hidden = torch.randn(chunk, hidden_size, dtype=torch.bfloat16)
    hidden[~valid] = 0.0
    shard_dims = [None, None]
    shard_dims[tp_axis] = -1
    shard_dims[sp_axis] = -2
    tt_h = ttnn.from_torch(
        hidden.reshape(1, 1, chunk, hidden_size),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )

    tt_q = mla_tt._ssmax_scale(mla_tt._q_direct(tt_h), start, chunk_local, None)
    tt_query = mla_tt._q_heads(tt_q, rope_tensors, start, chunk_local, None)
    _check_ssmax_lerope_query(mla_tt, tt_query, config, weights, hidden, positions, valid, f"start {start}")
    ttnn.deallocate(tt_query)

    _, _, intermediates = mla_tt._kv_stem(tt_h, rope_tensors, start, chunk_local, True, kvpe_cache)
    concat_dims = [None, None]
    concat_dims[tp_axis] = 1  # every TP rank holds the reduced rows
    concat_dims[sp_axis] = 2
    k_pe = ttnn.to_torch(
        intermediates["tt_kv_rope"],
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=concat_dims, mesh_shape=mesh_device.shape),
    ).to(torch.float32)[0]
    assert all(torch.equal(k_pe[0], k_pe[rank]) for rank in range(1, k_pe.shape[0])), "TP ranks differ in k_pe"
    kv_a = hidden.float() @ weights["kv_a_proj_with_mqa.weight"].float().T
    expected = _lerope_rotate(config, kv_a[:, config.kv_lora_rank :], positions)
    rel = ((k_pe[0][valid] - expected[valid]).norm() / expected[valid].norm()).item()
    logger.info(f"  KV stem k_pe at start {start}: relative error {rel:.5f}")
    assert rel < SSMAX_LEROPE_QUERY_MAX_REL_ERROR, f"KV stem k_pe at start {start}: relative error {rel:.5f}"


@pytest.mark.parametrize("mesh_device", [(8, 1)], ids=["8x1"], indirect=True)
@pytest.mark.parametrize("device_params", [torus_y_device_params(l1_small_size=1152)], ids=["torus-y"], indirect=True)
@pytest.mark.parametrize("variant", ["mistral_small_4"], ids=["mistral4"], indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 LoudBox perf targets Blackhole")
@pytest.mark.timeout(0)
def test_mistral4_mla_chunked_prefill_loudbox(request, mesh_device, device_params, variant):
    """One functional 50k-prefix + 5k-chunk MLA forward at the PP4 stage shape.

    Prefix preparation is outside MLA_START/MLA_END. Scalar metadata and determinism checks are
    pinned so the perf wrapper measures exactly one forward. Use an eight-device LoudBox or a
    Galaxy column exposed with TT_VISIBLE_DEVICES; the fixture requires eight visible devices.
    """
    _run_chunked_prefill(
        request,
        mesh_device,
        reference=None,
        topology=per_axis_topology(device_params["fabric_config"]),
        use_metadata_tensor=False,
        determinism_check=False,
        iters_isl=[5120],
        prefill_len=50 * 1024,
    )


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(**_CHUNKED_DEVICE_PARAMS),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["kimi_k3"], indirect=True, ids=["k3"])
@pytest.mark.skipif(not is_blackhole(), reason="kimi_k3 is Blackhole-only")
@pytest.mark.timeout(0)
def test_mla_chunked_perf_check(request, mesh_device, device_params, variant):
    """Kimi-K3 chunked-prefill MLA perf on the 8x4 Galaxy: 50k cached prefix + one fresh 5k chunk, host time untraced
    and traced (tests/measure), and the traced output against eager."""
    require_high_power("kimi_k3 MLA chunked perf")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    host = {}
    _run_chunked_prefill(
        request,
        mesh_device,
        reference=None,
        topology=per_axis_topology(device_params["fabric_config"]),
        iters_isl=[5120],
        prefill_len=50 * 1024,
        host_times=host,
    )
    results = {}
    for mode in ("untraced", "traced"):
        target = K3_CHUNKED_HOST_TARGETS_MS[mode]
        results[mode] = (host[mode], min(host[mode]), target, MARGIN[mode])
        emit_perf_metrics(
            f"kimi_k3_mla_chunked_50k_5k_torus-xy-8x4_{mode}",
            f"Kimi-K3 MLA chunked 50k+5k perf (torus-xy 8x4, {mode})",
            {"prefill_len": 50 * 1024, "chunk": 5120, "mode": mode, "samples_ms": host[mode], "target_ms": target},
        )
    gate("kimi_k3 MLA chunked 50k+5k", results, host["trace_pcc"])
