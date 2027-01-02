# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
MLA device tests: chunked prefill against the CPU torch reference / a recorded GPU trace, plus the
chunked perf gate. ``run_mla_inference`` is the shared single-shot forward helper, also used by
tests/test_kv_cache_table.py and tests/sparse_mla/test_sparse_mla.py.
"""

import os
import sys

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    active_kv_rows,
    cache_bytes,
    make_sliding_window_cache,
    replicated_uint32_scalar,
    seed_cache,
    window_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, gate
from models.demos.deepseek_v3_d_p.tests.measure.nd_localize import Localizer
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, measure_host
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_large_4 import (
    DIRECT_Q_CASES,
    ML4_FABRIC_PAYLOAD,
    ssmax_lerope_config_weights,
)
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import num_full_indexer_layers, resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata, RotarySetup, write_chunk_metadata
from models.demos.deepseek_v3_d_p.tt.mla.utils import (
    blockcyclic_cache_host,
    blockcyclic_positions,
    create_balanced_chunk_order,
    reorder_tensor_chunks,
    rotated_chip_positions,
)
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl, per_axis_topology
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
from tt_py_test_utils_common.measure.accuracy import assert_equal, measure_accuracy
from tt_py_test_utils_common.measure.determinism import RUNS, check_determinism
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


def _gate_accuracy(pairs: dict, bars: dict) -> None:
    """Gate each (reference, device) pair of ``pairs`` on its bar in ``bars`` (name -> measure_accuracy's PCC and NRMSE
    thresholds) after logging every metric; a bar without a measurement or a measurement without a
    bar fails."""
    failures = [f"{name}: no measurement" for name in bars.keys() - pairs.keys()]
    failures += [f"{name}: no bar" for name in pairs.keys() - bars.keys()]
    report = []
    for name, (expected, actual) in pairs.items():
        if name in bars:
            result = measure_accuracy(expected.float(), actual.float(), name=name, **bars[name])
            report.append(f"{name}: PCC {result.pcc:.6f}, NRMSE {result.nrmse:.5f}")
            logger.info(f"  {report[-1]}")
            failures += result.failures
    assert not failures, "\n".join(failures) + "\nmeasured: " + "; ".join(report)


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
    accuracy_bars=None,
):
    """Unified chunked-prefill scenario, decoupled from the reference.

    `config_weights` is a (config, weights) pair that replaces the variant fixtures', for a model with no
    registered variant weights; `has_indexer` is ttMLA's (None resolves it from the config); `check_chunk`
    is called as check_chunk(mla_tt, tt_h, chunk_in) before each forward, for a check on one step of it.
    `layer_idx` is the layer the device and the CPU reference build, for a config with per-layer schedules.
    `accuracy_bars` gates the full measured output (``output``) and the KV cache's halves (``k_nope``, ``k_pe``)
    against the reference: name -> measure_accuracy's thresholds (``pcc_threshold``, ``nrmse_threshold``),
    for one user. None leaves them to the 0.98 PCC gates.

    `sp_axis` is the mesh axis the sequence is split over; TP takes the other one.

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
    det_runs = request.config.getoption("--mla-determinism-reps")
    det_runs = RUNS if det_runs is None else det_runs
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
    ssmax_terms_buf = rope_setup.make_ssmax_terms_buffer(chunk_size_global)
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
                kv_pad_metadata = ChunkMetadata(*scalars, ssmax_terms_buf)
                write_chunk_metadata(
                    kv_pad_metadata,
                    (u, kv_actual, valid_end),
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
                # On device (tt_py_test_utils_common/measure/determinism.py): det_runs eager forwards and RUNS replays of a captured one,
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
                    runs=det_runs,
                    make_localizer=(
                        (lambda: Localizer(mesh_device)) if request.config.getoption("--mla-nd-localize") else None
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
            f"✓ Chunked prefill determinism: {det_runs} eager runs, {RUNS} replays and traced vs eager identical "
            f"for every forward ({n_iters} iter(s) x {num_users} user(s))"
        )
        return

    if reference is None:
        logger.success(f"✓ Functional chunked prefill ran ({num_users} user(s), finite output)")
        return

    # ---- per-user full-measured-region output PCC ----
    assert accuracy_bars is None or num_users == 1, "accuracy_bars gate one user"
    accuracy_pairs = {}
    for u in range(num_users):
        if users[u]["ref_out"] is None:
            continue
        meas = out_accum[u][:, :, prefill_len:, :]
        ref_meas = users[u]["ref_out"][prefill_len:].reshape(1, 1, -1, hidden_size)
        _, msg = assert_with_pcc(ref_meas, meas, 0.98)
        logger.info(f"  user {u} full measured output PCC: {msg}")
        if accuracy_bars is not None:
            accuracy_pairs["output"] = (ref_meas, meas)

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
            if accuracy_bars is not None:
                accuracy_pairs["k_nope"] = (ref[:, :kv_lora], dev[:, :kv_lora])
                if ref_pe.shape[-1]:
                    accuracy_pairs["k_pe"] = (ref_pe, dev[:, kv_lora:])

    if accuracy_bars is not None:
        _gate_accuracy(accuracy_pairs, accuracy_bars)
    logger.success(f"✓ Chunked prefill passed ({'trace' if use_trace else 'cpu'} ref, {num_users} user(s))")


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
        # The DIDT weekly soak (tests/didt/runner_configs/weekly.json, mla-soak): a 200k prefix, k3 func only.
        ("deep-200k+5k", dict(iters_isl=[5120], prefill_len=200 * 1024)),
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
        # One 4x4 prefill stage (a Galaxy tray half): SP=4 on the axis-0 line, TP=4 on the axis-1 ring.
        pytest.param(
            (4, 4),
            torus_x_device_params(**_CHUNKED_DEVICE_PARAMS),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(l1_small_size=1152),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("reference", ["cpu", "trace", None], ids=["cpu", "trace", "func"])
@pytest.mark.parametrize("kwargs", [kw for _, kw in _CHUNKED_SCENARIOS], ids=[sid for sid, _ in _CHUNKED_SCENARIOS])
@pytest.mark.parametrize(
    "variant",
    ["kimi_k3"],
    indirect=True,
    ids=["k3"],
)
@pytest.mark.parametrize("use_metadata_tensor", [False, True], ids=["scalar", "metadata"])
@pytest.mark.parametrize("determinism_check", [False, True], ids=["no_determinism", "with_determinism"])
@pytest.mark.parametrize("tp_shard_kv", [False, True], ids=["sp_only", "tp_sharded"])
# deep-200k+5k is the DIDT soak's case alone: k3, func, with_determinism, the 8x4 galaxy. The variant-unqualified CI
# selectors (k3) pin no scenario, a CPU reference over a 200k prefix is not worth its time, and a 4x4 stage
# holds twice the per-chip KV.
@pytest.mark.uncollect_if(
    pred=lambda **p: p["kwargs"].get("prefill_len") == 200 * 1024
    and not (
        p["variant"] == "kimi_k3"
        and p["reference"] is None
        and p["determinism_check"]
        and tuple(p["mesh_device"]) == (8, 4)
    )
)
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

    kimi_k3 (NoPE + output gate, 96 heads) runs 'scalar' only -- 'metadata' is skipped explicitly
    below. It runs 'trace', taking real weights from layer 3 via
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
    # Variant-agnostic, not a name check: mla_trace_defaults is the adapter's own declaration that
    # no golden was ever recorded ("Empty = ..." in adapter.py), which is exactly the condition the
    # assert in _run_chunked_prefill reports. Skipping up front reads as out of scope instead of as
    # a hard failure, and any future variant without a trace is covered without editing this file.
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
# One 4x4 prefill stage (a Galaxy tray half) as Mistral Large 4 lays it out: SP=4 on the axis-0 line,
# TP=4 on the axis-1 ring, the fabric opened at the model's packet size.
_ML4_STAGE_4X4 = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (4, 4),
            torus_x_device_params(fabric_payload_size=ML4_FABRIC_PAYLOAD, **_CHUNKED_DEVICE_PARAMS),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=True,
)


# Per-layer NoPE (config.no_rope_layers, Mistral Large 4: every 4th layer): the model's layer 3. Built from the
# model's config and the layer index alone: ttMLA and MLAReference each read the schedule. The reference builds HF's
# NoPE layer (no rope columns anywhere, a 512-wide latent); the device keeps zero rope columns (ttMLA.layer_config),
# so its cache record and query rows are as wide as a RoPE layer's.
_NOPE_LAYER = 3


# ---------------------------------------------------------------------------------------------------
# SSMax query scaling and LeRoPE (Mistral Large 4). The CPU reference is MLAReference, checked against the HF
# classes during bring-up (that check is not in the tree).
#
# The output PCC gate alone does not certify SSMax: measured on the CPU reference at the reduced case,
# an SSMax factor built from chunk-local positions leaves the second chunk's output at PCC 0.9925
# against the true one, above the 0.98 gate. So the assembled query itself is compared as values, the
# device's (scaled, absorbed, rotated) rows against the same rows computed on the host from the chunk's
# input and its global positions; the mutation tests below must fail that comparison.
_SSMAX_LEROPE_Q_GATE = "SSMax/LeRoPE query"
# Two clean 4x4 runs of the chunked cases at b17fed0a59a. Worst head relative error was 0.01372
# for the absorbed query and 0.00964 for the rotated part.
SSMAX_LEROPE_QUERY_MAX_REL_ERROR = 0.03
# The existing gates are unchanged. Comments show the lowest PCC and highest NRMSE across both runs.
# NoPE layers have no rotated key (k_pe).
SSMAX_LEROPE_BARS = {
    "reduced": {  # clean worst (rope, nope, metadata rows): PCC, NRMSE
        "output": dict(pcc_threshold=0.99951, nrmse_threshold=0.032),  # 0.999515, 0.03193
        "k_nope": dict(pcc_threshold=0.999938, nrmse_threshold=0.012),  # 0.999939, 0.01128
        "k_pe": dict(pcc_threshold=0.999947, nrmse_threshold=0.011),  # 0.999948, 0.01082
    },
    "ml4": {
        "output": dict(pcc_threshold=0.9986, nrmse_threshold=0.054),  # 0.998642, 0.05311
        "k_nope": dict(pcc_threshold=0.999914, nrmse_threshold=0.014),  # 0.999915, 0.01364
        "k_pe": dict(pcc_threshold=0.999919, nrmse_threshold=0.016),  # 0.999920, 0.01501
    },
}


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


def _ssmax_lerope_bars(case, config, layer_idx):
    """``case``'s bars for ``layer_idx``: a NoPE layer's cache has no rotated key to gate (its zeros are checked
    exactly)."""
    bars = dict(SSMAX_LEROPE_BARS[case])
    if not config.no_rope_layers[layer_idx]:  # HF's flag: True where the layer rotates
        del bars["k_pe"]
    return bars


def _run_ssmax_lerope_chunked_prefill(
    request, mesh_device, device_params, monkeypatch, case, layer_idx, use_metadata_tensor=False
):
    """_run_chunked_prefill for an SSMax/LeRoPE layer against the CPU reference; every forward's assembled query is
    also compared with the host's (_check_ssmax_lerope_query), read where the forward itself produces it."""
    _, _, chunk, iters_isl = DIRECT_Q_CASES[case]
    config, weights = ssmax_lerope_config_weights(case, layer_idx)
    chunk_inputs = []
    checked = []

    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim

    def remember_chunk(mla_tt, tt_h, chunk_in):
        assert mla_tt._ssmax and mla_tt.ssmax_weight is not None, "the layer was built without SSMax"
        if not config.no_rope_layers[layer_idx]:
            # What a NoPE layer is built as. PCC cannot see a wrong softmax scale, so the scale is checked as a
            # value: the model's qk width, not the padded rows' (qk_head_dim + qk_rope_head_dim).
            assert mla_tt.scale == qk_head_dim**-0.5, f"softmax scale {mla_tt.scale} != {qk_head_dim}**-0.5"
            assert mla_tt._use_nope and mla_tt._apply_rope == mla_tt._apply_rope_none, "a NoPE layer has a rotation"
            assert (mla_tt.qk_nope_head_dim, mla_tt.qk_rope_head_dim) == (qk_head_dim, config.qk_rope_head_dim)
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

    monkeypatch.setattr(ttMLA, "_q_heads", q_heads_checked)
    _run_chunked_prefill(
        request,
        mesh_device,
        iters_isl=iters_isl,
        reference="cpu",
        chunk_size_global=chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        use_metadata_tensor=use_metadata_tensor,
        sp_axis=0,
        config_weights=(config, weights),
        has_indexer=False,
        check_chunk=remember_chunk,
        layer_idx=layer_idx,
        accuracy_bars=_ssmax_lerope_bars(case, config, layer_idx),
    )
    assert checked == list(range(len(iters_isl))), f"query checked for chunks {checked}"


@_ML4_STAGE_4X4
@pytest.mark.parametrize(
    "case,layer_idx,use_metadata_tensor",
    [
        ("reduced", 0, False),
        ("reduced", _NOPE_LAYER, False),
        ("reduced", 0, True),
        ("ml4", 0, False),
    ],
    # (the ML4 MLA block's determinism: test_mistral_large_4_indexer's full -> shared window, which runs the indexer)
    ids=["reduced-accuracy", "reduced-nope-accuracy", "reduced-metadata-accuracy", "ml4-accuracy"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_ssmax_lerope_chunked_prefill(
    request, mesh_device, device_params, monkeypatch, case, layer_idx, use_metadata_tensor
):
    """An SSMax/LeRoPE layer on device against the CPU MLA reference over two chunks, the second at a position
    offset: every chunk's assembled query as values, the attention output and the KV cache. `metadata` carries the chunk's SSMax position terms in
    the trace path's ChunkMetadata buffer instead of a host-built tensor; the NoPE row is a layer with SSMax and
    no rotation, built at the model's qk width (softmax scale, zero rope columns)."""
    _run_ssmax_lerope_chunked_prefill(
        request, mesh_device, device_params, monkeypatch, case, layer_idx, use_metadata_tensor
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
        _run_ssmax_lerope_chunked_prefill(request, mesh_device, device_params, monkeypatch, "reduced", 0)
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
    hidden_size, _, chunk, _ = DIRECT_Q_CASES[case]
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


@pytest.mark.parametrize("variant", ["kimi_k3"], indirect=True)
@pytest.mark.parametrize("cache_first", [False, True], ids=["dense-first", "cache-first"])
@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_dense_attention_and_sliding_window_cache_reuse_distinct_semaphores(
    request, mesh_device, device_params, variant, cache_first
):
    """Exercise both semaphore claim orders and reuse the same live counters after the other collective."""
    mesh = mesh_device
    owner = get_tt_ccl(mesh)
    meta = [replicated_uint32_scalar(mesh, v) for v in (0, 32, 160)]

    def dense():
        _run_chunked_prefill(
            request, mesh, iters_isl=[5120], reference=None, topology=per_axis_topology(device_params["fabric_config"])
        )

    if not cache_first:
        dense()
    cache = make_sliding_window_cache(mesh, slots=1)
    expected = cache_bytes(cache.saved_kv)
    tail = torch.arange(32, 160)

    def save_and_check(seed):
        active = seed_cache(cache.active_kv, seed)
        cache.save(meta, 0, prepare_next=True)
        expected[0, tail % 128] = active[active_kv_rows(32, tail)]
        assert_equal(expected, cache_bytes(cache.saved_kv), name=f"saved KV seed {seed}")

    save_and_check(47)
    dense()
    assert_equal(expected, cache_bytes(cache.saved_kv), name="saved KV after dense attention")
    ring = owner.get_ring_attention_semaphores()
    assert len({ttnn.get_global_semaphore_address(s) for s in [*ring, cache.semaphore]}) == 3
    assert owner.get_ring_attention_semaphores() is ring
    assert owner.get_sliding_window_semaphore() is cache.semaphore
    save_and_check(48)
