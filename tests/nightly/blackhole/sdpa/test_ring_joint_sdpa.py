# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Ring Joint Attention SDPA Tests for Video Generation and MLA Models on Blackhole

Tests Ring Joint Attention accuracy and determinism using:
- WAN 2.2 model shapes: standard attention with non-causal, non-balanced mode
- DeepSeek MLA (Multi-Latent Attention): causal attention with balanced zigzag work distribution
- GPT-OSS attention sinks: 64Q/8KV/64D causal GQA on a dedicated TP8/SP4 mesh

Runs on BH multi-chip setups (single ring 1xN or Galaxy 4x8 mesh).
Perf table generation is included but skipped on CI.

Model Configurations:
- WAN: nhq == nhk == nhv, d_q == d_k == d_v == 128, bfloat16 for all tensors
- MLA: nhk == 1, d_q == d_k == 576, d_v == 128, bfloat16 for Q, bfloat8_b for K/V
- Minimax3 GQA: nhk == nhv < nhq, d_q == d_k == d_v == 128, bfloat16 for Q, bfloat8_b for K/V
- GPT-OSS: 64Q/8KV, d_q == d_k == d_v == 64, bfloat16 for Q, bfloat8_b for K/V

BH adaptation: uses init_device_compute_kernel_config instead of WormholeComputeKernelConfig.
"""

import ast
import csv
import math
import operator
import os
import re
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from typing import Dict, List, Sequence, Tuple
from unittest import mock

import pytest
import torch
from loguru import logger
from ttnn.operations.ccl import Topology
from ttnn.operations.transformer_golden import torch_sdpa_reference

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import is_high_power
from models.demos.gemma4_d_p.tt.attention.global_kv_cache import GLOBAL_PACKED_DIM
from models.demos.gemma4_d_p.tt.attention import ring_prefill
from models.demos.gemma4_d_p.tt.attention.ring_prefill import ring_sdpa_chunk_sizes
from models.demos.gemma4_d_p.tt.runners.adapters.gemma4 import Gemma4ServiceConfig
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import bounded_blockcyclic_positions, sliding_capacity_tokens

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================
from tests.nightly.sdpa_perf_utils import MeshConfig
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import (
    comp_pcc,
)
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program

MESH_CONFIG = MeshConfig.detect()


def fitting_k_splits(bands, units):
    """At most `bands` K-split bands, as many as fit the SDPA grid in whole rows of `units` (head, Q chunk) units.
    The op refuses a count that does not fit: Galaxy's 11-column grid holds 3 bands of 32 units, QuietBox's 10 only 2.
    """
    return min(bands, MESH_CONFIG.grid_rows // -(-units // MESH_CONFIG.sdpa_cols))


# ============================================================================
# MODEL CONFIGURATIONS
# ============================================================================
#
# Each model defines per-device sequence lengths for Galaxy and Quiet Box,
# tuned so per-core work matches between platforms (11 vs 10 cores/head).
# See test_instructions.md for full parallelization context.

BATCH_SIZE = 1

# Experimental LLK-assert override: shrink user-allocatable worker L1 by 16 KiB so the
# kernel-config staging region grows from 69 KiB to 85 KiB on Blackhole.
LLK_ASSERT_WORKER_L1_SIZE = 1_444_992


@dataclass(frozen=True)
class GPTOSSRingSinkConfig:
    """Operator-only GPT-OSS attention geometry; intentionally separate from MODEL_CONFIGS."""

    global_q_heads: int = 64
    global_kv_heads: int = 8
    head_dim: int = 64
    tp_size: int = 8
    sp_size: int = 4
    sliding_window_size: int = 128
    q_dtype: ttnn.DataType = ttnn.bfloat16
    kv_dtype: ttnn.DataType = ttnn.bfloat8_b


GPT_OSS_RING_SINK_CONFIG = GPTOSSRingSinkConfig()
GPT_OSS_Q_CHUNK_SIZE = 128
GPT_OSS_K_CHUNK_SIZE = 128
GPT_OSS_CHUNKED_CHUNK_SIZE = 5120
GPT_OSS_CHUNKED_TOTAL_SEQ = 56320


@dataclass
class ModelConfig:
    """Benchmark configuration for a video generation or MLA model."""

    # Fixed model parameters
    name: str
    nhq: int  # Can be hardware-dependent to keep per-core work balanced between Galaxy and Quiet Box
    nhk: int
    nhv: int  # Can be hardware-dependent to keep per-core work balanced between Galaxy and Quiet Box
    d_q: int
    d_k: int
    d_v: int
    is_causal: bool

    # Dtypes
    q_dtype: ttnn.DataType
    kv_dtype: ttnn.DataType

    # Sweep parameters (chunk sizes to test)
    q_chunk_sizes: List[int]
    k_chunk_sizes: List[int]

    # Can be hardware-dependent to keep per-core work balanced between Galaxy and Quiet Box
    seq_len: int

    is_balanced: bool = False
    sliding_window_size: int = None
    scale: float = None
    topology: Topology = None
    total_seq: int = None
    use_ring_mla: bool = False
    matmul_math_fidelity: object = None
    nd_sharded_kv_cache: bool = False


def generate_model_configs(mesh_config: MeshConfig) -> Dict[str, ModelConfig]:
    """Generate model configurations for WAN and MLA based on mesh configuration."""
    configs = []

    # WAN 2.2 — 1×Galaxy deployment (32 chips, ~75K total tokens at 720p)

    configs.append(
        ModelConfig(
            name="wan2_2_1xGLX",
            nhq=10,
            nhk=10,
            nhv=10,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=[224, 256, 288],
            k_chunk_sizes=[128, 256, 512],
            seq_len=9472 if mesh_config.is_galaxy else 8544,  # Tuned for each platform to match per-core work
        )
    )

    configs.append(
        ModelConfig(
            name="minimax3_gqa_smoke",
            nhq=16,
            nhk=1,
            nhv=1,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=True,
            is_balanced=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            # q_chunk=256 (Sq_chunk_t > 2*qktv_h) exercises the full-size cb_out streaming path on the
            # production row-wide multicast transport — guards the streaming cb_out shrink fix.
            q_chunk_sizes=[128, 256],
            k_chunk_sizes=[512],
            seq_len=1024,
        )
    )

    configs.append(
        ModelConfig(
            name="minimax3_gqa_unicast_smoke",
            nhq=16,
            nhk=2,
            nhv=2,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=True,
            is_balanced=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            # Grouped-unicast fallback (nhk>1) is otherwise only nominally exercised, so sweep a
            # small q/k chunk cross-product over a longer prefix instead of a single shape.
            q_chunk_sizes=[128, 256],
            k_chunk_sizes=[256, 512],
            seq_len=1024,
        )
    )

    # WAN 2.2 — 4×Galaxy deployment (128 chips, 720p split across 4 Galaxies)
    configs.append(
        ModelConfig(
            name="wan2_2_4xGLX",
            nhq=10,
            nhk=10,
            nhv=10,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=[224, 256, 288],
            k_chunk_sizes=[128, 256, 512],
            seq_len=2368 if mesh_config.is_galaxy else 2240,  # Tuned for each platform to match per-core work
        )
    )

    # VideogenModel1 720p — 1×Galaxy deployment (115,200 total tokens)
    # Single benchmark config: Sq_chunk_t=7 (q=224), k=512
    # Galaxy: 14400/dev, q_per_core=6. QB: 13440/dev, q_per_core=6.
    configs.append(
        ModelConfig(
            name="videogen_model1_720p",
            nhq=10,
            nhk=10,
            nhv=10,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=[224],
            k_chunk_sizes=[512],
            seq_len=14400 if mesh_config.is_galaxy else 13440,  # Tuned for each platform to match per-core work
        )
    )

    # VideogenModel1 480p — 1×Galaxy deployment (49,920 total tokens)
    # q288 chosen for zero slot waste on Galaxy (22 chunks / 11 cores = 2 each).
    # Galaxy: 6240/dev, q_per_core=2. QB: 5760/dev, q_per_core=2.
    configs.append(
        ModelConfig(
            name="videogen_model1_480p",
            nhq=10,
            nhk=10,
            nhv=10,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=[288],
            k_chunk_sizes=[512],
            seq_len=6240 if mesh_config.is_galaxy else 5760,  # Tuned for each platform to match per-core work
        )
    )

    # VideogenModel1 768×512 — 1×Galaxy deployment (49,152 total tokens)
    # q288 chosen for zero slot waste on Galaxy (22 chunks / 11 cores = 2 each).
    # Zero K pad waste (6144 = 12×512 exactly).
    # Galaxy: 6144/dev, q_per_core=2. QB: 5760/dev, q_per_core=2.
    configs.append(
        ModelConfig(
            name="videogen_model1_768x512",
            nhq=10,
            nhk=10,
            nhv=10,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=[288],
            k_chunk_sizes=[512],
            seq_len=6144 if mesh_config.is_galaxy else 5760,  # Tuned for each platform to match per-core work
        )
    )

    # DeepSeek MLA configuration
    mla_nhq = 32 if mesh_config.is_galaxy else 29  # Tuned for each platform to match per-core work

    configs.append(
        ModelConfig(
            name="mla_100k",
            nhq=mla_nhq,
            nhk=1,
            nhv=mla_nhq,
            d_q=576,
            d_k=576,
            d_v=128,
            is_causal=True,
            is_balanced=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            q_chunk_sizes=[160],
            # k=160 -> Sk_chunk_t=5; k=256 straddles (3200%256=128); k=320 -> Sk_chunk_t=10 with kt-sub=2.
            k_chunk_sizes=[160, 256, 320],
            seq_len=3200,
        )
    )

    configs.append(
        ModelConfig(
            name="mla_128k",
            nhq=mla_nhq,
            nhk=1,
            nhv=mla_nhq,
            d_q=576,
            d_k=576,
            d_v=128,
            is_causal=True,
            is_balanced=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            q_chunk_sizes=[128],
            k_chunk_sizes=[128],
            seq_len=4096,
        )
    )

    # LTX-2.3 distilled video self-attention (spatial, non-causal)
    if mesh_config.is_galaxy:
        configs.append(
            ModelConfig(
                name="ltx_s1",
                nhq=8,
                nhk=8,
                nhv=8,
                d_q=128,
                d_k=128,
                d_v=128,
                is_causal=False,
                q_dtype=ttnn.bfloat16,
                kv_dtype=ttnn.bfloat16,
                q_chunk_sizes=[96],
                k_chunk_sizes=[256],
                seq_len=1216,
            )
        )
        configs.append(
            ModelConfig(
                name="ltx_s2",
                nhq=8,
                nhk=8,
                nhv=8,
                d_q=128,
                d_k=128,
                d_v=128,
                is_causal=False,
                q_dtype=ttnn.bfloat16,
                kv_dtype=ttnn.bfloat16,
                q_chunk_sizes=[192],
                k_chunk_sizes=[512],
                seq_len=4864,
            )
        )

    return {config.name: config for config in configs}


MODEL_CONFIGS = generate_model_configs(MESH_CONFIG)


def generate_ring_joint_perf_model_configs(
    mesh_config: MeshConfig, model_configs: Dict[str, ModelConfig]
) -> Dict[str, ModelConfig]:
    perf_configs = dict(model_configs)

    perf_configs["minimax3_gqa_causal_perf"] = ModelConfig(
        name="minimax3_gqa_causal_perf",
        nhq=16,
        nhk=1,
        nhv=1,
        d_q=128,
        d_k=128,
        d_v=128,
        is_causal=True,
        is_balanced=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat8_b,
        q_chunk_sizes=[128],
        k_chunk_sizes=[512],
        seq_len=4096,
    )

    # MiniMax-H3 t2va at 768P, TP=4 / SP=8 on a Galaxy. 56 attention heads / TP 4 = 14 per device,
    # head_dim 128, full (non-causal) attention. `seq_len` is the per-device packed sequence length
    # the pipeline produces at each duration -- text + audio + video in one packed stream -- which
    # `generate_test_configs` scales by sp_size for the global length. The model drives this op
    # through the joint entry point with zero-length joint inputs, which is what the harness already
    # does (it passes None for joint q/k/v), so these measure the path the model actually runs.
    #
    # These configs back `MiniMaxH3Attention.measured_sdpa_chunk_sizes`. They were previously cited
    # by that table's docstring but never committed, so the numbers in it were not reproducible from
    # the tree; that is what this restores.
    #
    # The chunk-size lists deliberately bracket the currently-shipped pick so a sweep produces the
    # baseline and the candidates in one table. The optimum tracks SDPA core-slot efficiency, and
    # the core count is architecture-dependent: `MeshConfig` gives 11x10 = 110 SDPA cores on a
    # Blackhole Galaxy but 7x9 = 63 on Wormhole. At 4768 the shipped q=320 wastes 4.5% of the slots
    # on 110 cores and 16.7% on 63 (210 work items, 4 passes, 42 idle slots), while q=544/576 divide
    # 63 exactly -- so Wormhole is where the candidate list is widest. 9216 and 13632 already land
    # clean on both, and carry a narrower list to confirm rather than to search.
    for _name, _seq_len, _q_chunks, _k_chunks in (
        # seq_len is the pipeline's rows/device with the gate's 39-token prompt (4736 / 9184 / 13664),
        # not the 4768 / 9216 / 13632 an audio-undercounting harness used to report. Slot arithmetic is
        # unchanged to the tile, and padding buckets prompt length, so these are the stable values.
        ("minimax_h3_5s_768p", 4736, [256, 320, 384, 544, 576], [256, 384, 512]),
        ("minimax_h3_10s_768p", 9184, [256, 352, 512], [256, 512]),
        # 15 s carries the widened list. The first pass here swept q in {256, 384, 512} x k in
        # {256, 512} and found the shipped (256, 512) already best, with every larger-q candidate
        # L1-infeasible. That search was bounded on the wrong axis: the CB footprint is dominated by
        # Sq_chunk_t * Sk_chunk_t, but Sq carries the heavier linear term (q, out_im, out0 and the
        # statistics FIFO all scale with it, against K/V's two buffers on Sk), which is why
        # (512, 256) fails while (256, 512) fits at the same product. The unexplored direction is
        # therefore SMALLER q with LARGER k -- which also halves the ring's K-loop iterations, the
        # thing that made k=512 win in the first place. q is restricted to the values that tile 63
        # cores well at seq 13664: 256 (0.0% slot waste), 192 (0.0%) and 128 (0.9%).
        # q=128 excluded: hung twice on 2026-09-17 on one Wormhole galaxy (seq_local 13632, k=512), did not
        # reproduce on another the same day (6/6), and is slower than q=192 at every feasible k regardless.
        ("minimax_h3_15s_768p", 13664, [192, 256], [512, 640, 768, 1024]),
    ):
        perf_configs[_name] = ModelConfig(
            name=_name,
            nhq=14,
            nhk=14,
            nhv=14,
            d_q=128,
            d_k=128,
            d_v=128,
            is_causal=False,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat16,
            q_chunk_sizes=_q_chunks,
            k_chunk_sizes=_k_chunks,
            seq_len=_seq_len,
        )

    return perf_configs


RING_JOINT_PERF_MODEL_CONFIGS = generate_ring_joint_perf_model_configs(MESH_CONFIG, MODEL_CONFIGS)


def model_uses_tp_replicated_shared_k(model: ModelConfig) -> bool:
    return model.nhk == 1 and model.nhv == model.nhq


def scaled_model_heads_for_mesh(model: ModelConfig, mesh_config: MeshConfig) -> Tuple[int, int, int]:
    nhq = model.nhq * mesh_config.tp_size
    nhk = model.nhk if model_uses_tp_replicated_shared_k(model) else model.nhk * mesh_config.tp_size
    nhv = model.nhv * mesh_config.tp_size
    return nhq, nhk, nhv


# Accuracy threshold constants
DEFAULT_PCC_THRESHOLD = 0.994
DEFAULT_RMSE_THRESHOLD = 0.05
# fp32_dest_acc_en=True routes cb_sum_A/B and cb_qk_im through fp32 CBs so the running
# softmax denominator and QK intermediates keep fp32 precision through the ring loop.
# The tighter threshold catches regressions that would silently drop those CBs back to bf16. streaming_fp32_dest keeps
# both in bf16 CBs and is held to the same threshold.
DEFAULT_PCC_THRESHOLD_FP32 = 0.997
NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK = 32

from tests.nightly.sdpa_perf_utils import (
    ARCH_CONSTANTS,
)
from tests.nightly.sdpa_perf_utils import compute_math_utilization as compute_ring_joint_utilization
from tests.nightly.sdpa_perf_utils import (
    compute_sdpa_flops,
    create_balanced_chunk_order,
    post_process_ops_log,
    reorder_tensor_chunks,
    reverse_reorder_tensor_chunks,
)


def fa_rand(*shape):
    """
    Generate random tensors with Flash Attention-style distribution.
    """
    normal_1 = torch.randn(shape)
    normal_2 = torch.randn(shape) * 10
    bernoulli = torch.bernoulli(torch.full(shape, 0.001))
    return normal_1 + normal_2 * bernoulli


def deterministic_input_tensor(*shape, offset=0.0):
    """Generate cheap finite inputs for determinism tests, where accuracy is checked elsewhere."""
    _, h, s, d = shape
    seq_pattern = (torch.arange(s, dtype=torch.float32).view(1, 1, s, 1) % 251) * 0.001
    head_pattern = (torch.arange(h, dtype=torch.float32).view(1, h, 1, 1) % 31) * 0.01
    dim_pattern = (torch.arange(d, dtype=torch.float32).view(1, 1, 1, d) % 37) * 0.0001
    return (seq_pattern + head_pattern + dim_pattern + offset).expand(shape).contiguous()


def compute_pcc_rmse(expected, actual):
    if expected.dtype != actual.dtype:
        actual = actual.type(expected.dtype)

    expected_flat = expected.reshape(-1).float()
    actual_flat = actual.reshape(-1).float()
    diff = expected_flat - actual_flat
    rmse = torch.linalg.vector_norm(diff).item() / math.sqrt(diff.numel())

    if not math.isfinite(rmse):
        return 0.0, rmse
    if torch.equal(expected_flat, actual_flat):
        return 1.0, rmse
    if expected_flat.numel() == 1:
        return float(torch.equal(expected_flat, actual_flat)), rmse

    expected_centered = expected_flat.double()
    actual_centered = actual_flat.double()
    expected_centered = expected_centered - expected_centered.mean()
    actual_centered = actual_centered - actual_centered.mean()
    denom = torch.linalg.vector_norm(expected_centered) * torch.linalg.vector_norm(actual_centered)
    if denom == 0:
        return float(torch.isclose(torch.max(expected_flat), torch.max(actual_flat)).item()), rmse

    pcc = (torch.dot(expected_centered, actual_centered) / denom).clamp(-1.0, 1.0).item()
    return pcc, rmse


def assert_pcc_rmse(expected, actual, pcc_threshold, rmse_threshold, label):
    pcc, rmse = compute_pcc_rmse(expected, actual)
    logger.info(f"{label} - PCC: {pcc}, RMSE: {rmse:.6f}")

    if rmse_threshold is not None:
        assert rmse < rmse_threshold, f"{label} RMSE {rmse:.6f} exceeds threshold {rmse_threshold}"
    assert pcc >= pcc_threshold, f"{label} PCC {pcc} below threshold {pcc_threshold}"
    return pcc, rmse


def is_supported_ring_joint_head_mode(nhq, nhk, nhv):
    is_mha = nhq == nhk == nhv
    is_separate_v_shared_k = nhk == 1 and nhv == nhq
    is_gqa_grouped_kv = nhk == nhv < nhq and nhk > 0 and nhq % nhk == 0
    return is_mha or is_separate_v_shared_k or is_gqa_grouped_kv


def device_tensors_mismatch_marker(reference_tensor, actual_tensor):
    """Return a reduced device tensor that is non-zero when any mesh shard has an exact mismatch."""
    mismatch = ttnn.ne(reference_tensor, actual_tensor, dtype=ttnn.bfloat16)
    return ttnn.max(mismatch)


def merge_device_mismatch_markers(current_marker, new_marker):
    if current_marker is None:
        return new_marker
    return ttnn.maximum(current_marker, new_marker)


def device_mismatch_marker_is_set(mismatch_marker):
    mismatch_marker_host = ttnn.from_device(mismatch_marker)
    return any(float(ttnn.to_torch(shard).item()) != 0.0 for shard in ttnn.get_device_tensors(mismatch_marker_host))


@dataclass
class RingJointSDPARuntime:
    mesh_device: object
    topology: object
    sp_axis: int
    tp_axis: int
    num_links: int
    sdpa_compute_grid: Tuple[int, int]
    ccl_column: int
    worker_sub_device_id: object
    ccl_semaphore_handles: object
    compute_kernel_config: object
    sub_device_manager_id: object = None


def fence_persistent_buffers(mesh_device):
    """Finish a host write to an all-gather persistent buffer on every device before the next op.

    The fused all-gather writes remote shards straight into each peer's persistent buffer, with no
    start barrier (persistent buffers are assumed ready). Each device's command queue runs on its
    own, so a peer still draining this zero-fill would overwrite shards that already arrived.
    """
    ttnn.synchronize_device(mesh_device)


def open_ring_joint_sdpa_runtime(
    mesh_config,
    *,
    fp32_dest_acc_en: bool = False,
    trace_region_size: int = 0,
    topology: Topology = None,
    reserve_llk_kernel_config: bool = True,
    full_mesh: bool = False,
    num_global_semaphores: int = 3,
    fabric_config: ttnn.FabricConfig = None,
    sub_device_skips_last_row: bool = False,
):
    if full_mesh:
        # The caller asks for a full-mesh gather; the op resolves whether that route closes.
        fabric_config = ttnn.FabricConfig.FABRIC_2D_TORUS_XY if fabric_config is None else fabric_config
        topology = Topology.Ring
    else:
        use_ring = mesh_config.sp_size > 2 if topology is None else topology == Topology.Ring
        fabric_config = ttnn.FabricConfig.FABRIC_1D_RING if use_ring else ttnn.FabricConfig.FABRIC_1D
        topology = Topology.Ring if use_ring else Topology.Linear

    sp_axis = 1
    tp_axis = 0

    if mesh_config.sp_size < 2:
        pytest.skip(f"Ring joint attention requires at least 2 devices in ring, got SP={mesh_config.sp_size}")

    mesh_device = None

    try:
        ttnn.set_fabric_config(
            fabric_config,
            ttnn.FabricReliabilityMode.STRICT_INIT,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
        )

        mesh_shape = ttnn.MeshShape(mesh_config.tp_size, mesh_config.sp_size)
        # trace_region_size defaults to 0 (no trace region), leaving every existing caller unchanged; only
        # the trace-replay test asks for one.
        mesh_device_kwargs = {"mesh_shape": mesh_shape, "trace_region_size": trace_region_size}
        if reserve_llk_kernel_config and os.getenv("TT_METAL_LLK_ASSERTS"):
            mesh_device_kwargs["worker_l1_size"] = LLK_ASSERT_WORKER_L1_SIZE
        mesh_device = ttnn.open_mesh_device(**mesh_device_kwargs)

        full_compute_grid = mesh_device.compute_with_storage_grid_size()
        last_row = full_compute_grid.y - (2 if sub_device_skips_last_row else 1)
        ccl_sub_device_crs = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_compute_grid.x - 1, last_row))}
        )
        worker_sub_device = ttnn.SubDevice([ccl_sub_device_crs])
        worker_sub_device_id = ttnn.SubDeviceId(0)
        sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
        mesh_device.load_sub_device_manager(sub_device_manager)
        mesh_device.set_sub_device_stall_group([worker_sub_device_id])

        return RingJointSDPARuntime(
            mesh_device=mesh_device,
            topology=topology,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            num_links=2,
            sdpa_compute_grid=(mesh_config.sdpa_cols, mesh_config.grid_rows),
            ccl_column=mesh_config.ccl_column,
            worker_sub_device_id=worker_sub_device_id,
            sub_device_manager_id=sub_device_manager,
            ccl_semaphore_handles=create_global_semaphores(
                mesh_device, ccl_sub_device_crs, 0, count=num_global_semaphores
            ),
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                mesh_device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=fp32_dest_acc_en,
                packer_l1_acc=False,
            ),
        )
    except Exception:
        try:
            if mesh_device is not None:
                ttnn.close_mesh_device(mesh_device)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise


def close_ring_joint_sdpa_runtime(runtime: RingJointSDPARuntime, *, clear_program_cache=False):
    try:
        if clear_program_cache:
            runtime.mesh_device.disable_and_clear_program_cache()
    finally:
        try:
            ttnn.close_mesh_device(runtime.mesh_device)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def nd_sharded_dram_memory_config(device, head_dim):
    num_dram_banks = device.dram_grid_size().x
    core_ranges = [
        ttnn.CoreRange(ttnn.CoreCoord(bank_id, 0), ttnn.CoreCoord(bank_id, 0)) for bank_id in range(num_dram_banks)
    ]
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, head_dim],
        grid=ttnn.CoreRangeSet(core_ranges),
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=nd_shard_spec)


# ============================================================================
# TEST CASE GENERATION
# ============================================================================


def get_test_case_id(config: ModelConfig, q_chunk_size: int, k_chunk_size: int) -> str:
    """Generate a unique test case ID based on model config and chunk sizes."""
    return f"{config.name}-q{q_chunk_size}-k{k_chunk_size}"


# fp32_dest_acc_en=True doubles the tile size of cb_qk_im (Sq×Sk tiles) and
# cb_sum_A/B (Sq tiles each). Extra static CB bytes per (q, k) combo:
#     Δ = (Sq·Sk + 2·Sq) · (fp32_tile_bytes − bf16_tile_bytes)
#       = Sq · (Sk + 2) · 2048 bytes
# 192 KB caps Δ at what wan/videogen shapes at d=128 can absorb without pushing
# static CBs past BH L1. Above that, promotion is dropped from the sweep.
FP32_MAX_STATIC_CB_DELTA_BYTES = 192 * 1024


def _fp32_static_cb_delta_bytes(q_chunk_size: int, k_chunk_size: int) -> int:
    Sq = q_chunk_size // 32
    Sk = k_chunk_size // 32
    return (Sq * Sk + 2 * Sq) * 2048


def get_model_qk_configs(config: ModelConfig, fp32_dest_acc_en: bool = False) -> List[Tuple[int, int]]:
    """Return q/k chunk-size combos for a model, filtered to those that fit static CB budget in fp32."""
    combos = list(product(config.q_chunk_sizes, config.k_chunk_sizes))
    if not fp32_dest_acc_en:
        return combos
    return [(q, k) for (q, k) in combos if _fp32_static_cb_delta_bytes(q, k) <= FP32_MAX_STATIC_CB_DELTA_BYTES]


def generate_test_configs(mesh_config: MeshConfig, model_configs: Dict[str, ModelConfig]):
    """
    Generate (b, sq, nhq, nhk, nhv, d_q, d_k, d_v, q_chunk_size, k_chunk_size, is_causal, is_balanced, q_dtype, kv_dtype) tuples for all model configs.

    Each model defines its own Q/K chunk sizes, so the cross-product is per-model.

    NOTE: Uses detect_devices_without_opening() to avoid holding device locks
    during pytest collection, which would block subprocess profiling.
    """
    if mesh_config.num_devices < 2:
        return [], []

    configs = []
    config_ids = []

    for _, model in model_configs.items():
        nhq, nhk, nhv = scaled_model_heads_for_mesh(model, mesh_config)
        for q_chunk, k_chunk in product(model.q_chunk_sizes, model.k_chunk_sizes):
            configs.append(
                (
                    BATCH_SIZE,
                    model.seq_len * mesh_config.sp_size,  # Global sequence length across all devices in the ring
                    nhq,  # Total query heads across all TP shards
                    nhk,  # Total key heads across all TP shards
                    nhv,  # Total value heads across all TP shards
                    model.d_q,
                    model.d_k,
                    model.d_v,
                    q_chunk,
                    k_chunk,
                    model.is_causal,
                    model.is_balanced,
                    model.q_dtype,
                    model.kv_dtype,
                )
            )
            config_ids.append(get_test_case_id(model, q_chunk, k_chunk))

    return configs, config_ids


def create_global_semaphores(mesh_device, cores, initial_value, *, count=2):
    """Create global semaphore handles for CCL coordination."""
    return [ttnn.create_global_semaphore(mesh_device, cores, initial_value) for _ in range(count)]


def profile_ring_joint_runtime_duration_ns(mesh_device, run_fn):
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for SDPA perf checks")

    _, records = profile_realtime_program(
        mesh_device,
        run_fn,
        collect_all=True,
    )
    runtime_id = records[0]["runtime_id"]
    first_program_records = [record for record in records if record["runtime_id"] == runtime_id]
    duration_ns = max(record["duration_ns"] for record in first_program_records)
    return int(duration_ns), first_program_records


def to_balanced_growing_cache_layout(src_full, sp_size, chunk_size, last_uploaded_chunk):
    """Pack a growing chunked K/V cache into the per-device slab layout expected by ring joint SDPA.

    "Balanced" here names the chunked cache storage layout, not the causal zigzag work balancing
    controlled by the is_balanced flag.
    """
    n_populated = last_uploaded_chunk + 1
    slab_rows = chunk_size // sp_size
    K_local_curr = n_populated * slab_rows
    populated_len = n_populated * chunk_size
    b, nh, _, d = src_full.shape
    perm = torch.zeros(b, nh, populated_len, d, dtype=src_full.dtype, device=src_full.device)
    for dev in range(sp_size):
        for chunk in range(n_populated):
            local_start = dev * K_local_curr + chunk * slab_rows
            global_start = chunk * chunk_size + dev * slab_rows
            perm[:, :, local_start : local_start + slab_rows, :] = src_full[
                :, :, global_start : global_start + slab_rows, :
            ]
    return perm


def to_circular_cache_layout(src_full, sp_size, chunk_size, chunk_idx, total_seq, sliding_window_size):
    """Pack the resident chunks into the circular per-device K/V cache exactly as the model lays it out:
    capacity from ``sliding_capacity_tokens`` (whole chunk slabs, chunk group g in slab g mod n_slabs) and
    each shard row's global position from ``bounded_blockcyclic_positions``, after chunks 0..chunk_idx were
    written. Rows never written stay zero. Device-major like to_balanced_growing_cache_layout."""
    capacity = sliding_capacity_tokens(total_seq, (chunk_size,), sliding_window=sliding_window_size)
    pos = bounded_blockcyclic_positions(sp_size, chunk_size, capacity, (chunk_idx + 1) * chunk_size)
    b, nh, _, d = src_full.shape
    perm = torch.zeros(b, nh, pos.numel(), d, dtype=src_full.dtype, device=src_full.device)
    valid = pos >= 0
    perm[:, :, valid, :] = src_full[:, :, pos[valid], :]
    return perm


def call_sdpa(
    tt_q,
    tt_k,
    tt_v,
    logical_n,
    is_causal,
    is_balanced,
    p_buf_k,
    p_buf_v,
    program_config,
    compute_kernel_config,
    ccl_semaphore_handles,
    num_links,
    sp_axis,
    mesh_device,
    topology,
    worker_sub_device_id,
    ccl_column,
    *,
    scale=None,
    kv_cache_batch_idx=None,
    kv_actual_isl=None,
    is_cross=False,
    attention_sink=None,
    sliding_window_size=None,
    slot_id=None,
    kv_actual_isl_tensor=None,
    kv_cache_num_layers=None,
    kv_cache_layer_idx=None,
    circular_kv_cache=False,
    kv_valid_end_tensor=None,
    ccl_core_grid_offset=None,
    output_concat_heads=False,
    v_heads_in_row=False,
):
    """The all-gather runs on column ccl_column, or row-major from ccl_core_grid_offset when given."""
    tt_out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
        tt_q,
        tt_k,
        tt_v,
        None,
        None,
        None,
        persistent_output_buffer_k=p_buf_k,
        persistent_output_buffer_v=p_buf_v,
        joint_strategy="rear",
        logical_n=logical_n,
        is_causal=is_causal,
        is_balanced=is_balanced,
        is_cross=is_cross,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_semaphore_handles,
        num_links=num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=topology,
        subdevice_id=worker_sub_device_id,
        ccl_core_grid_offset=(ccl_column, 0) if ccl_core_grid_offset is None else ccl_core_grid_offset,
        use_column_major_ccl=ccl_core_grid_offset is None,
        scale=scale,
        kv_cache_batch_idx=kv_cache_batch_idx,
        kv_actual_isl=kv_actual_isl,
        attention_sink=attention_sink,
        sliding_window_size=sliding_window_size,
        slot_id=slot_id,
        kv_actual_isl_tensor=kv_actual_isl_tensor,
        kv_cache_num_layers=kv_cache_num_layers,
        kv_cache_layer_idx=kv_cache_layer_idx,
        circular_kv_cache=circular_kv_cache,
        kv_valid_end_tensor=kv_valid_end_tensor,
        output_concat_heads=output_concat_heads,
        v_heads_in_row=v_heads_in_row,
    )
    return tt_out


def gpt_oss_tp8_sp4_mesh_config():
    cfg = GPT_OSS_RING_SINK_CONFIG
    if MESH_CONFIG.num_devices != cfg.tp_size * cfg.sp_size:
        pytest.skip(
            f"GPT-OSS ring-sink tests require {cfg.tp_size * cfg.sp_size} devices for "
            f"TP={cfg.tp_size}, SP={cfg.sp_size}; detected {MESH_CONFIG.num_devices}"
        )
    mesh_config = replace(MESH_CONFIG, tp_size=cfg.tp_size, sp_size=cfg.sp_size)
    assert mesh_config.num_devices == mesh_config.tp_size * mesh_config.sp_size
    assert cfg.global_q_heads % mesh_config.tp_size == 0
    assert cfg.global_kv_heads % mesh_config.tp_size == 0
    return mesh_config


def gpt_oss_chunked_mesh_config():
    """Use production TP8/SP4 on Galaxy and the supported native-ring surrogate elsewhere."""
    if MESH_CONFIG.num_devices == GPT_OSS_RING_SINK_CONFIG.tp_size * GPT_OSS_RING_SINK_CONFIG.sp_size:
        return gpt_oss_tp8_sp4_mesh_config()
    if MESH_CONFIG.num_devices not in (4, 8):
        pytest.skip(f"GPT-OSS chunked sliding requires a 4- or 8-device ring, got {MESH_CONFIG.num_devices}")
    return replace(MESH_CONFIG, tp_size=1, sp_size=MESH_CONFIG.num_devices)


def gpt_oss_native_ring_batch_size(mesh_config: MeshConfig) -> int:
    """Scale the native-ring GPT-OSS surrogate batch with its SP ring size.

    QuietBox's SP4 ring covers the B1 surrogate; LoudBox's SP8 ring covers the
    corresponding B2 schedule.  Keeping the total work per ring group constant
    lets the same coverage run on both systems.
    """
    if mesh_config.sp_size not in (4, 8):
        pytest.skip(f"GPT-OSS native-ring surrogate requires SP4 or SP8, got SP{mesh_config.sp_size}")
    return mesh_config.sp_size // 4


def run_ring_joint_sdpa(
    mesh_config,
    b,
    nhq,
    nhk,
    sq,
    d_q,
    q_chunk_size,
    k_chunk_size,
    q_dtype,
    *,
    nhv=None,
    d_k=None,
    d_v=None,
    kv_dtype=None,
    is_causal=False,
    is_balanced=False,
    pcc_threshold=DEFAULT_PCC_THRESHOLD,
    rmse_threshold=None,
    do_check=True,
    num_iterations=1,
    # logical_n as a device tensor instead of a host int. Pure transport change, so the accuracy check
    # below must pass identically.
    logical_as_tensor=False,
):
    """
    Run Ring Joint Attention SDPA using direct ttnn operations with auto-detected devices.

    Args:
        b: Batch size (typically 1)
        nhq: Number of query heads
        nhk: Number of key heads (can be 1 for MLA)
        sq: Base sequence length (will be distributed across ring)
        d_q: Query head dimension
        q_chunk_size: Query chunk size for tiling
        k_chunk_size: Key chunk size for tiling
        q_dtype: Data type for Q tensor (e.g., ttnn.bfloat16)
        nhv: Number of value heads (defaults to nhq)
        d_k: Key head dimension (defaults to d_q)
        d_v: Value head dimension (defaults to d_q)
        kv_dtype: Data type for K/V tensors (defaults to q_dtype, can be ttnn.bfloat8_b for MLA)
        is_causal: Whether to use causal attention mask
        is_balanced: Whether to use balanced zigzag work distribution (for causal attention)
        pcc_threshold: Pearson correlation threshold for accuracy
        rmse_threshold: Root mean square error threshold
        do_check: Whether to verify accuracy against PyTorch reference
        num_iterations: Number of times to run the op (>1 for determinism testing)
    """
    # Apply defaults for optional parameters
    if nhv is None:
        nhv = nhq
    if d_k is None:
        d_k = d_q
    if d_v is None:
        d_v = d_q
    if kv_dtype is None:
        kv_dtype = q_dtype

    logger.debug(
        f"run_ring_joint_sdpa params: b={b}, nhq={nhq}, nhk={nhk}, nhv={nhv}, "
        f"sq={sq}, d_q={d_q}, d_k={d_k}, d_v={d_v}, "
        f"q_chunk={q_chunk_size}, k_chunk={k_chunk_size}, "
        f"q_dtype={q_dtype}, kv_dtype={kv_dtype}, "
        f"is_causal={is_causal}, is_balanced={is_balanced}, "
        f"pcc_threshold={pcc_threshold}, rmse_threshold={rmse_threshold}, "
        f"do_check={do_check}, num_iterations={num_iterations}"
    )

    # Ensure reproducible results
    torch.manual_seed(1234)

    if not is_supported_ring_joint_head_mode(nhq, nhk, nhv):
        pytest.skip(f"Unsupported ring joint attention heads: nhq={nhq}, nhk={nhk}, nhv={nhv}")

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config

    try:
        if mesh_config.tp_size > 1 and nhq % mesh_config.tp_size != 0:
            pytest.skip(
                f"num_heads ({nhq}) must be divisible by TP size ({mesh_config.tp_size}) for multi-ring architecture"
            )

        # Create tensors with appropriate shapes
        # Q: [b, nhq, sq, d_q]
        # K: [b, nhk, sq, d_k] - nhk can be 1 for MLA (broadcast to all Q heads)
        # V: [b, nhv, sq, d_v] - nhv typically equals nhq
        Q = fa_rand(b, nhq, sq, d_q)
        K = fa_rand(b, nhk, sq, d_k)
        V = fa_rand(b, nhv, sq, d_v)

        # Keep original tensors for reference comparison (before any reordering)
        Q_original, K_original, V_original = Q, K, V

        # Apply balanced reordering if enabled (for causal attention workload balancing)
        chunk_order = None
        if is_balanced:
            chunk_order = create_balanced_chunk_order(mesh_config.sp_size)
            Q = reorder_tensor_chunks(Q, chunk_order)
            K = reorder_tensor_chunks(K, chunk_order)
            V = reorder_tensor_chunks(V, chunk_order)

        # Create persistent output buffers
        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = None
        if mesh_config.tp_size > 1:
            kv_shard_dims[tp_axis] = 1

        # Persistent K output buffer uses nhk and d_k dimensions
        # Persistent V output buffer uses nhv and d_v dimensions
        expected_output_seq_len = sq

        # For K buffer: handle nhk=1 case (MLA) - may need different sharding
        persistent_k_shard_dims = [None, None]
        persistent_k_shard_dims[sp_axis] = None
        if mesh_config.tp_size > 1 and nhk != 1:
            persistent_k_shard_dims[tp_axis] = 1

        persistent_output_buffer_k = ttnn.from_torch(
            torch.zeros(b, nhk, expected_output_seq_len, d_k),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_k_shard_dims
            ),
        )
        persistent_output_buffer_v = ttnn.from_torch(
            torch.zeros(b, nhv, expected_output_seq_len, d_v),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_shard_dims),
        )
        fence_persistent_buffers(mesh_device)

        # Create program config
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
        )

        # Convert to TT tensors with appropriate mesh sharding
        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        # K tensor may have nhk=1 (MLA), different sharding
        sdpa_k_shard_dims = [None, None]
        sdpa_k_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1 and nhk != 1:
            sdpa_k_shard_dims[tp_axis] = 1

        # Q tensor uses q_dtype
        tt_Q = ttnn.from_torch(
            Q,
            dtype=q_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            ),
        )
        # K, V tensors use kv_dtype (can be bfloat8_b for MLA)
        tt_K = ttnn.from_torch(
            K,
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_k_shard_dims
            ),
        )
        tt_V = ttnn.from_torch(
            V,
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            ),
        )

        # Set logical_n to the original full sequence length
        corrected_logical_n = sq
        if logical_as_tensor:
            corrected_logical_n = ttnn.from_torch(
                torch.tensor([sq], dtype=torch.int64).reshape(1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

        # Precompute mesh composer dims
        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1

        # Run ring joint attention
        reference_output = None
        for i in range(num_iterations):
            tt_out = call_sdpa(
                tt_Q,
                tt_K,
                tt_V,
                corrected_logical_n,
                is_causal=is_causal,
                is_balanced=is_balanced,
                p_buf_k=persistent_output_buffer_k,
                p_buf_v=persistent_output_buffer_v,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                ccl_semaphore_handles=ccl_semaphore_handles,
                num_links=num_links,
                sp_axis=sp_axis,
                mesh_device=mesh_device,
                topology=topology,
                worker_sub_device_id=worker_sub_device_id,
                ccl_column=ccl_column,
            )

            # Convert main output to torch and slice out tile-padding
            tt_out_torch = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.create_mesh_composer(
                    mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
                ),
            )
            tt_out_torch = tt_out_torch[:, :, :sq, :]

            # Reverse balanced reordering if enabled (restore original sequence order)
            if is_balanced and chunk_order is not None:
                tt_out_torch = reverse_reorder_tensor_chunks(tt_out_torch, chunk_order)

            # Determinism mode: compare each output to the first
            if num_iterations > 1:
                if reference_output is None:
                    reference_output = tt_out_torch
                elif not torch.equal(reference_output, tt_out_torch):
                    diff_mask = reference_output != tt_out_torch
                    num_diffs = diff_mask.sum().item()
                    max_diff = (reference_output - tt_out_torch).abs().max().item()
                    pytest.fail(
                        f"Ring joint SDPA output at iteration {i} differs from iteration 0: "
                        f"{num_diffs} differing elements, max diff = {max_diff}"
                    )

        if num_iterations > 1:
            logger.info(f"Ring joint SDPA determinism verified: all {num_iterations} outputs are exactly equal")
            return

        if not do_check:
            return

        # Compute PyTorch reference on ORIGINAL data (before balanced reordering)
        gt_main = torch_sdpa_reference(Q_original, K_original, V_original, is_causal=is_causal)

        # Verify accuracy for main output
        out_pass_main, out_pcc_main = comp_pcc(gt_main, tt_out_torch, pcc_threshold)
        rmse_main = torch.sqrt(((gt_main - tt_out_torch) ** 2).mean()).item()
        logger.info(f"Main output - PCC: {out_pcc_main}, RMSE: {rmse_main:.6f}")

        if rmse_threshold is not None:
            assert rmse_main < rmse_threshold, f"Main RMSE {rmse_main:.6f} exceeds threshold {rmse_threshold}"
        assert out_pass_main, f"Main PCC {out_pcc_main} below threshold {pcc_threshold}"

    finally:
        close_ring_joint_sdpa_runtime(runtime)


def run_ring_joint_sdpa_model_configs(
    mesh_config,
    model: ModelConfig,
    qk_configs: Sequence[Tuple[int, int]],
    *,
    pcc_threshold=DEFAULT_PCC_THRESHOLD,
    rmse_threshold=None,
    do_check=True,
    num_iterations=1,
    runtime: RingJointSDPARuntime = None,
    fp32_dest_acc_en: bool = False,
    use_attention_sink: bool = False,
    streaming_fp32_dest: bool = False,
):
    """Run all q/k configs for one model while reusing shared inputs, mesh setup, and reference data."""
    qk_configs = list(qk_configs)
    assert qk_configs, f"No q/k configs provided for {model.name}"

    torch.manual_seed(1234)

    b = BATCH_SIZE
    nhq, nhk, nhv = scaled_model_heads_for_mesh(model, mesh_config)
    sq = model.seq_len * mesh_config.sp_size
    d_q, d_k, d_v = model.d_q, model.d_k, model.d_v
    q_dtype, kv_dtype = model.q_dtype, model.kv_dtype
    is_causal, is_balanced = model.is_causal, model.is_balanced
    if use_attention_sink:
        assert is_causal, "attention sink coverage requires causal attention"

    logger.debug(
        f"run_ring_joint_sdpa_model_configs params: model={model.name}, b={b}, "
        f"nhq={nhq}, nhk={nhk}, nhv={nhv}, sq={sq}, d_q={d_q}, d_k={d_k}, d_v={d_v}, "
        f"qk_configs={qk_configs}, q_dtype={q_dtype}, kv_dtype={kv_dtype}, "
        f"is_causal={is_causal}, is_balanced={is_balanced}, "
        f"pcc_threshold={pcc_threshold}, rmse_threshold={rmse_threshold}, "
        f"do_check={do_check}, num_iterations={num_iterations}"
    )

    if not is_supported_ring_joint_head_mode(nhq, nhk, nhv):
        pytest.skip(f"Unsupported ring joint attention heads: nhq={nhq}, nhk={nhk}, nhv={nhv}")

    owns_runtime = runtime is None
    if runtime is None:
        runtime = open_ring_joint_sdpa_runtime(mesh_config, fp32_dest_acc_en=fp32_dest_acc_en)

    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config
    worker_sub_device_id = runtime.worker_sub_device_id

    try:
        if mesh_config.tp_size > 1 and nhq % mesh_config.tp_size != 0:
            pytest.skip(
                f"num_heads ({nhq}) must be divisible by TP size ({mesh_config.tp_size}) for multi-ring architecture"
            )

        if num_iterations > 1:
            Q = deterministic_input_tensor(b, nhq, sq, d_q, offset=0.125)
            K = deterministic_input_tensor(b, nhk, sq, d_k, offset=0.25)
            V = deterministic_input_tensor(b, nhv, sq, d_v, offset=0.375)
        else:
            Q = fa_rand(b, nhq, sq, d_q)
            K = fa_rand(b, nhk, sq, d_k)
            V = fa_rand(b, nhv, sq, d_v)
        Q_original, K_original, V_original = Q, K, V
        operator_sink = None
        if use_attention_sink:
            scale = d_q**-0.5
            model_sink = torch.linspace(-4.0, 12.0, nhq).reshape(1, nhq, 1, 1)
            operator_sink = model_sink / scale

        chunk_order = None
        if is_balanced:
            chunk_order = create_balanced_chunk_order(mesh_config.sp_size)
            Q = reorder_tensor_chunks(Q, chunk_order)
            K = reorder_tensor_chunks(K, chunk_order)
            V = reorder_tensor_chunks(V, chunk_order)

        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = None
        if mesh_config.tp_size > 1:
            kv_shard_dims[tp_axis] = 1

        persistent_k_shard_dims = [None, None]
        persistent_k_shard_dims[sp_axis] = None
        if mesh_config.tp_size > 1 and nhk != 1:
            persistent_k_shard_dims[tp_axis] = 1

        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        sdpa_k_shard_dims = [None, None]
        sdpa_k_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1 and nhk != 1:
            sdpa_k_shard_dims[tp_axis] = 1

        tt_Q = ttnn.from_torch(
            Q,
            dtype=q_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            ),
        )
        tt_K = ttnn.from_torch(
            K,
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_k_shard_dims
            ),
        )
        tt_V = ttnn.from_torch(
            V,
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            ),
        )
        tt_attention_sink = None
        if operator_sink is not None:
            sink_shard_dims = [None, None]
            if mesh_config.tp_size > 1:
                sink_shard_dims[tp_axis] = 1
            tt_attention_sink = ttnn.from_torch(
                operator_sink,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sink_shard_dims
                ),
            )

        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
        mesh_composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        gt_main = None
        if do_check and num_iterations == 1:
            gt_main = torch_sdpa_reference(
                Q_original, K_original, V_original, is_causal=is_causal, attention_sink=operator_sink
            )

        use_device_determinism_compare = num_iterations > 1 and sq % ttnn.TILE_SIZE == 0 and d_v % ttnn.TILE_SIZE == 0

        def create_persistent_buffers():
            persistent_output_buffer_k = ttnn.from_torch(
                torch.zeros(b, nhk, sq, d_k),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_k_shard_dims
                ),
            )
            persistent_output_buffer_v = ttnn.from_torch(
                torch.zeros(b, nhv, sq, d_v),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_shard_dims
                ),
            )
            fence_persistent_buffers(mesh_device)
            return persistent_output_buffer_k, persistent_output_buffer_v

        persistent_output_buffer_k, persistent_output_buffer_v = create_persistent_buffers()
        model_mismatch_marker = None
        model_mismatch_markers_by_config = []
        for q_chunk_size, k_chunk_size in qk_configs:
            config_id = get_test_case_id(model, q_chunk_size, k_chunk_size)
            logger.info(f"Running ring joint SDPA {config_id}")

            program_config = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=sdpa_compute_grid,
                q_chunk_size=q_chunk_size,
                k_chunk_size=k_chunk_size,
                exp_approx_mode=False,
                streaming_fp32_dest=streaming_fp32_dest,
            )

            reference_output = None
            reference_tt_out = None
            mismatch_marker = None
            tt_out_torch = None
            for i in range(num_iterations):
                tt_out = call_sdpa(
                    tt_Q,
                    tt_K,
                    tt_V,
                    sq,
                    is_causal=is_causal,
                    is_balanced=is_balanced,
                    p_buf_k=persistent_output_buffer_k,
                    p_buf_v=persistent_output_buffer_v,
                    program_config=program_config,
                    compute_kernel_config=compute_kernel_config,
                    ccl_semaphore_handles=ccl_semaphore_handles,
                    num_links=num_links,
                    sp_axis=sp_axis,
                    mesh_device=mesh_device,
                    topology=topology,
                    worker_sub_device_id=worker_sub_device_id,
                    ccl_column=ccl_column,
                    attention_sink=tt_attention_sink,
                )

                if use_device_determinism_compare:
                    if reference_tt_out is None:
                        reference_tt_out = tt_out
                    else:
                        mismatch_marker = merge_device_mismatch_markers(
                            mismatch_marker,
                            device_tensors_mismatch_marker(reference_tt_out, tt_out),
                        )
                    continue

                tt_out_torch = ttnn.to_torch(tt_out, mesh_composer=mesh_composer)
                tt_out_torch = tt_out_torch[:, :, :sq, :]

                if do_check and num_iterations == 1 and is_balanced and chunk_order is not None:
                    tt_out_torch = reverse_reorder_tensor_chunks(tt_out_torch, chunk_order)

                if num_iterations > 1:
                    if reference_output is None:
                        reference_output = tt_out_torch
                    elif not torch.equal(reference_output, tt_out_torch):
                        diff_mask = reference_output != tt_out_torch
                        num_diffs = diff_mask.sum().item()
                        max_diff = (reference_output - tt_out_torch).abs().max().item()
                        pytest.fail(
                            f"Ring joint SDPA {config_id} output at iteration {i} differs from iteration 0: "
                            f"{num_diffs} differing elements, max diff = {max_diff}"
                        )

            if num_iterations > 1:
                if use_device_determinism_compare and mismatch_marker is not None:
                    model_mismatch_marker = merge_device_mismatch_markers(model_mismatch_marker, mismatch_marker)
                    model_mismatch_markers_by_config.append((config_id, mismatch_marker))
                elif not use_device_determinism_compare:
                    logger.info(f"Ring joint SDPA {config_id} determinism verified: all {num_iterations} outputs match")
            elif do_check:
                assert_pcc_rmse(gt_main, tt_out_torch, pcc_threshold, rmse_threshold, f"Main output {config_id}")

        if num_iterations > 1 and use_device_determinism_compare and model_mismatch_marker is not None:
            if device_mismatch_marker_is_set(model_mismatch_marker):
                for config_id, mismatch_marker in model_mismatch_markers_by_config:
                    if device_mismatch_marker_is_set(mismatch_marker):
                        pytest.fail(f"Ring joint SDPA {config_id} produced output that differs from iteration 0")
                pytest.fail(f"Ring joint SDPA {model.name} produced output that differs from iteration 0")
            for config_id, _ in model_mismatch_markers_by_config:
                logger.info(f"Ring joint SDPA {config_id} determinism verified: all {num_iterations} outputs match")

    finally:
        if owns_runtime:
            close_ring_joint_sdpa_runtime(runtime)


def run_ring_mla_sdpa(
    mesh_config,
    b,
    nhq,
    nhk,
    sq,
    d_q,
    d_k,
    d_v,
    q_chunk_size,
    k_chunk_size,
    q_dtype,
    kv_dtype,
    *,
    is_balanced=True,
    pcc_threshold=DEFAULT_PCC_THRESHOLD,
    rmse_threshold=DEFAULT_RMSE_THRESHOLD,
    do_check=True,
    num_iterations=1,
    kv_cache_batch_idx=None,
    cache_batch=2,
    fp32_dest_acc_en: bool = False,
    runtime: RingJointSDPARuntime = None,
):
    """Run ring_mla where V is the first d_v columns of the single KV tensor."""
    if mesh_config.sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={mesh_config.sp_size}")
    if nhk != 1:
        pytest.skip(f"Focused ring_mla test covers MLA shared-KV-head shapes, got nhk={nhk}")

    torch.manual_seed(1234)

    owns_runtime = runtime is None
    if runtime is None:
        runtime = open_ring_joint_sdpa_runtime(mesh_config, fp32_dest_acc_en=fp32_dest_acc_en)
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config

    try:
        Q = fa_rand(b, nhq, sq, d_q)
        KV = fa_rand(b, nhk, sq, d_k)
        V_prefix = KV[:, :, :, :d_v]
        Q_original, KV_original, V_original = Q, KV, V_prefix
        if kv_cache_batch_idx is not None:
            assert b == 1, f"ring_mla indexed K/V cache requires Q batch 1, got {b}"
            assert (
                0 <= kv_cache_batch_idx < cache_batch
            ), f"kv_cache_batch_idx {kv_cache_batch_idx} must be in [0, {cache_batch})"

        chunk_order = None
        if is_balanced:
            chunk_order = create_balanced_chunk_order(mesh_config.sp_size)
            Q = reorder_tensor_chunks(Q, chunk_order)
            KV = reorder_tensor_chunks(KV, chunk_order)

        kv_cache_batch = b
        KV_input = KV
        if kv_cache_batch_idx is not None:
            kv_cache_batch = cache_batch
            KV_input = fa_rand(cache_batch, nhk, sq, d_k)
            KV_input[kv_cache_batch_idx : kv_cache_batch_idx + 1] = KV

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
        )

        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        sdpa_kv_shard_dims = [None, None]
        sdpa_kv_shard_dims[sp_axis] = 2

        persistent_kv_shard_dims = [None, None]
        persistent_kv_shard_dims[sp_axis] = None

        tt_Q = ttnn.from_torch(
            Q,
            dtype=q_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            ),
        )
        tt_KV = ttnn.from_torch(
            KV_input,
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_kv_shard_dims
            ),
        )
        persistent_output_buffer_kv = ttnn.from_torch(
            torch.zeros(kv_cache_batch, nhk, sq, d_k),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_kv_shard_dims
            ),
        )
        fence_persistent_buffers(mesh_device)

        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
        reference_output = None
        for i in range(num_iterations):
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_Q,
                tt_KV,
                persistent_output_buffer_kv=persistent_output_buffer_kv,
                head_dim_v=d_v,
                logical_n=sq,
                is_balanced=is_balanced,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=ccl_semaphore_handles,
                num_links=num_links,
                cluster_axis=sp_axis,
                mesh_device=mesh_device,
                topology=topology,
                subdevice_id=worker_sub_device_id,
                ccl_core_grid_offset=(ccl_column, 0),
                use_column_major_ccl=True,
                kv_cache_batch_idx=kv_cache_batch_idx,
            )

            tt_out_torch = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.create_mesh_composer(
                    mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
                ),
            )
            tt_out_torch = tt_out_torch[:, :, :sq, :d_v]
            if is_balanced and chunk_order is not None:
                tt_out_torch = reverse_reorder_tensor_chunks(tt_out_torch, chunk_order)

            if num_iterations > 1:
                if reference_output is None:
                    reference_output = tt_out_torch
                elif not torch.equal(reference_output, tt_out_torch):
                    max_diff = (reference_output - tt_out_torch).abs().max().item()
                    pytest.fail(f"ring_mla output at iteration {i} differs from iteration 0, max diff={max_diff}")

        if num_iterations > 1 or not do_check:
            return

        gt_main = torch_sdpa_reference(Q_original, KV_original, V_original, is_causal=True)
        out_pass, out_pcc = comp_pcc(gt_main, tt_out_torch, pcc_threshold)
        rmse = torch.sqrt(((gt_main - tt_out_torch) ** 2).mean()).item()
        logger.info(f"ring_mla output - PCC: {out_pcc}, RMSE: {rmse:.6f}")
        assert rmse < rmse_threshold, f"ring_mla RMSE {rmse:.6f} exceeds threshold {rmse_threshold}"
        assert out_pass, f"ring_mla PCC {out_pcc} below threshold {pcc_threshold}"

    finally:
        if owns_runtime:
            close_ring_joint_sdpa_runtime(runtime)


# ============================================================================
# CHUNKED-PREFILL VALIDATION
# ============================================================================
CHUNKED_PREFILL_PER_DEVICE_CHUNK = 640
CHUNKED_PREFILL_N_CHUNKS = 11
CHUNKED_PREFILL_CHUNK_SIZE = CHUNKED_PREFILL_PER_DEVICE_CHUNK * MESH_CONFIG.sp_size
CHUNKED_PREFILL_TOTAL_SEQ = CHUNKED_PREFILL_CHUNK_SIZE * CHUNKED_PREFILL_N_CHUNKS
CHUNKED_PREFILL_PCC_THRESHOLD = 0.99
CHUNKED_PREFILL_PCC_THRESHOLD_FP32 = 0.994
# Q/V heads are sharded across tp_axis, so every device in a ring holds the same
# head shard => heads-per-ring == heads-per-device. nhq/nhv below are PER RING; the
# run multiplies by tp_size for the total head count (e.g. 16 per ring => 64 total on
# galaxy 4x8), matching the per-ring convention used by the sweep configs.
# Hardware-dependent to keep per-core work balanced: galaxy has 110 SDPA cores, the
# non-galaxy single ring has 100 (10x10), so it carries fewer heads per ring.
CHUNKED_PREFILL_HEADS_PER_RING = 16 if MESH_CONFIG.is_galaxy else 14
CHUNKED_PREFILL_SEED = 1234
# Set to a chunk index to run/profile only that chunk in isolation instead of the
# full chunked-prefill sequence. Honored by both the accuracy and perf-table tests.
CHUNKED_PREFILL_CHUNK_ID_ENV = "RING_JOINT_CHUNKED_CHUNK_ID"


def get_chunked_only_chunk_id(n_chunks: int):
    """Parse RING_JOINT_CHUNKED_CHUNK_ID; return the chunk index to run, or None for all chunks."""
    raw = os.environ.get(CHUNKED_PREFILL_CHUNK_ID_ENV)
    if raw is None or raw == "":
        return None
    try:
        only_chunk = int(raw)
    except ValueError as e:
        raise AssertionError(f"{CHUNKED_PREFILL_CHUNK_ID_ENV}={raw!r} is not an integer") from e
    assert 0 <= only_chunk < n_chunks, f"{CHUNKED_PREFILL_CHUNK_ID_ENV}={only_chunk} out of range [0, {n_chunks})"
    return only_chunk


def run_ring_joint_sdpa_chunked(
    mesh_config,
    model: ModelConfig,
    batch_size: int = BATCH_SIZE,
    chunk_size: int = CHUNKED_PREFILL_CHUNK_SIZE,
    total_seq: int = CHUNKED_PREFILL_TOTAL_SEQ,
    pcc_threshold: float = CHUNKED_PREFILL_PCC_THRESHOLD,
    rmse_threshold: float = None,
    q_chunk_size: int = None,
    k_chunk_size: int = None,
    qk_configs: Sequence[Tuple[int, int]] = None,
    num_iterations: int = 1,
    indexed_nd_sharded_kv_cache: bool = False,
    kv_cache_batch_idx: int = 1,
    cache_batch: int = 2,
    persistent_buffer_mode: str = "exact_per_chunk",
    use_ring_mla: bool = False,
    do_check: bool = True,
    reuse_kv_buffer: bool = False,
    reuse_kv_upload_once: bool = False,
    use_compact_single_chunk_q: bool = False,
    nd_sharded_kv_cache: bool = False,
    fp32_dest_acc_en: bool = False,
    sliding_window_size: int = None,
    use_attention_sink: bool = False,
    runtime: RingJointSDPARuntime = None,
    reserve_llk_kernel_config: bool = True,
    circular_kv_cache: bool = False,
    attention_sink_values: torch.Tensor = None,
    k_splits: int = 1,
    matmul_math_fidelity=None,
    segmented_accumulation: bool = False,
    math_fidelity=None,
    kv_mean_offset: float = 0.0,
    chunk_indices: Sequence[int] = None,
):
    """
    Validate ring joint SDPA chunked-prefill, or verify deterministic replay.

    SUT: n_chunks calls; each call passes a short Q chunk at absolute positions
    [i*c, (i+1)*c) against a K/V cache holding the first (i+1)*c rows.
    If persistent_buffer_mode="reuse_max", one max-length persistent K/V buffer
    pair is allocated once and reused across all chunks and iterations.

    num_iterations > 1 switches to determinism mode: each chunk's uploaded
    device inputs are reused for num_iterations calls, and later outputs must
    be bit-exact with iteration 0. PCC/RMSE coverage is handled by accuracy tests.

    use_ring_mla=True drives ttnn.transformer.ring_mla instead of the classic
    separate-K/V op: K and V live in a single latent K/V tensor (width d_k) and V
    is its first d_v columns. This is the MLA latent-V deployment shape.

    use_compact_single_chunk_q=True stores only the selected Q chunk. K/V remain
    full-sequence, deterministic nonzero inputs and follow the normal production
    cache-packing path. This mode is only supported without a correctness check.

    nd_sharded_kv_cache=True uploads the K/V cache ND-sharded across DRAM banks, matching the
    production cache layout; the gather buffer stays interleaved, as in production.

    chunk_indices runs only those chunks (each is independent of the ones before it, see below);
    RING_JOINT_CHUNKED_CHUNK_ID, when set, takes precedence with its single chunk.
    """
    torch.manual_seed(CHUNKED_PREFILL_SEED)

    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"Ring joint chunked prefill requires at least 2 devices in ring, got SP={sp_size}")

    assert total_seq % sp_size == 0, f"total_seq {total_seq} must divide sp_size {sp_size}"
    assert chunk_size % sp_size == 0, f"chunk_size {chunk_size} must divide sp_size {sp_size}"
    assert total_seq % chunk_size == 0, f"total_seq {total_seq} must be a multiple of chunk_size {chunk_size}"
    assert persistent_buffer_mode in (
        "exact_per_chunk",
        "reuse_max",
    ), f"Unsupported persistent_buffer_mode={persistent_buffer_mode}"
    if use_ring_mla:
        assert model.nhk == 1, f"ring_mla requires one shared latent K/V head, got nhk={model.nhk}"
        assert not indexed_nd_sharded_kv_cache, "ring_mla chunked path here does not use the indexed ND-sharded cache"
        assert model.d_v <= model.d_k, f"latent V (d_v={model.d_v}) must fit within the K/V latent (d_k={model.d_k})"
    if use_attention_sink:
        assert not use_ring_mla, "attention sink coverage requires separate K/V ring joint SDPA"
    if attention_sink_values is not None:
        assert use_attention_sink, "attention_sink_values requires use_attention_sink"
    # circular_kv_cache: the per-device K/V input is the 2-slab circular cache of the bounded
    # sliding-window layout (current chunk + predecessor at slab g % 2) instead of the full growing
    # prefix; logical_n / kv_actual_isl stay absolute and the op derives the wrap on-device.
    if circular_kv_cache:
        assert sliding_window_size is not None, "circular_kv_cache is a sliding-window layout"
        assert not use_ring_mla and not reuse_kv_buffer and not indexed_nd_sharded_kv_cache
        assert persistent_buffer_mode == "exact_per_chunk", "circular_kv_cache builds a fresh 2-slab cache per chunk"
        assert chunk_size >= sliding_window_size, "the predecessor slab must hold the whole window"

    # reuse_kv_buffer: reuse one fixed, oversized KV cache across all chunks (logical_n / kv_actual_isl
    # grow per chunk) instead of a fresh right-sized input each chunk. Perf-only (pad-rotation permutes
    # the output); covers both ring_mla and classic separate-K/V.
    if reuse_kv_buffer:
        assert persistent_buffer_mode == "reuse_max", "reuse_kv_buffer requires reuse_max"
        assert not do_check, "reuse_kv_buffer is perf-only (pad-rotation permutes output; no PCC check)"
        assert num_iterations == 1, "reuse_kv_buffer is a single-pass perf path"
        assert not indexed_nd_sharded_kv_cache, "reuse_kv_buffer uses its own oversized cache layout"
    # reuse_kv_upload_once: build and upload that cache once with every chunk instead of per chunk (see
    # prepare_chunk_inputs); only the host-side setup changes, not what the device reads.
    assert not reuse_kv_upload_once or reuse_kv_buffer, "reuse_kv_upload_once requires reuse_kv_buffer"
    if indexed_nd_sharded_kv_cache:
        assert batch_size == 1, "Indexed K/V cache test path assumes query batch is 1"
        assert (
            0 <= kv_cache_batch_idx < cache_batch
        ), f"kv_cache_batch_idx {kv_cache_batch_idx} must be in [0, {cache_batch})"
        assert (
            persistent_buffer_mode == "exact_per_chunk"
        ), "Reusable max buffers are not combined with indexed K/V cache"

    n_chunks = total_seq // chunk_size

    # Optional single-chunk mode: run only the chunk whose index matches the env var.
    # Each chunk's K/V cache is rebuilt from scratch (to_balanced_growing_cache_layout), or under
    # reuse_kv_upload_once built once with every chunk, so chunk i does not depend on running chunks 0..i-1 and
    # its device kernel duration is identical whether run in isolation or as part of the full sequence.
    only_chunk = get_chunked_only_chunk_id(n_chunks)
    if only_chunk is not None:
        selected_chunks = {only_chunk}
    elif chunk_indices is not None:
        selected_chunks = set(chunk_indices)
        assert selected_chunks and all(
            0 <= i < n_chunks for i in selected_chunks
        ), f"chunk_indices {sorted(selected_chunks)} must be non-empty and within [0, {n_chunks})"
    else:
        selected_chunks = None

    if use_compact_single_chunk_q:
        assert only_chunk is not None, "Compact Q requires one profiler-selected chunk"
        assert num_iterations == 1, "Compact Q supports one iteration"
        assert not do_check, "Compact Q is not supported by the full-sequence correctness reference"

    if qk_configs is None:
        if q_chunk_size is None:
            q_chunk_size = model.q_chunk_sizes[0]
        if k_chunk_size is None:
            k_chunk_size = model.k_chunk_sizes[0]
        qk_configs = [(q_chunk_size, k_chunk_size)]
    else:
        qk_configs = list(qk_configs)
        assert qk_configs, f"No q/k configs provided for chunked model {model.name}"

    # model.nhq/nhk/nhv are PER RING; scale to total head counts across all TP shards.
    # Only the MLA-style shared-K path keeps nhk=1 replicated across TP.
    nhq, nhk, nhv = scaled_model_heads_for_mesh(model, mesh_config)
    d_q, d_k, d_v = model.d_q, model.d_k, model.d_v
    q_dtype, kv_dtype = model.q_dtype, model.kv_dtype
    # Chunked cache growth is linear in sequence order; balanced zigzag applies only to full prefill.
    is_balanced = False

    b = batch_size

    owns_runtime = runtime is None
    if runtime is None:
        runtime = open_ring_joint_sdpa_runtime(
            mesh_config,
            fp32_dest_acc_en=fp32_dest_acc_en,
            topology=model.topology,
            reserve_llk_kernel_config=reserve_llk_kernel_config,
        )
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config
    if math_fidelity is not None:
        compute_kernel_config = ttnn.init_device_compute_kernel_config(
            runtime.mesh_device.arch(),
            math_fidelity=math_fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=False,
        )

    try:
        torch.manual_seed(CHUNKED_PREFILL_SEED)
        q_storage_seq = chunk_size if use_compact_single_chunk_q else total_seq
        use_deterministic_inputs = num_iterations > 1 or use_compact_single_chunk_q
        if use_deterministic_inputs:
            Q_full = deterministic_input_tensor(b, nhq, q_storage_seq, d_q, offset=0.125)
            K_full = deterministic_input_tensor(b, nhk, total_seq, d_k, offset=0.25)
        else:
            Q_full = fa_rand(b, nhq, q_storage_seq, d_q)
            K_full = fa_rand(b, nhk, total_seq, d_k)
            if kv_mean_offset:
                # Real K/V rows share a mean direction, so the running output grows coherently with the prefix.
                K_full = K_full + kv_mean_offset * torch.randn(1, 1, 1, d_k).abs()

        if use_ring_mla:
            # Latent V: K's first d_v columns (MLA), or its last d_v when K is wider than Q (packed KV).
            V_full = K_full[:, :, :, d_k - d_v :] if d_k > d_q else K_full[:, :, :, :d_v]
        elif use_deterministic_inputs:
            V_full = deterministic_input_tensor(b, nhv, total_seq, d_v, offset=0.375)
        else:
            V_full = fa_rand(b, nhv, total_seq, d_v)
            if kv_mean_offset:
                V_full = V_full + kv_mean_offset * torch.randn(1, 1, 1, d_v).abs()

        operator_sink = None
        if use_attention_sink:
            scale = d_q**-0.5
            model_sink = (
                torch.linspace(-4.0, 12.0, nhq).reshape(1, nhq, 1, 1)
                if attention_sink_values is None
                else attention_sink_values
            )
            assert model_sink.shape == (1, nhq, 1, 1)
            operator_sink = model_sink / scale

        # do_check=False (perf/profiling) skips the full-sequence CPU torch reference: it is an
        # O(total_seq^2) host SDPA that dominates wall-clock, while the device kernel — the only
        # thing the profiler measures — still runs below. Mirrors run_ring_joint_sdpa's do_check.
        ref_full = None
        if num_iterations == 1 and do_check:
            if sliding_window_size is None and operator_sink is None:
                ref_full = torch_sdpa_reference(Q_full, K_full[..., :d_q], V_full, is_causal=True)
            else:
                ref_full = torch.cat(
                    [
                        torch_chunked_causal_sdpa_reference(
                            Q_full[:, :, s:e, :],
                            K_full[:, :, :e, :d_q],
                            V_full[:, :, :e, :],
                            s,
                            sliding_window_size=sliding_window_size,
                            attention_sink=operator_sink,
                        )
                        for s, e in ((i * chunk_size, (i + 1) * chunk_size) for i in range(n_chunks))
                    ],
                    dim=2,
                )

        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        sdpa_k_shard_dims = [None, None]
        sdpa_k_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1 and nhk != 1:
            sdpa_k_shard_dims[tp_axis] = 1

        persistent_k_shard_dims = [None, None]
        if mesh_config.tp_size > 1 and nhk != 1:
            persistent_k_shard_dims[tp_axis] = 1

        # K can be nhk=1 and replicated across TP; V follows nhv/nhq and stays TP-sharded.
        kv_persistent_shard_dims = [None, None]
        if mesh_config.tp_size > 1:
            kv_persistent_shard_dims[tp_axis] = 1

        program_configs = {
            (q_chunk, k_chunk): ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=sdpa_compute_grid,
                q_chunk_size=q_chunk,
                k_chunk_size=k_chunk,
                exp_approx_mode=False,
                k_splits=k_splits,
                matmul_math_fidelity=matmul_math_fidelity,
                segmented_accumulation=segmented_accumulation,
            )
            for q_chunk, k_chunk in qk_configs
        }

        # Dropping any opt-in below must change some chunk's output; a match means it was accepted but not applied.
        def feature_baseline(**overrides):
            base = dict(
                k_splits=k_splits,
                matmul_math_fidelity=matmul_math_fidelity,
                segmented_accumulation=segmented_accumulation,
            )
            base.update(overrides)
            return {
                (q_chunk, k_chunk): ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=sdpa_compute_grid,
                    q_chunk_size=q_chunk,
                    k_chunk_size=k_chunk,
                    exp_approx_mode=False,
                    **base,
                )
                for q_chunk, k_chunk in qk_configs
            }

        feature_baselines = {}
        if do_check and num_iterations == 1:
            if k_splits > 1:
                feature_baselines["K split"] = feature_baseline(k_splits=1)
            if matmul_math_fidelity is not None:
                feature_baselines["matmul_math_fidelity"] = feature_baseline(matmul_math_fidelity=None)
            if segmented_accumulation and k_splits == 1:
                feature_baselines["segmented accumulation"] = feature_baseline(segmented_accumulation=False)
        feature_differs = {}

        use_device_determinism_compare = (
            num_iterations > 1 and chunk_size % ttnn.TILE_SIZE == 0 and d_v % ttnn.TILE_SIZE == 0
        )

        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
        mesh_composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        def upload_q(q_host):
            return ttnn.from_torch(
                q_host,
                dtype=q_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
                ),
            )

        def upload_k(k_host, memory_config=None):
            kwargs = {}
            if memory_config is not None:
                kwargs["memory_config"] = memory_config
            return ttnn.from_torch(
                k_host,
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_k_shard_dims
                ),
                **kwargs,
            )

        def upload_v(v_host, memory_config=None):
            kwargs = {}
            if memory_config is not None:
                kwargs["memory_config"] = memory_config
            return ttnn.from_torch(
                v_host,
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
                ),
                **kwargs,
            )

        tt_attention_sink = None
        if operator_sink is not None:
            sink_shard_dims = [None, None]
            if mesh_config.tp_size > 1:
                sink_shard_dims[tp_axis] = 1
            tt_attention_sink = ttnn.from_torch(
                operator_sink,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sink_shard_dims
                ),
            )

        def to_host(tt_out, expected_q_len):
            out = ttnn.to_torch(tt_out, mesh_composer=mesh_composer)
            return out[:, :, :expected_q_len, :]

        def create_persistent_buffers(seq_len, kv_buffer_batch):
            persistent_output_buffer_k = ttnn.from_torch(
                torch.zeros(kv_buffer_batch, nhk, seq_len, d_k),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_k_shard_dims
                ),
            )
            persistent_output_buffer_v = ttnn.from_torch(
                torch.zeros(kv_buffer_batch, nhv, seq_len, d_v),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_persistent_shard_dims
                ),
            )
            fence_persistent_buffers(mesh_device)
            return persistent_output_buffer_k, persistent_output_buffer_v

        # ring_mla uses one shared latent K/V tensor (width d_k).
        ring_mla_kv_shard_dims = [None, None]
        ring_mla_kv_shard_dims[sp_axis] = 2  # input KV sharded along seq across the ring
        ring_mla_persistent_shard_dims = [None, None]  # gathered KV is replicated (full seq)
        if mesh_config.tp_size > 1 and nhk != 1:
            # One KV head per TP device; MLA keeps its single head replicated.
            ring_mla_kv_shard_dims[tp_axis] = 1
            ring_mla_persistent_shard_dims[tp_axis] = 1

        def upload_kv(kv_host, memory_config=None):
            kwargs = {}
            if memory_config is not None:
                kwargs["memory_config"] = memory_config
            return ttnn.from_torch(
                kv_host,
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=ring_mla_kv_shard_dims
                ),
                **kwargs,
            )

        def create_ring_mla_kv_buffer(seq_len, kv_buffer_batch):
            return ttnn.from_torch(
                torch.zeros(kv_buffer_batch, nhk, seq_len, d_k),
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=ring_mla_persistent_shard_dims
                ),
            )

        logger.info(
            f"Chunked prefill: model={model.name}, use_ring_mla={use_ring_mla}, total_seq={total_seq}, "
            f"sp_size={sp_size}, per-device Q seq_len={total_seq // sp_size}, "
            f"qk_configs={qk_configs}, "
            f"indexed_nd_sharded_kv_cache={indexed_nd_sharded_kv_cache}, "
            f"nd_sharded_kv_cache={nd_sharded_kv_cache}, "
            f"persistent_buffer_mode={persistent_buffer_mode}"
        )

        # Chunked K/V cache layout: device d's local slab c holds global rows
        # [c*chunk_size + d*slab_rows, c*chunk_size + (d+1)*slab_rows). This packing is
        # independent of the is_balanced causal zigzag mode; the cache grows one chunk per call.
        slab_rows = chunk_size // sp_size
        assert chunk_size % sp_size == 0, f"chunk_size {chunk_size} not divisible by sp_size {sp_size}"
        assert slab_rows % 32 == 0, f"slab_rows {slab_rows} not tile-aligned (TILE_HEIGHT=32)"

        # Oversized cache reused across chunks: strictly larger than any chunk's valid prefix, so its
        # stable shape hits one cached program.
        reuse_kv_stable_seq = (math.ceil(total_seq / chunk_size) + 1) * chunk_size

        use_nd_sharded_kv = indexed_nd_sharded_kv_cache or nd_sharded_kv_cache
        k_memory_config = nd_sharded_dram_memory_config(mesh_device, d_k) if use_nd_sharded_kv else None
        v_memory_config = nd_sharded_dram_memory_config(mesh_device, d_v) if use_nd_sharded_kv else None

        # reuse_kv_upload_once: the device K/V cache, uploaded on the first chunk and reused by every later one.
        reused_kv_cache = []

        def prepare_chunk_inputs(i):
            s, e = i * chunk_size, (i + 1) * chunk_size

            if reuse_kv_buffer:
                Q_chunk = Q_full if use_compact_single_chunk_q else Q_full[:, :, s:e, :].contiguous()
                stable_per_dev = reuse_kv_stable_seq // sp_size

                def oversize(host, nh, head_dim):
                    seq_per_dev = host.shape[2] // sp_size
                    assert stable_per_dev >= seq_per_dev, "reuse_kv_stable_seq too small for chunk's valid prefix"
                    out = torch.randn(host.shape[0], nh, sp_size, stable_per_dev, head_dim, dtype=host.dtype) * 100
                    out[:, :, :, :seq_per_dev, :] = host.reshape(host.shape[0], nh, sp_size, seq_per_dev, head_dim)
                    return out.reshape(host.shape[0], nh, reuse_kv_stable_seq, head_dim)

                if reuse_kv_upload_once:
                    # Chunk j sits at the same rows of each device's slab whatever the current chunk, so one oversized
                    # cache holding every chunk serves all calls: each reads only the prefix that logical_n=e /
                    # kv_actual_isl=s (set in run_chunk_call) make valid. Building and uploading it once leaves this
                    # chunk's Q as the only per-chunk host work. Past the valid prefix the slabs hold later chunks'
                    # K/V, then a garbage tail up to reuse_kv_stable_seq; perf-only, so neither is checked.
                    if not reused_kv_cache:

                        def full_cache(full, nh, head_dim):
                            layout = to_balanced_growing_cache_layout(full, sp_size, chunk_size, n_chunks - 1)
                            return oversize(layout, nh, head_dim)

                        if use_ring_mla:
                            reused_kv_cache.extend(
                                [upload_kv(full_cache(K_full, nhk, d_k), memory_config=k_memory_config), None]
                            )
                        else:
                            reused_kv_cache.extend(
                                [
                                    upload_k(full_cache(K_full, nhk, d_k), memory_config=k_memory_config),
                                    upload_v(full_cache(V_full, nhv, d_v), memory_config=v_memory_config),
                                ]
                            )
                    # A chunk-aligned start lays Q out as the chunk's own rows, device-major
                    # (kv_pad_rotation_destinations).
                    tt_K, tt_V = reused_kv_cache
                    return (s, e, b, None, upload_q(Q_chunk), tt_K, tt_V)

                # Pad-rotation layout for the [0, s) prefix + new [s, e) chunk, then grow each device's
                # slab to reuse_kv_stable_seq with a garbage tail. The tail is never read iff the gather
                # honours logical_n=e / kv_actual_isl=s (set in run_chunk_call).
                K_chunk = K_full[:, :, s:e, :].contiguous()

                if use_ring_mla:
                    q_host, kv_host, *_ = build_kv_pad_rotation_mla_inputs(
                        K_full[:, :, :s, :], Q_chunk, K_chunk, s, sp_size, slab_rows
                    )
                    tt_kv = upload_kv(oversize(kv_host, nhk, d_k), memory_config=k_memory_config)
                    return (s, e, b, None, upload_q(q_host), tt_kv, None)

                q_host, k_host, v_host, *_ = build_kv_pad_rotation_inputs(
                    K_full[:, :, :s, :],
                    V_full[:, :, :s, :],
                    Q_chunk,
                    K_chunk,
                    V_full[:, :, s:e, :].contiguous(),
                    s,
                    sp_size,
                    slab_rows,
                )
                return (
                    s,
                    e,
                    b,
                    None,
                    upload_q(q_host),
                    upload_k(oversize(k_host, nhk, d_k), memory_config=k_memory_config),
                    upload_v(oversize(v_host, nhv, d_v), memory_config=v_memory_config),
                )

            Q_chunk = Q_full if use_compact_single_chunk_q else Q_full[:, :, s:e, :].contiguous()
            if circular_kv_cache:
                assert i >= 1, "circular_kv_cache runs need a predecessor chunk (select chunk >= 1)"
                cache_layout = lambda full: to_circular_cache_layout(
                    full, sp_size, chunk_size, i, total_seq, sliding_window_size
                )
            else:
                cache_layout = lambda full: to_balanced_growing_cache_layout(full, sp_size, chunk_size, i)
            K_balanced = cache_layout(K_full)
            kv_buffer_batch = b
            kv_cache_batch_idx_arg = None

            if use_ring_mla:
                return (
                    s,
                    e,
                    kv_buffer_batch,
                    kv_cache_batch_idx_arg,
                    upload_q(Q_chunk),
                    upload_kv(K_balanced, memory_config=k_memory_config),
                    None,
                )

            V_balanced = cache_layout(V_full)
            if indexed_nd_sharded_kv_cache:
                kv_buffer_batch = cache_batch
                kv_cache_batch_idx_arg = kv_cache_batch_idx
                K_input = torch.randn(cache_batch, nhk, e, d_k, dtype=K_balanced.dtype) * 100
                V_input = torch.randn(cache_batch, nhv, e, d_v, dtype=V_balanced.dtype) * 100
                K_input[kv_cache_batch_idx : kv_cache_batch_idx + 1] = K_balanced
                V_input[kv_cache_batch_idx : kv_cache_batch_idx + 1] = V_balanced
            else:
                K_input = K_balanced
                V_input = V_balanced

            return (
                s,
                e,
                kv_buffer_batch,
                kv_cache_batch_idx_arg,
                upload_q(Q_chunk),
                upload_k(K_input, memory_config=k_memory_config),
                upload_v(V_input, memory_config=v_memory_config),
            )

        def get_persistent_buffers(shared_persistent_buffers, chunk_persistent_buffers):
            if persistent_buffer_mode == "reuse_max":
                return shared_persistent_buffers
            return chunk_persistent_buffers

        def run_chunk_call(
            config_id,
            program_config,
            it,
            i,
            s,
            e,
            tt_Q,
            tt_K,
            tt_V,
            persistent_output_buffer_k,
            persistent_output_buffer_v,
            kv_cache_batch_idx_arg,
        ):
            try:
                if use_ring_mla:
                    tt_out, _ = ttnn.transformer.ring_mla(
                        tt_Q,
                        tt_K,
                        persistent_output_buffer_kv=persistent_output_buffer_k,
                        head_dim_v=d_v,
                        logical_n=e,
                        is_balanced=is_balanced,
                        program_config=program_config,
                        compute_kernel_config=compute_kernel_config,
                        dim=2,
                        multi_device_global_semaphore=ccl_semaphore_handles,
                        num_links=num_links,
                        cluster_axis=sp_axis,
                        mesh_device=mesh_device,
                        topology=topology,
                        subdevice_id=worker_sub_device_id,
                        ccl_core_grid_offset=(ccl_column, 0),
                        use_column_major_ccl=True,
                        scale=model.scale,
                        kv_actual_isl=s if reuse_kv_buffer else None,
                    )
                    return tt_out

                return call_sdpa(
                    tt_Q,
                    tt_K,
                    tt_V,
                    e,
                    is_causal=True,
                    is_balanced=is_balanced,
                    p_buf_k=persistent_output_buffer_k,
                    p_buf_v=persistent_output_buffer_v,
                    program_config=program_config,
                    compute_kernel_config=compute_kernel_config,
                    ccl_semaphore_handles=ccl_semaphore_handles,
                    num_links=num_links,
                    sp_axis=sp_axis,
                    mesh_device=mesh_device,
                    topology=topology,
                    worker_sub_device_id=worker_sub_device_id,
                    ccl_column=ccl_column,
                    scale=model.scale,
                    kv_cache_batch_idx=kv_cache_batch_idx_arg,
                    kv_actual_isl=s if (reuse_kv_buffer or circular_kv_cache) else None,
                    sliding_window_size=sliding_window_size,
                    attention_sink=tt_attention_sink,
                    circular_kv_cache=circular_kv_cache,
                )
            except Exception as exc:
                op_name = "ring_mla" if use_ring_mla else "SDPA"
                pytest.fail(
                    f"Chunked prefill {op_name} {config_id} call raised on iter {it}, chunk {i} "
                    f"(Q rows [{s}, {e}), logical_n={e}): {type(exc).__name__}: {exc}"
                )
                raise

        def record_chunk_accuracy(config_id, per_chunk_results, i, s, e, out_i):
            expected_i = ref_full[:, :, s:e, :]
            pcc, rmse = compute_pcc_rmse(expected_i, out_i)
            pcc_passed = pcc >= pcc_threshold
            rmse_passed = rmse_threshold is None or rmse < rmse_threshold
            logger.info(
                f"{config_id} chunk {i:2d} [{s:6d}, {e:6d}) logical_n={e}: PCC={pcc} RMSE={rmse:.6f} "
                f"-> {'PASS' if pcc_passed and rmse_passed else 'FAIL'}"
            )
            if sliding_window_size is not None and not (pcc_passed and rmse_passed):
                q_rows_per_device = chunk_size // sp_size
                for device_index in range(sp_size):
                    row_start = device_index * q_rows_per_device
                    row_end = row_start + q_rows_per_device
                    device_pcc, device_rmse = compute_pcc_rmse(
                        expected_i[:, :, row_start:row_end, :], out_i[:, :, row_start:row_end, :]
                    )
                    logger.info(
                        f"{config_id} device {device_index}: rows=[{row_start}, {row_end}), "
                        f"PCC={device_pcc}, RMSE={device_rmse:.6f}"
                    )
            per_chunk_results.append((i, e, pcc_passed, pcc, rmse_passed, rmse))

        config_ids = {(q, k): get_test_case_id(model, q, k) for q, k in qk_configs}
        per_chunk_results_by_config = {config_id: [] for config_id in config_ids.values()}
        determinism_mismatch_marker = None
        shared_persistent_buffers = None
        compact_sliding_seq = None
        if sliding_window_size is not None:
            max_halo_tokens = max(math.ceil((sliding_window_size - 1) / k_chunk) * k_chunk for _, k_chunk in qk_configs)
            compact_sliding_seq = max(max_halo_tokens, ttnn.TILE_SIZE)
        if persistent_buffer_mode == "reuse_max":
            # The gather buffer must hold the full physical input — the oversized cache under reuse_kv_buffer.
            reuse_seq = (
                compact_sliding_seq
                if compact_sliding_seq is not None
                else reuse_kv_stable_seq
                if reuse_kv_buffer
                else total_seq
            )
            shared_persistent_buffers = (
                create_ring_mla_kv_buffer(reuse_seq, b) if use_ring_mla else create_persistent_buffers(reuse_seq, b)
            )

        for i in range(n_chunks):
            if selected_chunks is not None and i not in selected_chunks:
                continue

            (
                s,
                e,
                kv_buffer_batch,
                kv_cache_batch_idx_arg,
                tt_Q,
                tt_K,
                tt_V,
            ) = prepare_chunk_inputs(i)
            chunk_persistent_buffers = None
            if persistent_buffer_mode != "reuse_max":
                chunk_persistent_buffers = (
                    create_ring_mla_kv_buffer(compact_sliding_seq or e, kv_buffer_batch)
                    if use_ring_mla
                    else create_persistent_buffers(compact_sliding_seq or e, kv_buffer_batch)
                )

            for q_chunk_size, k_chunk_size in qk_configs:
                config_id = config_ids[(q_chunk_size, k_chunk_size)]
                program_config = program_configs[(q_chunk_size, k_chunk_size)]
                persistent_buffers = get_persistent_buffers(shared_persistent_buffers, chunk_persistent_buffers)
                if use_ring_mla:
                    persistent_output_buffer_k = persistent_buffers
                    persistent_output_buffer_v = None
                else:
                    persistent_output_buffer_k, persistent_output_buffer_v = persistent_buffers

                if num_iterations > 1:
                    reference_output = None
                    reference_tt_out = None
                    mismatch_marker = None
                    for it in range(num_iterations):
                        tt_out = run_chunk_call(
                            config_id,
                            program_config,
                            it,
                            i,
                            s,
                            e,
                            tt_Q,
                            tt_K,
                            tt_V,
                            persistent_output_buffer_k,
                            persistent_output_buffer_v,
                            kv_cache_batch_idx_arg,
                        )

                        if use_device_determinism_compare:
                            if reference_tt_out is None:
                                reference_tt_out = tt_out
                            else:
                                mismatch_marker = merge_device_mismatch_markers(
                                    mismatch_marker,
                                    device_tensors_mismatch_marker(reference_tt_out, tt_out),
                                )
                            continue

                        out_i = to_host(tt_out, chunk_size)
                        if use_ring_mla:
                            out_i = out_i[:, :, :, :d_v]

                        if reference_output is None:
                            reference_output = out_i
                        elif not torch.equal(reference_output, out_i):
                            num_diffs = (reference_output != out_i).sum().item()
                            max_diff = (reference_output - out_i).abs().max().item()
                            pytest.fail(
                                f"Chunked prefill {config_id} determinism failed at iter {it}, chunk {i}: "
                                f"{num_diffs} differing elements, max diff = {max_diff}"
                            )
                    if use_device_determinism_compare and mismatch_marker is not None:
                        determinism_mismatch_marker = merge_device_mismatch_markers(
                            determinism_mismatch_marker, mismatch_marker
                        )
                else:
                    tt_out = run_chunk_call(
                        config_id,
                        program_config,
                        0,
                        i,
                        s,
                        e,
                        tt_Q,
                        tt_K,
                        tt_V,
                        persistent_output_buffer_k,
                        persistent_output_buffer_v,
                        kv_cache_batch_idx_arg,
                    )
                    # do_check=False (perf/profiling): the device op above already ran for the
                    # profiler; skip the host readback and PCC comparison against ref_full.
                    if do_check:
                        out_i = to_host(tt_out, chunk_size)
                        if use_ring_mla:
                            out_i = out_i[:, :, :, :d_v]
                        record_chunk_accuracy(
                            config_id,
                            per_chunk_results_by_config[config_id],
                            i,
                            s,
                            e,
                            out_i,
                        )
                        for feature, baseline_configs in feature_baselines.items():
                            baseline_out = run_chunk_call(
                                config_id,
                                baseline_configs[(q_chunk_size, k_chunk_size)],
                                0,
                                i,
                                s,
                                e,
                                tt_Q,
                                tt_K,
                                tt_V,
                                persistent_output_buffer_k,
                                persistent_output_buffer_v,
                                kv_cache_batch_idx_arg,
                            )
                            baseline_i = to_host(baseline_out, chunk_size)
                            if use_ring_mla:
                                baseline_i = baseline_i[:, :, :, :d_v]
                            key = (config_id, feature)
                            feature_differs[key] = feature_differs.get(key, False) or not torch.equal(out_i, baseline_i)

        if num_iterations > 1 and use_device_determinism_compare and determinism_mismatch_marker is not None:
            assert not device_mismatch_marker_is_set(
                determinism_mismatch_marker
            ), "Chunked prefill produced output that differs from iteration 0"

        for (config_id, feature), differs in feature_differs.items():
            assert differs, f"{config_id}: output equals the run without {feature} on every chunk, so it never applied"

        for config_id, per_chunk_results in per_chunk_results_by_config.items():
            failures = [
                (i, e, pcc, rmse)
                for i, e, passed, pcc, rmse_passed, rmse in per_chunk_results
                if not passed or not rmse_passed
            ]
            if failures:
                details = "; ".join(
                    f"chunk {i} (logical_n={e}): PCC={pcc}, RMSE={rmse:.6f}" for i, e, pcc, rmse in failures
                )
                pytest.fail(
                    f"Chunked prefill {config_id} PCC/RMSE failures "
                    f"(pcc_threshold={pcc_threshold}, rmse_threshold={rmse_threshold}): {details}"
                )
            if num_iterations > 1:
                logger.info(
                    f"Chunked prefill {config_id} determinism verified: "
                    f"all {num_iterations} runs of {n_chunks if selected_chunks is None else len(selected_chunks)} "
                    f"chunks are exactly equal"
                )

    finally:
        if owns_runtime:
            close_ring_joint_sdpa_runtime(runtime)


def torch_chunked_causal_sdpa_reference(
    q, k, v, q_abs_offset, scale=None, sliding_window_size=None, attention_sink=None
):
    """Chunked causal SDPA reference where Q rows start at absolute position q_abs_offset."""
    nhq = q.shape[1]

    def take_q_heads(t):
        if t.shape[1] == nhq:
            return t
        assert nhq % t.shape[1] == 0
        heads_per_kv = nhq // t.shape[1]
        kv_indices = torch.arange(nhq) // heads_per_kv
        return t[:, kv_indices]

    if scale is None:
        scale = q.shape[-1] ** -0.5

    sq = q.shape[2]
    sk = k.shape[2]
    if sliding_window_size is not None:
        block_size = 256
        out = torch.empty_like(q)
        for q_start in range(0, sq, block_size):
            q_end = min(q_start + block_size, sq)
            abs_q_start = q_abs_offset + q_start
            abs_q_end = q_abs_offset + q_end
            k_start = max(0, abs_q_start - sliding_window_size + 1)
            k_end = min(sk, abs_q_end)
            q_block = q[:, :, q_start:q_end, :].float()
            k_block = take_q_heads(k[:, :, k_start:k_end, :]).float()
            v_block = take_q_heads(v[:, :, k_start:k_end, :]).float()
            scores = (q_block @ k_block.transpose(-2, -1)) * scale
            q_pos = torch.arange(abs_q_start, abs_q_end)
            k_pos = torch.arange(k_start, k_end)
            scores = scores.masked_fill(k_pos.unsqueeze(0) > q_pos.unsqueeze(1), float("-inf"))
            scores = scores.masked_fill(
                k_pos.unsqueeze(0) < q_pos.unsqueeze(1) - sliding_window_size + 1,
                float("-inf"),
            )
            if attention_sink is not None:
                sink_scores = attention_sink.float() * scale
                sink_scores = sink_scores.expand(q.shape[0], nhq, q_end - q_start, 1)
                weights = torch.softmax(torch.cat([scores, sink_scores], dim=-1), dim=-1)[..., :-1]
            else:
                weights = torch.softmax(scores, dim=-1)
            out[:, :, q_start:q_end, :] = (weights @ v_block).to(q.dtype)
        return out

    k = take_q_heads(k)
    v = take_q_heads(v)
    scores = (q.float() @ k.transpose(-2, -1).float()) * scale
    q_pos = torch.arange(sq) + q_abs_offset
    k_pos = torch.arange(sk)
    scores = scores.masked_fill(k_pos.unsqueeze(0) > q_pos.unsqueeze(1), float("-inf"))
    if attention_sink is not None:
        sink_scores = attention_sink.float() * scale
        sink_scores = sink_scores.expand(q.shape[0], nhq, sq, 1)
        weights = torch.softmax(torch.cat([scores, sink_scores], dim=-1), dim=-1)[..., :-1]
        return (weights @ v.float()).to(q.dtype)
    return (torch.softmax(scores, dim=-1) @ v.float()).to(q.dtype)


def kv_pad_rotation_destinations(kv_actual_isl, new_actual_isl, sp_size, chunk_size_local):
    """Map current valid tokens into the slab-major cache layout used by kv_actual_isl."""
    chunk_size_global = sp_size * chunk_size_local
    q_fill_cursor = [0] * sp_size
    destinations = []

    for token_idx in range(new_actual_isl):
        global_pos = kv_actual_isl + token_idx
        group = global_pos // chunk_size_global
        within_group = global_pos % chunk_size_global
        dev = within_group // chunk_size_local
        cell = within_group % chunk_size_local
        cache_row = group * chunk_size_local + cell
        q_row = q_fill_cursor[dev]
        assert q_row < chunk_size_local, "current chunk overfilled one device's Q slab"
        q_fill_cursor[dev] += 1
        destinations.append((token_idx, dev, cache_row, q_row, global_pos))

    return destinations


def build_kv_pad_rotation_inputs(
    old_cache_k,
    old_cache_v,
    new_tokens_q,
    new_tokens_k,
    new_tokens_v,
    kv_actual_isl,
    sp_size,
    chunk_size_local,
):
    """Build padded Q/K/V host tensors for one KV-pad-aware Ring SDPA call."""
    batch_size = new_tokens_q.shape[0]
    assert old_cache_k.shape[0] == batch_size
    assert old_cache_v.shape[0] == batch_size
    assert new_tokens_k.shape[0] == batch_size
    assert new_tokens_v.shape[0] == batch_size

    nhq = new_tokens_q.shape[1]
    nhk = new_tokens_k.shape[1]
    nhv = new_tokens_v.shape[1]
    d_q = new_tokens_q.shape[3]
    d_k = new_tokens_k.shape[3]
    d_v = new_tokens_v.shape[3]
    new_actual_isl = new_tokens_q.shape[2]
    chunk_size_global = sp_size * chunk_size_local
    logical_n = kv_actual_isl + new_actual_isl
    num_cache_slabs = max(2, math.ceil(logical_n / chunk_size_global))
    cache_seq_per_dev = num_cache_slabs * chunk_size_local

    k_per_dev = torch.zeros(batch_size, sp_size, nhk, cache_seq_per_dev, d_k, dtype=torch.bfloat16)
    v_per_dev = torch.zeros(batch_size, sp_size, nhv, cache_seq_per_dev, d_v, dtype=torch.bfloat16)
    for global_pos in range(kv_actual_isl):
        group = global_pos // chunk_size_global
        within_group = global_pos % chunk_size_global
        dev = within_group // chunk_size_local
        cell = within_group % chunk_size_local
        cache_row = group * chunk_size_local + cell
        k_per_dev[:, dev, :, cache_row, :] = old_cache_k[:, :, global_pos, :]
        v_per_dev[:, dev, :, cache_row, :] = old_cache_v[:, :, global_pos, :]

    q_per_dev = torch.zeros(batch_size, sp_size, nhq, chunk_size_local, d_q, dtype=torch.bfloat16)
    q_global_pos_per_dev = [[None] * chunk_size_local for _ in range(sp_size)]
    destinations = kv_pad_rotation_destinations(kv_actual_isl, new_actual_isl, sp_size, chunk_size_local)
    assert len(destinations) == new_actual_isl
    for token_idx, dev, cache_row, q_row, global_pos in destinations:
        k_per_dev[:, dev, :, cache_row, :] = new_tokens_k[:, :, token_idx, :]
        v_per_dev[:, dev, :, cache_row, :] = new_tokens_v[:, :, token_idx, :]
        q_per_dev[:, dev, :, q_row, :] = new_tokens_q[:, :, token_idx, :]
        q_global_pos_per_dev[dev][q_row] = global_pos

    q_host = q_per_dev.permute(0, 2, 1, 3, 4).reshape(batch_size, nhq, chunk_size_global, d_q)
    k_host = k_per_dev.permute(0, 2, 1, 3, 4).reshape(batch_size, nhk, sp_size * cache_seq_per_dev, d_k)
    v_host = v_per_dev.permute(0, 2, 1, 3, 4).reshape(batch_size, nhv, sp_size * cache_seq_per_dev, d_v)

    combined_q_global_pos = []
    for dev in range(sp_size):
        combined_q_global_pos.extend(q_global_pos_per_dev[dev])

    valid_rows = [None] * new_actual_isl
    for row, q_pos in enumerate(combined_q_global_pos):
        if q_pos is not None:
            valid_rows[q_pos - kv_actual_isl] = row
    assert all(row is not None for row in valid_rows)

    return q_host, k_host, v_host, valid_rows, num_cache_slabs


def build_kv_pad_rotation_mla_inputs(
    old_cache_kv,
    new_tokens_q,
    new_tokens_kv,
    kv_actual_isl,
    sp_size,
    chunk_size_local,
):
    """Build padded Q/KV host tensors for one KV-pad-aware ring_mla call."""
    assert old_cache_kv.shape[0] == 1
    assert new_tokens_q.shape[0] == 1

    nhq = new_tokens_q.shape[1]
    nhk = new_tokens_kv.shape[1]
    d_q = new_tokens_q.shape[3]
    d_k = new_tokens_kv.shape[3]
    new_actual_isl = new_tokens_q.shape[2]
    chunk_size_global = sp_size * chunk_size_local
    logical_n = kv_actual_isl + new_actual_isl
    num_cache_slabs = max(2, math.ceil(logical_n / chunk_size_global))
    cache_seq_per_dev = num_cache_slabs * chunk_size_local

    kv_per_dev = torch.zeros(sp_size, nhk, cache_seq_per_dev, d_k, dtype=torch.bfloat16)
    kv_valid_per_dev = torch.zeros(sp_size, cache_seq_per_dev, dtype=torch.bool)
    for global_pos in range(kv_actual_isl):
        group = global_pos // chunk_size_global
        within_group = global_pos % chunk_size_global
        dev = within_group // chunk_size_local
        cell = within_group % chunk_size_local
        cache_row = group * chunk_size_local + cell
        kv_per_dev[dev, :, cache_row, :] = old_cache_kv[0, :, global_pos, :]
        kv_valid_per_dev[dev, cache_row] = True

    q_per_dev = torch.zeros(sp_size, nhq, chunk_size_local, d_q, dtype=torch.bfloat16)
    q_global_pos_per_dev = [[None] * chunk_size_local for _ in range(sp_size)]
    destinations = kv_pad_rotation_destinations(kv_actual_isl, new_actual_isl, sp_size, chunk_size_local)
    assert len(destinations) == new_actual_isl
    for token_idx, dev, cache_row, q_row, global_pos in destinations:
        kv_per_dev[dev, :, cache_row, :] = new_tokens_kv[0, :, token_idx, :]
        kv_valid_per_dev[dev, cache_row] = True
        q_per_dev[dev, :, q_row, :] = new_tokens_q[0, :, token_idx, :]
        q_global_pos_per_dev[dev][q_row] = global_pos

    q_host = q_per_dev.permute(1, 0, 2, 3).reshape(1, nhq, chunk_size_global, d_q)
    kv_host = kv_per_dev.permute(1, 0, 2, 3).reshape(1, nhk, sp_size * cache_seq_per_dev, d_k)

    combined_q_global_pos = []
    for dev in range(sp_size):
        combined_q_global_pos.extend(q_global_pos_per_dev[dev])

    valid_rows = [None] * new_actual_isl
    for row, q_pos in enumerate(combined_q_global_pos):
        if q_pos is not None:
            valid_rows[q_pos - kv_actual_isl] = row
    assert all(row is not None for row in valid_rows)

    return q_host, kv_host, valid_rows, kv_valid_per_dev, num_cache_slabs


def run_ring_joint_sdpa_kv_pad_rotation_case(
    mesh_config,
    kv_actual_isl,
    new_actual_isl,
    seed,
    chunk_size_local=64,
    pcc_threshold=CHUNKED_PREFILL_PCC_THRESHOLD,
    rmse_threshold=DEFAULT_RMSE_THRESHOLD,
):
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"Ring joint KV-pad rotation requires at least 2 devices in ring, got SP={sp_size}")

    tile_height = 32
    assert chunk_size_local % tile_height == 0
    assert kv_actual_isl % tile_height == 0
    assert new_actual_isl % tile_height == 0

    b = BATCH_SIZE
    local_heads = 4
    nhq = local_heads * mesh_config.tp_size
    nhk = 1
    nhv = nhq
    d_q = 64
    d_k = 64
    d_v = 32
    q_dtype = ttnn.bfloat16
    kv_dtype = ttnn.bfloat16
    logical_n = kv_actual_isl + new_actual_isl
    chunk_size_global = chunk_size_local * sp_size

    torch.manual_seed(seed)
    old_cache_k = fa_rand(b, nhk, kv_actual_isl, d_k)
    old_cache_v = fa_rand(b, nhv, kv_actual_isl, d_v)
    new_tokens_q = fa_rand(b, nhq, new_actual_isl, d_q)
    new_tokens_k = fa_rand(b, nhk, new_actual_isl, d_k)
    new_tokens_v = fa_rand(b, nhv, new_actual_isl, d_v)

    q_host, k_host, v_host, valid_rows, num_cache_slabs = build_kv_pad_rotation_inputs(
        old_cache_k,
        old_cache_v,
        new_tokens_q,
        new_tokens_k,
        new_tokens_v,
        kv_actual_isl,
        sp_size,
        chunk_size_local,
    )
    cache_seq_per_dev = num_cache_slabs * chunk_size_local

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config

    try:
        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        sdpa_k_shard_dims = [None, None]
        sdpa_k_shard_dims[sp_axis] = 2

        # KV-pad rotation uses nhk=1, so K stays TP-replicated while V is TP-sharded with Q/nhv.
        persistent_k_shard_dims = [None, None]
        kv_persistent_shard_dims = [None, None]
        if mesh_config.tp_size > 1:
            kv_persistent_shard_dims[tp_axis] = 1

        def upload(host_tensor, dtype, shard_dims):
            return ttnn.from_torch(
                host_tensor,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
            )

        tt_q = upload(q_host, q_dtype, sdpa_input_shard_dims)
        tt_k = upload(k_host, kv_dtype, sdpa_k_shard_dims)
        tt_v = upload(v_host, kv_dtype, sdpa_input_shard_dims)

        persistent_output_buffer_k = ttnn.from_torch(
            torch.zeros(b, nhk, sp_size * cache_seq_per_dev, d_k),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_k_shard_dims
            ),
        )
        persistent_output_buffer_v = ttnn.from_torch(
            torch.zeros(b, nhv, sp_size * cache_seq_per_dev, d_v),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_persistent_shard_dims
            ),
        )
        fence_persistent_buffers(mesh_device)

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        logger.info(
            f"KV-pad rotation: sp_size={sp_size}, chunk_size_global={chunk_size_global}, "
            f"kv_actual_isl={kv_actual_isl}, new_actual_isl={new_actual_isl}, cache_slabs={num_cache_slabs}"
        )

        tt_out = call_sdpa(
            tt_q,
            tt_k,
            tt_v,
            logical_n,
            is_causal=True,
            is_balanced=False,
            p_buf_k=persistent_output_buffer_k,
            p_buf_v=persistent_output_buffer_v,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            ccl_semaphore_handles=ccl_semaphore_handles,
            num_links=num_links,
            sp_axis=sp_axis,
            mesh_device=mesh_device,
            topology=topology,
            worker_sub_device_id=worker_sub_device_id,
            ccl_column=ccl_column,
            kv_actual_isl=kv_actual_isl,
        )

        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
        out_host = ttnn.to_torch(
            tt_out,
            mesh_composer=ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)),
        )
        out_valid_natural = out_host[:, :, valid_rows, :]

        natural_k = torch.cat([old_cache_k, new_tokens_k], dim=2)
        natural_v = torch.cat([old_cache_v, new_tokens_v], dim=2)
        ref_out = torch_chunked_causal_sdpa_reference(new_tokens_q, natural_k, natural_v, kv_actual_isl)
        passed, pcc = comp_pcc(ref_out, out_valid_natural, pcc_threshold)
        rmse = torch.sqrt(((ref_out - out_valid_natural) ** 2).mean()).item()
        rmse_passed = rmse_threshold is None or rmse < rmse_threshold
        logger.info(f"KV-pad rotation PCC={pcc}, RMSE={rmse:.6f}")
        assert passed and rmse_passed, (
            f"KV-pad rotation accuracy failed: PCC={pcc} (threshold={pcc_threshold}), "
            f"RMSE={rmse:.6f} (threshold={rmse_threshold})"
        )

    finally:
        close_ring_joint_sdpa_runtime(runtime)


def run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
    mesh_config,
    batch_size,
    expect_error,
    chunk_size_local=128,
    sliding_window_size=128,
    local_q_heads=8,
    local_kv_heads=1,
    head_dim=GPT_OSS_RING_SINK_CONFIG.head_dim,
    prefix_group_counts=(0, 1, 2, 10),
    requests=None,
    q_chunk_size=64,
    num_iterations=2,
    pcc_threshold=CHUNKED_PREFILL_PCC_THRESHOLD,
    rmse_threshold=DEFAULT_RMSE_THRESHOLD,
    halo_slots=None,
    k_splits=1,
):
    """Numerically validate compact GQA sliding attention over a fixed, garbage-padded KV cache.

    The first case is the cache-backed first complete group (``logical_n == G``). It exercises the
    physical chunk-0 condition used by GPT-OSS and Gemma: Q is shorter than an oversized K/V cache,
    while the ignored group-0 wrap payload and device-0 causal clipping are checked against torch.
    """
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"sliding KV-pad reuse requires at least 2 devices in ring, got SP={sp_size}")

    tile_height = ttnn.TILE_SIZE
    assert chunk_size_local % tile_height == 0
    assert sliding_window_size > 0

    assert local_q_heads > 0 and local_kv_heads > 0
    assert local_q_heads % local_kv_heads == 0
    assert head_dim % tile_height == 0
    assert prefix_group_counts and prefix_group_counts[0] == 0
    assert all(groups >= 0 for groups in prefix_group_counts)
    nhq = local_q_heads * mesh_config.tp_size
    nhk = local_kv_heads * mesh_config.tp_size
    nhv = nhk
    gqa_ratio = local_q_heads // local_kv_heads
    d_q = head_dim
    d_k = d_q
    d_v = d_q
    q_dtype = GPT_OSS_RING_SINK_CONFIG.q_dtype
    kv_dtype = GPT_OSS_RING_SINK_CONFIG.kv_dtype
    chunk_size_global = chunk_size_local * sp_size
    # A complete first group is valid even though it has no predecessor *group*: device 0
    # clips at token zero while all other devices consume a predecessor within the group.
    # Exercise that path and the requested cache-growth or rotated/partial cases.
    if requests is None:
        prefix_lengths = tuple(groups * chunk_size_global for groups in prefix_group_counts)
        logical_lengths = tuple(prefix + chunk_size_global for prefix in prefix_lengths)
    else:
        prefix_lengths, logical_lengths = zip(*requests)
    max_logical_n = max(logical_lengths)

    # Keep one physical input shape across every logical length and leave a complete extra slab
    # filled with high-magnitude garbage. Correct logical_n/kv_actual_isl runtime patching must keep
    # every trailing invalid slab out of the result.
    stable_cache_slabs = math.ceil(max_logical_n / chunk_size_global) + 1
    stable_cache_seq_per_dev = stable_cache_slabs * chunk_size_local
    stable_kv_seq_len = sp_size * stable_cache_seq_per_dev
    k_chunk_size = 128
    halo_tokens = math.ceil((sliding_window_size - 1) / k_chunk_size) * k_chunk_size
    # Block-cyclic requests may wrap a slab, which needs a second halo slot, unless the caller knows none do.
    if halo_slots is None:
        halo_slots = 2 if requests is not None else 1
    compact_persistent_seq_len = max(halo_tokens, tile_height) * halo_slots

    torch.manual_seed(CHUNKED_PREFILL_SEED + batch_size)
    q_full = fa_rand(batch_size, nhq, max_logical_n, d_q)
    k_full = fa_rand(batch_size, nhk, max_logical_n, d_k)
    v_full = fa_rand(batch_size, nhv, max_logical_n, d_v)

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    try:
        input_shard_dims = [None, None]
        input_shard_dims[runtime.sp_axis] = 2
        if mesh_config.tp_size > 1:
            input_shard_dims[runtime.tp_axis] = 1
        persistent_shard_dims = [None, None]
        if mesh_config.tp_size > 1:
            persistent_shard_dims[runtime.tp_axis] = 1

        def upload(host_tensor, dtype, shard_dims):
            return ttnn.from_torch(
                host_tensor,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
            )

        persistent_output_buffer_k = upload(
            torch.zeros(batch_size, nhk, compact_persistent_seq_len, d_k),
            kv_dtype,
            persistent_shard_dims,
        )
        persistent_output_buffer_v = upload(
            torch.zeros(batch_size, nhv, compact_persistent_seq_len, d_v),
            kv_dtype,
            persistent_shard_dims,
        )
        fence_persistent_buffers(mesh_device)
        mesh_device.enable_program_cache()
        mesh_device.clear_program_cache()

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
            k_splits=k_splits,
        )
        main_row_dim = input_shard_dims[0] if input_shard_dims[0] is not None else -1
        main_col_dim = input_shard_dims[1] if input_shard_dims[1] is not None else -1

        logger.info(
            f"sliding KV-pad reuse: B={batch_size}, TP={mesh_config.tp_size}, SP={sp_size}, "
            f"local_heads={local_q_heads}Q/{local_kv_heads}KV, chunk_global={chunk_size_global}, "
            f"window={sliding_window_size}, prefixes={prefix_lengths}, "
            f"physical_kv={stable_kv_seq_len}, compact_persistent={compact_persistent_seq_len}"
        )

        reference_outputs = None
        accuracy_results = []
        cache_entries_after_first_call = None
        for iteration in range(num_iterations):
            iteration_outputs = []
            for case_index, kv_actual_isl in enumerate(prefix_lengths):
                logical_n = logical_lengths[case_index]
                new_tokens_q = q_full[:, :, kv_actual_isl:logical_n, :].contiguous()
                new_tokens_k = k_full[:, :, kv_actual_isl:logical_n, :].contiguous()
                new_tokens_v = v_full[:, :, kv_actual_isl:logical_n, :].contiguous()
                q_host, k_host, v_host, valid_rows, num_cache_slabs = build_kv_pad_rotation_inputs(
                    k_full[:, :, :kv_actual_isl, :],
                    v_full[:, :, :kv_actual_isl, :],
                    new_tokens_q,
                    new_tokens_k,
                    new_tokens_v,
                    kv_actual_isl,
                    sp_size,
                    chunk_size_local,
                )
                cache_seq_per_dev = k_host.shape[2] // sp_size
                assert stable_cache_seq_per_dev > cache_seq_per_dev

                valid_per_dev = torch.zeros(sp_size, cache_seq_per_dev, dtype=torch.bool)
                for global_pos in range(kv_actual_isl):
                    group = global_pos // chunk_size_global
                    within_group = global_pos % chunk_size_global
                    dev = within_group // chunk_size_local
                    cache_row = group * chunk_size_local + within_group % chunk_size_local
                    valid_per_dev[dev, cache_row] = True
                for _, dev, cache_row, _, _ in kv_pad_rotation_destinations(
                    kv_actual_isl, logical_n - kv_actual_isl, sp_size, chunk_size_local
                ):
                    valid_per_dev[dev, cache_row] = True

                def add_garbage_tail(host, num_heads, head_dim):
                    padded = (
                        torch.randn(
                            batch_size,
                            num_heads,
                            sp_size,
                            stable_cache_seq_per_dev,
                            head_dim,
                            dtype=host.dtype,
                        )
                        * 100
                    )
                    active = padded[:, :, :, :cache_seq_per_dev, :]
                    source = host.reshape(batch_size, num_heads, sp_size, cache_seq_per_dev, head_dim)
                    active.copy_(
                        torch.where(
                            valid_per_dev.reshape(1, 1, sp_size, cache_seq_per_dev, 1),
                            source,
                            active,
                        )
                    )
                    return padded.reshape(batch_size, num_heads, stable_kv_seq_len, head_dim)

                tt_q = upload(q_host, q_dtype, input_shard_dims)
                tt_k = upload(add_garbage_tail(k_host, nhk, d_k), kv_dtype, input_shard_dims)
                tt_v = upload(add_garbage_tail(v_host, nhv, d_v), kv_dtype, input_shard_dims)

                def run_device_call(logical_n_arg, kv_actual_isl_arg, sliding_window_size_arg=sliding_window_size):
                    return call_sdpa(
                        tt_q,
                        tt_k,
                        tt_v,
                        logical_n_arg,
                        is_causal=True,
                        is_balanced=False,
                        p_buf_k=persistent_output_buffer_k,
                        p_buf_v=persistent_output_buffer_v,
                        program_config=program_config,
                        compute_kernel_config=runtime.compute_kernel_config,
                        ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                        num_links=runtime.num_links,
                        sp_axis=runtime.sp_axis,
                        mesh_device=mesh_device,
                        topology=runtime.topology,
                        worker_sub_device_id=runtime.worker_sub_device_id,
                        ccl_column=runtime.ccl_column,
                        kv_actual_isl=kv_actual_isl_arg,
                        sliding_window_size=sliding_window_size_arg,
                    )

                tt_out = run_device_call(logical_n, kv_actual_isl)

                if iteration == 0 and case_index == 0:
                    with expect_error(RuntimeError, "sliding_window_size > 1"):
                        # Same physical tensors after a W=128 cache entry. This locks both the
                        # early zero-halo rejection and sliding_window_size's program-cache key.
                        run_device_call(logical_n, kv_actual_isl, sliding_window_size_arg=1)

                if requests is None and iteration == 0 and case_index == 3:
                    with expect_error(RuntimeError, "complete ring-group boundary"):
                        # Without KV-pad rotation logical_n is hash-pinned, so this exercises the
                        # ordinary cache-miss validation for a partial final ring group.
                        run_device_call(logical_n - tile_height, None)

                cache_entries = mesh_device.num_program_cache_entries()
                if cache_entries_after_first_call is None:
                    assert cache_entries > 0
                    cache_entries_after_first_call = cache_entries
                else:
                    assert cache_entries == cache_entries_after_first_call, (
                        f"sliding KV-pad calls must reuse one physical-shape program; got {cache_entries} entries "
                        f"for kv_actual_isl={kv_actual_isl}, expected {cache_entries_after_first_call}"
                    )

                out_host = ttnn.to_torch(
                    tt_out,
                    mesh_composer=ttnn.create_mesh_composer(
                        mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
                    ),
                )
                out_valid_natural = out_host[:, :, valid_rows, :]
                iteration_outputs.append(out_valid_natural)

                if iteration == 0:
                    natural_k = k_full[:, :, :logical_n, :].repeat_interleave(gqa_ratio, dim=1)
                    natural_v = v_full[:, :, :logical_n, :].repeat_interleave(gqa_ratio, dim=1)
                    ref_out = torch_chunked_causal_sdpa_reference(
                        new_tokens_q,
                        natural_k,
                        natural_v,
                        kv_actual_isl,
                        sliding_window_size=sliding_window_size,
                    )
                    passed, pcc = comp_pcc(ref_out, out_valid_natural, pcc_threshold)
                    rmse = torch.sqrt(((ref_out - out_valid_natural) ** 2).mean()).item()
                    rmse_passed = rmse_threshold is None or rmse < rmse_threshold
                    logger.info(
                        f"sliding KV-pad B{batch_size} case {case_index}: kv_actual_isl={kv_actual_isl}, "
                        f"logical_n={logical_n}, cache_slabs={num_cache_slabs}, "
                        f"PCC={pcc}, RMSE={rmse:.6f} -> "
                        f"{'PASS' if passed and rmse_passed else 'FAIL'}"
                    )
                    accuracy_results.append((case_index, kv_actual_isl, logical_n, passed, pcc, rmse_passed, rmse))

            if reference_outputs is None:
                reference_outputs = iteration_outputs
            else:
                for case_index, (expected, actual) in enumerate(zip(reference_outputs, iteration_outputs)):
                    assert torch.equal(expected, actual), (
                        f"sliding KV-pad cache replay is not bit-exact for B{batch_size}, "
                        f"case={case_index}, iteration={iteration}"
                    )

        failures = [result for result in accuracy_results if not result[3] or not result[5]]
        assert not failures, f"sliding KV-pad GQA accuracy failures for B{batch_size}: " + "; ".join(
            f"case={case_index}, kv_actual_isl={kv_actual_isl}, logical_n={logical_n}, " f"PCC={pcc}, RMSE={rmse:.6f}"
            for case_index, kv_actual_isl, logical_n, _, pcc, _, rmse in failures
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def run_ring_mla_sdpa_chunked_kv_actual_isl_reuse_max_case(
    mesh_config,
    chunk_size_local=32,
    num_chunks=5,
    num_iterations=2,
    kv_cache_batch_idx=1,
    cache_batch=2,
    pcc_threshold=CHUNKED_PREFILL_PCC_THRESHOLD,
    rmse_threshold=DEFAULT_RMSE_THRESHOLD,
    full_mesh=False,
    local_heads=4,
):
    sp_size = mesh_config.num_devices if full_mesh else mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla chunked kv_actual_isl requires at least 2 devices in ring, got SP={sp_size}")

    tile_height = 32
    assert chunk_size_local % tile_height == 0
    assert BATCH_SIZE == 1, "Indexed K/V cache test path assumes query batch is 1"
    assert (
        0 <= kv_cache_batch_idx < cache_batch
    ), f"kv_cache_batch_idx {kv_cache_batch_idx} must be in [0, {cache_batch})"

    b = BATCH_SIZE
    nhq = local_heads if full_mesh else local_heads * mesh_config.tp_size
    nhk = 1
    d_q = 64
    d_k = 64
    d_v = 32
    q_dtype = ttnn.bfloat16
    kv_dtype = ttnn.bfloat16
    chunk_size_global = chunk_size_local * sp_size
    # Drift chunk starts across cache-slab boundaries while keeping each chunk within one fixed Q slab.
    new_actual_isl = chunk_size_global // 2 + tile_height
    total_seq = new_actual_isl * num_chunks
    assert new_actual_isl % tile_height == 0
    assert new_actual_isl <= chunk_size_global
    assert total_seq % tile_height == 0

    max_cache_slabs = max(2, math.ceil(total_seq / chunk_size_global) + 1)
    max_cache_seq_per_dev = max_cache_slabs * chunk_size_local
    persistent_seq_len = sp_size * max_cache_seq_per_dev
    max_input_cache_slabs = max(
        max(2, math.ceil(((i + 1) * new_actual_isl) / chunk_size_global)) for i in range(num_chunks)
    )
    stable_kv_input_seq_len = sp_size * max_input_cache_slabs * chunk_size_local
    if full_mesh:
        persistent_seq_len = stable_kv_input_seq_len

    torch.manual_seed(CHUNKED_PREFILL_SEED)
    q_full = fa_rand(b, nhq, total_seq, d_q)
    kv_full = fa_rand(b, nhk, total_seq, d_k)

    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=full_mesh)
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config

    try:
        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            sdpa_input_shard_dims[tp_axis] = 1

        sdpa_kv_shard_dims = [None, None]
        sdpa_kv_shard_dims[sp_axis] = 2

        persistent_kv_shard_dims = [None, None]
        if full_mesh:
            sequence_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=2)
            persistent_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
            output_composer = ttnn.ConcatMeshToTensor(mesh_device, dim=2)
        else:
            sequence_mapper = None
            persistent_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_kv_shard_dims
            )
            main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
            main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
            output_composer = ttnn.create_mesh_composer(
                mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
            )

        def upload(host_tensor, dtype, shard_dims):
            return ttnn.from_torch(
                host_tensor,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=(
                    sequence_mapper
                    if full_mesh
                    else ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
                ),
            )

        persistent_output_buffer_kv = ttnn.from_torch(
            torch.zeros(cache_batch, nhk, persistent_seq_len, d_k),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=persistent_mapper,
        )
        fence_persistent_buffers(mesh_device)
        mesh_device.enable_program_cache()
        mesh_device.clear_program_cache()

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        logger.info(
            f"ring_mla chunked kv_actual_isl reuse-max: sp_size={sp_size}, "
            f"chunk_size_global={chunk_size_global}, new_actual_isl={new_actual_isl}, "
            f"num_chunks={num_chunks}, num_iterations={num_iterations}, "
            f"kv_cache_batch_idx={kv_cache_batch_idx}, cache_batch={cache_batch}, "
            f"stable_kv_input_seq_len={stable_kv_input_seq_len}, persistent_seq_len={persistent_seq_len}"
        )

        reference_outputs = None
        per_chunk_results = []
        cache_entries_after_first_call = None
        for it in range(num_iterations):
            iter_outputs = []
            for i in range(num_chunks):
                kv_actual_isl = i * new_actual_isl
                logical_n = kv_actual_isl + new_actual_isl
                new_tokens_q = q_full[:, :, kv_actual_isl:logical_n, :].contiguous()
                new_tokens_kv = kv_full[:, :, kv_actual_isl:logical_n, :].contiguous()

                q_host, kv_host, valid_rows, kv_valid_per_dev, num_cache_slabs = build_kv_pad_rotation_mla_inputs(
                    kv_full[:, :, :kv_actual_isl, :],
                    new_tokens_q,
                    new_tokens_kv,
                    kv_actual_isl,
                    sp_size,
                    chunk_size_local,
                )
                if full_mesh:
                    assert persistent_seq_len == stable_kv_input_seq_len
                else:
                    assert persistent_seq_len > kv_host.shape[2], (
                        f"test requires oversized persistent buffer, got persistent_seq_len={persistent_seq_len}, "
                        f"input KV seq={kv_host.shape[2]}"
                    )
                assert stable_kv_input_seq_len >= kv_host.shape[2], (
                    f"stable physical KV input is too small, got stable_kv_input_seq_len={stable_kv_input_seq_len}, "
                    f"input KV seq={kv_host.shape[2]}"
                )
                cache_seq_per_dev = kv_host.shape[2] // sp_size
                stable_cache_seq_per_dev = stable_kv_input_seq_len // sp_size
                assert kv_host.shape[2] % sp_size == 0
                assert stable_kv_input_seq_len % sp_size == 0
                kv_input_per_dev = (
                    torch.randn(cache_batch, nhk, sp_size, stable_cache_seq_per_dev, d_k, dtype=kv_host.dtype) * 100
                )
                active_kv_input = kv_input_per_dev[
                    kv_cache_batch_idx : kv_cache_batch_idx + 1, :, :, :cache_seq_per_dev, :
                ]
                active_kv_input.copy_(
                    torch.where(
                        kv_valid_per_dev.reshape(1, 1, sp_size, cache_seq_per_dev, 1),
                        kv_host.reshape(1, nhk, sp_size, cache_seq_per_dev, d_k),
                        active_kv_input,
                    )
                )
                kv_input = kv_input_per_dev.reshape(cache_batch, nhk, stable_kv_input_seq_len, d_k)

                tt_q = upload(q_host, q_dtype, sdpa_input_shard_dims)
                tt_kv = upload(kv_input, kv_dtype, sdpa_kv_shard_dims)

                try:
                    tt_out, _ = ttnn.transformer.ring_mla(
                        tt_q,
                        tt_kv,
                        persistent_output_buffer_kv=persistent_output_buffer_kv,
                        head_dim_v=d_v,
                        logical_n=logical_n,
                        is_balanced=False,
                        program_config=program_config,
                        compute_kernel_config=compute_kernel_config,
                        dim=2,
                        multi_device_global_semaphore=ccl_semaphore_handles,
                        num_links=num_links,
                        cluster_axis=None if full_mesh else sp_axis,
                        mesh_device=mesh_device,
                        topology=topology,
                        subdevice_id=worker_sub_device_id,
                        ccl_core_grid_offset=(ccl_column, 0),
                        use_column_major_ccl=True,
                        kv_cache_batch_idx=kv_cache_batch_idx,
                        kv_actual_isl=kv_actual_isl,
                    )
                except Exception as exc:
                    pytest.fail(
                        f"ring_mla chunked kv_actual_isl call raised on iter {it}, chunk {i} "
                        f"(kv_actual_isl={kv_actual_isl}, logical_n={logical_n}, "
                        f"input_kv_seq={kv_host.shape[2]}, kv_cache_batch_idx={kv_cache_batch_idx}, "
                        f"persistent_seq={persistent_seq_len}): "
                        f"{type(exc).__name__}: {exc}"
                    )

                cache_entries = mesh_device.num_program_cache_entries()
                if cache_entries_after_first_call is None:
                    assert cache_entries > 0, "ring_mla kv_actual_isl test expected at least one program-cache entry"
                    cache_entries_after_first_call = cache_entries
                else:
                    assert cache_entries == cache_entries_after_first_call, (
                        f"ring_mla kv_actual_isl should reuse program cache for stable physical KV shape; "
                        f"got {cache_entries} entries after iter {it}, chunk {i}, "
                        f"expected {cache_entries_after_first_call} "
                        f"(kv_actual_isl={kv_actual_isl}, logical_n={logical_n})"
                    )

                out_host = ttnn.to_torch(
                    tt_out,
                    mesh_composer=output_composer,
                )
                out_valid_natural = out_host[:, :, valid_rows, :]
                iter_outputs.append(out_valid_natural)

                if it == 0:
                    ref_out = torch_chunked_causal_sdpa_reference(
                        new_tokens_q, kv_full[:, :, :logical_n, :], kv_full[:, :, :logical_n, :d_v], kv_actual_isl
                    )
                    passed, pcc = comp_pcc(ref_out, out_valid_natural, pcc_threshold)
                    rmse = torch.sqrt(((ref_out - out_valid_natural) ** 2).mean()).item()
                    rmse_passed = rmse_threshold is None or rmse < rmse_threshold
                    logger.info(
                        f"ring_mla kv_actual_isl chunk {i:2d}: kv_actual_isl={kv_actual_isl}, "
                        f"logical_n={logical_n}, input_kv_seq={kv_host.shape[2]}, "
                        f"kv_cache_batch_idx={kv_cache_batch_idx}, persistent_seq={persistent_seq_len}, "
                        f"cache_slabs={num_cache_slabs}, "
                        f"PCC={pcc}, RMSE={rmse:.6f} -> {'PASS' if passed and rmse_passed else 'FAIL'}"
                    )
                    per_chunk_results.append((i, kv_actual_isl, logical_n, passed, pcc, rmse_passed, rmse))

            if reference_outputs is None:
                reference_outputs = iter_outputs
            else:
                diffs = []
                for i, (ref, cur) in enumerate(zip(reference_outputs, iter_outputs)):
                    if not torch.equal(ref, cur):
                        num_diffs = (ref != cur).sum().item()
                        max_diff = (ref - cur).abs().max().item()
                        diffs.append((i, num_diffs, max_diff))
                        logger.warning(f"  iter {it} chunk {i}: {num_diffs} diffs, max={max_diff}")
                if diffs:
                    details = "; ".join(f"chunk {i}: {n} diffs, max={m}" for i, n, m in diffs)
                    pytest.fail(f"ring_mla chunked kv_actual_isl determinism failed at iter {it}: {details}")

        failures = [
            (i, kv_actual_isl, logical_n, pcc, rmse)
            for i, kv_actual_isl, logical_n, passed, pcc, rmse_passed, rmse in per_chunk_results
            if not passed or not rmse_passed
        ]
        if failures:
            details = "; ".join(
                f"chunk {i} (kv_actual_isl={kv_actual_isl}, logical_n={logical_n}): PCC={pcc}, RMSE={rmse:.6f}"
                for i, kv_actual_isl, logical_n, pcc, rmse in failures
            )
            pytest.fail(
                f"ring_mla chunked kv_actual_isl PCC/RMSE failures "
                f"(pcc_threshold={pcc_threshold}, rmse_threshold={rmse_threshold}): {details}"
            )
        logger.info(
            f"ring_mla chunked kv_actual_isl verified: {num_chunks} chunks replayed {num_iterations} times with "
            f"kv_cache_batch_idx={kv_cache_batch_idx}, persistent_seq_len={persistent_seq_len}"
        )

    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def run_ring_mla_sdpa_chunked_indexed_kv_cache(
    mesh_config,
    model: ModelConfig,
    chunk_size: int,
    total_seq: int,
    pcc_threshold: float = DEFAULT_PCC_THRESHOLD,
    rmse_threshold: float = DEFAULT_RMSE_THRESHOLD,
    q_chunk_size: int = None,
    k_chunk_size: int = None,
    num_iterations: int = 2,
    kv_cache_batch_idx: int = 1,
    cache_batch: int = 2,
    full_mesh: bool = False,
):
    """
    Validate ring_mla chunked-prefill with an indexed shared K/V cache.

    The SUT replays a sequence of short Q chunks. For chunk i, the indexed cache
    slot contains K/V rows [0, (i + 1) * chunk_size), packed in the same growing
    cache layout used by ring_joint_sdpa chunked prefill. The unselected cache
    slots contain random data and must not affect output.
    """
    torch.manual_seed(CHUNKED_PREFILL_SEED)

    sp_size = mesh_config.num_devices if full_mesh else mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla chunked prefill requires at least 2 devices in ring, got SP={sp_size}")
    if model.nhk != 1:
        pytest.skip(f"ring_mla chunked prefill requires one shared KV head, got nhk={model.nhk}")

    assert BATCH_SIZE == 1, "Indexed K/V cache test path assumes query batch is 1"
    assert total_seq % sp_size == 0, f"total_seq {total_seq} must divide sp_size {sp_size}"
    assert chunk_size % sp_size == 0, f"chunk_size {chunk_size} must divide sp_size {sp_size}"
    assert total_seq % chunk_size == 0, f"total_seq {total_seq} must be a multiple of chunk_size {chunk_size}"
    assert (
        0 <= kv_cache_batch_idx < cache_batch
    ), f"kv_cache_batch_idx {kv_cache_batch_idx} must be in [0, {cache_batch})"

    n_chunks = total_seq // chunk_size
    if q_chunk_size is None:
        q_chunk_size = model.q_chunk_sizes[0]
    if k_chunk_size is None:
        k_chunk_size = model.k_chunk_sizes[0]

    b = BATCH_SIZE
    nhq = model.nhq if full_mesh else model.nhq * mesh_config.tp_size
    nhk = model.nhk
    d_q, d_k, d_v = model.d_q, model.d_k, model.d_v
    q_dtype, kv_dtype = model.q_dtype, model.kv_dtype

    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=full_mesh)
    mesh_device = runtime.mesh_device
    topology = runtime.topology
    sp_axis = runtime.sp_axis
    tp_axis = runtime.tp_axis
    num_links = runtime.num_links
    sdpa_compute_grid = runtime.sdpa_compute_grid
    ccl_column = runtime.ccl_column
    worker_sub_device_id = runtime.worker_sub_device_id
    ccl_semaphore_handles = runtime.ccl_semaphore_handles
    compute_kernel_config = runtime.compute_kernel_config

    try:
        Q_full = fa_rand(b, nhq, total_seq, d_q)
        KV_full = fa_rand(b, nhk, total_seq, d_k)
        V_full = KV_full[:, :, :, :d_v]
        ref_full = torch_sdpa_reference(Q_full, KV_full, V_full, is_causal=True)

        if full_mesh:
            sequence_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=2)
            kv_mapper = sequence_mapper
            persistent_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
            output_composer = ttnn.ConcatMeshToTensor(mesh_device, dim=2)
        else:
            sdpa_input_shard_dims = [None, None]
            sdpa_input_shard_dims[sp_axis] = 2
            if mesh_config.tp_size > 1:
                sdpa_input_shard_dims[tp_axis] = 1

            sdpa_kv_shard_dims = [None, None]
            sdpa_kv_shard_dims[sp_axis] = 2
            persistent_kv_shard_dims = [None, None]
            sequence_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_input_shard_dims
            )
            kv_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=sdpa_kv_shard_dims
            )
            persistent_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_kv_shard_dims
            )
            main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
            main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
            output_composer = ttnn.create_mesh_composer(
                mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
            )

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
        )

        kv_memory_config = nd_sharded_dram_memory_config(mesh_device, d_k)

        def upload_q(q_host):
            return ttnn.from_torch(
                q_host,
                dtype=q_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=sequence_mapper,
            )

        def upload_kv(kv_host):
            return ttnn.from_torch(
                kv_host,
                dtype=kv_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=kv_memory_config,
                mesh_mapper=kv_mapper,
            )

        def to_host(tt_out, expected_q_len):
            out = ttnn.to_torch(
                tt_out,
                mesh_composer=output_composer,
            )
            return out[:, :, :expected_q_len, :d_v]

        logger.info(
            f"ring_mla chunked indexed cache: model={model.name}, total_seq={total_seq}, "
            f"chunk_size={chunk_size}, n_chunks={n_chunks}, q_chunk={q_chunk_size}, k_chunk={k_chunk_size}, "
            f"kv_cache_batch_idx={kv_cache_batch_idx}, cache_batch={cache_batch}, full_mesh={full_mesh}"
        )
        if full_mesh:
            mesh_device.enable_program_cache()
            mesh_device.clear_program_cache()

        reference_outputs = None
        per_chunk_results = []
        program_cache_entries_after_first_iteration = None
        for it in range(num_iterations):
            iter_outputs = []
            for i in range(n_chunks):
                s, e = i * chunk_size, (i + 1) * chunk_size
                KV_balanced = to_balanced_growing_cache_layout(KV_full, sp_size, chunk_size, i)
                Q_chunk = Q_full[:, :, s:e, :].contiguous()
                KV_input = torch.randn(cache_batch, nhk, e, d_k, dtype=KV_balanced.dtype) * 100
                KV_input[kv_cache_batch_idx : kv_cache_batch_idx + 1] = KV_balanced

                tt_Q = upload_q(Q_chunk)
                tt_KV = upload_kv(KV_input)
                persistent_output_buffer_kv = ttnn.from_torch(
                    torch.zeros(cache_batch, nhk, e, d_k),
                    dtype=kv_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    mesh_mapper=persistent_mapper,
                )
                fence_persistent_buffers(mesh_device)

                try:
                    tt_out, _ = ttnn.transformer.ring_mla(
                        tt_Q,
                        tt_KV,
                        persistent_output_buffer_kv=persistent_output_buffer_kv,
                        head_dim_v=d_v,
                        logical_n=e,
                        is_balanced=False,
                        program_config=program_config,
                        compute_kernel_config=compute_kernel_config,
                        dim=2,
                        multi_device_global_semaphore=ccl_semaphore_handles,
                        num_links=num_links,
                        cluster_axis=None if full_mesh else sp_axis,
                        mesh_device=mesh_device,
                        topology=topology,
                        subdevice_id=worker_sub_device_id,
                        ccl_core_grid_offset=(ccl_column, 0),
                        use_column_major_ccl=True,
                        kv_cache_batch_idx=kv_cache_batch_idx,
                    )
                except Exception as exc:
                    pytest.fail(
                        f"ring_mla chunked indexed-cache call raised on iter {it}, chunk {i} "
                        f"(Q rows [{s}, {e}), logical_n={e}): {type(exc).__name__}: {exc}"
                    )

                out_i = to_host(tt_out, chunk_size)
                iter_outputs.append(out_i)

                if it == 0:
                    expected_i = ref_full[:, :, s:e, :]
                    passed, pcc = comp_pcc(expected_i, out_i, pcc_threshold)
                    rmse = torch.sqrt(((expected_i - out_i) ** 2).mean()).item()
                    rmse_passed = rmse < rmse_threshold
                    logger.info(
                        f"ring_mla chunk {i:2d} [{s:6d}, {e:6d}) logical_n={e}: "
                        f"PCC={pcc} RMSE={rmse:.6f} -> {'PASS' if passed and rmse_passed else 'FAIL'}"
                    )
                    per_chunk_results.append((i, e, passed, pcc, rmse_passed, rmse))

            if reference_outputs is None:
                reference_outputs = iter_outputs
            else:
                diffs = []
                for i, (ref, cur) in enumerate(zip(reference_outputs, iter_outputs)):
                    if not torch.equal(ref, cur):
                        num_diffs = (ref != cur).sum().item()
                        max_diff = (ref - cur).abs().max().item()
                        diffs.append((i, num_diffs, max_diff))
                        logger.warning(f"  iter {it} chunk {i}: {num_diffs} diffs, max={max_diff}")
                if diffs:
                    details = "; ".join(f"chunk {i}: {n} diffs, max={m}" for i, n, m in diffs)
                    pytest.fail(f"ring_mla chunked indexed-cache determinism failed at iter {it}: {details}")

            if full_mesh:
                program_cache_entries = mesh_device.num_program_cache_entries()
                if program_cache_entries_after_first_iteration is None:
                    assert program_cache_entries > 0
                    program_cache_entries_after_first_iteration = program_cache_entries
                else:
                    assert program_cache_entries == program_cache_entries_after_first_iteration, (
                        "full-mesh ring_mla replay must reuse its cached programs; "
                        f"got {program_cache_entries} entries, expected {program_cache_entries_after_first_iteration}"
                    )

        failures = [
            (i, e, pcc, rmse)
            for i, e, passed, pcc, rmse_passed, rmse in per_chunk_results
            if not passed or not rmse_passed
        ]
        if failures:
            details = "; ".join(
                f"chunk {i} (logical_n={e}): PCC={pcc}, RMSE={rmse:.6f}" for i, e, pcc, rmse in failures
            )
            pytest.fail(
                f"ring_mla chunked indexed-cache PCC/RMSE failures "
                f"(pcc_threshold={pcc_threshold}, rmse_threshold={rmse_threshold}): {details}"
            )
        logger.info(f"ring_mla chunked indexed-cache verified: {n_chunks} chunks replayed {num_iterations} times")

    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=full_mesh)


@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
def test_ring_joint_attention_chunked_nd_sharded_indexed_kv_cache_accuracy(fp32_dest_acc_en):
    """Validate chunked direct ND-sharded K/V cache inputs selected by kv_cache_batch_idx."""
    mesh_config = MESH_CONFIG
    local_heads = 4
    chunk_seq_len = 64
    total_seq_len = 128
    model = ModelConfig(
        name="mla_indexed_nd_sharded_kv",
        nhq=local_heads,
        nhk=1,
        nhv=local_heads,
        d_q=64,
        d_k=64,
        d_v=32,
        is_causal=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat16,
        q_chunk_sizes=[32],
        k_chunk_sizes=[32],
        seq_len=total_seq_len,
    )

    pcc_threshold = DEFAULT_PCC_THRESHOLD_FP32 if fp32_dest_acc_en else DEFAULT_PCC_THRESHOLD
    run_ring_joint_sdpa_chunked(
        mesh_config,
        model,
        chunk_size=chunk_seq_len * mesh_config.sp_size,
        total_seq=total_seq_len * mesh_config.sp_size,
        pcc_threshold=pcc_threshold,
        rmse_threshold=DEFAULT_RMSE_THRESHOLD,
        q_chunk_size=model.q_chunk_sizes[0],
        k_chunk_size=model.k_chunk_sizes[0],
        indexed_nd_sharded_kv_cache=True,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


@pytest.mark.parametrize(
    "case_name",
    [
        "cold_start_one_slot",
        "partial_old_pad",
        "no_old_pad",
        "multi_slab_wrap",
    ],
)
def test_ring_joint_attention_kv_pad_aware_rotation_accuracy(case_name):
    """Validate kv_actual_isl pad-aware rotation against a natural-order causal reference."""
    mesh_config = MESH_CONFIG
    chunk_size_local = 64
    chunk_size_global = chunk_size_local * mesh_config.sp_size
    cases = {
        "cold_start_one_slot": (0, 64),
        "partial_old_pad": (32, 64),
        "no_old_pad": (chunk_size_global, 64),
        "multi_slab_wrap": (2 * chunk_size_global - 32, 64),
    }
    kv_actual_isl, new_actual_isl = cases[case_name]
    run_ring_joint_sdpa_kv_pad_rotation_case(
        mesh_config,
        kv_actual_isl=kv_actual_isl,
        new_actual_isl=new_actual_isl,
        seed=4321 + list(cases).index(case_name),
        chunk_size_local=chunk_size_local,
    )


def test_ring_joint_attention_gpt_oss_first_complete_group_sliding_kv_pad_reuse_accuracy_and_determinism(
    expect_error,
):
    """GPT-OSS-shaped numerical regression for chunk 0 plus cache growth/replay.

    The 256-token local Q slab is deliberately larger than the 128-token halo: this exercises the
    nonzero first-group predecessor tail, rather than the degenerate full-slab halo case.
    """
    batch_size = gpt_oss_native_ring_batch_size(MESH_CONFIG)
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        MESH_CONFIG, batch_size=batch_size, expect_error=expect_error, chunk_size_local=256
    )


def test_ring_mla_chunked_kv_actual_isl_indexed_reuse_max_accuracy_and_determinism():
    """Validate chunked ring_mla with kv_cache_batch_idx, kv_actual_isl, and oversized reusable persistent KV cache."""
    mesh_config = MESH_CONFIG
    run_ring_mla_sdpa_chunked_kv_actual_isl_reuse_max_case(
        mesh_config,
    )


def test_ring_mla_chunked_nd_sharded_indexed_kv_cache_accuracy_and_determinism():
    """Validate ring_mla chunked prefill with indexed ND-sharded shared K/V cache."""
    mesh_config = MESH_CONFIG
    local_heads = 4
    chunk_seq_len = 64
    total_seq_len = 128
    model = ModelConfig(
        name="mla_chunked_indexed_nd_sharded_kv",
        nhq=local_heads,
        nhk=1,
        nhv=local_heads,
        d_q=64,
        d_k=64,
        d_v=32,
        is_causal=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat16,
        q_chunk_sizes=[32],
        k_chunk_sizes=[32],
        seq_len=total_seq_len,
    )

    run_ring_mla_sdpa_chunked_indexed_kv_cache(
        mesh_config,
        model,
        chunk_size=chunk_seq_len * mesh_config.sp_size,
        total_seq=total_seq_len * mesh_config.sp_size,
        pcc_threshold=DEFAULT_PCC_THRESHOLD,
        rmse_threshold=DEFAULT_RMSE_THRESHOLD,
        q_chunk_size=model.q_chunk_sizes[0],
        k_chunk_size=model.k_chunk_sizes[0],
        num_iterations=2,
        kv_cache_batch_idx=1,
        cache_batch=2,
    )


def test_ring_mla_nd_sharded_indexed_kv_cache_accuracy():
    """Validate ring_mla selects the requested batch slot from an indexed K/V cache."""
    mesh_config = MESH_CONFIG
    local_heads = 4
    per_device_seq_len = 128

    run_ring_mla_sdpa(
        mesh_config,
        b=1,
        nhq=local_heads * mesh_config.tp_size,
        nhk=1,
        sq=per_device_seq_len * mesh_config.sp_size,
        d_q=64,
        d_k=64,
        d_v=32,
        q_chunk_size=32,
        k_chunk_size=32,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat16,
        is_balanced=False,
        pcc_threshold=DEFAULT_PCC_THRESHOLD,
        rmse_threshold=DEFAULT_RMSE_THRESHOLD,
        kv_cache_batch_idx=1,
        cache_batch=2,
    )


@pytest.mark.parametrize("mesh_scope", ["2x2", "complete"], ids=["2x2", "complete_mesh"])
@pytest.mark.parametrize("is_balanced", [False, True], ids=["unbalanced", "balanced"])
@pytest.mark.parametrize(
    "fabric_config",
    [ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.FabricConfig.FABRIC_2D],
    ids=["torus_xy", "fabric_2d"],
)
def test_ring_mla_full_mesh_accuracy_row_major_gather_and_cache_reuse(mesh_scope, is_balanced, fabric_config):
    """Run one snake across the complete 2D mesh and verify canonical KV placement.

    A torus closes the snake; a plain 2D fabric has no closing edge and resolves the same walk as
    an open path. The gathered KV placement must be identical either way."""
    if mesh_scope == "2x2":
        if MESH_CONFIG.num_devices != 4:
            pytest.skip("2x2 full-mesh ring_mla requires an exact four-device physical mesh")
        mesh_config = replace(MESH_CONFIG, is_galaxy=False, num_devices=4, tp_size=2, sp_size=2)
    else:
        mesh_config = (
            MESH_CONFIG
            if MESH_CONFIG.is_galaxy
            else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
        )
    if mesh_config.tp_size < 2 or mesh_config.sp_size < 2:
        pytest.skip(f"full-mesh ring_mla requires a non-degenerate 2D mesh, got {mesh_config}")
    if mesh_config.tp_size % 2 and mesh_config.sp_size % 2:
        pytest.skip(f"full-mesh ring_mla requires at least one even mesh dimension, got {mesh_config}")
    if fabric_config == ttnn.FabricConfig.FABRIC_2D_TORUS_XY and not (
        MESH_CONFIG.is_galaxy and mesh_scope == "complete"
    ):
        pytest.skip(f"a torus needs the complete 8x4; {mesh_scope} has no closing edge")

    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=True, fabric_config=fabric_config)
    try:
        mesh_device = runtime.mesh_device
        ring_size = mesh_device.get_num_devices()
        local_seq = 64
        global_seq = local_seq * ring_size
        b, nhq, nhk, d_q, d_k, d_v = 1, 4, 1, 64, 64, 32
        torch.manual_seed(2026)
        q = fa_rand(b, nhq, global_seq, d_q)
        kv = fa_rand(b, nhk, global_seq, d_k)
        reference_q = q
        reference_kv = kv
        if is_balanced:
            chunk_order = create_balanced_chunk_order(ring_size)
            q = reorder_tensor_chunks(q, chunk_order)
            kv = reorder_tensor_chunks(kv, chunk_order)
        else:
            chunk_order = None

        flat_sequence_shard = ttnn.ShardTensorToMesh(mesh_device, dim=2)
        tt_q = ttnn.from_torch(
            q,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=flat_sequence_shard,
        )
        tt_kv = ttnn.from_torch(
            kv,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=flat_sequence_shard,
        )
        gathered_kv = ttnn.from_torch(
            torch.zeros(b, nhk, global_seq, d_k),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        outputs = []
        mesh_device.enable_program_cache()
        mesh_device.clear_program_cache()
        cache_entries_after_first_call = None
        for _ in range(2):
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_q,
                tt_kv,
                persistent_output_buffer_kv=gathered_kv,
                head_dim_v=d_v,
                logical_n=global_seq,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=None,
                mesh_device=mesh_device,
                topology=Topology.Ring,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                is_balanced=is_balanced,
            )
            ttnn.synchronize_device(mesh_device)
            output = ttnn.to_torch(tt_out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[
                :, :, :global_seq, :d_v
            ]
            if chunk_order is not None:
                output = reverse_reorder_tensor_chunks(output, chunk_order)
            outputs.append(output)
            cache_entries = mesh_device.num_program_cache_entries()
            if cache_entries_after_first_call is None:
                assert cache_entries > 0
                cache_entries_after_first_call = cache_entries
            else:
                assert cache_entries == cache_entries_after_first_call, (
                    f"full-mesh replay added program-cache entries: {cache_entries} vs "
                    f"{cache_entries_after_first_call}"
                )

        assert torch.equal(outputs[0], outputs[1]), "full-mesh ring_mla cache-hit output is not deterministic"
        reference = torch_sdpa_reference(reference_q, reference_kv, reference_kv[:, :, :, :d_v], is_causal=True)
        output_pass, output_pcc = comp_pcc(reference, outputs[0], DEFAULT_PCC_THRESHOLD)
        logger.info(f"full-mesh ring_mla output PCC: {output_pcc}")
        assert output_pass, f"full-mesh ring_mla PCC {output_pcc} below threshold {DEFAULT_PCC_THRESHOLD}"

        local_kv_shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tt_kv)]
        gathered_kv_shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(gathered_kv)]
        assert len(local_kv_shards) == len(gathered_kv_shards) == ring_size
        for destination_rank, gathered_shard in enumerate(gathered_kv_shards):
            for tensor_rank, local_shard in enumerate(local_kv_shards):
                slot = gathered_shard[:, :, tensor_rank * local_seq : (tensor_rank + 1) * local_seq, :]
                if tensor_rank == destination_rank:
                    continue
                assert torch.equal(
                    slot, local_shard
                ), f"destination {destination_rank} stores tensor rank {tensor_rank} in the wrong KV slot"
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def test_ring_mla_full_mesh_chunked_indexed_cache_accuracy_and_determinism():
    """Exercise indexed cache selection and changing logical lengths on one complete-mesh snake."""
    mesh_config = (
        MESH_CONFIG if MESH_CONFIG.is_galaxy else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
    )
    if mesh_config.tp_size < 2 or mesh_config.sp_size < 2:
        pytest.skip(f"full-mesh ring_mla requires a non-degenerate 2D mesh, got {mesh_config}")
    if mesh_config.tp_size % 2 and mesh_config.sp_size % 2:
        pytest.skip(f"full-mesh ring_mla requires at least one even mesh dimension, got {mesh_config}")

    local_chunk_seq_len = 32
    local_total_seq_len = 64
    model = ModelConfig(
        name="mla_full_mesh_chunked_indexed_kv",
        nhq=4,
        nhk=1,
        nhv=4,
        d_q=64,
        d_k=64,
        d_v=32,
        is_causal=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat16,
        q_chunk_sizes=[32],
        k_chunk_sizes=[32],
        seq_len=local_total_seq_len,
    )

    run_ring_mla_sdpa_chunked_indexed_kv_cache(
        mesh_config,
        model,
        chunk_size=local_chunk_seq_len * mesh_config.num_devices,
        total_seq=local_total_seq_len * mesh_config.num_devices,
        pcc_threshold=DEFAULT_PCC_THRESHOLD,
        rmse_threshold=DEFAULT_RMSE_THRESHOLD,
        q_chunk_size=model.q_chunk_sizes[0],
        k_chunk_size=model.k_chunk_sizes[0],
        num_iterations=2,
        kv_cache_batch_idx=1,
        cache_batch=2,
        full_mesh=True,
    )


def test_ring_mla_full_mesh_kv_actual_isl_cache_patch_accuracy_and_determinism():
    """Exercise nonzero rotated starts and tensor-rank scalar patching on cache hits."""
    mesh_config = (
        MESH_CONFIG if MESH_CONFIG.is_galaxy else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
    )
    if mesh_config.tp_size < 2 or mesh_config.sp_size < 2:
        pytest.skip(f"full-mesh ring_mla requires a non-degenerate 2D mesh, got {mesh_config}")
    if mesh_config.tp_size % 2 and mesh_config.sp_size % 2:
        pytest.skip(f"full-mesh ring_mla requires at least one even mesh dimension, got {mesh_config}")

    run_ring_mla_sdpa_chunked_kv_actual_isl_reuse_max_case(
        mesh_config,
        chunk_size_local=32,
        num_chunks=3,
        num_iterations=2,
        kv_cache_batch_idx=1,
        cache_batch=2,
        full_mesh=True,
    )


def test_ring_mla_full_mesh_rejects_invalid_placements(expect_error):
    """Full-mesh-only preconditions must fail on the host before any device dispatch."""
    mesh_config = (
        MESH_CONFIG if MESH_CONFIG.is_galaxy else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
    )
    if mesh_config.tp_size < 2 or mesh_config.sp_size < 2:
        pytest.skip(f"full-mesh ring_mla requires a non-degenerate 2D mesh, got {mesh_config}")

    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=True)
    try:
        mesh_device = runtime.mesh_device
        ring_size = mesh_device.get_num_devices()
        local_seq = 32
        global_seq = local_seq * ring_size
        torch.manual_seed(2026)
        q = fa_rand(1, 4, global_seq, 64)
        kv = fa_rand(1, 1, global_seq, 64)
        flat_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=2)
        replicated_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
        axis_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=[None, 2])

        def upload(host, mapper):
            return ttnn.from_torch(
                host,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=mapper,
            )

        tt_q = upload(q, flat_mapper)
        tt_kv = upload(kv, flat_mapper)
        tt_persistent = upload(torch.zeros(1, 1, global_seq, 64), replicated_mapper)
        tt_axis_q = upload(q, axis_mapper)
        tt_axis_kv = upload(kv, axis_mapper)
        tt_sharded_persistent = upload(torch.zeros(1, 1, global_seq, 64), flat_mapper)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        def invoke(q_tensor, kv_tensor, persistent_tensor, topology):
            return ttnn.transformer.ring_mla(
                q_tensor,
                kv_tensor,
                persistent_output_buffer_kv=persistent_tensor,
                head_dim_v=32,
                logical_n=global_seq,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=None,
                mesh_device=mesh_device,
                topology=topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
            )

        with expect_error(RuntimeError, "requires KV sequence shards on every device"):
            invoke(tt_axis_q, tt_axis_kv, tt_persistent, Topology.Ring)
        with expect_error(RuntimeError, "persistent gathered-KV buffer to be replicated"):
            invoke(tt_q, tt_kv, tt_sharded_persistent, Topology.Ring)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


# ============================================================================
# TRACE-SAFE METADATA PATH: metadata-path == scalar-path (bit-exact)
# ============================================================================
# ring_mla gains an opt-in `metadata` tensor (the runner's canonical h2d_socket_sync payload
# [slot_id, actual_start, actual_end], replicated uint32 DRAM). When set, the per-chunk scalars
# (kv_cache_batch_idx = slot_id; kv_actual_isl = actual_start; logical_n = actual_start +
# chunk_size_global) are read ON-DEVICE from this tensor instead of being baked into the program by
# the host, so a single captured ttnn trace replays across chunks. These tests assert the metadata
# path is BIT-IDENTICAL to the classic host-scalar path on every supported case (the op is the same
# kernel math; only where the scalars come from differs).
#
# The migration is incremental (see TRACEABLE_METADATA_PATH.md): each scalar is moved on-device one
# at a time. `META_PATH_HOST_SCALARS` lists the scalars whose on-device read has NOT landed yet -- a
# listed scalar is still passed as a host arg on the metadata path so the comparison stays exact.
# Drop an entry the moment its on-device read is implemented; the bit-exact assert then proves the
# new on-device computation matches the host one.
# kv_cache_batch_idx (metadata[0]) and kv_actual_isl (metadata[1]) are BOTH read on-device now (all-gather
# reader + SDPA reader), so the metadata path passes neither as a host scalar -- the set is empty and the
# bit-exact assert is fully discriminating. (The rotation test passes kv_actual_isl=None and relies
# entirely on the on-device derivation, so keeping it in the set was stale/misleading.)
META_PATH_HOST_SCALARS: set = set()


def _make_ring_mla_scalar_tensor(mesh_device, value):
    """1-element uint32 replicated DRAM tensor ([1,1,1,1]) holding a single per-chunk scalar that the
    trace-safe ring_mla reads on-device. Mirrors the update_padded_kv_cache / rotary metadata layout."""
    payload = torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)
    return ttnn.from_torch(
        payload,
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _make_ring_mla_metadata(mesh_device, slot_id, actual_start):
    """Build the two 1-element uint32 DRAM tensors the trace-safe ring_mla reads on-device: slot_id
    (was metadata[0]) and kv_actual_isl == actual_start (was metadata[1]). Returns
    (slot_id_tensor, kv_actual_isl_tensor). The runner's canonical h2d payload also carries actual_end,
    but this op never reads it (logical_n stays a host arg), so it is not a parameter here."""
    return (
        _make_ring_mla_scalar_tensor(mesh_device, slot_id),
        _make_ring_mla_scalar_tensor(mesh_device, actual_start),
    )


@pytest.mark.parametrize("kv_cache_batch_idx", [0, 1], ids=["slot0", "slot1"])
@pytest.mark.parametrize("full_mesh", [False, True], ids=["axis", "full_mesh"])
def test_ring_mla_metadata_matches_scalar_indexed(kv_cache_batch_idx, full_mesh):
    """Indexed K/V cache (no rotation): the metadata path (slot read on-device from metadata[0])
    must produce a bit-identical output to the scalar path (kv_cache_batch_idx host arg).

    This is the first migration increment -- it exercises kv_cache_batch_idx, which the fused
    all-gather reader will read from metadata[0]. While 'kv_cache_batch_idx' is still in
    META_PATH_HOST_SCALARS the metadata path also passes the host scalar, so the only thing under
    test today is the metadata plumbing (nanobind kwarg + tensor_args + program hash). Once the
    on-device read lands, drop it from the set and this asserts the on-device slot select."""
    mesh_config = (
        MESH_CONFIG
        if not full_mesh or MESH_CONFIG.is_galaxy
        else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
    )
    sp_size = mesh_config.num_devices if full_mesh else mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={sp_size}")

    b, local_heads, per_device_seq_len = 1, 4, 128
    nhq = local_heads if full_mesh else local_heads * mesh_config.tp_size
    nhk = 1
    sq = per_device_seq_len * sp_size
    d_q, d_k, d_v = 64, 64, 32
    cache_batch = 2
    assert 0 <= kv_cache_batch_idx < cache_batch

    torch.manual_seed(1234)
    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=full_mesh)
    mesh_device = runtime.mesh_device
    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    try:
        Q = fa_rand(b, nhq, sq, d_q)
        KV = fa_rand(b, nhk, sq, d_k)
        # Embed the real K/V at the requested cache slot; other slots are garbage that must not leak.
        KV_input = fa_rand(cache_batch, nhk, sq, d_k) * 100
        KV_input[kv_cache_batch_idx : kv_cache_batch_idx + 1] = KV

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        q_shard_dims = [None, None]
        q_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_shard_dims[tp_axis] = 1
        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = 2
        persistent_shard_dims = [None, None]  # gathered KV replicated (single latent head)

        if full_mesh:
            q_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=2)
            kv_mapper = q_mapper
            persistent_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
            composer = ttnn.ConcatMeshToTensor(mesh_device, dim=2)
        else:
            q_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=q_shard_dims)
            kv_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_shard_dims)
            persistent_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_shard_dims
            )
            main_row_dim = q_shard_dims[0] if q_shard_dims[0] is not None else -1
            main_col_dim = q_shard_dims[1] if q_shard_dims[1] is not None else -1
            composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        tt_Q = ttnn.from_torch(
            Q,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=q_mapper,
        )
        tt_KV = ttnn.from_torch(
            KV_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=kv_mapper,
        )

        # ring_mla writes into the persistent gather buffer, so each run gets its OWN freshly-zeroed
        # instance: sharing one across the two runs would let the scalar run's leftovers stand in for
        # anything the metadata run fails to gather, and the comparison could pass on stale data.
        def make_persistent_output_buffer_kv():
            buffer = ttnn.from_torch(
                torch.zeros(cache_batch, nhk, sq, d_k),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=persistent_mapper,
            )
            fence_persistent_buffers(mesh_device)
            return buffer

        # No rotation here: the whole sq is valid, so actual_start=0.
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, slot_id=kv_cache_batch_idx, actual_start=0)

        def run(use_metadata):
            # On the metadata path, a scalar still in META_PATH_HOST_SCALARS is also passed as a host
            # arg (its on-device read has not landed yet) so the result stays bit-exact.
            pass_kv_idx = (not use_metadata) or ("kv_cache_batch_idx" in META_PATH_HOST_SCALARS)
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_Q,
                tt_KV,
                persistent_output_buffer_kv=make_persistent_output_buffer_kv(),
                head_dim_v=d_v,
                logical_n=sq,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=None if full_mesh else sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                kv_cache_batch_idx=kv_cache_batch_idx if pass_kv_idx else None,
                slot_id=tt_slot_id if use_metadata else None,
                kv_actual_isl_tensor=tt_kv_actual_isl if use_metadata else None,
            )
            return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, :sq, :d_v]

        out_scalar = run(use_metadata=False)
        out_meta = run(use_metadata=True)

        assert torch.equal(out_scalar, out_meta), (
            f"slot {kv_cache_batch_idx}: metadata-path ring_mla output differs from scalar-path "
            f"(max abs diff {(out_scalar - out_meta).abs().max().item()})"
        )
        logger.success(f"ring_mla slot {kv_cache_batch_idx}: metadata path == scalar path (bit-exact)")
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize("kv_actual_isl", [64, 256, 320], ids=["kv64", "kv256", "kv320"])
@pytest.mark.parametrize("full_mesh", [False, True], ids=["axis", "full_mesh"])
def test_ring_mla_metadata_matches_scalar_rotation(kv_actual_isl, full_mesh):
    """KV-pad rotation: the metadata path (kv_actual_isl read on-device from metadata[1], with logical_nt
    / q-mapping / ring masks derived in the reader and handed to compute via cb_kv_pad_derived) must be
    bit-identical to the scalar path (host kv_actual_isl). This is the discriminating test for the task-4
    on-device derivation: on the metadata path kv_actual_isl is dropped, so the host CANNOT compute the
    q-mapping -- it comes solely from the reader's metadata-driven derivation. Both paths run indexed
    (single-slot) mode at slot 0 so the only difference under test is where kv_actual_isl comes from."""
    mesh_config = (
        MESH_CONFIG
        if not full_mesh or MESH_CONFIG.is_galaxy
        else replace(MESH_CONFIG, tp_size=2, sp_size=MESH_CONFIG.num_devices // 2)
    )
    sp_size = mesh_config.num_devices if full_mesh else mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={sp_size}")
    tile = 32
    chunk_size_local = 64
    chunk_size_global = chunk_size_local * sp_size
    new_actual_isl = chunk_size_global  # one full new chunk
    assert kv_actual_isl % tile == 0

    b, local_heads = 1, 4
    nhq = local_heads if full_mesh else local_heads * mesh_config.tp_size
    nhk = 1
    d_q, d_k, d_v = 64, 64, 32
    logical_n = kv_actual_isl + new_actual_isl

    torch.manual_seed(1234)
    old_cache_kv = fa_rand(b, nhk, kv_actual_isl, d_k)
    new_tokens_q = fa_rand(b, nhq, new_actual_isl, d_q)
    new_tokens_kv = fa_rand(b, nhk, new_actual_isl, d_k)
    q_host, kv_host, valid_rows, _, num_cache_slabs = build_kv_pad_rotation_mla_inputs(
        old_cache_kv, new_tokens_q, new_tokens_kv, kv_actual_isl, sp_size, chunk_size_local
    )
    cache_seq_per_dev = num_cache_slabs * chunk_size_local

    runtime = open_ring_joint_sdpa_runtime(mesh_config, full_mesh=full_mesh)
    mesh_device = runtime.mesh_device
    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    try:
        q_shard_dims = [None, None]
        q_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_shard_dims[tp_axis] = 1
        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = 2  # latent K/V sharded along seq across the ring
        persistent_shard_dims = [None, None]  # gathered KV replicated

        if full_mesh:
            q_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=2)
            kv_mapper = q_mapper
            persistent_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
            composer = ttnn.ConcatMeshToTensor(mesh_device, dim=2)
        else:
            q_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=q_shard_dims)
            kv_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=kv_shard_dims)
            persistent_mapper = ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=persistent_shard_dims
            )
            main_row_dim = q_shard_dims[0] if q_shard_dims[0] is not None else -1
            main_col_dim = q_shard_dims[1] if q_shard_dims[1] is not None else -1
            composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        tt_q = ttnn.from_torch(
            q_host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=q_mapper,
        )
        tt_kv = ttnn.from_torch(
            kv_host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=kv_mapper,
        )

        # Own instance per run -- ring_mla writes this buffer, so sharing it between the two runs would let
        # the scalar run's leftovers stand in for anything the metadata run fails to gather.
        def make_persistent_output_buffer_kv():
            buffer = ttnn.from_torch(
                torch.zeros(b, nhk, sp_size * cache_seq_per_dev, d_k),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=persistent_mapper,
            )
            fence_persistent_buffers(mesh_device)
            return buffer

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )
        # metadata tensors: slot_id=0, kv_actual_isl tensor = kv_actual_isl.
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, slot_id=0, actual_start=kv_actual_isl)

        def run(use_metadata):
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_q,
                tt_kv,
                persistent_output_buffer_kv=make_persistent_output_buffer_kv(),
                head_dim_v=d_v,
                logical_n=logical_n,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=None if full_mesh else sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                # Both paths run indexed at slot 0; the metadata path additionally drops kv_actual_isl so
                # the q-mapping must be derived on-device from metadata[1].
                kv_cache_batch_idx=None if use_metadata else 0,
                kv_actual_isl=None if use_metadata else kv_actual_isl,
                slot_id=tt_slot_id if use_metadata else None,
                kv_actual_isl_tensor=tt_kv_actual_isl if use_metadata else None,
            )
            return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, valid_rows, :d_v]

        out_scalar = run(use_metadata=False)
        out_meta = run(use_metadata=True)
        assert torch.equal(out_scalar, out_meta), (
            f"kv_actual_isl={kv_actual_isl}: metadata-path ring_mla output differs from scalar-path "
            f"(max abs diff {(out_scalar - out_meta).abs().max().item()})"
        )
        logger.success(f"ring_mla rotation kv_actual_isl={kv_actual_isl}: metadata path == scalar path (bit-exact)")
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "chunk_local, local_heads, d_k, d_v, k_chunk, kv_actual_isl, new_actual_isl",
    [
        (64, 4, 64, 32, 32, 64, 96),
        (640, 8, 320, 256, 640, 0, 1024),
        (640, 8, 320, 256, 640, 5120, 1280),
    ],
    ids=["toy-64-96", "mistral-0-1024", "mistral-5120-1280"],
)
def test_ring_mla_kv_valid_end_matches_unclamped(
    chunk_local, local_heads, d_k, d_v, k_chunk, kv_actual_isl, new_actual_isl
):
    """kv_valid_end_tensor must not change the real rows (padded KV rows hold large garbage), and the
    kernel must actually read it: a valid end one tile past the cached prefix skips the later real rows,
    so their output has to differ from the unclamped run. Without that control, an op that ignored the
    tensor would pass the equality check. It must also not read past the clamp: NaN in every K chunk
    without a real row leaves the output bit-identical."""
    mesh_config = MESH_CONFIG
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={sp_size}")
    chunk_size_global = chunk_local * sp_size
    b, nhk = 1, 1
    nhq = local_heads * mesh_config.tp_size
    logical_n = kv_actual_isl + new_actual_isl

    torch.manual_seed(1234)
    q_host, kv_host, valid_rows, kv_valid_per_dev, num_cache_slabs = build_kv_pad_rotation_mla_inputs(
        fa_rand(b, nhk, kv_actual_isl, d_k),
        fa_rand(b, nhq, new_actual_isl, d_k),
        fa_rand(b, nhk, new_actual_isl, d_k),
        kv_actual_isl,
        sp_size,
        chunk_local,
    )
    cache_seq_per_dev = num_cache_slabs * chunk_local
    kv_per_dev = kv_host.reshape(1, nhk, sp_size, cache_seq_per_dev, d_k)
    kv_valid = kv_valid_per_dev.reshape(1, 1, sp_size, cache_seq_per_dev, 1)
    kv_host = torch.where(kv_valid, kv_per_dev, torch.randn_like(kv_per_dev) * 100).reshape(kv_host.shape)
    # The kernel loads K in k_chunk-row chunks and masks the tail of a chunk holding real rows, so only chunks
    # with no real row are never read. NaN there, and nowhere else, must leave the output bit-identical.
    assert cache_seq_per_dev % k_chunk == 0
    chunk_has_real_row = kv_valid_per_dev.reshape(sp_size, -1, k_chunk).any(dim=-1, keepdim=True)
    never_read = (~chunk_has_real_row).expand(-1, -1, k_chunk).reshape(1, 1, sp_size, cache_seq_per_dev, 1)
    kv_host_nan = torch.where(
        never_read, torch.full_like(kv_per_dev, float("nan")), kv_host.reshape(kv_per_dev.shape)
    ).reshape(kv_host.shape)

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    try:
        q_shard_dims = [None, None]
        q_shard_dims[runtime.sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_shard_dims[runtime.tp_axis] = 1
        kv_shard_dims = [None, None]
        kv_shard_dims[runtime.sp_axis] = 2
        mesh_shape = tuple(mesh_device.shape)
        composer = ttnn.create_mesh_composer(
            mesh_device,
            ttnn.MeshComposerConfig(*(dim if dim is not None else -1 for dim in q_shard_dims)),
        )
        tt_q = ttnn.from_torch(
            q_host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=q_shard_dims),
        )

        def kv_to_device(host):
            return ttnn.from_torch(
                host,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=kv_shard_dims),
            )

        tt_kv = kv_to_device(kv_host)
        tt_kv_nan = kv_to_device(kv_host_nan)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, slot_id=0, actual_start=kv_actual_isl)
        tt_kv_valid_end = _make_ring_mla_scalar_tensor(mesh_device, logical_n)

        def run(kv_valid_end_tensor, kv=tt_kv):
            persistent_kv = ttnn.from_torch(
                torch.zeros(b, nhk, sp_size * cache_seq_per_dev, d_k),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            fence_persistent_buffers(mesh_device)
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_q,
                kv,
                persistent_output_buffer_kv=persistent_kv,
                head_dim_v=d_v,
                logical_n=logical_n,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                slot_id=tt_slot_id,
                kv_actual_isl_tensor=tt_kv_actual_isl,
                kv_valid_end_tensor=kv_valid_end_tensor,
            )
            return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, valid_rows, :d_v]

        unclamped = run(None)
        clamped = run(tt_kv_valid_end)
        passed, pcc = comp_pcc(unclamped, clamped, 0.9999)
        assert passed, f"kv_valid_end changed the real-row output: PCC={pcc}"

        # Nothing past the clamp is read: a masked read of a NaN row still turns the real rows to NaN.
        assert torch.equal(clamped, run(tt_kv_valid_end, tt_kv_nan)), "the clamped op read a K chunk with no real row"

        # Negative control: the kernel only honours a valid end strictly between the chunk start and the
        # padded end, so one tile past the cached prefix must drop the real rows that follow it.
        tt_kv_valid_end_early = _make_ring_mla_scalar_tensor(mesh_device, kv_actual_isl + 32)
        passed_early, pcc_early = comp_pcc(unclamped, run(tt_kv_valid_end_early), 0.9999)
        assert (
            not passed_early
        ), f"kv_valid_end_tensor was ignored: an early valid end left the output unchanged, PCC={pcc_early}"

        # A valid end outside (chunk start, padded end) keeps the padded end, so the output is bit-identical.
        for fallback_end in sorted({0, kv_actual_isl, kv_actual_isl + 2 * chunk_size_global}):
            fallback = run(_make_ring_mla_scalar_tensor(mesh_device, fallback_end))
            assert torch.equal(unclamped, fallback), f"valid end {fallback_end} should fall back to the padded end"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def _ring_mla_host_scalar_tensor(mesh_device, value):
    """HOST-side twin of _make_ring_mla_scalar_tensor, for refreshing a metadata tensor in place with
    ttnn.copy_host_to_device_tensor (the specs must match exactly). Mirrors the runner's own update path."""
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


# One captured ring_mla is small; 4 MB is ample headroom for the segment plus its runtime args.
RING_MLA_TRACE_REGION_SIZE = 4 * 1024 * 1024


@pytest.mark.parametrize("num_chunks", [4], ids=["chunks4"])
def test_ring_mla_metadata_trace_replay_matches_scalar(num_chunks):
    """ONE captured trace, replayed once per chunk with only the metadata tensors refreshed in place,
    must match the scalar path chunk-for-chunk.

    This is the coverage the single-dispatch metadata tests structurally cannot provide, and it is the
    whole point of the metadata path. Both hazards the kernels work around are multi-dispatch phenomena:

      * the op-start NoC drop-to-zero on a reader's FIRST read recurs on every dispatch, so it can appear
        on replay 3 having been absent on replays 0-2;
      * the metadata tensors sit at FIXED DRAM addresses that the host rewrites between replays, so a
        missing invalidate_l1_cache() surfaces as a replay computing from the PRIOR chunk's slot /
        kv_actual_isl.

    Neither is a small numeric drift: a chunk that replays the previous chunk's kv_actual_isl gathers the
    wrong KV prefix and mis-maps Q, so a bit-exact comparison fails loudly rather than degrading.

    What makes this discriminating is where the per-chunk geometry comes from. The metadata path is driven
    exactly as the model drives it (mla.py: `ring_logical_n = global cache capacity` when metadata is
    set): the host `logical_n` is a CONSTANT placeholder -- full capacity, identical for every chunk --
    because logical_n is excluded from the program hash and runtime-patched
    (compute_program_hash: cache_key_logical_n = 0 when rotation is on), and a captured trace freezes
    runtime args. So the only thing that distinguishes one replay from the next is the metadata tensors,
    and a replay is correct ONLY IF logical_nt, the q-mapping and the ring masks are truly re-derived
    on-device from kv_actual_isl. The scalar reference, by contrast, gets the real per-chunk logical_n."""
    mesh_config = MESH_CONFIG
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={sp_size}")

    tile_height = 32
    chunk_size_local = 32
    chunk_size_global = chunk_size_local * sp_size
    # Chunk starts drift across cache-slab boundaries (not slab-aligned), so consecutive chunks exercise
    # different rotation geometry -- a stale kv_actual_isl cannot accidentally produce the right answer.
    new_actual_isl = chunk_size_global // 2 + tile_height
    assert new_actual_isl % tile_height == 0 and new_actual_isl <= chunk_size_global
    total_seq = new_actual_isl * num_chunks

    b, local_heads, nhk = 1, 4, 1
    nhq = local_heads * mesh_config.tp_size
    d_q, d_k, d_v = 64, 64, 32
    cache_batch = 2
    slot_id = 1  # non-zero: a dropped/stale slot read lands on the garbage slot, not silently on ours

    # Fixed max-sized allocations, exactly as the model does: the buffers are sized for the longest chunk
    # and only kv_actual_isl grows, so shapes stay constant and a single capture is legitimate.
    max_cache_slabs = max(2, math.ceil(total_seq / chunk_size_global) + 1)
    persistent_seq_len = sp_size * max_cache_slabs * chunk_size_local
    max_input_cache_slabs = max(
        max(2, math.ceil(((i + 1) * new_actual_isl) / chunk_size_global)) for i in range(num_chunks)
    )
    stable_kv_input_seq_len = sp_size * max_input_cache_slabs * chunk_size_local
    stable_cache_seq_per_dev = stable_kv_input_seq_len // sp_size

    torch.manual_seed(CHUNKED_PREFILL_SEED)
    q_full = fa_rand(b, nhq, total_seq, d_q)
    kv_full = fa_rand(b, nhk, total_seq, d_k)

    # Per-chunk host inputs, built up front so both paths see byte-identical device inputs.
    chunks = []
    for i in range(num_chunks):
        kv_actual_isl = i * new_actual_isl
        logical_n = kv_actual_isl + new_actual_isl
        q_host, kv_host, valid_rows, kv_valid_per_dev, _ = build_kv_pad_rotation_mla_inputs(
            kv_full[:, :, :kv_actual_isl, :],
            q_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            kv_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            kv_actual_isl,
            sp_size,
            chunk_size_local,
        )
        cache_seq_per_dev = kv_host.shape[2] // sp_size
        assert stable_kv_input_seq_len >= kv_host.shape[2] and persistent_seq_len > kv_host.shape[2]
        # Embed this chunk's rotated KV into the stable physical layout; the untouched remainder is
        # garbage that must not leak into the result.
        kv_input_per_dev = torch.randn(cache_batch, nhk, sp_size, stable_cache_seq_per_dev, d_k) * 100
        active = kv_input_per_dev[slot_id : slot_id + 1, :, :, :cache_seq_per_dev, :]
        active.copy_(
            torch.where(
                kv_valid_per_dev.reshape(1, 1, sp_size, cache_seq_per_dev, 1),
                kv_host.reshape(1, nhk, sp_size, cache_seq_per_dev, d_k),
                active,
            )
        )
        chunks.append(
            {
                "kv_actual_isl": kv_actual_isl,
                "logical_n": logical_n,
                "q_host": q_host,
                "kv_host": kv_input_per_dev.reshape(cache_batch, nhk, stable_kv_input_seq_len, d_k),
                "valid_rows": valid_rows,
            }
        )

    runtime = open_ring_joint_sdpa_runtime(mesh_config, trace_region_size=RING_MLA_TRACE_REGION_SIZE)
    mesh_device = runtime.mesh_device
    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    trace_id = None
    try:
        mesh_device.enable_program_cache()  # a trace replays cached programs; capture cannot JIT-compile

        q_shard_dims = [None, None]
        q_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_shard_dims[tp_axis] = 1
        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = 2
        persistent_shard_dims = [None, None]

        def host_sharded(host_tensor, dims):
            return ttnn.from_torch(
                host_tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        def upload(host_tensor, dims):
            return ttnn.from_torch(
                host_tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        # Allocated ONCE. Under trace these addresses are baked into the capture, so every chunk must be
        # delivered by updating these same buffers in place -- the model's exact discipline.
        tt_q = upload(chunks[0]["q_host"], q_shard_dims)
        tt_kv = upload(chunks[0]["kv_host"], kv_shard_dims)
        persistent_output_buffer_kv = upload(
            torch.zeros(cache_batch, nhk, persistent_seq_len, d_k), persistent_shard_dims
        )
        fence_persistent_buffers(mesh_device)
        zeros_persistent_host = host_sharded(
            torch.zeros(cache_batch, nhk, persistent_seq_len, d_k), persistent_shard_dims
        )
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(
            mesh_device, slot_id=slot_id, actual_start=chunks[0]["kv_actual_isl"]
        )

        def load_chunk(i):
            """Deliver chunk i the way a traced runner does: in-place refresh of the input and metadata
            tensors, no reallocation. The gather buffer is re-zeroed so a replay that fails to gather
            cannot pass on the previous chunk's leftovers."""
            ttnn.copy_host_to_device_tensor(host_sharded(chunks[i]["q_host"], q_shard_dims), tt_q)
            ttnn.copy_host_to_device_tensor(host_sharded(chunks[i]["kv_host"], kv_shard_dims), tt_kv)
            ttnn.copy_host_to_device_tensor(zeros_persistent_host, persistent_output_buffer_kv)
            fence_persistent_buffers(mesh_device)
            ttnn.copy_host_to_device_tensor(_ring_mla_host_scalar_tensor(mesh_device, slot_id), tt_slot_id)
            ttnn.copy_host_to_device_tensor(
                _ring_mla_host_scalar_tensor(mesh_device, chunks[i]["kv_actual_isl"]), tt_kv_actual_isl
            )

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )
        main_row_dim = q_shard_dims[0] if q_shard_dims[0] is not None else -1
        main_col_dim = q_shard_dims[1] if q_shard_dims[1] is not None else -1
        composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        def call(*, use_metadata, logical_n, kv_actual_isl):
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_q,
                tt_kv,
                persistent_output_buffer_kv=persistent_output_buffer_kv,
                head_dim_v=d_v,
                logical_n=logical_n,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                kv_cache_batch_idx=None if use_metadata else slot_id,
                kv_actual_isl=None if use_metadata else kv_actual_isl,
                slot_id=tt_slot_id if use_metadata else None,
                kv_actual_isl_tensor=tt_kv_actual_isl if use_metadata else None,
            )
            return tt_out

        # 1) Scalar reference per chunk (host scalars, eager) -- the ground truth to match.
        references = []
        for i, chunk in enumerate(chunks):
            load_chunk(i)
            out = call(use_metadata=False, logical_n=chunk["logical_n"], kv_actual_isl=chunk["kv_actual_isl"])
            references.append(ttnn.to_torch(out, mesh_composer=composer)[:, :, chunk["valid_rows"], :d_v])
            ttnn.deallocate(out)

        # 2) Compile the metadata-path program, then capture it ONCE. logical_n is the model's constant
        #    placeholder -- the KV input's global capacity, the same for every chunk (mla.py sets
        #    ring_logical_n = cache capacity on the metadata path) -- so the capture carries no per-chunk
        #    information at all and every replay must derive its geometry from the metadata tensors.
        capture_logical_n = stable_kv_input_seq_len
        load_chunk(0)
        warm = call(use_metadata=True, logical_n=capture_logical_n, kv_actual_isl=None)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(warm)

        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_out_traced = call(use_metadata=True, logical_n=capture_logical_n, kv_actual_isl=None)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device)

        # 3) Replay the single capture, refreshing only the inputs + metadata in place before each replay.
        #    The order is deliberately not just ascending: a forward pass, a descending pass (where a stale
        #    kv_actual_isl would be too LARGE and over-gather), then an out-of-order pass. Repeated
        #    dispatches also matter in their own right -- the op-start drop-to-zero recurs per dispatch, so
        #    more replays is strictly more exposure at ~10ms each.
        replay_order = list(range(num_chunks)) + list(reversed(range(num_chunks))) + [0, num_chunks - 1, 1]
        for replay_idx, i in enumerate(replay_order):
            chunk = chunks[i]
            load_chunk(i)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            got = ttnn.to_torch(tt_out_traced, mesh_composer=composer)[:, :, chunk["valid_rows"], :d_v]
            assert torch.equal(got, references[i]), (
                f"replay {replay_idx} of order {replay_order}: "
                f"chunk {i} (kv_actual_isl={chunk['kv_actual_isl']}, real logical_n={chunk['logical_n']}, "
                f"capture placeholder logical_n={capture_logical_n}): traced metadata replay differs from the "
                f"scalar path (max abs diff {(got - references[i]).abs().max().item()}). A replay matching "
                f"chunk {i - 1} instead points at a stale metadata read; zeros point at the op-start "
                f"drop-to-zero."
            )
            logger.info(
                f"ring_mla trace replay {replay_idx} (chunk {i}, kv_actual_isl={chunk['kv_actual_isl']}): bit-exact"
            )

        logger.success(
            f"ring_mla trace: 1 capture, {len(replay_order)} replays over {num_chunks} chunks "
            f"(order {replay_order}), all bit-exact vs the scalar path"
        )
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.timeout(900)
def test_ring_mla_segmented_accumulation_matches_unsegmented():
    """Segmented accumulation on the KV-pad-rotated ring_mla path must match the unsegmented result, at Gemma4's
    global shape (1024 tokens per device, packed 640-wide K/V, q96/k256). At chunk 0 a device's later shards lie
    wholly after its queries, so their segments are fully masked."""
    num_chunks = 2
    mesh_config = MESH_CONFIG
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_mla requires at least 2 devices in ring, got SP={sp_size}")

    chunk_size_local = 1024
    chunk_size_global = chunk_size_local * sp_size
    new_actual_isl = chunk_size_global
    total_seq = new_actual_isl * num_chunks

    b, local_heads, nhk = 1, 8, 1
    nhq = local_heads * mesh_config.tp_size
    d_q, d_k, d_v = 512, 640, 512
    cache_batch = 2
    slot_id = 1  # non-zero: a dropped/stale slot read lands on the garbage slot, not silently on ours

    # Buffers sized for the longest chunk, as the model does.
    max_cache_slabs = max(2, math.ceil(total_seq / chunk_size_global) + 1)
    persistent_seq_len = sp_size * max_cache_slabs * chunk_size_local
    max_input_cache_slabs = max(
        max(2, math.ceil(((i + 1) * new_actual_isl) / chunk_size_global)) for i in range(num_chunks)
    )
    stable_kv_input_seq_len = sp_size * max_input_cache_slabs * chunk_size_local
    stable_cache_seq_per_dev = stable_kv_input_seq_len // sp_size

    torch.manual_seed(CHUNKED_PREFILL_SEED)
    q_full = fa_rand(b, nhq, total_seq, d_q)
    kv_full = fa_rand(b, nhk, total_seq, d_k)

    # Per-chunk host inputs, so both configs see byte-identical device inputs.
    chunks = []
    for i in range(num_chunks):
        kv_actual_isl = i * new_actual_isl
        logical_n = kv_actual_isl + new_actual_isl
        q_host, kv_host, valid_rows, kv_valid_per_dev, _ = build_kv_pad_rotation_mla_inputs(
            kv_full[:, :, :kv_actual_isl, :],
            q_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            kv_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            kv_actual_isl,
            sp_size,
            chunk_size_local,
        )
        cache_seq_per_dev = kv_host.shape[2] // sp_size
        assert (
            stable_kv_input_seq_len >= kv_host.shape[2] and persistent_seq_len > kv_host.shape[2]
        ), f"chunk {i}: KV length {kv_host.shape[2]}, stable {stable_kv_input_seq_len}, persistent {persistent_seq_len}"
        # Embed this chunk's rotated KV into the stable physical layout; the untouched remainder is
        # garbage that must not leak into the result.
        kv_input_per_dev = torch.randn(cache_batch, nhk, sp_size, stable_cache_seq_per_dev, d_k) * 100
        active = kv_input_per_dev[slot_id : slot_id + 1, :, :, :cache_seq_per_dev, :]
        active.copy_(
            torch.where(
                kv_valid_per_dev.reshape(1, 1, sp_size, cache_seq_per_dev, 1),
                kv_host.reshape(1, nhk, sp_size, cache_seq_per_dev, d_k),
                active,
            )
        )
        chunks.append(
            {
                "kv_actual_isl": kv_actual_isl,
                "logical_n": logical_n,
                "q_host": q_host,
                "kv_host": kv_input_per_dev.reshape(cache_batch, nhk, stable_kv_input_seq_len, d_k),
                "valid_rows": valid_rows,
            }
        )

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    try:
        mesh_device.enable_program_cache()

        q_shard_dims = [None, None]
        q_shard_dims[sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_shard_dims[tp_axis] = 1
        kv_shard_dims = [None, None]
        kv_shard_dims[sp_axis] = 2
        persistent_shard_dims = [None, None]

        def host_sharded(host_tensor, dims, dtype=ttnn.bfloat16):
            return ttnn.from_torch(
                host_tensor,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        def upload(host_tensor, dims, dtype=ttnn.bfloat16):
            return ttnn.from_torch(
                host_tensor,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        # Allocated once and refreshed per chunk, as the model does.
        tt_q = upload(chunks[0]["q_host"], q_shard_dims)
        tt_kv = upload(chunks[0]["kv_host"], kv_shard_dims, ttnn.bfloat8_b)
        persistent_output_buffer_kv = upload(
            torch.zeros(cache_batch, nhk, persistent_seq_len, d_k), persistent_shard_dims, ttnn.bfloat8_b
        )
        fence_persistent_buffers(mesh_device)
        zeros_persistent_host = host_sharded(
            torch.zeros(cache_batch, nhk, persistent_seq_len, d_k), persistent_shard_dims, ttnn.bfloat8_b
        )

        def load_chunk(i):
            ttnn.copy_host_to_device_tensor(host_sharded(chunks[i]["q_host"], q_shard_dims), tt_q)
            ttnn.copy_host_to_device_tensor(host_sharded(chunks[i]["kv_host"], kv_shard_dims, ttnn.bfloat8_b), tt_kv)
            ttnn.copy_host_to_device_tensor(zeros_persistent_host, persistent_output_buffer_kv)
            fence_persistent_buffers(mesh_device)

        program_configs = [
            ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=runtime.sdpa_compute_grid,
                q_chunk_size=96,
                k_chunk_size=256,
                exp_approx_mode=False,
                segmented_accumulation=segmented,
            )
            for segmented in (False, True)
        ]
        main_row_dim = q_shard_dims[0] if q_shard_dims[0] is not None else -1
        main_col_dim = q_shard_dims[1] if q_shard_dims[1] is not None else -1
        composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim))

        def call(*, logical_n, kv_actual_isl, program_config):
            tt_out, _ = ttnn.transformer.ring_mla(
                tt_q,
                tt_kv,
                persistent_output_buffer_kv=persistent_output_buffer_kv,
                head_dim_v=d_v,
                logical_n=logical_n,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
                kv_cache_batch_idx=slot_id,
                kv_actual_isl=kv_actual_isl,
            )
            return tt_out

        segmentation_changed_output = False
        for i, chunk in enumerate(chunks):
            load_chunk(i)
            outputs = []
            for program_config in program_configs:
                out = call(
                    logical_n=chunk["logical_n"],
                    kv_actual_isl=chunk["kv_actual_isl"],
                    program_config=program_config,
                )
                outputs.append(ttnn.to_torch(out, mesh_composer=composer)[:, :, chunk["valid_rows"], :d_v])
                ttnn.deallocate(out)
            unsegmented, segmented = outputs
            assert torch.isfinite(segmented).all(), f"chunk {i}: segmented output is not finite"
            pcc_passed, pcc = comp_pcc(unsegmented, segmented, 0.9999)
            assert pcc_passed, f"chunk {i} (kv_actual_isl={chunk['kv_actual_isl']}): segmented vs unsegmented PCC {pcc}"
            segmentation_changed_output |= not torch.equal(unsegmented, segmented)
        # Segments merge in a different order, so identical output on every chunk means segmentation never applied.
        assert segmentation_changed_output, "segmented output equals unsegmented on every chunk"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


RING_JOINT_TRACE_REGION_SIZE = 32 * 1024 * 1024


@pytest.mark.parametrize(
    "prefix_kind,halo_slots,sliding_window_size",
    [
        pytest.param("aligned", 1, 128, id="aligned-single-halo"),
        # A 256-token slab: the 384 and 1024 windows need two (the second a partial slab) and four halo
        # hops, so replays also cover the per-hop page ranges and the shared-link hand-off.
        pytest.param("aligned", 1, 384, id="aligned-two-hop-partial"),
        pytest.param("aligned", 1, 1024, id="aligned-four-hop"),
        # Slab-aligned but not group-aligned prefixes: the four-hop multicast splits into two runs whose
        # origins change per replay.
        pytest.param("slab_rotated", 1, 1024, id="slab-rotated-four-hop"),
        pytest.param("rotated", 2, 128, id="rotated-two-halos"),
        # Wrapping Q with a multi-hop halo: 384 has a partial farthest hop, 1024 four whole ones.
        pytest.param("rotated", 2, 384, id="rotated-two-halos-two-hop-partial"),
        pytest.param("rotated", 2, 1024, id="rotated-two-halos-four-hop"),
        pytest.param(
            "rotated",
            1,
            128,
            id="rotated-single-halo-guard",
            marks=[
                skip_with_watcher("Exercises the invalid-metadata fallback with device assertions disabled."),
                skip_with_llk_assert("Exercises the invalid-metadata fallback with device assertions disabled."),
            ],
        ),
    ],
)
@pytest.mark.parametrize("k_splits", [1, 3], ids=["unsplit", "ksplit"])
def test_ring_joint_metadata_trace_replay_mixed_sliding_dense_three_semaphores(
    prefix_kind, halo_slots, sliding_window_size, k_splits
):
    """Replay changing prefixes and slots; undersized halos use the bounded fallback. The dense layer's 32 units
    (8 heads x 4 q64 chunks) are eligible for the K split."""
    invalid_wrap = prefix_kind == "rotated" and halo_slots == 1
    halo_tokens = math.ceil((sliding_window_size - 1) / 128) * 128
    mesh_config = gpt_oss_chunked_mesh_config()
    sp_size = mesh_config.sp_size
    chunk_local = 256
    halo_tokens = math.ceil((sliding_window_size - 1) / 128) * 128
    chunk_global = chunk_local * sp_size
    prefix_lengths = {
        "aligned": (0, chunk_global, 2 * chunk_global),
        "slab_rotated": (0, chunk_global + 2 * chunk_local, chunk_local),
        "rotated": (0, chunk_global + 32, 2 * chunk_global - 32),
    }[prefix_kind]
    stable_groups = 4
    stable_kv_seq = sp_size * stable_groups * chunk_local

    local_q_heads, local_kv_heads, head_dim = 8, 1, 64
    k_splits = fitting_k_splits(k_splits, local_q_heads * chunk_local // 64)
    nhq = local_q_heads * mesh_config.tp_size
    nhk = local_kv_heads * mesh_config.tp_size
    cache_user_slots = (1, 0, 2)
    num_layers, layer_idx = 2, 1
    cache_batch = max(cache_user_slots) * num_layers + layer_idx + 1

    torch.manual_seed(CHUNKED_PREFILL_SEED + 701)
    total_seq = max(prefix_lengths) + chunk_global
    q_full = fa_rand(1, nhq, total_seq, head_dim)
    k_full = fa_rand(1, nhk, total_seq, head_dim)
    v_full = fa_rand(1, nhk, total_seq, head_dim)
    chunks = []
    for kv_actual_isl, cache_user_slot in zip(prefix_lengths, cache_user_slots, strict=True):
        cache_batch_idx = cache_user_slot * num_layers + layer_idx
        logical_n = kv_actual_isl + chunk_global
        q_host, k_host, v_host, valid_rows, _ = build_kv_pad_rotation_inputs(
            k_full[:, :, :kv_actual_isl, :],
            v_full[:, :, :kv_actual_isl, :],
            q_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            k_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            v_full[:, :, kv_actual_isl:logical_n, :].contiguous(),
            kv_actual_isl,
            sp_size,
            chunk_local,
        )
        # Pad each device slab independently. Padding the already-flattened sequence would move later
        # devices into an earlier device's stable-capacity tail and invalidate the physical cache layout.
        stable_seq_per_dev = stable_kv_seq // sp_size
        active_seq_per_dev = k_host.shape[2] // sp_size
        k_cache_per_dev = torch.randn(cache_batch, nhk, sp_size, stable_seq_per_dev, head_dim) * 100
        v_cache_per_dev = torch.randn(cache_batch, nhk, sp_size, stable_seq_per_dev, head_dim) * 100
        k_cache_per_dev[cache_batch_idx, :, :, :active_seq_per_dev, :].copy_(
            k_host[0].reshape(nhk, sp_size, active_seq_per_dev, head_dim)
        )
        v_cache_per_dev[cache_batch_idx, :, :, :active_seq_per_dev, :].copy_(
            v_host[0].reshape(nhk, sp_size, active_seq_per_dev, head_dim)
        )
        k_cache = k_cache_per_dev.reshape(cache_batch, nhk, stable_kv_seq, head_dim)
        v_cache = v_cache_per_dev.reshape(cache_batch, nhk, stable_kv_seq, head_dim)
        chunks.append(
            (kv_actual_isl, logical_n, q_host, k_cache, v_cache, valid_rows, cache_user_slot, cache_batch_idx)
        )

    runtime = open_ring_joint_sdpa_runtime(
        mesh_config, trace_region_size=RING_JOINT_TRACE_REGION_SIZE, num_global_semaphores=3
    )
    mesh_device = runtime.mesh_device
    trace_id = None
    try:
        mesh_device.enable_program_cache()
        input_dims = [None, None]
        input_dims[runtime.sp_axis] = 2
        if mesh_config.tp_size > 1:
            input_dims[runtime.tp_axis] = 1
        persistent_dims = [None, None]
        if mesh_config.tp_size > 1:
            persistent_dims[runtime.tp_axis] = 1

        def make_tensor(host, dtype, dims, *, device=None):
            return ttnn.from_torch(
                host,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        def upload(host, dtype, dims):
            return make_tensor(host, dtype, dims, device=mesh_device)

        tt_q = upload(chunks[0][2], ttnn.bfloat16, input_dims)
        tt_k = upload(chunks[0][3], ttnn.bfloat8_b, input_dims)
        tt_v = upload(chunks[0][4], ttnn.bfloat8_b, input_dims)
        sliding_shape = (1, nhk, halo_slots * halo_tokens, head_dim)
        dense_shape = (1, nhk, stable_kv_seq, head_dim)
        sliding_k = upload(torch.zeros(sliding_shape), ttnn.bfloat8_b, persistent_dims)
        sliding_v = upload(torch.zeros(sliding_shape), ttnn.bfloat8_b, persistent_dims)
        dense_k = upload(torch.zeros(dense_shape), ttnn.bfloat8_b, persistent_dims)
        dense_v = upload(torch.zeros(dense_shape), ttnn.bfloat8_b, persistent_dims)
        zero_buffers = (
            make_tensor(torch.zeros(sliding_shape), ttnn.bfloat8_b, persistent_dims),
            make_tensor(torch.zeros(sliding_shape), ttnn.bfloat8_b, persistent_dims),
            make_tensor(torch.zeros(dense_shape), ttnn.bfloat8_b, persistent_dims),
            make_tensor(torch.zeros(dense_shape), ttnn.bfloat8_b, persistent_dims),
        )
        device_buffers = (sliding_k, sliding_v, dense_k, dense_v)
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, chunks[0][6], chunks[0][0])

        def stage(chunk_index):
            kv_actual_isl, _, q_host, k_host, v_host, _, cache_user_slot, _ = chunks[chunk_index]
            ttnn.copy_host_to_device_tensor(make_tensor(q_host, ttnn.bfloat16, input_dims), tt_q)
            ttnn.copy_host_to_device_tensor(make_tensor(k_host, ttnn.bfloat8_b, input_dims), tt_k)
            ttnn.copy_host_to_device_tensor(make_tensor(v_host, ttnn.bfloat8_b, input_dims), tt_v)
            for zero, buffer in zip(zero_buffers, device_buffers):
                ttnn.copy_host_to_device_tensor(zero, buffer)
            ttnn.copy_host_to_device_tensor(_ring_mla_host_scalar_tensor(mesh_device, cache_user_slot), tt_slot_id)
            ttnn.copy_host_to_device_tensor(_ring_mla_host_scalar_tensor(mesh_device, kv_actual_isl), tt_kv_actual_isl)

        k_chunk = 128

        def mixed_program_config(k_splits):
            return ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=runtime.sdpa_compute_grid,
                q_chunk_size=64,
                k_chunk_size=k_chunk,
                exp_approx_mode=False,
                k_splits=k_splits,
            )

        program_config = mixed_program_config(k_splits)
        # Each sliding band needs two halo K chunks; the op refuses more.
        sliding_program_config = mixed_program_config(k_splits if k_splits <= halo_tokens // k_chunk // 2 else 1)
        composer = ttnn.create_mesh_composer(
            mesh_device,
            ttnn.MeshComposerConfig(
                input_dims[0] if input_dims[0] is not None else -1,
                input_dims[1] if input_dims[1] is not None else -1,
            ),
        )

        def invoke(*, use_metadata, logical_n, kv_actual_isl, cache_batch_idx=None):
            common = dict(
                logical_n=logical_n,
                is_causal=True,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
                kv_cache_batch_idx=None if use_metadata else cache_batch_idx,
                kv_actual_isl=None if use_metadata else kv_actual_isl,
                slot_id=tt_slot_id if use_metadata else None,
                kv_actual_isl_tensor=tt_kv_actual_isl if use_metadata else None,
                kv_cache_num_layers=num_layers if use_metadata else None,
                kv_cache_layer_idx=layer_idx if use_metadata else None,
            )
            sliding_args = {**common, "program_config": sliding_program_config}
            if invalid_wrap and not use_metadata:
                # Scalar reference for the invalid replay's first-chunk safety fallback.
                sliding_args = {**sliding_args, "kv_actual_isl": 0, "logical_n": chunk_global}
            sliding = call_sdpa(
                tt_q,
                tt_k,
                tt_v,
                p_buf_k=sliding_k,
                p_buf_v=sliding_v,
                sliding_window_size=sliding_window_size,
                **sliding_args,
            )
            dense = call_sdpa(tt_q, tt_k, tt_v, p_buf_k=dense_k, p_buf_v=dense_v, **common)
            return sliding, dense

        def read_outputs(outputs, chunk_index):
            rows = chunks[chunk_index][5]
            return tuple(ttnn.to_torch(out, mesh_composer=composer)[:, :, rows, :] for out in outputs)

        references = []
        for chunk_index, (kv_actual_isl, logical_n, *_, cache_batch_idx) in enumerate(chunks):
            stage(chunk_index)
            outputs = invoke(
                use_metadata=False,
                logical_n=logical_n,
                kv_actual_isl=kv_actual_isl,
                cache_batch_idx=cache_batch_idx,
            )
            ttnn.synchronize_device(mesh_device)
            references.append(read_outputs(outputs, chunk_index))
            for output in outputs:
                ttnn.deallocate(output)

        gqa_ratio = local_q_heads // local_kv_heads
        torch_sliding_ref = torch_chunked_causal_sdpa_reference(
            q_full[:, :, :chunk_global, :],
            k_full[:, :, :chunk_global, :].repeat_interleave(gqa_ratio, dim=1),
            v_full[:, :, :chunk_global, :].repeat_interleave(gqa_ratio, dim=1),
            0,
            sliding_window_size=sliding_window_size,
        )
        scalar_rmse = torch.sqrt(((torch_sliding_ref - references[0][0]) ** 2).mean()).item()
        assert scalar_rmse < DEFAULT_RMSE_THRESHOLD, f"scalar sliding reference RMSE={scalar_rmse}"
        # The replays below compare against these references exactly, so a K-split merge that is wrong the same way
        # every run is caught only here.
        torch_dense_ref = torch_chunked_causal_sdpa_reference(
            q_full[:, :, :chunk_global, :],
            k_full[:, :, :chunk_global, :].repeat_interleave(gqa_ratio, dim=1),
            v_full[:, :, :chunk_global, :].repeat_interleave(gqa_ratio, dim=1),
            0,
        )
        dense_rmse = torch.sqrt(((torch_dense_ref - references[0][1]) ** 2).mean()).item()
        assert dense_rmse < DEFAULT_RMSE_THRESHOLD, f"scalar dense reference RMSE={dense_rmse}"

        # The host value remains fixed at the stable cache capacity. Cache-slot selection, prefix growth,
        # and halo relocation must therefore come exclusively from the two metadata tensors refreshed by stage().
        capture_logical_n = stable_kv_seq
        stage(0)
        warm = invoke(use_metadata=True, logical_n=capture_logical_n, kv_actual_isl=None)
        ttnn.synchronize_device(mesh_device)
        for mode, got, expected in zip(("sliding", "dense"), read_outputs(warm, 0), references[0]):
            mismatch = got != expected
            assert not mismatch.any(), (
                f"eager {mode} metadata differs from scalar path: mismatches={mismatch.sum().item()}, "
                f"first={mismatch.nonzero()[0].tolist()}, "
                f"heads={mismatch.any(dim=(0, 2, 3)).nonzero().flatten().tolist()}, "
                f"rows={mismatch.any(dim=(0, 1, 3)).nonzero().flatten().tolist()}, "
                f"max abs diff={(got - expected).abs().max().item()}"
            )
        for output in warm:
            ttnn.deallocate(output)

        stage(0)
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        traced_outputs = invoke(use_metadata=True, logical_n=capture_logical_n, kv_actual_isl=None)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device)

        for chunk_index in (0, 1, 2, 1, 0):
            stage(chunk_index)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            for mode, got, expected in zip(
                ("sliding", "dense"), read_outputs(traced_outputs, chunk_index), references[chunk_index]
            ):
                assert torch.equal(got, expected), (
                    f"{mode} metadata replay differs from scalar path at prefix {chunks[chunk_index][0]}; "
                    f"max abs diff={(got - expected).abs().max().item()}"
                )

        # Avoid intermediate readbacks here: they used to add enough settling to hide the CCL race.
        for replay in range(32):
            stage(replay % len(chunks))
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)

        stage(2)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        for mode, got, expected in zip(("sliding", "dense"), read_outputs(traced_outputs, 2), references[2]):
            assert torch.equal(got, expected), f"{mode} output changed after the readback-free stress loop"
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


# Generate perf test parameters dynamically based on detected hardware for different models (WAN, MLA, VideGen...)
TEST_CONFIGS, TEST_CONFIG_IDS = generate_test_configs(MESH_CONFIG, RING_JOINT_PERF_MODEL_CONFIGS)
TEST_CONFIG_MODELS = list(MODEL_CONFIGS.keys())
PERF_TEST_CONFIG_MODELS = list(RING_JOINT_PERF_MODEL_CONFIGS.keys())


def generate_ring_mla_test_configs(mesh_config: MeshConfig, model_configs: Dict[str, ModelConfig]):
    if mesh_config.sp_size < 2 or "mla_100k" not in model_configs:
        return [], []
    model = model_configs["mla_100k"]
    q_chunk_size = 160
    k_chunk_size = 320
    config = (
        BATCH_SIZE,
        model.seq_len * mesh_config.sp_size,
        model.nhq * mesh_config.tp_size,
        model.nhk,
        model.d_q,
        model.d_k,
        model.d_v,
        q_chunk_size,
        k_chunk_size,
        model.is_balanced,
        model.q_dtype,
        model.kv_dtype,
    )
    return [config], [f"ring_mla-{model.name}-q{q_chunk_size}-k{k_chunk_size}"]


RING_MLA_TEST_CONFIGS, RING_MLA_TEST_CONFIG_IDS = generate_ring_mla_test_configs(MESH_CONFIG, MODEL_CONFIGS)


def _generate_standard_model_groups():
    if os.environ.get("CI") == "true":
        return [tuple(TEST_CONFIG_MODELS)], ["all-models"]
    return [(model_name,) for model_name in TEST_CONFIG_MODELS], TEST_CONFIG_MODELS


STANDARD_MODEL_GROUPS, STANDARD_MODEL_GROUP_IDS = _generate_standard_model_groups()


# === TEST 1: PERFORMANCE SWEEP (skipped on CI) ===
# Causal / balanced-zigzag coverage for the logical_n tensor transport, where the ring-work masks
# additionally carry the causal skip rule. models/tt_dit covers the non-causal shapes.
@pytest.mark.parametrize(
    "is_causal, is_balanced", [(True, False), (True, True), (False, False)], ids=["causal", "balanced", "noncausal"]
)
def test_ring_joint_attention_logical_tensor_accuracy(is_causal, is_balanced):
    """logical_n read on-device must clear the same accuracy bar as the host scalar: run_ring_joint_sdpa
    checks the CPU reference, so a mis-derived logical_nt or a missed tail mask shows up as a PCC failure."""
    run_ring_joint_sdpa(
        MESH_CONFIG,
        1,  # b
        8,  # nhq
        8,  # nhk
        256 * MESH_CONFIG.sp_size,  # sq: 256 per device, so half the local seq divides q_chunk_size (balanced case)
        128,  # d_q
        128,  # q_chunk_size
        128,  # k_chunk_size
        ttnn.bfloat16,
        is_causal=is_causal,
        is_balanced=is_balanced,
        logical_as_tensor=True,
    )


# (tile rows per chip, k_chunk_size, pad rows, fp32 accumulation, logical_n as a device tensor, balanced); q_chunk 128.
# In the first six a Q chunk's causal cut ends before the length-boundary tile of its K chunk; the rest are controls.
CAUSAL_PARTIAL_TILE_CASES = [
    (5, 512, 20, False, True, False),
    (5, 512, 20, False, False, False),
    (5, 160, 31, False, True, False),
    (5, 96, 20, False, True, False),
    (9, 512, 1, False, True, False),
    (8, 512, 20, False, True, True),
    (9, 128, 20, False, True, False),
    (5, 512, 40, False, True, False),
    (9, 512, 20, True, True, False),
]
# Per-row relative squared error against the CPU reference: correct rows measure up to 0.01, rows that lost keys 1.0.
CAUSAL_PARTIAL_TILE_ROW_ERROR_BOUND = 0.1


@pytest.mark.timeout(600)
def test_ring_joint_attention_causal_logical_n_inside_tile():
    """Causal attention with logical_n ending inside a tile: every real row ahead of the masked keys must equal the
    run of the same data with no pad rows, and every real row must stay within the per-row error bound of the CPU
    reference without those keys. PCC does not see a few rows."""
    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        heads_per_chip, head_dim, sp = 4, 128, mesh_config.sp_size
        failures = []
        for case in CAUSAL_PARTIAL_TILE_CASES:
            tile_rows, k_chunk_size, pad_rows, fp32_dest_acc_en, logical_as_tensor, is_balanced = case
            sq = tile_rows * 32 * sp
            logical_n = sq - pad_rows
            torch.manual_seed(1234)
            # K = Q: every row attends mostly to itself, so a row that loses its newest keys is far from the reference.
            q, v = (
                torch.randn(1, heads_per_chip * mesh_config.tp_size, sq, head_dim, dtype=torch.bfloat16)
                for _ in range(2)
            )
            # The device takes balanced input in zigzag chunk order, and logical_n masks the tail of the device order.
            order = create_balanced_chunk_order(sp) if is_balanced else list(range(2 * sp))
            masked = reverse_reorder_tensor_chunks((torch.arange(sq) >= logical_n).view(1, 1, sq, 1), order).flatten()
            device_q, device_v = (reorder_tensor_chunks(t, order) for t in (q, v))
            gather_k, gather_v = _h3_dynamic_gather_buffers(
                runtime, mesh_config, head_dim, heads_per_chip=heads_per_chip, capacity_tiles=tile_rows
            )
            outputs = []
            for n in (sq, logical_n):
                tt_q, tt_k, tt_v, n_tensor = _h3_dynamic_device_inputs(runtime, device_q, device_q, device_v, n)
                tt_out = call_sdpa(
                    tt_q,
                    tt_k,
                    tt_v,
                    n_tensor if logical_as_tensor else n,
                    is_causal=True,
                    is_balanced=is_balanced,
                    p_buf_k=gather_k,
                    p_buf_v=gather_v,
                    program_config=ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=runtime.sdpa_compute_grid,
                        q_chunk_size=128,
                        k_chunk_size=k_chunk_size,
                        exp_approx_mode=False,
                    ),
                    compute_kernel_config=ttnn.init_device_compute_kernel_config(
                        runtime.mesh_device.arch(),
                        math_fidelity=ttnn.MathFidelity.HiFi2,
                        math_approx_mode=False,
                        fp32_dest_acc_en=fp32_dest_acc_en,
                    ),
                    ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                    num_links=runtime.num_links,
                    sp_axis=runtime.sp_axis,
                    mesh_device=runtime.mesh_device,
                    topology=runtime.topology,
                    worker_sub_device_id=runtime.worker_sub_device_id,
                    ccl_column=runtime.ccl_column,
                )
                outputs.append(reverse_reorder_tensor_chunks(_h3_dynamic_to_torch(runtime, tt_out), order)[0].float())
            unpadded, padded = outputs
            first_masked = int(masked.nonzero()[0])
            changed = torch.nonzero((padded[:, :first_masked] != unpadded[:, :first_masked]).any(-1).any(0)).flatten()
            real_q, real_v = (t[:, :, ~masked].float() for t in (q, v))
            ref = torch_sdpa_reference(real_q, real_q, real_v, is_causal=True)[0]
            row_error = (((padded[:, ~masked] - ref) ** 2).sum(-1) / (ref**2).sum(-1)).amax(0)
            result = (
                f"tiles={tile_rows} k_chunk={k_chunk_size} pad={pad_rows} fp32={fp32_dest_acc_en} "
                f"tensor={logical_as_tensor} balanced={is_balanced}: {changed.numel()} rows ahead of the masked keys "
                f"differ from the run with no pad rows, first and last "
                f"{changed[[0, -1]].tolist() if changed.numel() else None}; max row error {float(row_error.max()):.5f}"
            )
            logger.info(result)
            if changed.numel() or not row_error.max() < CAUSAL_PARTIAL_TILE_ROW_ERROR_BOUND:
                failures.append(result)
        assert not failures, "\n".join(failures)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize(
    "b,sq,nhq,nhk,nhv,d_q,d_k,d_v,q_chunk_size,k_chunk_size,is_causal,is_balanced,q_dtype,kv_dtype",
    TEST_CONFIGS,
    ids=TEST_CONFIG_IDS,
)
def test_ring_joint_attention_sdpa_sweep_perf_impl(
    b,
    sq,
    nhq,
    nhk,
    nhv,
    d_q,
    d_k,
    d_v,
    q_chunk_size,
    k_chunk_size,
    is_causal,
    is_balanced,
    q_dtype,
    kv_dtype,
):
    """
    Performance sweep test for ring joint attention SDPA.
    Skipped on CI - run locally for performance measurement.
    Supports both WAN and MLA configurations.
    """
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa(
        mesh_config,
        b,
        nhq,
        nhk,
        sq,
        d_q,
        q_chunk_size,
        k_chunk_size,
        q_dtype,
        nhv=nhv,
        d_k=d_k,
        d_v=d_v,
        kv_dtype=kv_dtype,
        is_causal=is_causal,
        is_balanced=is_balanced,
        do_check=False,
    )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize(
    "b,sq,nhq,nhk,d_q,d_k,d_v,q_chunk_size,k_chunk_size,is_balanced,q_dtype,kv_dtype",
    RING_MLA_TEST_CONFIGS,
    ids=RING_MLA_TEST_CONFIG_IDS,
)
def test_ring_mla_sweep_perf_impl(
    b,
    sq,
    nhq,
    nhk,
    d_q,
    d_k,
    d_v,
    q_chunk_size,
    k_chunk_size,
    is_balanced,
    q_dtype,
    kv_dtype,
):
    run_ring_mla_sdpa(
        MESH_CONFIG,
        b,
        nhq,
        nhk,
        sq,
        d_q,
        d_k,
        d_v,
        q_chunk_size,
        k_chunk_size,
        q_dtype,
        kv_dtype,
        is_balanced=is_balanced,
        do_check=False,
    )


# === TEST 2: ACCURACY VERIFICATION ===
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
@pytest.mark.parametrize("model_name", TEST_CONFIG_MODELS)
def test_ring_joint_attention_sdpa_accuracy(model_name, fp32_dest_acc_en):
    """
    Accuracy verification for every q/k chunk-size config in a model.

    ACCURACY METRICS:
    - PCC (Pearson Correlation Coefficient): Measures linear correlation
    - RMSE (Root Mean Square Error): Measures absolute error magnitude

    THRESHOLD RATIONALE:
    - PCC = 0.994 (bf16), 0.997 (fp32 dest): fp32 CBs preserve softmax denominator
      and QK precision through the ring loop, so the fp32 branch must clear a
      strictly tighter floor to catch regressions that silently drop back to bf16.
    """
    mesh_config = MESH_CONFIG
    model = MODEL_CONFIGS[model_name]

    qk_configs = get_model_qk_configs(model, fp32_dest_acc_en=fp32_dest_acc_en)
    if fp32_dest_acc_en and not qk_configs:
        pytest.skip(f"{model_name}: no q/k combo fits BH L1 static CB budget with fp32 dest")

    pcc_threshold = DEFAULT_PCC_THRESHOLD_FP32 if fp32_dest_acc_en else DEFAULT_PCC_THRESHOLD
    rmse_threshold = DEFAULT_RMSE_THRESHOLD
    run_ring_joint_sdpa_model_configs(
        mesh_config,
        model,
        qk_configs,
        pcc_threshold=pcc_threshold,
        rmse_threshold=rmse_threshold,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


@pytest.mark.parametrize("model_name", ["wan2_2_1xGLX"])
def test_ring_joint_attention_sdpa_streaming_fp32_dest_accuracy(model_name):
    """streaming_fp32_dest at the fp32-dest thresholds."""
    model = MODEL_CONFIGS[model_name]
    qk_configs = get_model_qk_configs(model, fp32_dest_acc_en=True)
    assert qk_configs, f"{model.name}: no q/k config fits with fp32 dest"
    # The output depends on k_chunk_size only: one q chunk per k chunk is enough
    q_chunk = min(q for q, _ in qk_configs)
    run_ring_joint_sdpa_model_configs(
        MESH_CONFIG,
        model,
        [(q, k) for q, k in qk_configs if q == q_chunk],
        pcc_threshold=DEFAULT_PCC_THRESHOLD_FP32,
        rmse_threshold=DEFAULT_RMSE_THRESHOLD,
        fp32_dest_acc_en=True,
        streaming_fp32_dest=True,
    )


@pytest.mark.parametrize("model_name", ["wan2_2_1xGLX"])
def test_ring_joint_attention_sdpa_streaming_fp32_dest_determinism(model_name):
    """Two calls on the streaming fp32-dest path give identical bytes."""
    model = MODEL_CONFIGS[model_name]
    run_ring_joint_sdpa_model_configs(
        MESH_CONFIG,
        model,
        get_model_qk_configs(model, fp32_dest_acc_en=True)[:1],
        num_iterations=2,
        fp32_dest_acc_en=True,
        streaming_fp32_dest=True,
    )


def _wan_ring_joint_sdpa_runner(runtime, mesh_config, model):
    """wan2_2 inputs on the runtime's mesh; returns run(inputs=(Q, K, V), **program_config_kwargs) -> output, the
    reference and (Q, K, V). Every call's inputs and output land on new addresses (earlier calls' tensors stay
    allocated, and run asserts it), so a repeated call is a program-cache hit with moved buffers."""
    assert not model.is_causal and not model.is_balanced
    mesh_device = runtime.mesh_device
    nhq, nhk, nhv = scaled_model_heads_for_mesh(model, mesh_config)
    sq = model.seq_len * mesh_config.sp_size
    q_chunk_size, k_chunk_size = get_model_qk_configs(model)[0]
    full_grid = mesh_device.compute_with_storage_grid_size()
    grid = (full_grid.x, full_grid.y - 1)
    torch.manual_seed(1234)
    Q = torch.randn(BATCH_SIZE, nhq, sq, model.d_q)
    K = torch.randn(BATCH_SIZE, nhk, sq, model.d_k)
    V = torch.randn(BATCH_SIZE, nhv, sq, model.d_v)

    dims = [None, None]
    dims[runtime.sp_axis] = 2
    gathered_dims = [None, None]
    if mesh_config.tp_size > 1:
        dims[runtime.tp_axis] = 1
        gathered_dims[runtime.tp_axis] = 1

    def to_device(t, dtype, shard_dims):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        )

    p_buf_k = to_device(torch.zeros_like(K), model.kv_dtype, gathered_dims)
    p_buf_v = to_device(torch.zeros_like(V), model.kv_dtype, gathered_dims)
    fence_persistent_buffers(mesh_device)
    composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(*[-1 if d is None else d for d in dims]))

    live = []

    def run(inputs=(Q, K, V), **config):
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
            **config,
        )
        tt_inputs = [
            to_device(t, dtype, dims) for t, dtype in zip(inputs, (model.q_dtype, model.kv_dtype, model.kv_dtype))
        ]
        earlier = {t.buffer_address() for t in live}
        assert not earlier & {t.buffer_address() for t in tt_inputs}, "an input landed on an earlier call's address"
        live.extend(tt_inputs)
        tt_out = call_sdpa(
            *tt_inputs,
            sq,
            is_causal=False,
            is_balanced=False,
            p_buf_k=p_buf_k,
            p_buf_v=p_buf_v,
            program_config=program_config,
            compute_kernel_config=runtime.compute_kernel_config,
            ccl_semaphore_handles=runtime.ccl_semaphore_handles,
            num_links=runtime.num_links,
            sp_axis=runtime.sp_axis,
            mesh_device=mesh_device,
            topology=runtime.topology,
            worker_sub_device_id=runtime.worker_sub_device_id,
            ccl_column=None,
            ccl_core_grid_offset=(0, grid[1]),
        )
        assert tt_out.buffer_address() not in earlier, "the output landed on an earlier call's address"
        live.append(tt_out)
        return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, :sq, :]

    return run, torch_sdpa_reference(Q, K, V, is_causal=False), (Q, K, V)


@pytest.mark.parametrize("model_name", ["wan2_2_1xGLX"])
def test_ring_joint_attention_sdpa_streaming_fp32_dest_takes_streaming_path(model_name):
    """With fp32 dest, streaming_fp32_dest changes the compute path: same inputs, different bytes (the streaming path
    packs a bf16 score block), both at the fp32-dest thresholds."""
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, fp32_dest_acc_en=True)
    try:
        run, reference, _ = _wan_ring_joint_sdpa_runner(runtime, MESH_CONFIG, MODEL_CONFIGS[model_name])
        legacy = run()
        streaming = run(streaming_fp32_dest=True)
        assert_pcc_rmse(reference, legacy, DEFAULT_PCC_THRESHOLD_FP32, DEFAULT_RMSE_THRESHOLD, "legacy fp32 dest")
        assert_pcc_rmse(reference, streaming, DEFAULT_PCC_THRESHOLD_FP32, DEFAULT_RMSE_THRESHOLD, "streaming_fp32_dest")
        assert not torch.equal(legacy, streaming), "streaming_fp32_dest gave the legacy path's bytes"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_attention_sdpa_ccl_row_cores(expect_error):
    """ccl_row_sdpa_start_x also runs SDPA on the CCL row's cores that the all-gather leaves free. Only the core each
    (head, Q chunk) unit runs on changes, so the output equals the rectangle's byte for byte. A program-cache hit with
    new inputs at new addresses matches their own reference: buffers move on a hit, the CCL row's cores included. A
    start column inside the all-gather's cores is refused."""
    model = MODEL_CONFIGS["wan2_2_1xGLX"]
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        run, reference, inputs = _wan_ring_joint_sdpa_runner(runtime, MESH_CONFIG, model)
        all_gather_cores = 2 * runtime.num_links
        rectangle = run()
        assert_pcc_rmse(reference, rectangle, DEFAULT_PCC_THRESHOLD, DEFAULT_RMSE_THRESHOLD, "rectangle")
        entries = runtime.mesh_device.num_program_cache_entries()
        with_ccl_row = run(ccl_row_sdpa_start_x=all_gather_cores)
        assert runtime.mesh_device.num_program_cache_entries() == entries + 1, "the CCL row did not get its own program"
        assert torch.equal(rectangle, with_ccl_row), "the CCL row's cores changed the output"
        new_inputs = tuple(torch.randn_like(t) for t in inputs)
        new_reference = torch_sdpa_reference(*new_inputs, is_causal=False)
        hit = run(new_inputs, ccl_row_sdpa_start_x=all_gather_cores)
        assert runtime.mesh_device.num_program_cache_entries() == entries + 1, "the CCL-row call missed the cache"
        assert_pcc_rmse(new_reference, hit, DEFAULT_PCC_THRESHOLD, DEFAULT_RMSE_THRESHOLD, "CCL-row hit, new inputs")
        assert torch.equal(run(new_inputs), hit), "the CCL-row cache hit differs from the rectangle on its inputs"
        with expect_error(RuntimeError, "overlap the all-gather cores"):
            run(ccl_row_sdpa_start_x=all_gather_cores - 1)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_attention_sdpa_concat_heads_and_v_in_row():
    """output_concat_heads writes the heads side by side, [B, 1, N, NH * DH]: byte for byte what nlp_concat_heads makes
    of the default [B, NH, N, DH] output. v_heads_in_row reads V (and its gathered buffer) as [B, 1, N, NH * DH], the
    QKV projection's layout: the output equals the default byte for byte."""
    mesh_config = MESH_CONFIG
    model = MODEL_CONFIGS["wan2_2_1xGLX"]
    assert not model.is_causal and not model.is_balanced
    nhq, nhk, nhv = scaled_model_heads_for_mesh(model, mesh_config)
    sq = model.seq_len * mesh_config.sp_size
    q_chunk_size, k_chunk_size = get_model_qk_configs(model)[0]
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh_device = runtime.mesh_device
        torch.manual_seed(1234)
        Q = torch.randn(BATCH_SIZE, nhq, sq, model.d_q)
        K = torch.randn(BATCH_SIZE, nhk, sq, model.d_k)
        V = torch.randn(BATCH_SIZE, nhv, sq, model.d_v)

        def mesh_dims(seq_dim, heads_dim):  # SP shards the sequence, TP the heads (dim 1, or dim 3 side by side)
            dims = [None, None]
            dims[runtime.sp_axis] = seq_dim
            if mesh_config.tp_size > 1:
                dims[runtime.tp_axis] = heads_dim
            return dims

        def to_device(t, dtype, shard_dims):
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
            )

        tt_q = to_device(Q, model.q_dtype, mesh_dims(2, 1))
        tt_k = to_device(K, model.kv_dtype, mesh_dims(2, 1))
        tt_v = to_device(V, model.kv_dtype, mesh_dims(2, 1))
        p_buf_k = to_device(torch.zeros_like(K), model.kv_dtype, mesh_dims(None, 1))
        p_buf_v = to_device(torch.zeros_like(V), model.kv_dtype, mesh_dims(None, 1))
        fence_persistent_buffers(mesh_device)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
        )

        def run(out_heads_dim, v=tt_v, buf_v=p_buf_v, **kwargs):
            tt_out = call_sdpa(
                tt_q,
                tt_k,
                v,
                sq,
                is_causal=False,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=buf_v,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
                **kwargs,
            )
            dims = mesh_dims(2, out_heads_dim)
            composer = ttnn.create_mesh_composer(
                mesh_device, ttnn.MeshComposerConfig(*[-1 if d is None else d for d in dims])
            )
            return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, :sq, :]

        default = run(1)
        side_by_side = default.permute(0, 2, 1, 3).reshape(BATCH_SIZE, 1, sq, nhq * model.d_v)
        assert torch.equal(run(3, output_concat_heads=True), side_by_side), "output_concat_heads changed the output"
        assert nhq == nhk == nhv, "v_heads_in_row is MHA only"
        v_row = V.permute(0, 2, 1, 3).reshape(BATCH_SIZE, 1, sq, nhv * model.d_v)
        tt_v_row = to_device(v_row, model.kv_dtype, mesh_dims(2, 3))
        p_buf_v_row = to_device(torch.zeros_like(v_row), model.kv_dtype, mesh_dims(None, 3))
        fence_persistent_buffers(mesh_device)
        in_row = run(1, v=tt_v_row, buf_v=p_buf_v_row, v_heads_in_row=True)
        assert torch.equal(in_row, default), "v_heads_in_row changed the output"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


# One case per refusal of output_concat_heads, v_heads_in_row, streaming_fp32_dest and ccl_row_sdpa_start_x: (changes
# to a valid non-causal MHA call, text of that refusal). "v": "row" passes V and its gathered buffer as
# [B, 1, N, NH * DH], "row_v_only" only V. "x0": the CCL-row start column, "grid" for one past the SDPA grid,
# "overlap" for the last all-gather core; "full_height": the SDPA grid takes every core row; "sub_device_skips_last_row":
# the worker sub-device leaves out the CCL row. "heads": local heads (one
# MHA head takes the shared-K chain). "d": the head dim, "chunked": Q half as long as K (chunked prefill),
# "metadata": pass slot_id and kv_actual_isl_tensor, "sink": an attention sink (its own checks pass: fp32 dest off),
# "bf8_kv": K, V and their buffers in bf8. The latent-V and missing-V refusals are C++-only (no Python call reaches them):
# RingJointSdpaCclRowTest covers them. kv_valid_end_tensor never reaches these checks: without the metadata path
# validate_metadata_tensors refuses it first.
OPT_IN_REFUSALS = {
    "concat_joint": ({"output_concat_heads": True, "joint": True}, "output_concat_heads: no joint inputs"),
    "concat_sliding": (
        {"output_concat_heads": True, "sliding_window_size": 128},
        "output_concat_heads: self-attention only, not with the sliding-window",
    ),
    "concat_cross": ({"output_concat_heads": True, "is_cross": True}, "output_concat_heads: self-attention only"),
    "concat_kv_actual_isl": (
        {"output_concat_heads": True, "kv_actual_isl": 256},
        "output_concat_heads: self-attention only",
    ),
    "concat_chunked": ({"output_concat_heads": True, "chunked": True}, "output_concat_heads: self-attention only"),
    "concat_kv_cache_batch_idx": (
        {"output_concat_heads": True, "kv_cache_batch_idx": 0},
        "output_concat_heads: self-attention only",
    ),
    "concat_causal": ({"output_concat_heads": True, "is_causal": True}, "output_concat_heads: non-causal, unbalanced"),
    "concat_gqa": ({"output_concat_heads": True, "gqa": True}, "output_concat_heads: non-causal, unbalanced"),
    "concat_sink": ({"output_concat_heads": True, "sink": True}, "output_concat_heads: self-attention only"),
    "concat_head_dim_80": (
        {"output_concat_heads": True, "d": 80},
        "output_concat_heads: the V head dim must be a multiple",
    ),
    "in_row_joint": ({"v_heads_in_row": True, "v": "row", "joint": True}, "v_heads_in_row: no joint inputs"),
    "in_row_sliding": (
        {"v_heads_in_row": True, "v": "row", "sliding_window_size": 128},
        "v_heads_in_row: self-attention only, not with the sliding-window",
    ),
    "in_row_cross": ({"v_heads_in_row": True, "v": "row", "is_cross": True}, "v_heads_in_row: self-attention only"),
    "in_row_chunked": ({"v_heads_in_row": True, "v": "row", "chunked": True}, "v_heads_in_row: self-attention only"),
    "in_row_kv_actual_isl": (
        {"v_heads_in_row": True, "v": "row", "kv_actual_isl": 256},
        "v_heads_in_row: self-attention only",
    ),
    "in_row_metadata": ({"v_heads_in_row": True, "v": "row", "metadata": True}, "v_heads_in_row: self-attention only"),
    "in_row_causal": (
        {"v_heads_in_row": True, "v": "row", "is_causal": True},
        "v_heads_in_row: non-causal, unbalanced",
    ),
    "in_row_balanced": (
        {"v_heads_in_row": True, "v": "row", "is_balanced": True},
        "v_heads_in_row: non-causal, unbalanced",
    ),
    "in_row_sink": ({"v_heads_in_row": True, "v": "row", "sink": True}, "v_heads_in_row: self-attention only"),
    "in_row_head_dim_80": (
        {"v_heads_in_row": True, "v": "row", "d": 80},
        "v_heads_in_row: the head dim must be a multiple",
    ),
    "in_row_head_major_v": ({"v_heads_in_row": True}, "v_heads_in_row: V must be [B, 1, N, NH * DH]"),
    "in_row_gqa": ({"v_heads_in_row": True, "v": "row", "gqa": True}, "v_heads_in_row: V must be [B, 1, N, NH * DH]"),
    "in_row_head_major_buffer": ({"v_heads_in_row": True, "v": "row_v_only"}, "the gathered V buffer must have V's"),
    "in_row_dynamic_local_n": (
        {"v_heads_in_row": True, "v": "row", "dynamic_local_n": True},
        "dynamic_local_n is not supported with v_heads_in_row",
    ),
    "streaming_bf16_dest": ({"streaming_fp32_dest": True}, "streaming_fp32_dest requires fp32_dest_acc_en=true"),
    "streaming_k_splits": (
        {"fp32": True, "streaming_fp32_dest": True, "k_splits": 2},
        "streaming_fp32_dest is not supported with k_splits > 1",
    ),
    "streaming_causal": (
        {"fp32": True, "streaming_fp32_dest": True, "is_causal": True},
        "streaming_fp32_dest supports non-causal, unbalanced attention only",
    ),
    "streaming_balanced": (
        {"fp32": True, "streaming_fp32_dest": True, "is_balanced": True},
        "streaming_fp32_dest supports non-causal, unbalanced attention only",
    ),
    "streaming_gqa": (
        {"fp32": True, "streaming_fp32_dest": True, "gqa": True},
        "streaming_fp32_dest supports MHA with its own V only",
    ),
    "streaming_joint": (
        {"fp32": True, "streaming_fp32_dest": True, "joint": True},
        "streaming_fp32_dest does not support joint tensors",
    ),
    "streaming_cross": (
        {"fp32": True, "streaming_fp32_dest": True, "is_cross": True},
        "streaming_fp32_dest does not support cross attention, sliding windows",
    ),
    "streaming_sliding": (
        {"fp32": True, "streaming_fp32_dest": True, "sliding_window_size": 128},
        "streaming_fp32_dest does not support cross attention, sliding windows",
    ),
    "streaming_kv_actual_isl": (
        {"fp32": True, "streaming_fp32_dest": True, "kv_actual_isl": 256},
        "streaming_fp32_dest does not support cross attention, sliding windows",
    ),
    "streaming_chunked": (
        {"fp32": True, "streaming_fp32_dest": True, "chunked": True},
        "streaming_fp32_dest does not support cross attention, sliding windows",
    ),
    "streaming_bf8_kv": (
        {"fp32": True, "streaming_fp32_dest": True, "bf8_kv": True},
        "streaming_fp32_dest does not support cross attention, sliding windows",
    ),
    "streaming_dynamic_local_n": (
        {"fp32": True, "streaming_fp32_dest": True, "dynamic_local_n": True},
        "streaming_fp32_dest does not support dynamic_local_n",
    ),
    "streaming_matmul_fidelity": (
        {"fp32": True, "streaming_fp32_dest": True, "matmul_math_fidelity": ttnn.MathFidelity.LoFi},
        "streaming_fp32_dest does not support matmul_math_fidelity",
    ),
    "ccl_row_column_major": ({"x0": 4, "column_major": True}, "needs the all-gather on the row right below"),
    "ccl_row_start_past_grid": ({"x0": "grid"}, "needs a start column < grid.x"),
    "ccl_row_overlap": ({"x0": "overlap"}, "overlap the all-gather cores"),
    "ccl_row_gqa": ({"x0": 4, "gqa": True}, "ccl_row_sdpa_start_x supports neither K split"),
    "ccl_row_k_splits": ({"x0": 4, "k_splits": 2}, "ccl_row_sdpa_start_x supports neither K split"),
    "ccl_row_full_height": ({"x0": 4, "full_height": True}, "are not all worker cores of the op's sub-device"),
    "ccl_row_outside_sub_device": (
        {"x0": 4, "sub_device_skips_last_row": True},
        "are not all worker cores of the op's sub-device",
    ),
    "ccl_row_shared_k": ({"x0": 4, "heads": 1}, "ccl_row_sdpa_start_x supports neither K split"),
    "ccl_row_sliding": ({"x0": 4, "sliding_window_size": 128}, "ccl_row_sdpa_start_x supports neither K split"),
    "ccl_row_dynamic_local_n": (
        {"x0": 4, "dynamic_local_n": True},
        "ccl_row_sdpa_start_x does not support dynamic_local_n, cross attention, the KV-cache paths",
    ),
    "ccl_row_kv_actual_isl": (
        {"x0": 4, "kv_actual_isl": 256},
        "ccl_row_sdpa_start_x does not support dynamic_local_n, cross attention, the KV-cache paths",
    ),
    "ccl_row_cross": (
        {"x0": 4, "is_cross": True},
        "ccl_row_sdpa_start_x does not support dynamic_local_n, cross attention, the KV-cache paths",
    ),
    "ccl_row_chunked": (
        {"x0": 4, "chunked": True},
        "ccl_row_sdpa_start_x does not support dynamic_local_n, cross attention, the KV-cache paths",
    ),
    "ccl_row_causal": ({"x0": 4, "is_causal": True}, "ccl_row_sdpa_start_x supports non-causal, unbalanced attention"),
    "ccl_row_balanced": (
        {"x0": 4, "is_balanced": True},
        "ccl_row_sdpa_start_x supports non-causal, unbalanced attention",
    ),
    "ccl_row_joint": ({"x0": 4, "joint": True}, "ccl_row_sdpa_start_x supports non-causal, unbalanced attention"),
}


@pytest.fixture(scope="class")
def refusal_runtime(request):
    """One runtime per (fp32_dest_acc_en, sub_device_skips_last_row) pair (request.param) for the refusal cases, which run
    no kernels: pytest groups the cases by it and closes one before opening the next, so no mesh outlives the class."""
    fp32_dest_acc_en, sub_device_skips_last_row = request.param
    runtime = open_ring_joint_sdpa_runtime(
        MESH_CONFIG, fp32_dest_acc_en=fp32_dest_acc_en, sub_device_skips_last_row=sub_device_skips_last_row
    )
    yield runtime
    close_ring_joint_sdpa_runtime(runtime)


class TestRingJointSdpaOptInRefusals:
    @pytest.mark.parametrize(
        "refusal_runtime, case",
        [
            ((change.get("fp32", False), change.get("sub_device_skips_last_row", False)), case)
            for case, (change, _) in OPT_IN_REFUSALS.items()
        ],
        indirect=["refusal_runtime"],
        ids=list(OPT_IN_REFUSALS),
    )
    def test_ring_joint_attention_sdpa_opt_in_refusals(self, expect_error, refusal_runtime, case):
        """Each refusal of the four opt-ins fires on its own input, matched by its own text."""
        change, message = OPT_IN_REFUSALS[case]
        mesh_config = MESH_CONFIG
        runtime = refusal_runtime
        mesh_device = runtime.mesh_device
        local_heads, d = change.get("heads", 2), change.get("d", 128)
        sq = 256 * mesh_config.sp_size
        nhq = local_heads * mesh_config.tp_size
        nhkv = nhq // 2 if change.get("gqa") else nhq

        def to_device(t, seq_dim, heads_dim, mapper=None, dtype=ttnn.bfloat16):
            dims = [None, None]
            dims[runtime.sp_axis] = seq_dim
            if mesh_config.tp_size > 1:
                dims[runtime.tp_axis] = heads_dim
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=mapper
                or ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        tt_q = to_device(fa_rand(BATCH_SIZE, nhq, sq // 2 if change.get("chunked") else sq, d), 2, 1)
        kv_dtype = ttnn.bfloat8_b if change.get("bf8_kv") else ttnn.bfloat16
        tt_k = to_device(fa_rand(BATCH_SIZE, nhkv, sq, d), 2, 1, dtype=kv_dtype)
        p_buf_k = to_device(torch.zeros(BATCH_SIZE, nhkv, sq, d), None, 1, dtype=kv_dtype)
        v = fa_rand(BATCH_SIZE, nhkv, sq, d)
        v_row = v.permute(0, 2, 1, 3).reshape(BATCH_SIZE, 1, sq, nhkv * d)
        layout = change.get("v")
        tt_v = to_device(v_row, 2, 3, dtype=kv_dtype) if layout else to_device(v, 2, 1, dtype=kv_dtype)
        p_buf_v = (
            to_device(torch.zeros_like(v_row), None, 3, dtype=kv_dtype)
            if layout == "row"
            else to_device(torch.zeros_like(v), None, 1, dtype=kv_dtype)
        )
        sink = to_device(torch.zeros(1, nhq, 1, 1), None, 1) if change.get("sink") else None
        joint = [None] * 3
        if change.get("joint"):
            replicate = ttnn.ReplicateTensorToMesh(mesh_device)
            joint = [to_device(fa_rand(BATCH_SIZE, nh, 32, d), None, None, replicate) for nh in (nhq, nhkv, nhkv)]
        logical_n = sq
        if change.get("dynamic_local_n"):
            logical_n = ttnn.from_torch(
                torch.tensor([sq], dtype=torch.int64).reshape(1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
        slot_id = kv_actual_isl_tensor = None
        if change.get("metadata"):
            slot_id, kv_actual_isl_tensor = (_make_ring_mla_scalar_tensor(mesh_device, value) for value in (0, sq))
        x0 = change.get("x0")
        grid, ccl_offset, column_major = runtime.sdpa_compute_grid, (runtime.ccl_column, 0), True
        if x0 is not None and not change.get("column_major"):
            full = mesh_device.compute_with_storage_grid_size()
            grid, column_major = (full.x, full.y if change.get("full_height") else full.y - 1), False
            ccl_offset = (0, grid[1])
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
            k_splits=change.get("k_splits", 1),
            matmul_math_fidelity=change.get("matmul_math_fidelity"),
            streaming_fp32_dest=change.get("streaming_fp32_dest", False),
            ccl_row_sdpa_start_x={"grid": grid[0], "overlap": 2 * runtime.num_links - 1}.get(x0, x0),
        )
        with expect_error(RuntimeError, re.escape(message)):
            ttnn.transformer.ring_joint_scaled_dot_product_attention(
                tt_q,
                tt_k,
                tt_v,
                *joint,
                persistent_output_buffer_k=p_buf_k,
                persistent_output_buffer_v=p_buf_v,
                joint_strategy="rear",
                logical_n=logical_n,
                is_causal=change.get("is_causal", False),
                is_balanced=change.get("is_balanced", False),
                is_cross=change.get("is_cross", False),
                kv_actual_isl=change.get("kv_actual_isl"),
                kv_cache_batch_idx=change.get("kv_cache_batch_idx"),
                slot_id=slot_id,
                kv_actual_isl_tensor=kv_actual_isl_tensor,
                sliding_window_size=change.get("sliding_window_size"),
                attention_sink=sink,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=ccl_offset,
                use_column_major_ccl=column_major,
                dynamic_local_n=change.get("dynamic_local_n", False),
                output_concat_heads=change.get("output_concat_heads", False),
                v_heads_in_row=change.get("v_heads_in_row", False),
            )


def test_ring_joint_attention_sdpa_served_flux3_klein_config():
    """The ring call FLUX 3 Klein serves: fp32 dest with streaming_fp32_dest, ccl_row_sdpa_start_x, V in row, the
    concat-heads output, approximate exp, q 224 / k 512 with more Q chunks than cores, and logical_n as a device tensor
    ending inside the last device's rows. Checked against an fp64 reference on sampled query rows."""
    mesh_config = MESH_CONFIG
    runtime = open_ring_joint_sdpa_runtime(mesh_config, fp32_dest_acc_en=True)
    try:
        mesh_device = runtime.mesh_device
        nh, d, pad = 6 * mesh_config.tp_size, 128, 704
        sq = 4480 * mesh_config.sp_size
        logical_n = sq - pad
        torch.manual_seed(1234)
        Q, K, V = (torch.randn(BATCH_SIZE, nh, sq, d) for _ in range(3))
        v_row = V.permute(0, 2, 1, 3).reshape(BATCH_SIZE, 1, sq, nh * d)

        def mesh_dims(seq_dim, heads_dim):
            dims = [None, None]
            dims[runtime.sp_axis] = seq_dim
            if mesh_config.tp_size > 1:
                dims[runtime.tp_axis] = heads_dim
            return dims

        def to_device(t, seq_dim, heads_dim):
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_dims(seq_dim, heads_dim)
                ),
            )

        tt_q, tt_k = to_device(Q, 2, 1), to_device(K, 2, 1)
        tt_v = to_device(v_row, 2, 3)
        p_buf_k = to_device(torch.zeros_like(K), None, 1)
        p_buf_v = to_device(torch.zeros_like(v_row), None, 3)
        fence_persistent_buffers(mesh_device)
        logical_n_tensor = ttnn.from_torch(
            torch.tensor([logical_n], dtype=torch.int64).reshape(1, 1, 1, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        full = mesh_device.compute_with_storage_grid_size()
        grid = (full.x, full.y - 1)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=224,
            k_chunk_size=512,
            exp_approx_mode=True,
            min_blocked_pack_tiles=2,
            streaming_fp32_dest=True,
            ccl_row_sdpa_start_x=2 * runtime.num_links,
        )
        tt_out = call_sdpa(
            tt_q,
            tt_k,
            tt_v,
            logical_n_tensor,
            is_causal=False,
            is_balanced=False,
            p_buf_k=p_buf_k,
            p_buf_v=p_buf_v,
            program_config=program_config,
            compute_kernel_config=runtime.compute_kernel_config,
            ccl_semaphore_handles=runtime.ccl_semaphore_handles,
            num_links=runtime.num_links,
            sp_axis=runtime.sp_axis,
            mesh_device=mesh_device,
            topology=runtime.topology,
            worker_sub_device_id=runtime.worker_sub_device_id,
            ccl_column=None,
            ccl_core_grid_offset=(0, grid[1]),
            output_concat_heads=True,
            v_heads_in_row=True,
        )
        composer = ttnn.create_mesh_composer(
            mesh_device, ttnn.MeshComposerConfig(*[-1 if dim is None else dim for dim in mesh_dims(2, 3)])
        )
        out = ttnn.to_torch(tt_out, mesh_composer=composer)
        rows = torch.linspace(0, logical_n - 1, 64).long()
        got = out[0, 0, rows].reshape(len(rows), nh, d).permute(1, 0, 2).double()
        scores = torch.einsum("hrd,hkd->hrk", Q[0][:, rows].double(), K[0][:, :logical_n].double()) / d**0.5
        expected = torch.einsum("hrk,hkd->hrd", torch.softmax(scores, dim=-1), V[0][:, :logical_n].double())
        assert_pcc_rmse(expected, got, DEFAULT_PCC_THRESHOLD_FP32, DEFAULT_RMSE_THRESHOLD, "served FLUX 3 Klein config")
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "b,sq,nhq,nhk,d_q,d_k,d_v,q_chunk_size,k_chunk_size,is_balanced,q_dtype,kv_dtype",
    RING_MLA_TEST_CONFIGS,
    ids=RING_MLA_TEST_CONFIG_IDS,
)
def test_ring_mla_accuracy(
    b,
    sq,
    nhq,
    nhk,
    d_q,
    d_k,
    d_v,
    q_chunk_size,
    k_chunk_size,
    is_balanced,
    q_dtype,
    kv_dtype,
):
    run_ring_mla_sdpa(
        MESH_CONFIG,
        b,
        nhq,
        nhk,
        sq,
        d_q,
        d_k,
        d_v,
        q_chunk_size,
        k_chunk_size,
        q_dtype,
        kv_dtype,
        is_balanced=is_balanced,
    )


# === TEST 3: DETERMINISM VERIFICATION ===
@pytest.mark.parametrize(
    "model_names",
    STANDARD_MODEL_GROUPS,
    ids=STANDARD_MODEL_GROUP_IDS,
)
def test_ring_joint_attention_sdpa_determinism(model_names):
    """
    Test determinism for every q/k chunk-size config in a model.
    """
    mesh_config = MESH_CONFIG
    num_iterations = 10

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        for model_name in model_names:
            model = MODEL_CONFIGS[model_name]
            run_ring_joint_sdpa_model_configs(
                mesh_config,
                model,
                get_model_qk_configs(model),
                num_iterations=num_iterations,
                runtime=runtime,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "b,sq,nhq,nhk,d_q,d_k,d_v,q_chunk_size,k_chunk_size,is_balanced,q_dtype,kv_dtype",
    RING_MLA_TEST_CONFIGS,
    ids=RING_MLA_TEST_CONFIG_IDS,
)
def test_ring_mla_determinism(
    b,
    sq,
    nhq,
    nhk,
    d_q,
    d_k,
    d_v,
    q_chunk_size,
    k_chunk_size,
    is_balanced,
    q_dtype,
    kv_dtype,
):
    run_ring_mla_sdpa(
        MESH_CONFIG,
        b,
        nhq,
        nhk,
        sq,
        d_q,
        d_k,
        d_v,
        q_chunk_size,
        k_chunk_size,
        q_dtype,
        kv_dtype,
        is_balanced=is_balanced,
        do_check=False,
        num_iterations=10,
    )


# === TEST 4: PERFORMANCE TABLE GENERATOR (skipped on CI) ===
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("model_name", PERF_TEST_CONFIG_MODELS)
def test_ring_joint_attention_create_perf_table(model_name):
    """
    Sweep chunk sizes for ring joint attention SDPA and print a performance table.
    Skipped on CI - run locally with tracy profiler.
    """
    from tracy.process_model_log import run_device_profiler

    mesh_config = MESH_CONFIG
    model_configs = RING_JOINT_PERF_MODEL_CONFIGS

    ring_size = mesh_config.sp_size

    if ring_size < 2:
        pytest.skip(f"Ring joint attention requires at least 2 devices, got {ring_size}")

    # Generate test configs for this model
    test_configs, test_config_ids = generate_test_configs(mesh_config, model_configs)
    sweep_configs = [
        (config, config_id)
        for config, config_id in zip(test_configs, test_config_ids)
        if config_id.startswith(model_name)
    ]

    # Use hardware config values (cannot query device due to TLB conflicts with subprocess tests)
    full_grid_rows = mesh_config.grid_rows
    total_compute_cores = mesh_config.sdpa_cores
    total_cores = mesh_config.total_cores

    ccl_cores = full_grid_rows  # Full column height for CCL

    subdir = "ttnn_ring_joint_sdpa_performance"
    perf_results = []

    for config, config_id in sweep_configs:
        float_cols = ["CORE COUNT", "DEVICE KERNEL DURATION [ns]", "PM FPU UTIL (%)"]
        cols = ["ATTRIBUTES"]

        command = (
            f"pytest tests/nightly/blackhole/sdpa/"
            f"test_ring_joint_sdpa.py::"
            f"test_ring_joint_attention_sdpa_sweep_perf_impl"
            f"[{config_id}]"
        )

        (
            b,
            sq,
            nhq,
            nhk,
            nhv,
            d_q,
            d_k,
            d_v,
            q_chunk_size,
            k_chunk_size,
            is_causal,
            is_balanced,
            q_dtype,
            kv_dtype,
        ) = config

        # Config now contains global (TP/SP-scaled) values
        # Convert to local (per-device) values for performance calculations
        s = sq  # sq is already global sequence length
        local_seq_len = sq // ring_size
        local_nhq = nhq // mesh_config.tp_size

        try:
            run_device_profiler(command, subdir, device_analysis_types=["device_kernel_duration"])
            r = post_process_ops_log(
                subdir,
                float_columns=float_cols,
                columns=cols,
                op_name="RingJointSDPADeviceOperation",
                sum_vals=False,
                has_signposts=False,
            )

            measured_core_count = int(r["CORE COUNT"][0]) if len(r["CORE COUNT"]) > 0 else 0
            duration_ns = (
                int(r["DEVICE KERNEL DURATION [ns]"].max()) if len(r["DEVICE KERNEL DURATION [ns]"]) > 0 else 0
            )
            fpu_util_col = r.get("PM FPU UTIL (%)", [])
            fpu_util_min = float(fpu_util_col.min()) if len(fpu_util_col) > 0 else 0.0
            fpu_util_max = float(fpu_util_col.max()) if len(fpu_util_col) > 0 else 0.0

            B = b
            local_q_num_chunks = math.ceil(local_seq_len / q_chunk_size)
            local_k_num_chunks = math.ceil(local_seq_len / k_chunk_size)
            # Each ring step iterates over the device's local K shard (padded up to k_chunk_size),
            # so total K chunks traversed is ring_size * local_k_num_chunks — not ceil(s / k_chunk_size),
            # which would amortize per-device padding globally.
            k_num_chunks = ring_size * local_k_num_chunks

            total_work_items = B * local_nhq * local_q_num_chunks
            q_per_core = (
                math.ceil(total_work_items / total_compute_cores) if total_compute_cores > 0 else total_work_items
            )
            iters_per_core = q_per_core * k_num_chunks

            # Padding waste
            local_q_padded = local_q_num_chunks * q_chunk_size
            global_q_padded = local_q_padded * ring_size
            local_k_padded = local_k_num_chunks * k_chunk_size
            global_k_padded = local_k_padded * ring_size
            actual_work = s * s
            padded_work = global_q_padded * global_k_padded
            total_waste_pct = ((padded_work - actual_work) / padded_work) * 100 if padded_work > 0 else 0

            # Slot waste: leftover capacity after distributing (b, h, q) work items flatly across all cores.
            total_q_slots = q_per_core * total_compute_cores
            wasted_q_slots = max(0, total_q_slots - total_work_items)
            slot_waste_pct = (wasted_q_slots / total_q_slots) * 100 if total_q_slots > 0 else 0

            # Math utilization — tracy reports SDPA + CCL cores together; strip the CCL contribution
            # by rounding down to the nearest multiple of grid_rows (CCL adds < grid_rows cores).
            effective_cores = (measured_core_count // mesh_config.grid_rows) * mesh_config.grid_rows
            heads_per_device = local_nhq
            utilization = compute_ring_joint_utilization(
                local_seq_len, s, d_q, d_v, heads_per_device, duration_ns, effective_cores, is_causal
            )

            perf_results.append(
                {
                    "q_chunk_size": q_chunk_size,
                    "k_chunk_size": k_chunk_size,
                    "cores_used": effective_cores,
                    "iters_per_core": iters_per_core,
                    "total_waste_pct": total_waste_pct,
                    "slot_waste_pct": slot_waste_pct,
                    "duration_ns": duration_ns,
                    "duration_ms": duration_ns / 1e6,
                    "utilization": utilization,
                    "fpu_util_min": fpu_util_min,
                    "fpu_util_max": fpu_util_max,
                }
            )
            logger.info(
                f"q={q_chunk_size}, k={k_chunk_size}: {duration_ns/1e6:.3f} ms, "
                f"util={utilization:.1f}%, cores={effective_cores}/{total_compute_cores}, "
                f"iters/core={iters_per_core}"
            )

        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logger.error(
                f"Error running ring joint SDPA with q_chunk_size={q_chunk_size}, k_chunk_size={k_chunk_size}: {e}"
            )
            perf_results.append(
                {
                    "q_chunk_size": q_chunk_size,
                    "k_chunk_size": k_chunk_size,
                    "duration_ns": None,
                }
            )

    # Sort by duration (best first)
    valid_results = [r for r in perf_results if r["duration_ns"] is not None]
    valid_results.sort(key=lambda x: x["duration_ns"])

    mm_flops = compute_sdpa_flops(s, s, d_q, d_v, nhq, is_causal)

    # Print summary table
    print(f"\n{'='*150}")
    print(
        f"Ring Joint Attention Performance Sweep ({model_name.upper()}): b={b}, nh={nhq} (global), s={s}, d_q={d_q}, d_v={d_v}, causal={is_causal}"
    )
    print(f"Architecture: {mesh_config.arch_type}, Ring size: {ring_size} devices, TP size: {mesh_config.tp_size}")
    print(f"Total MM FLOPs (all devices): {mm_flops:,} ({mm_flops/1e9:.2f} GFLOPs)")
    print(f"Per-device workload: Q={s // ring_size} tokens, K/V={s} tokens (via ring), {local_nhq} heads")
    print(f"Core Allocation: {total_compute_cores} compute + {ccl_cores} CCL = {total_cores} total cores")
    print(f"{'='*150}")
    header = "| Rank | q_chunk | k_chunk | Duration (ms) | Cores Used | Iters/Core | Pad Waste | Slot Waste | FPU Util (%)  | Math Util |"
    sep = "|------|---------|---------|---------------|------------|------------|-----------|------------|---------------|-----------|"
    print(header)
    print(sep)

    for rank, result in enumerate(valid_results, 1):
        fpu_range = f"{result['fpu_util_min']:.1f}-{result['fpu_util_max']:.1f}"
        print(
            f"| {rank:4d} | {result['q_chunk_size']:7d} | {result['k_chunk_size']:7d} | {result['duration_ms']:13.3f} | "
            f"{result['cores_used']:10d} | {result['iters_per_core']:10d} | "
            f"{result['total_waste_pct']:8.1f}% | {result['slot_waste_pct']:9.1f}% | {fpu_range:>13} | {result['utilization']:8.1f}% |"
        )

    failed_results = [r for r in perf_results if r["duration_ns"] is None]
    if failed_results:
        print(f"\nFailed configurations:")
        for result in failed_results:
            print(f"  q_chunk_size={result['q_chunk_size']}, k_chunk_size={result['k_chunk_size']}")

    if valid_results:
        best = valid_results[0]
        print(
            f"\nBest configuration: q_chunk_size={best['q_chunk_size']}, "
            f"k_chunk_size={best['k_chunk_size']} "
            f"({best['duration_ms']:.3f} ms, {best['utilization']:.1f}% math util, "
            f"{best['cores_used']}/{total_compute_cores} compute cores, {best['iters_per_core']} iters/core, "
            f"{best['total_waste_pct']:.1f}% pad waste, {best['slot_waste_pct']:.1f}% slot waste)"
        )

    print(f"{'='*150}\n")


# === TEST 5: PERFORMANCE CHECK ===
# Symmetric +/- band — catches both regressions and unexpected speedups. Default for every
# perf check in this file; checks with a margin column can override it per config entry.
DEFAULT_PERF_MARGIN = 0.01

# Ring/TP geometry and per-device shapes are auto-selected by MeshConfig.detect():
#   QuietBox -> 4-device ring (sp=4, tp=1);  Galaxy -> 8-device ring x 4 TP shards (sp=8, tp=4).
if MESH_CONFIG.is_galaxy:
    RING_JOINT_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util, margin)
        # 8-device ring (Galaxy, sp=8 tp=4)
        ("wan2_2_1xGLX", 288, 512, 8, 70.7, DEFAULT_PERF_MARGIN),
        # mla_100k on Galaxy is noisier than the other cases: observed run-to-run util spans
        # ~64.8-67.8% (midpoint ~66.3%, ~+/-2.3%), well beyond the default +/-1% band. Widen to
        # +/-3% so the gate tracks regressions without flagging this case's normal variance.
        ("mla_100k", 160, 320, 8, 66.3, 0.03),
    ]
else:
    RING_JOINT_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util, margin)
        # 4-device ring (QuietBox, sp=4 tp=1)
        ("wan2_2_1xGLX", 288, 512, 4, 68.5, DEFAULT_PERF_MARGIN),
        ("mla_100k", 160, 320, 4, 62.5, DEFAULT_PERF_MARGIN),
    ]


@pytest.mark.parametrize(
    "model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util, margin",
    RING_JOINT_PERF_CHECK_CONFIGS,
    ids=[f"{cfg[0]}-q{cfg[1]}-k{cfg[2]}-ring{cfg[3]}" for cfg in RING_JOINT_PERF_CHECK_CONFIGS],
)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
# Galaxy only: the gate guards the exabox.tenstorrent.com/power=14kw label. QuietBox reports a
# sub-130W TDP, so an unconditional gate skipped every ring-4 entry below on every CI run.
@pytest.mark.skipif(
    MESH_CONFIG.is_galaxy and not is_high_power(),
    reason="galaxy perf job requires a high-power (>=130W TDP) host; guards the exabox.tenstorrent.com/power=14kw label",
)
def test_ring_joint_attention_perf_check(
    model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util, margin
):
    """Measure ring joint SDPA math utilization via real-time device program records."""
    if MESH_CONFIG.sp_size != ring_size_expected:
        pytest.skip(f"Expected ring size {ring_size_expected}, current topology has ring size {MESH_CONFIG.sp_size}")

    if model_name not in MODEL_CONFIGS:
        pytest.skip(f"Model {model_name} not available for current mesh config")

    model = MODEL_CONFIGS[model_name]
    config_id = get_test_case_id(model, q_chunk_size, k_chunk_size)

    sq = model.seq_len * MESH_CONFIG.sp_size
    local_seq_len = model.seq_len
    local_nhq = model.nhq

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
            runtime.mesh_device,
            lambda: run_ring_joint_sdpa_model_configs(
                MESH_CONFIG,
                model,
                [(q_chunk_size, k_chunk_size)],
                do_check=False,
                runtime=runtime,
            ),
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    effective_cores = MESH_CONFIG.sdpa_cores

    utilization = compute_ring_joint_utilization(
        local_seq_len, sq, model.d_q, model.d_v, local_nhq, duration_ns, effective_cores, model.is_causal
    )

    lower = expected_util * (1 - margin)
    upper = expected_util * (1 + margin)

    logger.info(
        f"Ring joint SDPA perf check {config_id}: "
        f"duration={duration_ns/1e6:.3f} ms, math_util={utilization:.2f}% "
        f"(expected {expected_util:.2f}%, band [{lower:.2f}, {upper:.2f}]), "
        f"profiler_records={len(perf_records)}"
    )

    assert_perf_gate(
        lower <= utilization <= upper,
        (
            f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
            f"(expected {expected_util:.2f}%, margin +/- {margin*100:.1f}%)"
        ),
    )


@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_ring_mla_perf_better_than_separate_v_ring_joint():
    """Profile ring_mla against the existing separate-V MLA ring joint path and require a speedup."""
    model_name = "mla_100k"
    q_chunk_size = 160
    k_chunk_size = 320
    ring_size_expected = 4

    if MESH_CONFIG.sp_size != ring_size_expected:
        pytest.skip(f"Expected ring size {ring_size_expected}, current topology has ring size {MESH_CONFIG.sp_size}")
    if model_name not in MODEL_CONFIGS or not RING_MLA_TEST_CONFIG_IDS:
        pytest.skip("ring_mla perf config unavailable for current mesh")

    model = MODEL_CONFIGS[model_name]

    def profile_with_runtime(run_fn):
        runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
        try:
            duration_ns, _ = profile_ring_joint_runtime_duration_ns(runtime.mesh_device, lambda: run_fn(runtime))
            return duration_ns
        finally:
            close_ring_joint_sdpa_runtime(runtime)

    (
        b,
        sq,
        nhq,
        nhk,
        d_q,
        d_k,
        d_v,
        mla_q_chunk_size,
        mla_k_chunk_size,
        is_balanced,
        q_dtype,
        kv_dtype,
    ) = RING_MLA_TEST_CONFIGS[0]
    ring_mla_duration_ns = profile_with_runtime(
        lambda runtime: run_ring_mla_sdpa(
            MESH_CONFIG,
            b,
            nhq,
            nhk,
            sq,
            d_q,
            d_k,
            d_v,
            mla_q_chunk_size,
            mla_k_chunk_size,
            q_dtype,
            kv_dtype,
            is_balanced=is_balanced,
            do_check=False,
            runtime=runtime,
        )
    )
    separate_v_duration_ns = profile_with_runtime(
        lambda runtime: run_ring_joint_sdpa_model_configs(
            MESH_CONFIG,
            model,
            [(q_chunk_size, k_chunk_size)],
            do_check=False,
            runtime=runtime,
        )
    )

    logger.info(
        f"ring_mla perf: {ring_mla_duration_ns/1e6:.3f} ms, "
        f"separate-V ring_joint: {separate_v_duration_ns/1e6:.3f} ms"
    )
    assert ring_mla_duration_ns < separate_v_duration_ns, (
        f"ring_mla must beat separate-V ring_joint for {model_name} q={q_chunk_size} k={k_chunk_size}: "
        f"{ring_mla_duration_ns/1e6:.3f} ms >= {separate_v_duration_ns/1e6:.3f} ms"
    )


# === TEST 6: CHUNKED-PREFILL ACCURACY ===
# Chunked-prefill tests use a kimi-K2.7-style MLA config (16 Q heads, single KV head,
# DeepSeek V3 dims) kept separate from the global MODEL_CONFIGS so the kimi parameters
# don't leak into the non-chunked sweep/perf/determinism tests.
CHUNKED_PREFILL_MODEL_CONFIGS = {
    "kimi50k": ModelConfig(
        name="kimi50k",
        nhq=CHUNKED_PREFILL_HEADS_PER_RING,
        nhk=1,
        nhv=CHUNKED_PREFILL_HEADS_PER_RING,
        d_q=576,
        d_k=576,
        d_v=128,
        is_causal=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat8_b,
        q_chunk_sizes=[32],
        k_chunk_sizes=[512, 640],
        seq_len=CHUNKED_PREFILL_CHUNK_SIZE,  # unused by chunked path
    ),
}


def get_matmul_peak_multiplier(model):
    """Return matmul throughput relative to the HiFi2 perf-model baseline."""
    return 2.0 if model.matmul_math_fidelity == ttnn.MathFidelity.LoFi else 1.0


# Gemma 4 31B production chunked-prefill shapes. Keep these performance-only so they do not
# implicitly join the Kimi accuracy/determinism matrix or the derived ring_mla configurations.
GEMMA4_CHUNKED_TOTAL_SEQ = 262144
GEMMA4_CHUNKED_PERF_CHUNK_SIZES = (2048, 4096, 8192)
GEMMA4_CHUNKED_PERF_MODEL_CONFIGS = {}
if MESH_CONFIG.is_galaxy:
    GEMMA4_CHUNKED_PERF_MODEL_CONFIGS = {
        "gemma4_global": ModelConfig(
            name="gemma4_global",
            nhq=8,
            nhk=1,
            nhv=1,
            d_q=512,
            # Production stores [Krot128 | Vordered512] in one packed row. ring_mla
            # reads the first 512 channels as K and the last 512 channels as V.
            d_k=GLOBAL_PACKED_DIM,
            d_v=512,
            is_causal=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            q_chunk_sizes=list(range(32, 129, 32)),
            # q=128, k=320 exceeds L1 capacity; stop at k=288 to keep the Cartesian sweep fully runnable.
            k_chunk_sizes=list(range(32, 320, 32)),
            seq_len=GEMMA4_CHUNKED_TOTAL_SEQ,  # unused by chunked path
            scale=1.0,
            topology=Topology.Linear,
            total_seq=GEMMA4_CHUNKED_TOTAL_SEQ,
            use_ring_mla=True,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi,
            nd_sharded_kv_cache=True,
        ),
        "gemma4_swa": ModelConfig(
            name="gemma4_swa",
            nhq=8,
            nhk=4,
            nhv=4,
            d_q=256,
            d_k=256,
            d_v=256,
            is_causal=True,
            q_dtype=ttnn.bfloat16,
            kv_dtype=ttnn.bfloat8_b,
            q_chunk_sizes=[128],
            k_chunk_sizes=[128],
            seq_len=GEMMA4_CHUNKED_TOTAL_SEQ,  # unused by chunked path
            sliding_window_size=1024,
            scale=1.0,
            topology=Topology.Linear,
            total_seq=GEMMA4_CHUNKED_TOTAL_SEQ,
            nd_sharded_kv_cache=True,
        ),
    }


@dataclass(frozen=True)
class ChunkedPerfConfig:
    """One chunked-prefill perf case: the model plus the ring SDPA tuning it runs with."""

    model: ModelConfig
    chunk_size: int  # Global chunk; each ring device holds chunk_size // sp_size Q rows.
    q_chunk_size: int
    k_chunk_size: int
    k_splits: int = 1
    segmented_accumulation: bool = False

    @property
    def tuning_id(self):
        return f"ksplit{self.k_splits}-{'seg' if self.segmented_accumulation else 'unseg'}"

    @property
    def id(self):
        qk_id = get_test_case_id(self.model, self.q_chunk_size, self.k_chunk_size)
        return f"{qk_id}-chunk{self.chunk_size}-{self.tuning_id}"


def generate_chunked_perf_configs(model, chunk_sizes, k_splits=(1,), segmented_accumulation=(False,)):
    """Every runnable combination of chunk size, the model's Q/K chunks and the given ring SDPA tuning."""
    configs = []
    for chunk_size, q_chunk_size, k_chunk_size, splits, segmented in product(
        chunk_sizes, model.q_chunk_sizes, model.k_chunk_sizes, k_splits, segmented_accumulation
    ):
        # Segmented accumulation needs at most one (head, Q chunk) unit per SDPA core.
        num_q_chunks = math.ceil(chunk_size // MESH_CONFIG.sp_size / q_chunk_size)
        if segmented and num_q_chunks * model.nhq > MESH_CONFIG.sdpa_cores:
            continue
        configs.append(ChunkedPerfConfig(model, chunk_size, q_chunk_size, k_chunk_size, splits, segmented))
    return configs


# ring_joint::kKSplitMaxCount (kernels/ring_joint_ksplit.hpp).
RING_JOINT_K_SPLIT_MAX_COUNT = 4


def gemma4_effective_ring_sdpa_tuning(config):
    """(K split count, segmented accumulation) the op can apply for a Gemma 4 perf case; it refuses more.

    The K split needs whole grid rows per band, so at most grid_rows // ceil(units / sdpa_cols); a sliding band also
    needs two of the halo's K chunks; segmented accumulation applies only where K is not split, and never to sliding
    attention. Assumes what holds for Gemma 4's chunked ring path: one local KV head for global attention,
    B=1, no joint input, bf16 dest (so every whole-tile Q chunk passes the merge's row-group check).
    """
    model = config.model
    sliding = model.sliding_window_size is not None
    units = math.ceil(config.chunk_size // MESH_CONFIG.sp_size / config.q_chunk_size) * model.nhq
    if units > MESH_CONFIG.sdpa_cores:
        return 1, False
    rows_per_split = math.ceil(units / MESH_CONFIG.sdpa_cols)
    # The halo is the window's history in whole K chunks.
    sliding_cap = (
        math.ceil((model.sliding_window_size - 1) / config.k_chunk_size) // 2
        if sliding
        else RING_JOINT_K_SPLIT_MAX_COUNT
    )
    k_splits = max(
        1,
        min(
            config.k_splits,
            MESH_CONFIG.grid_rows // rows_per_split,
            RING_JOINT_K_SPLIT_MAX_COUNT,
            sliding_cap,
        ),
    )
    return k_splits, config.segmented_accumulation and k_splits == 1 and not sliding


def gemma4_production_perf_config(model, chunk_size):
    """The ring SDPA tuning Gemma 4 uses in production for this chunk size."""
    q_chunk_size, k_chunk_size, k_splits, segmented_accumulation = ring_sdpa_chunk_sizes(
        chunk_size // MESH_CONFIG.sp_size,
        sliding=model.sliding_window_size is not None,
        num_heads=model.nhq,
        grid=(MESH_CONFIG.sdpa_cols, MESH_CONFIG.grid_rows),
    )
    return ChunkedPerfConfig(model, chunk_size, q_chunk_size, k_chunk_size, k_splits, segmented_accumulation)


def gemma4_built_tuning_id(config):
    """Case id naming the tuning the op builds for this request."""
    k_splits, segmented = gemma4_effective_ring_sdpa_tuning(config)
    return replace(config, k_splits=k_splits, segmented_accumulation=segmented).id


GEMMA4_CHUNKED_PRODUCTION_PERF_CONFIGS = [
    gemma4_production_perf_config(model, chunk_size)
    for model in GEMMA4_CHUNKED_PERF_MODEL_CONFIGS.values()
    for chunk_size in GEMMA4_CHUNKED_PERF_CHUNK_SIZES
]
# Gemma 4 perf sweep: for each prefill chunk size, the ring SDPA programs worth timing (q chunk, k chunk, K split,
# segmented accumulation; math fidelity and exp approximation stay production's), each profiled at a few positions of
# one prefill. Options are environment variables, not pytest options: the perf table profiles its case in a pytest
# subprocess, which must collect the same cases.
#
#   GEMMA4_PERF_SWEEP_CHUNK_SIZES  prefill chunk sizes c, comma-separated (default production's); each must be
#                                  a chunk size production accepts (prefill_chunk_geometry_error)
#   GEMMA4_PERF_SWEEP_ISL          input sequence length the prefill reaches, in tokens; a multiple of every c
#                                  (default 262144)
#   GEMMA4_PERF_SWEEP_PREFIXES     where to profile: prefix lengths (tokens already cached), comma-separated expressions
#                                  in c and isl (integers, + - * / // and parentheses), rounded down to whole chunks
#                                  (default 0,c,isl/2,isl-c: the first, second, middle and last chunk; defaults past a
#                                  shorter prefill are dropped)
#
# Every distinct program is swept. Narrow a run with pytest -k (e.g. -k "q96 or q128"); RING_JOINT_CHUNKED_CHUNK_ID,
# when set, profiles only that chunk. An invalid option fails the Gemma 4 sweep tests with its message (one
# placeholder case) instead of breaking this module's collection.
GEMMA4_PERF_SWEEP_CHUNK_SIZES_ENV = "GEMMA4_PERF_SWEEP_CHUNK_SIZES"
GEMMA4_PERF_SWEEP_ISL_ENV = "GEMMA4_PERF_SWEEP_ISL"
GEMMA4_PERF_SWEEP_PREFIXES_ENV = "GEMMA4_PERF_SWEEP_PREFIXES"
GEMMA4_PERF_SWEEP_DEFAULT_CHUNK_SIZES = (Gemma4ServiceConfig.CHUNK_SIZE,)
GEMMA4_PERF_SWEEP_DEFAULT_PREFIXES = "0,c,isl/2,isl-c"
_PREFIX_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_PREFIX_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _gemma4_prefix_tokens(expression, chunk_size, isl):
    """Value of one prefix expression: integers, c, isl, + - * / // (also unary + -) and parentheses."""

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.Name) and node.id in ("c", "isl"):
            return Fraction(chunk_size if node.id == "c" else isl)
        if isinstance(node, ast.BinOp) and type(node.op) in _PREFIX_OPERATORS:
            return Fraction(_PREFIX_OPERATORS[type(node.op)](value(node.left), value(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _PREFIX_UNARY_OPERATORS:
            return _PREFIX_UNARY_OPERATORS[type(node.op)](value(node.operand))
        raise ValueError("only integers, c, isl, + - * / // and parentheses are allowed")

    return value(ast.parse(expression, mode="eval").body)


def _gemma4_perf_sweep_options():
    """(chunk sizes, isl, chunk indices to profile per chunk size, error message or "")."""
    errors = []

    def invalid():
        return GEMMA4_PERF_SWEEP_DEFAULT_CHUNK_SIZES, GEMMA4_CHUNKED_TOTAL_SEQ, {}, "; ".join(dict.fromkeys(errors))

    if not GEMMA4_CHUNKED_PERF_MODEL_CONFIGS:
        return invalid()
    from models.demos.gemma4_d_p.tt.model import prefill_chunk_geometry_error

    default_sizes = ",".join(map(str, GEMMA4_PERF_SWEEP_DEFAULT_CHUNK_SIZES))
    sizes_text = os.environ.get(GEMMA4_PERF_SWEEP_CHUNK_SIZES_ENV) or default_sizes
    isl_text = os.environ.get(GEMMA4_PERF_SWEEP_ISL_ENV) or str(GEMMA4_CHUNKED_TOTAL_SEQ)
    user_prefixes = os.environ.get(GEMMA4_PERF_SWEEP_PREFIXES_ENV)
    prefixes_text = user_prefixes or GEMMA4_PERF_SWEEP_DEFAULT_PREFIXES
    try:
        chunk_sizes = tuple(dict.fromkeys(int(size) for size in sizes_text.split(",")))
        isl = int(isl_text)
    except ValueError:
        errors.append(
            f"{GEMMA4_PERF_SWEEP_CHUNK_SIZES_ENV}={sizes_text!r} and {GEMMA4_PERF_SWEEP_ISL_ENV}={isl_text!r} "
            f"must be integers (token counts)"
        )
        return invalid()
    expressions = [expression.strip() for expression in prefixes_text.split(",") if expression.strip()]
    if not expressions:
        errors.append(f"{GEMMA4_PERF_SWEEP_PREFIXES_ENV}={prefixes_text!r} gives no position")
        return invalid()
    chunk_indices = {}
    for chunk_size in chunk_sizes:
        geometry_error = prefill_chunk_geometry_error(
            chunk_size, MESH_CONFIG.sp_size, isl, tp_degree=MESH_CONFIG.tp_size
        )
        if geometry_error:
            errors.append(f"chunk size {chunk_size} with {GEMMA4_PERF_SWEEP_ISL_ENV}={isl}: {geometry_error}")
            continue
        indices = set()
        for expression in expressions:
            try:
                tokens = _gemma4_prefix_tokens(expression, chunk_size, isl)
            except (SyntaxError, ValueError, ZeroDivisionError) as e:
                errors.append(f"{GEMMA4_PERF_SWEEP_PREFIXES_ENV} entry {expression!r}: {e}")
                continue
            index = math.floor(tokens / chunk_size)
            if not 0 <= index < isl // chunk_size:
                if not user_prefixes:
                    continue
                errors.append(
                    f"{GEMMA4_PERF_SWEEP_PREFIXES_ENV} entry {expression!r} = {float(tokens):g} tokens is "
                    f"outside [0, isl - c] = [0, {isl - chunk_size}] for c = {chunk_size}"
                )
                continue
            indices.add(index)
        chunk_indices[chunk_size] = sorted(indices)
    if errors:
        return invalid()
    return chunk_sizes, isl, chunk_indices, ""


(
    GEMMA4_PERF_SWEEP_CHUNK_SIZES,
    GEMMA4_PERF_SWEEP_ISL,
    GEMMA4_PERF_SWEEP_CHUNK_INDICES,
    GEMMA4_PERF_SWEEP_OPTIONS_ERROR,
) = _gemma4_perf_sweep_options()
_GEMMA4_PERF_SWEEP_MODELS = [
    replace(model, total_seq=GEMMA4_PERF_SWEEP_ISL) for model in GEMMA4_CHUNKED_PERF_MODEL_CONFIGS.values()
]

# Global attention sweeps K splits and segmented accumulation, sliding attention K splits (segmented accumulation
# does not apply to it). Only tunings the op runs as requested are kept, so each program it can build is swept once,
# under an id that names what runs. A Q chunk never exceeds a device's chunk_size / sp_size rows.
GEMMA4_CHUNKED_PERF_PROGRAM_CONFIGS = [
    config
    for model in _GEMMA4_PERF_SWEEP_MODELS
    for config in generate_chunked_perf_configs(
        model,
        GEMMA4_PERF_SWEEP_CHUNK_SIZES,
        k_splits=tuple(range(1, RING_JOINT_K_SPLIT_MAX_COUNT + 1)),
        segmented_accumulation=(False, True) if model.sliding_window_size is None else (False,),
    )
    if gemma4_effective_ring_sdpa_tuning(config) == (config.k_splits, config.segmented_accumulation)
    and config.q_chunk_size <= config.chunk_size // MESH_CONFIG.sp_size
]


_gemma4_perf_sweep_logged = False


def check_gemma4_perf_sweep_options():
    """Fail on an invalid option; otherwise log the sweep selection once, from the first sweep test that runs."""
    global _gemma4_perf_sweep_logged
    if GEMMA4_PERF_SWEEP_OPTIONS_ERROR:
        pytest.fail(f"Invalid Gemma 4 perf sweep option: {GEMMA4_PERF_SWEEP_OPTIONS_ERROR}")
    if not _gemma4_perf_sweep_logged:
        _gemma4_perf_sweep_logged = True
        positions = ", ".join(
            f"c={size}: chunks {GEMMA4_PERF_SWEEP_CHUNK_INDICES[size]}" for size in GEMMA4_PERF_SWEEP_CHUNK_SIZES
        )
        logger.info(
            f"Gemma 4 perf sweep: {GEMMA4_PERF_SWEEP_ISL_ENV}={GEMMA4_PERF_SWEEP_ISL}, {positions}; "
            f"{len(GEMMA4_CHUNKED_PERF_SWEEP_CONFIGS)} programs"
        )


if GEMMA4_PERF_SWEEP_OPTIONS_ERROR:
    GEMMA4_CHUNKED_PERF_SWEEP_CONFIGS = [pytest.param(None, id="invalid-gemma4-perf-sweep-options")]
else:
    GEMMA4_CHUNKED_PERF_SWEEP_CONFIGS = GEMMA4_CHUNKED_PERF_PROGRAM_CONFIGS

# Each perf table case records its results as one row of this CSV (a rerun replaces the case's row for that ISL), so a
# sweep split over several pytest runs still ends up in one report.
GEMMA4_PERF_SWEEP_REPORT_ENV = "GEMMA4_PERF_SWEEP_REPORT"
GEMMA4_PERF_SWEEP_DEFAULT_REPORT = "generated/gemma4_perf_sweep/report.csv"
_GEMMA4_PERF_SWEEP_REPORT_FIELDS = (
    "case",
    "model",
    "isl",
    "chunk_size",
    "q_chunk",
    "k_chunk",
    "k_splits",
    "segmented",
    "chunks",
    "chunk_ms",
    "chunk_util",
    "prefill_ms",
    "prefill_util",
)


def _gemma4_perf_sweep_report_path():
    return os.environ.get(GEMMA4_PERF_SWEEP_REPORT_ENV) or GEMMA4_PERF_SWEEP_DEFAULT_REPORT


def _read_gemma4_perf_sweep_report(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(row["case"], row["isl"]): row for row in csv.DictReader(f)}


def record_gemma4_perf_sweep_result(perf_config, result):
    path = _gemma4_perf_sweep_report_path()
    rows = _read_gemma4_perf_sweep_report(path)
    chunks = result["chunks"]
    row = {
        "case": perf_config.id,
        "model": perf_config.model.name,
        "isl": str(GEMMA4_PERF_SWEEP_ISL),
        "chunk_size": perf_config.chunk_size,
        "q_chunk": perf_config.q_chunk_size,
        "k_chunk": perf_config.k_chunk_size,
        "k_splits": perf_config.k_splits,
        "segmented": perf_config.segmented_accumulation,
        "chunks": " ".join(str(chunk["chunk"]) for chunk in chunks),
        "chunk_ms": " ".join(f"{chunk['duration_ns'] / 1e6:.3f}" for chunk in chunks),
        "chunk_util": " ".join(f"{chunk['util']:.2f}" for chunk in chunks),
        "prefill_ms": "" if result["prefill_ns"] is None else f"{result['prefill_ns'] / 1e6:.3f}",
        "prefill_util": "" if result["prefill_util"] is None else f"{result['prefill_util']:.2f}",
    }
    rows[(row["case"], row["isl"])] = row
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(f"{path}.tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_GEMMA4_PERF_SWEEP_REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    os.replace(f"{path}.tmp", path)


def print_gemma4_perf_sweep_report(selected_cases):
    """Every recorded case at the current ISL, fastest whole prefill first per (model, chunk size), against
    production's program; then the selected cases that have no row."""
    path = _gemma4_perf_sweep_report_path()
    rows = [row for row in _read_gemma4_perf_sweep_report(path).values() if row["isl"] == str(GEMMA4_PERF_SWEEP_ISL)]
    if not rows:
        return
    production = {
        (model.name, chunk_size): gemma4_built_tuning_id(gemma4_production_perf_config(model, chunk_size))
        for model in _GEMMA4_PERF_SWEEP_MODELS
        for chunk_size in {int(row["chunk_size"]) for row in rows}
    }
    by_case = {row["case"]: row for row in rows}
    print(f"\n{'=' * 130}\nGemma 4 perf sweep report: {path}, {GEMMA4_PERF_SWEEP_ISL_ENV}={GEMMA4_PERF_SWEEP_ISL}")
    for model_name, chunk_size in sorted({(row["model"], int(row["chunk_size"])) for row in rows}):
        group = [row for row in rows if row["model"] == model_name and int(row["chunk_size"]) == chunk_size]
        group.sort(key=lambda row: (row["prefill_ms"] == "", float(row["prefill_ms"] or 0), row["case"]))
        prod_row = by_case.get(production[(model_name, chunk_size)])
        chunk_utils = {row["case"]: dict(zip(row["chunks"].split(), row["chunk_util"].split())) for row in group}
        chunks = sorted({int(chunk) for utils in chunk_utils.values() for chunk in utils})
        header = [
            "Case",
            "Prefill SDPA (ms, all chunks summed, interpolated)",
            "Prefill util (%, all chunks, interpolated)",
            "Config vs production overall time (%, + = slower)",
        ] + [f"Chunk {chunk} util (%)" for chunk in chunks]
        print(f"\n{model_name}, chunk {chunk_size}")
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join("-" * (len(column) + 2) for column in header) + "|")
        for row in group:
            if row is prod_row:
                vs_production = "production config"
            elif prod_row and row["prefill_ms"] and prod_row["prefill_ms"]:
                vs_production = f"{(float(row['prefill_ms']) / float(prod_row['prefill_ms']) - 1) * 100:+.1f}"
            else:
                vs_production = "-"
            cells = [row["case"], row["prefill_ms"] or "-", row["prefill_util"] or "-", vs_production]
            cells += [chunk_utils[row["case"]].get(str(chunk), "-") for chunk in chunks]
            print("| " + " | ".join(cells) + " |")
    missing = [case for case in selected_cases if case not in by_case]
    if missing:
        print(f"\nNot measured ({len(missing)} of {len(selected_cases)} selected): {', '.join(missing)}")


@pytest.fixture(scope="module")
def gemma4_perf_sweep_report(request):
    yield
    print_gemma4_perf_sweep_report(
        [
            item.callspec.id
            for item in request.session.items
            if item.originalname == "test_ring_joint_attention_gemma4_create_chunked_perf_table"
        ]
    )


# ring_mla (latent-V) chunked-prefill configs are identical to the classic separate-V configs
# except V lives in the first d_v columns of the shared K/V latent (the MLA deployment shape):
# d_v widens to the latent V dimension. Derive them so the two paths can't drift apart.
RING_MLA_CHUNKED_LATENT_D_V = 512
RING_MLA_CHUNKED_MODEL_CONFIGS = {
    name: replace(cfg, d_v=RING_MLA_CHUNKED_LATENT_D_V) for name, cfg in CHUNKED_PREFILL_MODEL_CONFIGS.items()
}

# Kimi-K3 MLA: K2.7's latent geometry (d_q = d_k = 576, latent d_v = 512, one MQA KV head), with
# nhq pinned to the production 96 / TP=4 = 24 -- no galaxy split, unlike CHUNKED_PREFILL_HEADS_PER_RING.
KIMI_K3_HEADS_PER_DEVICE = 24
RING_MLA_CHUNKED_MODEL_CONFIGS["kimi_k3"] = ModelConfig(
    name="kimi_k3",
    nhq=KIMI_K3_HEADS_PER_DEVICE,
    nhk=1,
    nhv=KIMI_K3_HEADS_PER_DEVICE,
    d_q=576,
    d_k=576,
    d_v=RING_MLA_CHUNKED_LATENT_D_V,
    is_causal=True,
    q_dtype=ttnn.bfloat16,
    kv_dtype=ttnn.bfloat8_b,
    q_chunk_sizes=[32],
    # K2.6's list. 640 is what K3 deploys; a wider k sweep is a local run, not CI cost.
    k_chunk_sizes=[512, 640],
    seq_len=CHUNKED_PREFILL_CHUNK_SIZE,  # unused by chunked path
)

# Minimax3 production chunked-prefill GQA shape. The full model is 64 Q heads and 4 K/V
# heads. With TP=4, each chip sees one KV head; keep the config per-ring so the generic
# TP scaling produces 64Q/4KV globally on Galaxy and still exercises one-KV-head GQA locally.
MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS = {
    "minimax3_55k": ModelConfig(
        name="minimax3_55k",
        nhq=16,
        nhk=1,
        nhv=1,
        d_q=128,
        d_k=128,
        d_v=128,
        is_causal=True,
        q_dtype=ttnn.bfloat16,
        kv_dtype=ttnn.bfloat8_b,
        q_chunk_sizes=[128],
        k_chunk_sizes=[512],
        seq_len=CHUNKED_PREFILL_CHUNK_SIZE,  # unused by chunked path
    ),
}

GPT_OSS_CHUNKED_MODEL = ModelConfig(
    name="gpt_oss_55k_sliding",
    nhq=8,
    nhk=1,
    nhv=1,
    d_q=GPT_OSS_RING_SINK_CONFIG.head_dim,
    d_k=GPT_OSS_RING_SINK_CONFIG.head_dim,
    d_v=GPT_OSS_RING_SINK_CONFIG.head_dim,
    is_causal=True,
    q_dtype=GPT_OSS_RING_SINK_CONFIG.q_dtype,
    kv_dtype=GPT_OSS_RING_SINK_CONFIG.kv_dtype,
    q_chunk_sizes=[GPT_OSS_Q_CHUNK_SIZE],
    k_chunk_sizes=[GPT_OSS_K_CHUNK_SIZE],
    seq_len=GPT_OSS_CHUNKED_CHUNK_SIZE,
)


def _generate_chunked_configs(model_configs):
    configs = []
    ids = []
    for model_name, model in model_configs.items():
        for q, k in product(model.q_chunk_sizes, model.k_chunk_sizes):
            configs.append((model_name, q, k))
            ids.append(f"{model_name}-q{q}-k{k}")
    return configs, ids


CHUNKED_CONFIGS, CHUNKED_CONFIG_IDS = _generate_chunked_configs(CHUNKED_PREFILL_MODEL_CONFIGS)
RING_MLA_CHUNKED_CONFIGS, RING_MLA_CHUNKED_CONFIG_IDS = _generate_chunked_configs(RING_MLA_CHUNKED_MODEL_CONFIGS)
MINIMAX3_GQA_CHUNKED_CONFIGS, MINIMAX3_GQA_CHUNKED_CONFIG_IDS = _generate_chunked_configs(
    MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS
)


def _generate_chunked_test_configs(model_configs, chunked_configs, chunked_config_ids):
    if os.environ.get("CI") == "true":
        configs = []
        ids = []
        for model_name, model in model_configs.items():
            configs.append((model_name, get_model_qk_configs(model)))
            ids.append(f"{model_name}-all-qk")
        return configs, ids

    configs = []
    for model_name, q_chunk_size, k_chunk_size in chunked_configs:
        configs.append((model_name, [(q_chunk_size, k_chunk_size)]))
    return configs, chunked_config_ids


CHUNKED_TEST_CONFIGS, CHUNKED_TEST_CONFIG_IDS = _generate_chunked_test_configs(
    CHUNKED_PREFILL_MODEL_CONFIGS,
    CHUNKED_CONFIGS,
    CHUNKED_CONFIG_IDS,
)
RING_MLA_CHUNKED_TEST_CONFIGS, RING_MLA_CHUNKED_TEST_CONFIG_IDS = _generate_chunked_test_configs(
    RING_MLA_CHUNKED_MODEL_CONFIGS,
    RING_MLA_CHUNKED_CONFIGS,
    RING_MLA_CHUNKED_CONFIG_IDS,
)
MINIMAX3_GQA_CHUNKED_TEST_CONFIGS, MINIMAX3_GQA_CHUNKED_TEST_CONFIG_IDS = _generate_chunked_test_configs(
    MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS,
    MINIMAX3_GQA_CHUNKED_CONFIGS,
    MINIMAX3_GQA_CHUNKED_CONFIG_IDS,
)

MINIMAX3_GQA_CHUNKED_ACCURACY_CHUNK_SIZE = CHUNKED_PREFILL_CHUNK_SIZE
MINIMAX3_GQA_CHUNKED_ACCURACY_TOTAL_SEQ = 3 * MINIMAX3_GQA_CHUNKED_ACCURACY_CHUNK_SIZE


@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    CHUNKED_TEST_CONFIGS,
    ids=CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_joint_attention_sdpa_chunked_accuracy(model_name, qk_configs, chunk_size, fp32_dest_acc_en):
    """Validate ring joint SDPA chunked prefill with reusable max-sized K/V buffers."""
    mesh_config = MESH_CONFIG

    pcc_threshold = CHUNKED_PREFILL_PCC_THRESHOLD_FP32 if fp32_dest_acc_en else CHUNKED_PREFILL_PCC_THRESHOLD
    run_ring_joint_sdpa_chunked(
        mesh_config,
        CHUNKED_PREFILL_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        persistent_buffer_mode="reuse_max",
        pcc_threshold=pcc_threshold,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


def test_ring_joint_attention_gpt_oss_chunked_sliding_native_ring_gqa_accuracy_and_determinism():
    """Validate GPT-OSS grouped-schedule accuracy and cache-hit determinism on the native ring."""
    batch_size = gpt_oss_native_ring_batch_size(MESH_CONFIG)
    chunk_size = 1024
    total_seq = 3 * chunk_size
    final_chunk = total_seq // chunk_size - 1
    model = replace(
        GPT_OSS_CHUNKED_MODEL,
        name="gpt_oss_chunked_sliding_multibatch_gqa",
        q_chunk_sizes=[64],
        seq_len=chunk_size,
    )

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    runtime.mesh_device.enable_program_cache()
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                batch_size=batch_size,
                chunk_size=chunk_size,
                total_seq=total_seq,
                qk_configs=[(64, 128)],
                persistent_buffer_mode="exact_per_chunk",
                sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                runtime=runtime,
            )

            # Reuse the exact runtime and physical shapes from the PCC pass. This is a real
            # program-cache hit, rather than merely a disk-JIT-cache hit after reopening the mesh.
            # The determinism comparison itself adds its own tiny comparison program.
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                batch_size=batch_size,
                chunk_size=chunk_size,
                total_seq=total_seq,
                qk_configs=[(64, 128)],
                num_iterations=3,
                persistent_buffer_mode="exact_per_chunk",
                sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                runtime=runtime,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def test_ring_joint_attention_gemma_complete_group_sliding_geometry(expect_error):
    """Numerically validate the generalized Gemma sliding geometry on the native SP ring.

    This validates Gemma's D256, 4Q:2K:2V and W1024 geometry, where the
    K-chunk-rounded halo exactly fills one local 1024-token slab.
    """
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        gpt_oss_chunked_mesh_config(),
        batch_size=1,
        expect_error=expect_error,
        # The helper keeps the physical K/V cache oversized even for group 0, so both
        # first-group and cache-growth layouts are checked numerically.
        chunk_size_local=1024,
        sliding_window_size=1024,
        local_q_heads=4,
        local_kv_heads=2,
        head_dim=256,
        prefix_group_counts=(0, 1),
        num_iterations=1,
    )


@pytest.mark.parametrize("q_chunk_size", [64, 128])
@pytest.mark.parametrize("local,window,heads,kv_heads,width", [(1024, 1024, 4, 2, 256), (1280, 128, 8, 1, 64)])
def test_ring_joint_attention_block_cyclic_sliding_reuse(
    local, window, heads, kv_heads, width, q_chunk_size, expect_error
):
    mesh_config = gpt_oss_chunked_mesh_config()
    chunk = local * mesh_config.sp_size
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        mesh_config,
        batch_size=1,
        expect_error=expect_error,
        chunk_size_local=local,
        sliding_window_size=window,
        local_q_heads=heads,
        local_kv_heads=kv_heads,
        head_dim=width,
        q_chunk_size=q_chunk_size,
        requests=[
            (0, 32),
            (32, 96),
            (local - 32, chunk + local - 32),
            (local, chunk + local),
            (chunk - 32, 2 * chunk - 32),
            (2 * chunk + 32, 2 * chunk + 96),
            (chunk + 32, 2 * chunk),
        ],
    )


@pytest.mark.parametrize("chunk_size_local", [512, 384, 256], ids=["two_hop", "three_hop_partial", "four_hop"])
def test_ring_joint_attention_gemma_multi_hop_sliding_halo_geometry(expect_error, chunk_size_local):
    """Gemma's W1024 window over a Q slab too narrow to hold it, so the halo spans several predecessors.

    The Gemma4 chunk-4096 (two-hop) and chunk-2048 (four-hop) shapes at CP8, plus a 384-token slab
    whose farthest hop carries only a partial slab. On this SP4 ring the four-hop halo also wraps
    onto the device's own earlier slab, which is read locally.
    """
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        gpt_oss_chunked_mesh_config(),
        batch_size=1,
        expect_error=expect_error,
        chunk_size_local=chunk_size_local,
        sliding_window_size=1024,
        local_q_heads=4,
        local_kv_heads=2,
        head_dim=256,
        prefix_group_counts=(0, 1),
        num_iterations=1,
    )


@pytest.mark.parametrize("k_splits", [2, 3, 4])
@pytest.mark.parametrize("chunk_size_local", [512, 256], ids=["two_hop", "four_hop"])
def test_ring_joint_attention_gemma_sliding_ksplit_accuracy(expect_error, chunk_size_local, k_splits):
    """Gemma's W1024 sliding attention with each (head, Q chunk) unit's work plan split across K-split bands."""
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        gpt_oss_chunked_mesh_config(),
        batch_size=1,
        expect_error=expect_error,
        chunk_size_local=chunk_size_local,
        sliding_window_size=1024,
        local_q_heads=4,
        local_kv_heads=2,
        head_dim=256,
        q_chunk_size=128,
        prefix_group_counts=(0, 1, 3),
        num_iterations=1,
        k_splits=k_splits,
    )


# The multi-hop Gemma geometries under block-cyclic requests: 256- and 512-token slabs with W1024 are the
# per-rank slabs of Gemma4 chunk 2048 and 4096 at CP8. Starts may be unaligned as long as no device's Q
# wraps a slab; a one-slot halo buffer is enough for those.
@pytest.mark.parametrize("local", [256, 512], ids=["four_hop", "two_hop"])
def test_ring_joint_attention_multi_hop_block_cyclic_sliding_reuse(local, expect_error):
    mesh_config = gpt_oss_chunked_mesh_config()
    chunk = local * mesh_config.sp_size
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        mesh_config,
        batch_size=1,
        expect_error=expect_error,
        chunk_size_local=local,
        sliding_window_size=1024,
        local_q_heads=4,
        local_kv_heads=2,
        head_dim=256,
        q_chunk_size=128,
        requests=[(0, 32), (32, 96), (local, chunk + local), (chunk + 32, 2 * chunk), (2 * chunk + 32, 2 * chunk + 96)],
        halo_slots=1,
    )


# Block-cyclic requests whose Q wraps a slab with a multi-hop halo, mixed with aligned ones on one program.
@pytest.mark.parametrize("local", [256, 512], ids=["four_hop", "two_hop"])
def test_ring_joint_attention_multi_hop_wrapping_block_cyclic_sliding_reuse(local, expect_error):
    mesh_config = gpt_oss_chunked_mesh_config()
    chunk = local * mesh_config.sp_size
    run_ring_joint_sdpa_sliding_kv_pad_reuse_case(
        mesh_config,
        batch_size=1,
        expect_error=expect_error,
        chunk_size_local=local,
        sliding_window_size=1024,
        local_q_heads=4,
        local_kv_heads=2,
        head_dim=256,
        q_chunk_size=128,
        requests=[
            (local - 32, chunk + local - 32),
            (0, chunk),
            (chunk + 3 * local + 32, 2 * chunk + 3 * local + 32),
            (chunk + 64, 2 * chunk + 64),
            (2 * chunk - 32, 3 * chunk - 32),
        ],
        halo_slots=2,
    )


def test_ring_joint_attention_gpt_oss_chunked_sliding_indexed_kv_cache_accuracy():
    """Validate sliding halo reads from each requested indexed K/V-cache slot on a cache hit."""
    chunk_size = 1024
    total_seq = 2 * chunk_size
    final_chunk = total_seq // chunk_size - 1
    model = replace(
        GPT_OSS_CHUNKED_MODEL,
        name="gpt_oss_chunked_sliding_indexed_kv_cache",
        q_chunk_sizes=[64],
        seq_len=chunk_size,
    )

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    runtime.mesh_device.enable_program_cache()
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
            for kv_cache_batch_idx in (0, 1):
                # The runner fills non-selected slots with conspicuously different data. Both calls
                # have identical program-cache keys (the key records only that indexing is enabled),
                # so slot 1 verifies that the cached neighbor-halo reader patches its batch base.
                run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    batch_size=1,
                    chunk_size=chunk_size,
                    total_seq=total_seq,
                    qk_configs=[(64, 128)],
                    indexed_nd_sharded_kv_cache=True,
                    kv_cache_batch_idx=kv_cache_batch_idx,
                    cache_batch=2,
                    persistent_buffer_mode="exact_per_chunk",
                    sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                    runtime=runtime,
                )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def test_ring_joint_attention_gpt_oss_chunked_sliding_linear_topology_accuracy():
    """Validate the compact cyclic predecessor halo over a physical linear fabric."""
    chunk_size = 1024
    total_seq = 2 * chunk_size
    final_chunk = total_seq // chunk_size - 1
    model = replace(
        GPT_OSS_CHUNKED_MODEL,
        name="gpt_oss_chunked_sliding_linear",
        q_chunk_sizes=[64],
        seq_len=chunk_size,
    )

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, topology=Topology.Linear)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                batch_size=1,
                chunk_size=chunk_size,
                total_seq=total_seq,
                qk_configs=[(64, 128)],
                persistent_buffer_mode="exact_per_chunk",
                sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                runtime=runtime,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "window_multiplier, hops",
    [(2, 2), (4, 4)],
    ids=["two_hop", "four_hop"],
)
def test_ring_joint_attention_multi_hop_sliding_halo_linear_topology_accuracy(window_multiplier, hops):
    """Multi-hop sliding halo on an SP8 ring with linear fabric, where wrapping hops travel backward.

    A 1024-token chunk gives each rank a 128-token Q slab, so a 2x / 4x window needs two / four hops.
    On a BH Galaxy's two fabric links the four-hop case time-shares them, two hops per link.
    """
    chunk_size = 1024
    total_seq = 2 * chunk_size
    final_chunk = total_seq // chunk_size - 1
    model = replace(
        GPT_OSS_CHUNKED_MODEL,
        name=f"gpt_oss_chunked_sliding_linear_{hops}_hop",
        q_chunk_sizes=[64],
        seq_len=chunk_size,
    )

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, topology=Topology.Linear)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                batch_size=1,
                chunk_size=chunk_size,
                total_seq=total_seq,
                qk_configs=[(64, 128)],
                persistent_buffer_mode="exact_per_chunk",
                sliding_window_size=window_multiplier * GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                runtime=runtime,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_attention_gpt_oss_chunked_sliding_production_accuracy():
    """Validate the final 5K Q chunk against the 55K KV cache with the GPT-OSS sink and dtypes."""
    mesh_config = gpt_oss_chunked_mesh_config()
    final_chunk = GPT_OSS_CHUNKED_TOTAL_SEQ // GPT_OSS_CHUNKED_CHUNK_SIZE - 1
    with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
        run_ring_joint_sdpa_chunked(
            mesh_config,
            GPT_OSS_CHUNKED_MODEL,
            chunk_size=GPT_OSS_CHUNKED_CHUNK_SIZE,
            total_seq=GPT_OSS_CHUNKED_TOTAL_SEQ,
            qk_configs=[(GPT_OSS_Q_CHUNK_SIZE, GPT_OSS_K_CHUNK_SIZE)],
            persistent_buffer_mode="exact_per_chunk",
            sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
            use_attention_sink=True,
        )


def test_ring_joint_attention_gpt_oss_chunked_sliding_circular_cache_accuracy():
    """Production sliding+sink config read from the 2-slab CIRCULAR K/V cache of the bounded
    sliding-window layout: the chunk and its predecessor sit at slab g % 2 (after several wraps),
    logical_n / kv_actual_isl stay absolute, circular_kv_cache=True. Both slab parities run through
    ONE runtime: the first call creates the program, the second is a program-cache hit whose scalar
    runtime args must relocate the circular halo for a new logical_n and parity. Same reference as
    the unbounded production test."""
    mesh_config = gpt_oss_chunked_mesh_config()
    n_chunks = GPT_OSS_CHUNKED_TOTAL_SEQ // GPT_OSS_CHUNKED_CHUNK_SIZE
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        cache_entries = None
        for chunk in (n_chunks - 2, n_chunks - 1):  # slab parity g % 2 = 1, then 0
            with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(chunk)}):
                run_ring_joint_sdpa_chunked(
                    mesh_config,
                    GPT_OSS_CHUNKED_MODEL,
                    chunk_size=GPT_OSS_CHUNKED_CHUNK_SIZE,
                    total_seq=GPT_OSS_CHUNKED_TOTAL_SEQ,
                    qk_configs=[(GPT_OSS_Q_CHUNK_SIZE, GPT_OSS_K_CHUNK_SIZE)],
                    persistent_buffer_mode="exact_per_chunk",
                    sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                    use_attention_sink=True,
                    circular_kv_cache=True,
                    runtime=runtime,
                )
            if cache_entries is None:
                cache_entries = runtime.mesh_device.num_program_cache_entries()
                assert cache_entries > 0, "circular-cache dispatch did not populate the program cache"
            else:
                assert runtime.mesh_device.num_program_cache_entries() == cache_entries, (
                    "second circular-cache chunk (other slab parity) must hit the cached program, not "
                    "create a new one"
                )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def _zero_chunked_sdpa_inputs(runtime, tp_size, chunk_global, head_dim, nhq, nhk):
    """Zero (Q, K, V, persistent K buffer, persistent V buffer) for a chunked-shaped ring_joint call: Q one
    chunk, K/V two chunk slabs, sequence-sharded over SP and head-sharded over TP. For host-side validation
    tests, where only shapes matter."""
    mesh_device = runtime.mesh_device

    def zeros_on_mesh(shape, dtype, seq_sharded):
        dims = [None, None]
        if seq_sharded:
            dims[runtime.sp_axis] = 2
        if tp_size > 1:
            dims[runtime.tp_axis] = 1
        mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)
        return ttnn.from_torch(
            torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper
        )

    return (
        zeros_on_mesh((1, nhq, chunk_global, head_dim), ttnn.bfloat16, True),
        zeros_on_mesh((1, nhk, 2 * chunk_global, head_dim), ttnn.bfloat8_b, True),
        zeros_on_mesh((1, nhk, 2 * chunk_global, head_dim), ttnn.bfloat8_b, True),
        zeros_on_mesh((1, nhk, 128, head_dim), ttnn.bfloat8_b, False),
        zeros_on_mesh((1, nhk, 128, head_dim), ttnn.bfloat8_b, False),
    )


def test_ring_joint_circular_kv_cache_rejects_metadata_path(expect_error):
    """circular_kv_cache is rejected on the trace-safe metadata path (its halo derivation has no slab
    wrap and kv_actual_isl is clamped to the physical capacity). The check fires on the host before any
    value is read, so zero tensors of the right shapes (Q one chunk, K/V two chunk slabs) suffice."""
    mesh_config = gpt_oss_chunked_mesh_config()
    sp_size, tp_size = mesh_config.sp_size, mesh_config.tp_size
    chunk_global, head_dim = 256 * sp_size, 64
    nhq, nhk = 8 * tp_size, 1 * tp_size
    runtime = open_ring_joint_sdpa_runtime(mesh_config, num_global_semaphores=3)
    mesh_device = runtime.mesh_device
    try:
        tt_q, tt_k, tt_v, p_buf_k, p_buf_v = _zero_chunked_sdpa_inputs(
            runtime, tp_size, chunk_global, head_dim, nhq, nhk
        )
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, 0, chunk_global)
        with expect_error(RuntimeError, "does not support the trace-safe metadata path"):
            call_sdpa(
                tt_q,
                tt_k,
                tt_v,
                slot_id=tt_slot_id,
                kv_actual_isl_tensor=tt_kv_actual_isl,
                kv_cache_num_layers=1,
                kv_cache_layer_idx=0,
                logical_n=2 * chunk_global,
                is_causal=True,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=p_buf_v,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=runtime.sdpa_compute_grid,
                    q_chunk_size=64,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                ),
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
                sliding_window_size=128,
                circular_kv_cache=True,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_kv_valid_end_matches_unclamped():
    """ring_joint takes the same kv_valid_end_tensor as ring_mla (one kernel path). A valid end covering the
    real rows leaves them unchanged, and one tile past the cached prefix must change them: without that
    control an op that ignored the tensor would pass. The fallbacks and the NaN probe are covered by the
    ring_mla twin."""
    mesh_config = MESH_CONFIG
    sp_size = mesh_config.sp_size
    if sp_size < 2:
        pytest.skip(f"ring_joint requires at least 2 devices in ring, got SP={sp_size}")
    chunk_local, local_heads, d_k, d_v = 64, 4, 64, 32
    kv_actual_isl, new_actual_isl = 64, 96
    b, nhk = BATCH_SIZE, 1
    nhq = nhv = local_heads * mesh_config.tp_size
    logical_n = kv_actual_isl + new_actual_isl

    torch.manual_seed(1234)
    q_host, k_host, v_host, valid_rows, num_cache_slabs = build_kv_pad_rotation_inputs(
        fa_rand(b, nhk, kv_actual_isl, d_k),
        fa_rand(b, nhv, kv_actual_isl, d_v),
        fa_rand(b, nhq, new_actual_isl, d_k),
        fa_rand(b, nhk, new_actual_isl, d_k),
        fa_rand(b, nhv, new_actual_isl, d_v),
        kv_actual_isl,
        sp_size,
        chunk_local,
    )
    cache_seq_per_dev = num_cache_slabs * chunk_local

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    mesh_device = runtime.mesh_device
    try:
        mesh_shape = tuple(mesh_device.shape)
        q_dims = [None, None]
        q_dims[runtime.sp_axis] = 2
        if mesh_config.tp_size > 1:
            q_dims[runtime.tp_axis] = 1
        k_dims = [None, None]
        k_dims[runtime.sp_axis] = 2
        # nhk=1, so K and its persistent buffer stay TP-replicated while V follows Q.
        v_persistent_dims = [None, None]
        if mesh_config.tp_size > 1:
            v_persistent_dims[runtime.tp_axis] = 1

        def to_mesh(host, dims):
            return ttnn.from_torch(
                host,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
            )

        tt_q, tt_k, tt_v = to_mesh(q_host, q_dims), to_mesh(k_host, k_dims), to_mesh(v_host, q_dims)
        composer = ttnn.create_mesh_composer(
            mesh_device, ttnn.MeshComposerConfig(*(dim if dim is not None else -1 for dim in q_dims))
        )
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, slot_id=0, actual_start=kv_actual_isl)

        def run(kv_valid_end):
            p_buf_k = to_mesh(torch.zeros(b, nhk, sp_size * cache_seq_per_dev, d_k), [None, None])
            p_buf_v = to_mesh(torch.zeros(b, nhv, sp_size * cache_seq_per_dev, d_v), v_persistent_dims)
            fence_persistent_buffers(mesh_device)
            tt_out = call_sdpa(
                tt_q,
                tt_k,
                tt_v,
                logical_n,
                is_causal=True,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=p_buf_v,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
                slot_id=tt_slot_id,
                kv_actual_isl_tensor=tt_kv_actual_isl,
                kv_valid_end_tensor=kv_valid_end,
            )
            return ttnn.to_torch(tt_out, mesh_composer=composer)[:, :, valid_rows, :]

        unclamped = run(None)
        passed, pcc = comp_pcc(unclamped, run(_make_ring_mla_scalar_tensor(mesh_device, logical_n)), 0.9999)
        assert passed, f"kv_valid_end changed the real-row output: PCC={pcc}"

        early = _make_ring_mla_scalar_tensor(mesh_device, kv_actual_isl + 32)
        passed_early, pcc_early = comp_pcc(unclamped, run(early), 0.9999)
        assert (
            not passed_early
        ), f"kv_valid_end_tensor was ignored: an early valid end left the output unchanged, PCC={pcc_early}"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_kv_valid_end_rejects_invalid_use(expect_error):
    """Host-side rejections on the metadata path, all in one runtime (opening the mesh dominates the cost).
    The checks fire before any value is read, so zero tensors of the right shapes suffice. Covers
    kv_valid_end_tensor (needs the metadata path; one-element UINT32 DRAM; no sliding window) and, as the
    sibling rule, logical_n as a tensor."""
    mesh_config = gpt_oss_chunked_mesh_config()
    sp_size, tp_size = mesh_config.sp_size, mesh_config.tp_size
    chunk_global, head_dim = 256 * sp_size, 64
    runtime = open_ring_joint_sdpa_runtime(mesh_config, num_global_semaphores=3)
    mesh_device = runtime.mesh_device
    try:
        tt_q, tt_k, tt_v, p_buf_k, p_buf_v = _zero_chunked_sdpa_inputs(
            runtime, tp_size, chunk_global, head_dim, nhq=8 * tp_size, nhk=tp_size
        )
        tt_slot_id, tt_kv_actual_isl = _make_ring_mla_metadata(mesh_device, 0, chunk_global)
        metadata = {
            "slot_id": tt_slot_id,
            "kv_actual_isl_tensor": tt_kv_actual_isl,
            "kv_cache_num_layers": 1,
            "kv_cache_layer_idx": 0,
        }

        def scalar_tensor(values=(chunk_global,), dtype=ttnn.uint32, memory_config=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.from_torch(
                torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, len(values)),
                device=mesh_device,
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=memory_config,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

        def call(**kwargs):
            call_sdpa(
                tt_q,
                tt_k,
                tt_v,
                **{"logical_n": 2 * chunk_global, **kwargs},
                is_causal=True,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=p_buf_v,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=runtime.sdpa_compute_grid,
                    q_chunk_size=64,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                ),
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
            )

        cases = [
            (
                "requires the slot_id / kv_actual_isl metadata path",
                {
                    "kv_cache_batch_idx": 0,
                    "kv_actual_isl": 0,
                    "logical_n": chunk_global,
                    "kv_valid_end_tensor": scalar_tensor(),
                },
            ),
            (
                "kv_valid_end_tensor must have UINT32 dtype",
                {**metadata, "kv_valid_end_tensor": scalar_tensor(dtype=ttnn.int32)},
            ),
            (
                "kv_valid_end_tensor must contain exactly one element",
                {**metadata, "kv_valid_end_tensor": scalar_tensor((chunk_global, chunk_global))},
            ),
            (
                "kv_valid_end_tensor must be stored in DRAM",
                {**metadata, "kv_valid_end_tensor": scalar_tensor(memory_config=ttnn.L1_MEMORY_CONFIG)},
            ),
            (
                "kv_valid_end_tensor is incompatible with sliding-window attention",
                {**metadata, "kv_valid_end_tensor": scalar_tensor(), "sliding_window_size": 128},
            ),
            (
                "logical_n as a tensor is incompatible",
                {**metadata, "logical_n": _make_ring_mla_scalar_tensor(mesh_device, 2 * chunk_global)},
            ),
        ]
        for error, kwargs in cases:
            with expect_error(RuntimeError, error):
                call(**kwargs)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_attention_gpt_oss_chunked_full_causal_attention_sink_accuracy():
    """GPT-OSS-shaped full-attention layer: no window, but the same per-head sink as sliding layers."""
    chunk_size = 1024
    total_seq = 3 * chunk_size
    final_chunk = total_seq // chunk_size - 1
    model = replace(
        GPT_OSS_CHUNKED_MODEL,
        name="gpt_oss_chunked_full_causal_sink",
        q_chunk_sizes=[64],
        seq_len=chunk_size,
    )

    with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
        run_ring_joint_sdpa_chunked(
            gpt_oss_chunked_mesh_config(),
            model,
            chunk_size=chunk_size,
            total_seq=total_seq,
            qk_configs=[(64, 128)],
            persistent_buffer_mode="exact_per_chunk",
            use_attention_sink=True,
        )


@pytest.mark.parametrize(
    "nhq, nhk, nhv, supported",
    [
        # Supported head modes (mirror the device-op classification in ring_joint_sdpa_device_operation.cpp).
        (16, 16, 16, True),  # MHA
        (16, 1, 16, True),  # separate-V shared-K
        (16, 1, 1, True),  # GQA, one local KV head (production multicast case)
        (16, 2, 2, True),  # GQA, grouped KV (unicast-fallback case)
        (16, 4, 4, True),  # GQA, larger group count
        # Rejected: GQA ratio must divide evenly and K/V head counts must match.
        (16, 3, 3, False),  # nhq % nhk != 0
        (16, 5, 5, False),  # nhq % nhk != 0
        (16, 2, 4, False),  # nhk != nhv
        (16, 16, 1, False),  # NVH must equal NQH for shared-K, or NQH for GQA
        (16, 32, 32, False),  # nhk > nhq
    ],
)
def test_is_supported_ring_joint_head_mode(nhq, nhk, nhv, supported):
    """Lock the GQA head-mode acceptance contract that the test harness uses to skip and that the
    device op enforces via TT_FATAL (ring_joint_sdpa_device_operation.cpp head-relationship check).
    Pure host-side check — no device required."""
    assert is_supported_ring_joint_head_mode(nhq, nhk, nhv) == supported


@pytest.mark.parametrize(
    "use_attention_sink,include_joint_tensors,is_causal,expected_message",
    [
        (False, True, False, "GQA with joint tensors"),
        (True, True, True, "attention_sink does not support joint attention tensors"),
    ],
    ids=["gqa_joint", "sink_joint"],
)
def test_ring_joint_attention_gqa_with_joint_tensors_rejected(
    expect_error, use_attention_sink, include_joint_tensors, is_causal, expected_message
):
    """Validation-only coverage for GQA joints and unsupported attention-sink combinations."""
    mesh_config = MESH_CONFIG
    b, nhq, nhk, nhv, d = 1, 16, 2, 2, 128  # GQA grouped K/V (nhk == nhv < nhq)
    sq = 512 * mesh_config.sp_size
    joint_l = 32  # tile-aligned joint length

    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh_device = runtime.mesh_device
        sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
        mesh_shape = tuple(mesh_device.shape)
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)

        # Mirror the run helper's sharding so the gathered-buffer shape check (input_seq * ring_size)
        # passes and validation proceeds to the GQA-with-joint check.
        def sharded(t, shard_heads):
            dims = [None, None]
            dims[sp_axis] = 2  # shard inputs on the sequence dim
            if mesh_config.tp_size > 1 and shard_heads:
                dims[tp_axis] = 1
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
            )

        def persistent(t):
            dims = [None, None]  # seq NOT sharded: holds the gathered full sequence
            if mesh_config.tp_size > 1:
                dims[tp_axis] = 1
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
            )

        def replicated(t):
            return ttnn.from_torch(
                t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=replicate
            )

        tt_q = sharded(fa_rand(b, nhq, sq, d), shard_heads=True)
        tt_k = sharded(fa_rand(b, nhk, sq, d), shard_heads=True)
        tt_v = sharded(fa_rand(b, nhv, sq, d), shard_heads=True)
        # Joint tensors only need to exist with valid shapes to reach the validation checks.
        joint_q = replicated(fa_rand(b, nhq, joint_l, d)) if include_joint_tensors else None
        joint_k = replicated(fa_rand(b, nhk, joint_l, d)) if include_joint_tensors else None
        joint_v = replicated(fa_rand(b, nhv, joint_l, d)) if include_joint_tensors else None
        p_buf_k, p_buf_v = persistent(torch.zeros(b, nhk, sq, d)), persistent(torch.zeros(b, nhv, sq, d))
        tt_attention_sink = None
        if use_attention_sink:
            sink_shard_dims = [None, None]
            if mesh_config.tp_size > 1:
                sink_shard_dims[tp_axis] = 1
            tt_attention_sink = ttnn.from_torch(
                torch.zeros(1, nhq, 1, 1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=sink_shard_dims),
            )

        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=128,
            k_chunk_size=512,
            exp_approx_mode=False,
        )

        with expect_error(RuntimeError, expected_message):
            ttnn.transformer.ring_joint_scaled_dot_product_attention(
                tt_q,
                tt_k,
                tt_v,
                joint_q,
                joint_k,
                joint_v,
                persistent_output_buffer_k=p_buf_k,
                persistent_output_buffer_v=p_buf_v,
                joint_strategy="rear",
                logical_n=sq,
                is_causal=is_causal,
                is_balanced=False,
                attention_sink=tt_attention_sink,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def test_ring_joint_attention_minimax3_gqa_chunked_accuracy():
    """Small causal GQA chunked-prefill PCC gate for Minimax3 dims without the full 55k CPU reference."""
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS["minimax3_55k"],
        chunk_size=MINIMAX3_GQA_CHUNKED_ACCURACY_CHUNK_SIZE,
        total_seq=MINIMAX3_GQA_CHUNKED_ACCURACY_TOTAL_SEQ,
        qk_configs=[(128, 512)],
        persistent_buffer_mode="reuse_max",
    )


@pytest.mark.timeout(600)
def test_ring_joint_attention_minimax3_gqa_rotated_q_accuracy():
    """Validate rotated Q scheduling for GQA against the CPU reference."""
    # q32 gives 16 heads * (640 / 32) = 320 work units, leaving remainder chunks
    # on both 100 and 110 cores. This exercises GQA rotated-Q handoffs; the
    # existing q128 case has only 80 units and cannot activate rotation there.
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS["minimax3_55k"],
        chunk_size=MINIMAX3_GQA_CHUNKED_ACCURACY_CHUNK_SIZE,
        total_seq=MINIMAX3_GQA_CHUNKED_ACCURACY_TOTAL_SEQ,
        qk_configs=[(32, 512)],
        persistent_buffer_mode="reuse_max",
    )


@pytest.mark.parametrize("use_rotation", [False, True], ids=["static", "rotated"])
def test_ring_joint_balanced_overlapping_padding_and_causal_masks(use_rotation):
    """Local K padding and the balanced half boundary constrain the same K chunk."""
    # A single multicast row cannot rotate ownership; multiple rows exercise rotation.
    mesh_config = replace(MESH_CONFIG, grid_cols=3, grid_rows=MESH_CONFIG.sp_size if use_rotation else 1)
    model = replace(MODEL_CONFIGS["minimax3_gqa_smoke"], nhq=173, seq_len=64, is_balanced=True)
    run_ring_joint_sdpa_model_configs(mesh_config, model, qk_configs=[(32, 128)])


@pytest.mark.parametrize("is_balanced", [False, True], ids=["chunks", "pairs"])
def test_ring_joint_rotated_q_compact_runtime_args(is_balanced):
    """Large base ranges still rotate without overflowing the portable runtime-arg budget."""
    # Four SDPA cores keep the reference small while producing >= 86 chunks/core.
    # Explicit per-iteration base-ID lists would need > 341 writer args even on ring4.
    mesh_config = replace(MESH_CONFIG, grid_cols=3, grid_rows=2)
    model = replace(MODEL_CONFIGS["minimax3_gqa_smoke"], nhq=173, seq_len=128, is_balanced=is_balanced)
    run_ring_joint_sdpa_model_configs(mesh_config, model, qk_configs=[(64, 128)])


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "head_mode,q_chunk_size,k_chunk_size,local_q_pairs",
    [
        pytest.param("gqa", 64, 448, 8, id="gqa-base_one_pair-straddle"),
        pytest.param("gqa_sink", 32, 512, 15, id="gqa_sink-base_two_pairs-single_k"),
        pytest.param("mla", 32, 512, 15, id="mla-base_two_pairs-single_k"),
    ],
)
def test_ring_joint_balanced_rotated_q_pairs_accuracy_and_cache_reuse(
    q_chunk_size, k_chunk_size, local_q_pairs, head_mode
):
    """Whole-pair rotation preserves causal skips, padded multicast slots and final normalization.

    Q32/base-two also reduces a remote balanced K range from two chunks to one,
    requiring the writer to flush staging before its next restore prefetch.
    """
    local_heads = 17
    base_pairs, remainder = divmod(local_heads * local_q_pairs, MESH_CONFIG.sdpa_cores)
    assert base_pairs == (1 if local_q_pairs == 8 else 2)
    assert 0 < remainder < MESH_CONFIG.sdpa_cores - MESH_CONFIG.sdpa_cols
    assert remainder % MESH_CONFIG.sdpa_cols != 0
    local_seq = 2 * local_q_pairs * q_chunk_size
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    runtime.mesh_device.enable_program_cache()
    try:
        cache_entries = None
        # Two accuracy calls exercise cached runtime args; replay also checks semaphore resets.
        for num_iterations in (1, 1, 3):
            if head_mode == "mla":
                run_ring_mla_sdpa(
                    MESH_CONFIG,
                    1,
                    local_heads * MESH_CONFIG.tp_size,
                    1,
                    local_seq * MESH_CONFIG.sp_size,
                    576,
                    576,
                    512,
                    q_chunk_size,
                    k_chunk_size,
                    ttnn.bfloat16,
                    ttnn.bfloat8_b,
                    is_balanced=True,
                    num_iterations=num_iterations,
                    runtime=runtime,
                )
            else:
                model = replace(
                    MODEL_CONFIGS["minimax3_gqa_smoke"], nhq=local_heads, seq_len=local_seq, is_balanced=True
                )
                run_ring_joint_sdpa_model_configs(
                    MESH_CONFIG,
                    model,
                    qk_configs=[(q_chunk_size, k_chunk_size)],
                    use_attention_sink=head_mode == "gqa_sink",
                    num_iterations=num_iterations,
                    runtime=runtime,
                )
            if num_iterations == 1:
                current_entries = runtime.mesh_device.num_program_cache_entries()
                assert current_entries > 0
                if cache_entries is not None:
                    assert current_entries == cache_entries
                cache_entries = current_entries
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.parametrize("all_rows_have_remainder", [False, True], ids=["no_remainder", "all_rows_have_remainder"])
def test_ring_joint_balanced_nonmoving_q_pairs_accuracy(all_rows_have_remainder):
    """Retain the static paired allocation when rotating cannot free a multicast group."""
    local_heads = 2 * MESH_CONFIG.sdpa_cores - 1 if all_rows_have_remainder else MESH_CONFIG.sdpa_cores
    model = replace(MODEL_CONFIGS["minimax3_gqa_smoke"], nhq=local_heads, seq_len=128, is_balanced=True)
    run_ring_joint_sdpa_model_configs(MESH_CONFIG, model, qk_configs=[(64, 128)])


@pytest.mark.timeout(600)
@pytest.mark.parametrize("q_chunk_size", [32, 64], ids=["q32", "q64"])
@pytest.mark.parametrize("local_q_chunks", [8, 15], ids=["base_one", "base_two"])
def test_ring_joint_attention_rotated_q_sink_accuracy_and_cache_reuse(q_chunk_size, local_q_chunks):
    """Rotated chunks select their own head's sink once, on the last active iteration.

    Seventeen heads leave a partial multicast row on both QuietBox and Galaxy, so
    padded reader slots must not push sinks. The first prefill chunk has partial
    active ring masks; later chunks migrate ownership through the complete ring.
    """
    model = replace(MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS["minimax3_55k"], nhq=17)
    work_units = model.nhq * local_q_chunks
    base, remainder = divmod(work_units, MESH_CONFIG.sdpa_cores)
    assert base == (1 if local_q_chunks == 8 else 2)
    assert 0 < remainder < MESH_CONFIG.sdpa_cores - MESH_CONFIG.sdpa_cols
    assert remainder % MESH_CONFIG.sdpa_cols != 0
    chunk_size = local_q_chunks * q_chunk_size * MESH_CONFIG.sp_size
    sink_values = torch.linspace(-4.0, 12.0, model.nhq * MESH_CONFIG.tp_size).reshape(1, -1, 1, 1)
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    runtime.mesh_device.enable_program_cache()
    try:
        cache_entries = None
        # Reverse per-head values on a cached dispatch: ignoring sinks or using the
        # previous owner's head must fail the CPU-reference accuracy checks.
        for values in (sink_values, sink_values.flip(1)):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                chunk_size=chunk_size,
                total_seq=3 * chunk_size,
                qk_configs=[(q_chunk_size, 512)],
                persistent_buffer_mode="reuse_max",
                use_attention_sink=True,
                attention_sink_values=values,
                runtime=runtime,
            )
            current_entries = runtime.mesh_device.num_program_cache_entries()
            assert current_entries > 0
            if cache_entries is not None:
                assert current_entries == cache_entries, "Changing sink values must reuse the cached program"
            cache_entries = current_entries
        run_ring_joint_sdpa_chunked(
            MESH_CONFIG,
            model,
            chunk_size=chunk_size,
            total_seq=3 * chunk_size,
            qk_configs=[(q_chunk_size, 512)],
            persistent_buffer_mode="reuse_max",
            use_attention_sink=True,
            num_iterations=3,
            runtime=runtime,
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def run_ring_joint_non_causal(
    runtime,
    mesh_config,
    *,
    heads_per_chip,
    local_seq,
    pad_rows,
    q_chunk_size,
    k_chunk_size,
    kv_dtype=ttnn.bfloat16,
    use_attention_sink=False,
    sink_range=(-4.0, 12.0),
    program_config_kwargs=None,
    inputs=None,
    check_rows=None,
    timed_iterations=0,
    ccl_row=False,
    compute_kernel_config=None,
):
    """Runs non-causal ring SDPA (the last pad_rows rows are padding), checks it, returns (real-row output, ms/call).
    ccl_row: the all-gather runs row-major on the last core row below a full-width SDPA grid, not on the CCL column.
    compute_kernel_config: in place of the runtime's."""
    sp, tp = mesh_config.sp_size, mesh_config.tp_size
    nh, sq = heads_per_chip * tp, local_seq * sp
    logical_n = sq - pad_rows
    head_dim = 128 if inputs is None else inputs[0].shape[-1]
    mesh_device = runtime.mesh_device
    torch.manual_seed(1234)
    if inputs is None:
        inputs = tuple(fa_rand(1, nh, sq, head_dim) for _ in range(3))
    Q, K, V = inputs
    sink = None
    if use_attention_sink:
        sink = torch.linspace(*sink_range, nh).reshape(1, nh, 1, 1) / head_dim**-0.5  # the op takes sink / scale
        sink = sink.bfloat16().float()

    tp_dim = 1 if tp > 1 else None

    def to_device(t, dtype, seq_dim):
        dims = [None, None]
        dims[runtime.tp_axis], dims[runtime.sp_axis] = tp_dim, seq_dim
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

    tt_Q = to_device(Q, ttnn.bfloat16, 2)
    tt_K, tt_V = (to_device(t, kv_dtype, 2) for t in (K, V))
    gather_k, gather_v = (to_device(torch.zeros(1, nh, sq, head_dim), kv_dtype, None) for _ in range(2))
    fence_persistent_buffers(mesh_device)
    tt_sink = to_device(sink, ttnn.bfloat16, None) if sink is not None else None
    sdpa_grid, ccl_core_grid_offset = runtime.sdpa_compute_grid, None
    if ccl_row:
        full_grid = mesh_device.compute_with_storage_grid_size()
        sdpa_grid, ccl_core_grid_offset = (full_grid.x, full_grid.y - 1), (0, full_grid.y - 1)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=sdpa_grid,
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=False,
        **(program_config_kwargs or {}),
    )

    def run():
        return call_sdpa(
            tt_Q,
            tt_K,
            tt_V,
            logical_n,
            is_causal=False,
            is_balanced=False,
            p_buf_k=gather_k,
            p_buf_v=gather_v,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config or runtime.compute_kernel_config,
            ccl_semaphore_handles=runtime.ccl_semaphore_handles,
            num_links=runtime.num_links,
            sp_axis=runtime.sp_axis,
            mesh_device=mesh_device,
            topology=runtime.topology,
            worker_sub_device_id=runtime.worker_sub_device_id,
            ccl_column=runtime.ccl_column,
            attention_sink=tt_sink,
            ccl_core_grid_offset=ccl_core_grid_offset,
        )

    tt_out = run()
    ms = None
    if timed_iterations:
        ttnn.synchronize_device(mesh_device)
        start = time.perf_counter()
        for _ in range(timed_iterations):
            tt_out = run()
        ttnn.synchronize_device(mesh_device)
        ms = (time.perf_counter() - start) * 1000 / timed_iterations
    dims = [-1, -1]
    dims[runtime.tp_axis], dims[runtime.sp_axis] = 1, 2
    composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(*dims))
    out = ttnn.to_torch(tt_out, mesh_composer=composer).float()
    if "score_bound" in (program_config_kwargs or {}):  # the pad rows sharing tiles with real rows stay finite
        assert out[:, :, : -(-logical_n // 32) * 32].isfinite().all()
    out = out[:, :, :logical_n]

    rows = torch.arange(logical_n) if check_rows is None else torch.randperm(logical_n)[:check_rows].sort().values
    kv_ref = [t[:, :, :logical_n] for t in (K, V)]
    if kv_dtype == ttnn.bfloat8_b:  # compare with what the device holds
        kv_ref = [ttnn.to_torch(ttnn.from_torch(t, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT)) for t in kv_ref]
    ref = torch_sdpa_reference(*(t.bfloat16().float() for t in [Q[:, :, rows]] + kv_ref), attention_sink=sink)
    assert_pcc_rmse(
        ref.float(),
        out[:, :, rows],
        DEFAULT_PCC_THRESHOLD,
        DEFAULT_RMSE_THRESHOLD,
        f"non-causal ring SDPA {heads_per_chip}h x {sq - pad_rows} rows q{q_chunk_size} k{k_chunk_size} "
        f"kv {kv_dtype} sink {use_attention_sink} {program_config_kwargs or ''}",
    )
    if ms is not None:
        logger.info(f"non-causal ring SDPA {sq - pad_rows} rows {program_config_kwargs or ''}: {ms:.3f} ms per call")
    return out, ms


# padded: logical_n falls inside a tile, with partial Q and K chunks.
NON_CAUSAL_SHAPES = [(1024, 0, 128, 512), (608, 45, 128, 256)]
NON_CAUSAL_SHAPE_AXIS = dict(zip(["aligned", "padded"], NON_CAUSAL_SHAPES))


def ci_cases(axes, ci_ids):
    """pytest.params of the product of axes ({id: values}), ids joined with "-"; on CI only those in ci_ids."""
    cases = [
        pytest.param(*(v for _, vals in combo for v in vals), id="-".join(i for i, _ in combo))
        for combo in product(*(axis.items() for axis in axes))
    ]
    return [c for c in cases if os.environ.get("CI") != "true" or c.id in ci_ids]


@pytest.mark.parametrize(
    "kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {"sink": (ttnn.bfloat16, True), "bf8_kv": (ttnn.bfloat8_b, False), "bf8_kv_sink": (ttnn.bfloat8_b, True)},
            NON_CAUSAL_SHAPE_AXIS,
        ],
        {"sink-aligned", "bf8_kv_sink-padded"},
    ),
)
def test_ring_joint_attention_non_causal_sink_and_bf8_kv_accuracy(
    local_seq, pad_rows, q_chunk_size, k_chunk_size, kv_dtype, use_attention_sink
):
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        run_ring_joint_non_causal(
            runtime,
            MESH_CONFIG,
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=use_attention_sink,
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def score_bound(q, k):
    """scale * max|q| * max|k| over the bf16 rows: no scaled score q.k * scale exceeds it (Cauchy-Schwarz)."""
    norms = [t.bfloat16().float().norm(dim=-1).amax().item() for t in (q, k)]
    return norms[0] * norms[1] * q.shape[-1] ** -0.5


@pytest.mark.parametrize(
    "bound, kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {"tight": (None,), "max": (40.0,)},
            {"bf16": (ttnn.bfloat16, False), "bf16_sink": (ttnn.bfloat16, True), "bf8_kv_sink": (ttnn.bfloat8_b, True)},
            NON_CAUSAL_SHAPE_AXIS,
        ],
        {"tight-bf16-aligned", "tight-bf8_kv_sink-padded"},
    ),
)
def test_ring_joint_attention_score_bound_accuracy(
    local_seq, pad_rows, q_chunk_size, k_chunk_size, kv_dtype, use_attention_sink, bound, expect_error
):
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    # Gaussian inputs: the bound is ~2x the largest score (fa_rand's outlier rows would push it past the range).
    inputs = tuple(torch.randn(1, nh, sq, 128) for _ in range(3))
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        case = dict(
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=use_attention_sink,
            inputs=inputs,
        )
        bound = bound or float(math.ceil(score_bound(*inputs[:2])))
        run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bound}, **case)
        for bad in (80.5, 0.0, float("nan")):
            with expect_error(RuntimeError, "must be in"):
                run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bad}, **case)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def score_bound_edge_inputs(case, nh, sq):
    """(q, k, v, score_bound, sink_range). q, k = +-2 in their first 112 (q) or n (k) elements: the raw scores 4 n are
    exact in bf16, and the scaled ones +-0.354 n reach +-39.6."""
    d, width = 128, 112
    v = torch.randn(1, nh, sq, d)

    def rows(n):
        return 2.0 * (torch.arange(d) < n).float()

    def sign():
        return torch.randint(0, 2, (1, nh, sq, 1)).float() * 2 - 1

    u = rows(width).expand(1, nh, sq, d).contiguous()
    if case == "at_bound":  # every score is +B or -B
        return sign() * u, sign() * u, v, 4 * width * d**-0.5, (-4.0, 12.0)
    if case.startswith("near_minus_bound"):  # B = 40; the -u rows' scores are all in [-39.6, -35.4], exp inputs to -80
        sink_range = (-34.0, -26.0) if case.endswith("sink") else None  # comparable to those rows' sums
        return sign() * u, rows(torch.randint(100, width + 1, (1, nh, sq, 1))), v, 40.0, sink_range
    if case == "sink_above_bound":  # every score is 39.6 and scale * sink = 49 > B: the sink and the keys weigh alike
        return u, u, torch.randn(1, nh, 1, d).expand_as(v).contiguous(), 40.0, (49.0, 49.0)
    q, k, v = (torch.randn(1, nh, sq, 192) for _ in range(3))
    return q, k, v, float(math.ceil(score_bound(q, k))), (-4.0, 12.0)


@pytest.mark.parametrize(
    "case, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {c: (c,) for c in ("d192", "at_bound", "near_minus_bound", "near_minus_bound_sink", "sink_above_bound")},
            NON_CAUSAL_SHAPE_AXIS,
        ],
        {"at_bound-padded", "near_minus_bound_sink-padded"},
    ),
)
def test_ring_joint_attention_score_bound_edge_cases(case, local_seq, pad_rows, q_chunk_size, k_chunk_size):
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    q, k, v, bound, sink_range = score_bound_edge_inputs(case, nh, sq)
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        run_ring_joint_non_causal(
            runtime,
            MESH_CONFIG,
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            use_attention_sink=sink_range is not None,
            sink_range=sink_range or (0.0, 0.0),
            program_config_kwargs={"score_bound": bound},
            inputs=(q, k, v),
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


def score_bound_large_inputs(case, nh, sq):
    """(q, k, v, score_bound, sink_range) past B = 40. q, k = +-a in their first n elements: the raw scores a^2 n are
    exact in bf16, the scaled ones a^2 n / sqrt(128)."""
    d = 128
    v = torch.randn(1, nh, sq, d)

    def rows(a, n):
        return (a * (torch.arange(d) < n).float()).expand(1, nh, sq, d).contiguous()

    def sign():
        return torch.randint(0, 2, (1, nh, sq, 1)).float() * 2 - 1

    if case == "pm80":
        # every score is +-79.5 (9 x 100 / sqrt(128)) and B = 80: the -79.5 keys' exp inputs reach -159.5, the deepest
        # a bound of 80 allows (the approximate exp's output there is in (-2, 0], ReLU'd to 0); sinks >= B - 60
        return sign() * rows(3.0, 100), sign() * rows(3.0, 100), v, 80.0, (20.0, 28.0)
    if case == "small_z60":
        # scores of a few units under B = 60 with every sink at B - 60 = 0, the rule's edge: every exp input is near
        # -60, so the unnormalized sums are ~N e^-60 and 1/Z ~e^60 / N
        return 0.25 * torch.randn(1, nh, sq, d), 0.25 * torch.randn(1, nh, sq, d), v, 60.0, (0.0, 0.0)
    if case == "violated":
        # the rule broken: every score is -10 (1 x 113 / sqrt(128)) with B = 80, so every key's exp input is -90, and
        # the sink at -30 gives -110: each row's sum underflows and the outputs are wrong (the documented failure mode;
        # measured: zeros with bf8 K / V and matmul row sums, large finite values with the pack-thread sums)
        return -rows(1.0, 113), rows(1.0, 113), v, 80.0, (-30.0, -30.0)
    raise ValueError(case)


@pytest.mark.parametrize("prec", ["lossless", "lp"])
@pytest.mark.parametrize(
    "case, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {c: (c,) for c in ("pm80", "small_z60", "violated")},
            {"padded": (608, 45, 128, 256), "q384": (1536, 0, 384, 256)},
        ],
        {"pm80-q384", "small_z60-q384"},
    ),
)
def test_ring_joint_attention_score_bound_large(prec, case, local_seq, pad_rows, q_chunk_size, k_chunk_size):
    """score_bound past 40 (up to 80) with the caller's sink rule (scaled sink logit >= B - 60), in the MAGI-2
    lossless (HiFi2, bf16 K / V, pack-thread row sums) and low-precision (LoFi, bf8 K / V, matmul row sums)
    configurations: the deepest exp inputs a bound of 80 reaches, the smallest denominators the rule allows, and a
    broken rule (rows normalized from an underflowed sum: wrong, as documented)."""
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    q, k, v, bound, sink_range = score_bound_large_inputs(case, nh, sq)
    lp = prec == "lp"
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        kwargs = dict(
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=ttnn.bfloat8_b if lp else ttnn.bfloat16,
            use_attention_sink=True,
            sink_range=sink_range,
            program_config_kwargs={
                "score_bound": bound,
                "interleave_pv": True,
                "stream_scores": True,
                "accumulate_in_place": True,
                "matmul_row_sums": lp,
            },
            inputs=(q, k, v),
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                runtime.mesh_device.arch(),
                math_fidelity=ttnn.MathFidelity.LoFi if lp else ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
            ),
        )
        if case == "violated":
            with pytest.raises(AssertionError) as err:
                run_ring_joint_non_causal(runtime, MESH_CONFIG, **kwargs)
            logger.info(f"score_bound {bound} with the sink rule broken: {str(err.value).splitlines()[0][:200]}")
        else:
            run_ring_joint_non_causal(runtime, MESH_CONFIG, **kwargs)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {"bf16": (ttnn.bfloat16, False), "bf8_kv_sink": (ttnn.bfloat8_b, True)},
            # q384: 12-tile Q chunks, several P@V row groups inside the QK^T phase (k256: bf16 K / V fit L1); padded: masked
            # K chunks
            {**NON_CAUSAL_SHAPE_AXIS, "q384": (1536, 0, 384, 256), "q384_padded": (1536, 45, 384, 256)},
        ],
        {"bf16-q384_padded", "bf8_kv_sink-q384"},
    ),
)
def test_ring_joint_attention_score_bound_interleave_pv(
    kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size, expect_error
):
    """interleave_pv only reorders the work and stream_scores only shrinks the score buffer: outputs byte-identical to
    score_bound without them."""
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    inputs = tuple(torch.randn(1, nh, sq, 128) for _ in range(3))
    bound = float(math.ceil(score_bound(*inputs[:2])))
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        case = dict(
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=use_attention_sink,
            inputs=inputs,
        )
        off, _ = run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bound}, **case)
        on, _ = run_ring_joint_non_causal(
            runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bound, "interleave_pv": True}, **case
        )
        assert torch.equal(on, off)
        streamed, _ = run_ring_joint_non_causal(
            runtime,
            MESH_CONFIG,
            program_config_kwargs={"score_bound": bound, "interleave_pv": True, "stream_scores": True},
            **case,
        )
        assert torch.equal(streamed, off)
        with expect_error(RuntimeError, "interleave_pv needs score_bound"):
            run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"interleave_pv": True}, **case)
        with expect_error(RuntimeError, "stream_scores needs interleave_pv"):
            run_ring_joint_non_causal(
                runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bound, "stream_scores": True}, **case
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi], ids=["hifi2", "lofi"])
@pytest.mark.parametrize(
    "kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {"bf16": (ttnn.bfloat16, False), "bf8_kv_sink": (ttnn.bfloat8_b, True)},
            {**NON_CAUSAL_SHAPE_AXIS, "q384": (1536, 0, 384, 256), "q384_padded": (1536, 45, 384, 256)},
        ],
        {"bf16-padded", "bf8_kv_sink-q384"},
    ),
)
def test_ring_joint_attention_score_bound_matmul_row_sums(
    fidelity, kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size, expect_error
):
    """matmul_row_sums: the row sums from P x a column of ones on the math thread. The outputs match the pack-thread
    sums' up to the sums' rounding, at HiFi2 and LoFi, alone and with interleave_pv / stream_scores (each also checked
    against torch inside run_ring_joint_non_causal)."""
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    inputs = tuple(torch.randn(1, nh, sq, 128) for _ in range(3))
    bound = float(math.ceil(score_bound(*inputs[:2])))
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        case = dict(
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=use_attention_sink,
            inputs=inputs,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                runtime.mesh_device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=False
            ),
        )
        pack, _ = run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"score_bound": bound}, **case)
        for extra in ({}, {"interleave_pv": True}, {"interleave_pv": True, "stream_scores": True}):
            kwargs = {"score_bound": bound, "matmul_row_sums": True, **extra}
            out, _ = run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs=kwargs, **case)
            assert_pcc_rmse(pack, out, 0.9999, None, f"matmul_row_sums {extra} vs pack-thread sums")
        with expect_error(RuntimeError, "matmul_row_sums needs score_bound"):
            run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs={"matmul_row_sums": True}, **case)
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi], ids=["hifi2", "lofi"])
@pytest.mark.parametrize(
    "kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [
            {"bf16": (ttnn.bfloat16, False), "bf8_kv_sink": (ttnn.bfloat8_b, True)},
            # q384: one Q chunk per core (the in-place path); aligned / padded: several per core (ignored there)
            {**NON_CAUSAL_SHAPE_AXIS, "q384": (1536, 0, 384, 256), "q384_padded": (1536, 45, 384, 256)},
        ],
        {"bf16-padded", "bf8_kv_sink-q384"},
    ),
)
def test_ring_joint_attention_score_bound_accumulate_in_place(
    fidelity, kv_dtype, use_attention_sink, local_seq, pad_rows, q_chunk_size, k_chunk_size, expect_error
):
    """accumulate_in_place: each K chunk's P@V (and with matmul_row_sums its row sums) L1-accumulated onto the
    running state instead of a second buffer plus an add pass. The packer adds the same two values either way:
    outputs byte-identical, two calls each (the program cache)."""
    nh, sq = 4 * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
    torch.manual_seed(1234)
    inputs = tuple(torch.randn(1, nh, sq, 128) for _ in range(3))
    bound = float(math.ceil(score_bound(*inputs[:2])))
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        case = dict(
            heads_per_chip=4,
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=use_attention_sink,
            inputs=inputs,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                runtime.mesh_device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=False
            ),
        )
        for extra in (
            {},
            {"interleave_pv": True, "stream_scores": True},
            {"interleave_pv": True, "stream_scores": True, "matmul_row_sums": True},
            {"matmul_row_sums": True},
        ):
            base = {"score_bound": bound, **extra}
            ref, _ = run_ring_joint_non_causal(runtime, MESH_CONFIG, program_config_kwargs=base, **case)
            for _ in range(2):
                out, _ = run_ring_joint_non_causal(
                    runtime, MESH_CONFIG, program_config_kwargs={**base, "accumulate_in_place": True}, **case
                )
                assert torch.equal(out, ref), f"accumulate_in_place {extra}: not byte-identical"
        with expect_error(RuntimeError, "accumulate_in_place needs score_bound"):
            run_ring_joint_non_causal(
                runtime, MESH_CONFIG, program_config_kwargs={"accumulate_in_place": True}, **case
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize(
    "heads_per_chip, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    [(6, 7232, 244, 192, 512), (10, 9472, 0, 256, 512)],
    ids=["h6_n7232", "h10_n9472"],
)
@pytest.mark.parametrize("kv_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["kv_bf16", "kv_bf8"])
def test_ring_joint_attention_score_bound_perf(
    heads_per_chip, local_seq, pad_rows, q_chunk_size, k_chunk_size, kv_dtype
):
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        nh, sq = heads_per_chip * MESH_CONFIG.tp_size, local_seq * MESH_CONFIG.sp_size
        torch.manual_seed(1234)
        inputs = tuple(torch.randn(1, nh, sq, 128) for _ in range(3))
        bound = float(math.ceil(score_bound(*inputs[:2])))
        variants = {"online": None, f"score_bound {bound:g}": {"score_bound": bound}}
        times = {name: [] for name in variants}
        for _ in range(2):
            for name, kwargs in variants.items():
                _, ms = run_ring_joint_non_causal(
                    runtime,
                    MESH_CONFIG,
                    heads_per_chip=heads_per_chip,
                    local_seq=local_seq,
                    pad_rows=pad_rows,
                    q_chunk_size=q_chunk_size,
                    k_chunk_size=k_chunk_size,
                    kv_dtype=kv_dtype,
                    use_attention_sink=True,
                    program_config_kwargs=kwargs,
                    inputs=inputs,
                    check_rows=256,
                    timed_iterations=10,
                )
                times[name].append(round(ms, 3))
        logger.info(f"score_bound perf {nh} heads x {sq - pad_rows} rows kv {kv_dtype}: ms per call {times}")
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.parametrize(
    "kv_dtype, local_seq, pad_rows, q_chunk_size, k_chunk_size",
    ci_cases(
        [{"sink": (ttnn.bfloat16,), "bf8_kv_sink": (ttnn.bfloat8_b,)}, NON_CAUSAL_SHAPE_AXIS], {"bf8_kv_sink-padded"}
    ),
)
def test_ring_joint_attention_ccl_row_cores_sink_and_bf8_kv(local_seq, pad_rows, q_chunk_size, k_chunk_size, kv_dtype):
    """ccl_row_sdpa_start_x with an attention sink and bf16 or bf8 K / V: every SDPA core, the CCL row's included, gets
    Q chunks, and the output equals the rectangle's byte for byte."""
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        grid = runtime.mesh_device.compute_with_storage_grid_size()
        start_x = 2 * runtime.num_links  # the all-gather takes 2 cores per link
        workers = grid.x * (grid.y - 1) + grid.x - start_x
        case = dict(
            heads_per_chip=math.ceil(workers / math.ceil(local_seq / q_chunk_size)),
            local_seq=local_seq,
            pad_rows=pad_rows,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            kv_dtype=kv_dtype,
            use_attention_sink=True,
            ccl_row=True,
        )
        rectangle, _ = run_ring_joint_non_causal(runtime, MESH_CONFIG, **case)
        with_ccl_row, _ = run_ring_joint_non_causal(
            runtime, MESH_CONFIG, program_config_kwargs={"ccl_row_sdpa_start_x": start_x}, **case
        )
        assert torch.equal(rectangle, with_ccl_row), "the CCL row's cores changed the output"
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("v_tiles", [16, 17], ids=["v512", "v544_tail"])
def test_ring_mla_split_accumulation_cancellation(v_tiles):
    """Cancellation across 256-row blocks, K640 and a final 32-row K tail.

    Q reads only the non-V features, so opposite V blocks have matching logits.
    Exactly representable K/V values keep BFP8 quantization from dominating cancellation.
    V544 also exercises a full DST batch followed by one output-column tile.
    """
    d_v = v_tiles * 32
    model = replace(
        RING_MLA_CHUNKED_MODEL_CONFIGS["kimi_k3"],
        nhq=8,
        nhv=8,
        d_q=576,
        d_k=576,
        d_v=d_v,
        kv_dtype=ttnn.bfloat8_b,
    )
    chunk_size = 672 * MESH_CONFIG.sp_size
    generator = torch.Generator().manual_seed(71)
    q = torch.zeros(1, 8, chunk_size, 576)
    q[..., d_v:] = torch.randn(1, 8, chunk_size, 576 - d_v, generator=generator) * 0.25
    pattern = torch.randint(-16, 17, (1, 1, 256, 576), generator=generator).float() / 16
    rows = torch.arange(chunk_size)
    kv = pattern[:, :, rows % 256, :].clone()
    signs = torch.where((rows // 256) % 2 == 0, 1.0, -1.0).view(1, 1, -1, 1)
    kv[..., :d_v] = kv[..., :d_v] * signs + 0.03125
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, reserve_llk_kernel_config=False)
    try:
        with mock.patch(f"{__name__}.fa_rand", side_effect=[q, kv]):
            duration_ns, _ = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    chunk_size=chunk_size,
                    total_seq=chunk_size,
                    qk_configs=[(32, 640)],
                    use_ring_mla=True,
                    rmse_threshold=0.01,
                    runtime=runtime,
                    reserve_llk_kernel_config=False,
                ),
            )
        logger.info(f"Cancellation V{d_v}, K640 + K32 tail: {duration_ns / 1e6:.3f} ms")
    finally:
        close_ring_joint_sdpa_runtime(runtime)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("q_chunk_size,k_chunk_size", [(32, 640), (64, 448)], ids=["q32", "q64_pack_unpack"])
def test_ring_mla_rotated_q_accuracy_and_determinism(q_chunk_size, k_chunk_size):
    """Exercise shared-K rotation, accumulator handoffs, and cached replay against a CPU reference.

    q64/k448 pins the PACK-to-UNPACK race: QK uses one tile row per subblock while
    the V matmul reads two. Galaxy covers eight active ordinals in the completion
    bitmap; QuietBox covers four. Replays check that teardown clears the bitmap.
    """
    chunk_size = 640 * MESH_CONFIG.sp_size
    model = RING_MLA_CHUNKED_MODEL_CONFIGS["kimi_k3"]
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, reserve_llk_kernel_config=False)
    runtime.mesh_device.enable_program_cache()
    try:
        for num_iterations in (1, 3):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                chunk_size=chunk_size,
                total_seq=3 * chunk_size,
                qk_configs=[(q_chunk_size, k_chunk_size)],
                persistent_buffer_mode="reuse_max",
                use_ring_mla=True,
                num_iterations=num_iterations,
                runtime=runtime,
                reserve_llk_kernel_config=False,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("q_chunk_size,k_chunk_size", [(32, 640), (64, 448)], ids=["q32", "q64"])
def test_ring_mla_rotated_q_base_two_restore_accuracy_and_determinism(q_chunk_size, k_chunk_size):
    """Fixed slot 1 switches LAST/INNER tags when a core gains or loses a remainder."""
    local_heads = 16
    local_q_chunks = 15  # 240 work units: base=2 with a moving remainder on 100/110 cores.
    assert 2 * MESH_CONFIG.sdpa_cores < local_heads * local_q_chunks < 3 * MESH_CONFIG.sdpa_cores
    chunk_size = local_q_chunks * q_chunk_size * MESH_CONFIG.sp_size
    model = replace(RING_MLA_CHUNKED_MODEL_CONFIGS["kimi_k3"], nhq=local_heads, nhv=local_heads)
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, reserve_llk_kernel_config=False)
    runtime.mesh_device.enable_program_cache()
    try:
        for num_iterations in (1, 3):
            run_ring_joint_sdpa_chunked(
                MESH_CONFIG,
                model,
                chunk_size=chunk_size,
                total_seq=3 * chunk_size,
                qk_configs=[(q_chunk_size, k_chunk_size)],
                persistent_buffer_mode="reuse_max",
                use_ring_mla=True,
                num_iterations=num_iterations,
                runtime=runtime,
                reserve_llk_kernel_config=False,
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("all_rows_have_remainder", [False, True], ids=["even", "all_rows_have_remainder"])
def test_ring_mla_nonmoving_q_split_accuracy(all_rows_have_remainder):
    """Non-moving schedules retain static allocation, including single-Q L1 persistence.

    The third prefill chunk also crosses two cache-slab boundaries within one K chunk;
    causal masking must account for both global-position jumps.
    """
    chunk_size = 64 * MESH_CONFIG.sp_size
    local_heads = 2 * MESH_CONFIG.sdpa_cores - 1 if all_rows_have_remainder else MESH_CONFIG.sdpa_cores
    model = replace(RING_MLA_CHUNKED_MODEL_CONFIGS["kimi_k3"], nhq=local_heads, nhv=local_heads)
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        model,
        chunk_size=chunk_size,
        total_seq=3 * chunk_size,
        qk_configs=[(64, 448)],
        persistent_buffer_mode="reuse_max",
        use_ring_mla=True,
        reserve_llk_kernel_config=False,
    )


@pytest.mark.timeout(600)
def test_ring_mla_rotated_q_partial_mask_cache_reuse():
    """Rotate 128 Q chunks over 100/110 cores while KV padding changes the active mask.

    The helper checks numerical output, bit-exact replay, and an unchanged program-cache
    entry count as the prefix grows from a partial ring to all active iterations.
    """
    run_ring_mla_sdpa_chunked_kv_actual_isl_reuse_max_case(
        MESH_CONFIG, chunk_size_local=256, local_heads=16, num_chunks=5, num_iterations=3
    )


def test_ring_joint_attention_minimax3_gqa_full_causal_attention_sink_accuracy_and_determinism():
    """Balanced M3 full-causal GQA consumes sinks without the sliding-window specialization."""
    model = replace(MODEL_CONFIGS["minimax3_gqa_smoke"], name="minimax3_gqa_full_causal_sink", seq_len=512)
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    runtime.mesh_device.enable_program_cache()
    try:
        # Accuracy covers the balanced normalize-only path on the final ring iteration.
        run_ring_joint_sdpa_model_configs(
            MESH_CONFIG,
            model,
            qk_configs=[(128, 256)],
            runtime=runtime,
            use_attention_sink=True,
        )
        cache_entries = runtime.mesh_device.num_program_cache_entries()
        assert cache_entries > 0, "full-causal attention-sink dispatch did not populate the program cache"
        # A fresh sink allocation on the cached program validates runtime-address rebinding.
        run_ring_joint_sdpa_model_configs(
            MESH_CONFIG,
            model,
            qk_configs=[(128, 256)],
            runtime=runtime,
            use_attention_sink=True,
            do_check=False,
        )
        assert runtime.mesh_device.num_program_cache_entries() == cache_entries
        # The deterministic replay below also adds device comparison programs to the cache.
        run_ring_joint_sdpa_model_configs(
            MESH_CONFIG,
            model,
            qk_configs=[(128, 256)],
            runtime=runtime,
            use_attention_sink=True,
            do_check=False,
            num_iterations=3,
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


def test_ring_joint_attention_minimax3_gqa_chunked_reuse_kv_hang_regression():
    """Liveness gate for the RingJointSDPA cross-call chunked-prefill hang.

    GQA chunked prefill reusing one oversized KV buffer: successive chunks share one cached program
    while logical_n grows. Before the idle-core cache-hit patch, an idle core kept a stale
    active_ring_iter_mask and skipped a ring iter the injector still multicast to, hanging forever.

    Runs only on bh_quietbox_2 (QuietBox 2, 4 chips, single ring sp_size=4). The hang needs an
    idle core inside an active row-wide mcast row; on the fixed 10x10 grid that requires
    all_heads_num_q_chunks = NH*ceil(640/q_chunk) to not be a multiple of the row width. Production
    q=128 -> 80 = full rows (idle cores only in fully-idle rows, never hangs); q=320 -> 32 leaves a
    partial active row of 8 idle cores that reproduces it. Verified: hangs without the patch, passes
    with it. reuse_kv_buffer permutes the output, so this is liveness-only (do_check=False).
    """
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS["minimax3_55k"],
        chunk_size=CHUNKED_PREFILL_CHUNK_SIZE,
        qk_configs=[(320, 512)],
        persistent_buffer_mode="reuse_max",
        do_check=False,
        reuse_kv_buffer=True,
    )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("reuse_kv_buffer", [False, True], ids=["fresh_kv", "reuse_kv"])
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    CHUNKED_TEST_CONFIGS,
    ids=CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_joint_attention_chunked_perf_impl(model_name, qk_configs, chunk_size, reuse_kv_buffer):
    """Classic separate-K/V ring joint SDPA chunked prefill without the CPU reference (profiled by
    test_ring_joint_attention_create_chunked_perf_table). reuse_kv: one oversized cache reused across
    chunks; fresh_kv: a per-chunk right-sized input."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        CHUNKED_PREFILL_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        persistent_buffer_mode="reuse_max",
        do_check=False,
        reuse_kv_buffer=reuse_kv_buffer,
    )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("reuse_kv_buffer", [False, True], ids=["fresh_kv", "reuse_kv"])
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    MINIMAX3_GQA_CHUNKED_TEST_CONFIGS,
    ids=MINIMAX3_GQA_CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_joint_attention_minimax3_gqa_chunked_perf_impl(model_name, qk_configs, chunk_size, reuse_kv_buffer):
    """Minimax3 GQA chunked prefill without the CPU reference. This mirrors the Kimi chunked
    perf harness but uses one KV head per TP shard."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        persistent_buffer_mode="reuse_max",
        do_check=False,
        reuse_kv_buffer=reuse_kv_buffer,
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    RING_MLA_CHUNKED_TEST_CONFIGS,
    ids=RING_MLA_CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_mla_chunked_accuracy(model_name, qk_configs, chunk_size):
    """Validate ring_mla (latent V) chunked prefill with reusable max-sized K/V buffers."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        RING_MLA_CHUNKED_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        persistent_buffer_mode="reuse_max",
        use_ring_mla=True,
        reserve_llk_kernel_config=False,
    )


# Perf-profiling twin of test_ring_mla_chunked_accuracy: identical device work, but do_check=False
# skips the O(total_seq^2) CPU torch reference so the run fits the profiler timeout.
# Kept for the Tracy perf table generator.
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("reuse_kv_buffer", [False, True], ids=["fresh_kv", "reuse_kv"])
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    RING_MLA_CHUNKED_TEST_CONFIGS,
    ids=RING_MLA_CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_mla_chunked_perf_impl(model_name, qk_configs, chunk_size, reuse_kv_buffer):
    """ring_mla chunked prefill without the CPU reference (profiled by the perf table and check).
    reuse_kv: one oversized cache reused across chunks; fresh_kv (what the CI perf check profiles):
    a per-chunk right-sized input."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        RING_MLA_CHUNKED_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        persistent_buffer_mode="reuse_max",
        use_ring_mla=True,
        do_check=False,
        reuse_kv_buffer=reuse_kv_buffer,
    )


# === TEST 7: CHUNKED-PREFILL DETERMINISM ===
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    CHUNKED_TEST_CONFIGS,
    ids=CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_joint_attention_sdpa_chunked_determinism(model_name, qk_configs, chunk_size):
    """Run each chunked prefill step 3 times and require bit-exact per-chunk outputs."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        CHUNKED_PREFILL_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        num_iterations=3,
    )


@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    MINIMAX3_GQA_CHUNKED_TEST_CONFIGS,
    ids=MINIMAX3_GQA_CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_joint_attention_minimax3_gqa_chunked_determinism(model_name, qk_configs, chunk_size):
    """Run the Minimax3 final chunk three times and require bit-exact output. The final chunk is
    the production-shaped 5k Q chunk attending to the full 55k K/V cache on Galaxy."""
    mesh_config = MESH_CONFIG
    n_chunks = CHUNKED_PREFILL_TOTAL_SEQ // chunk_size
    final_chunk = n_chunks - 1

    with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
        run_ring_joint_sdpa_chunked(
            mesh_config,
            MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS[model_name],
            chunk_size=chunk_size,
            qk_configs=qk_configs,
            num_iterations=3,
        )


@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,qk_configs",
    RING_MLA_CHUNKED_TEST_CONFIGS,
    ids=RING_MLA_CHUNKED_TEST_CONFIG_IDS,
)
def test_ring_mla_chunked_determinism(model_name, qk_configs, chunk_size):
    """Run each ring_mla chunked prefill step 3 times and require bit-exact per-chunk outputs."""
    mesh_config = MESH_CONFIG

    run_ring_joint_sdpa_chunked(
        mesh_config,
        RING_MLA_CHUNKED_MODEL_CONFIGS[model_name],
        chunk_size=chunk_size,
        qk_configs=qk_configs,
        num_iterations=3,
        use_ring_mla=True,
        reserve_llk_kernel_config=False,
    )


# === TEST 8: CHUNKED-PREFILL PERF TABLE (skipped on CI) ===
def _run_chunked_perf_table(
    mesh_config,
    model,
    model_name,
    q_chunk_size,
    k_chunk_size,
    chunk_size,
    accuracy_test_name,
    subdir,
    label,
    id_suffix="",
    chunk_indices=None,
    print_prefill_summary=False,
):
    """Run chunked prefill once with tracy and print a per-chunk math-util table.

    Global-attention work is rectangle (Q_chunk vs prefix K/V, non-causal) + triangle
    (Q_chunk vs current K/V, causal half). Sliding-window work is capped by the model window.

    accuracy_test_name selects which chunked-accuracy test the profiler subprocess drives
    (classic separate-K/V vs the ring_mla latent-V fork); everything else is identical.

    chunk_indices profiles only those chunks; it must match the subset the profiled test runs.
    print_prefill_summary adds the whole prefill's SDPA time and math util, measured or interpolated from chunk_indices.
    """
    from tracy.process_model_log import run_device_profiler

    ring_size = mesh_config.sp_size

    if ring_size < 2:
        pytest.skip(f"Ring joint chunked prefill requires at least 2 devices, got {ring_size}")

    total_seq = model.total_seq or CHUNKED_PREFILL_TOTAL_SEQ
    n_chunks = total_seq // chunk_size

    # Single-chunk mode: when RING_JOINT_CHUNKED_CHUNK_ID is set, the accuracy subprocess
    # runs only that chunk, so we profile/report just that one. The env var is inherited by
    # the run_device_profiler subprocess.
    only_chunk = get_chunked_only_chunk_id(n_chunks)
    if only_chunk is not None:
        chunk_indices = [only_chunk]
    elif chunk_indices is not None:
        chunk_indices = sorted(set(chunk_indices))
    else:
        chunk_indices = list(range(n_chunks))
    num_profiled = len(chunk_indices)

    config_id = f"{get_test_case_id(model, q_chunk_size, k_chunk_size)}-chunk{chunk_size}{id_suffix}"
    command = f"pytest tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py::{accuracy_test_name}[{config_id}]"

    float_cols = ["CORE COUNT", "DEVICE KERNEL DURATION [ns]", "PM FPU UTIL (%)"]
    cols = ["ATTRIBUTES"]

    run_device_profiler(command, subdir, device_analysis_types=["device_kernel_duration"])
    r = post_process_ops_log(
        subdir,
        float_columns=float_cols,
        columns=cols,
        op_name="RingJointSDPADeviceOperation",
        sum_vals=False,
        has_signposts=False,
    )

    durations = r["DEVICE KERNEL DURATION [ns]"].tolist()
    core_counts = r["CORE COUNT"].tolist()
    fpu_util_col = r.get("PM FPU UTIL (%)", [])

    # Tracy emits one entry per (chunk, device). Group every devs_per_chunk consecutive
    # entries into a chunk and take the max duration (critical path: chunk completes when
    # the slowest device finishes).
    assert (
        len(durations) % num_profiled == 0
    ), f"RingJointSDPADeviceOperation entry count ({len(durations)}) is not a multiple of profiled chunks ({num_profiled})"
    devs_per_chunk = len(durations) // num_profiled
    expected_devs = mesh_config.tp_size * mesh_config.sp_size
    assert (
        devs_per_chunk == expected_devs
    ), f"Expected {expected_devs} entries per chunk (tp_size * sp_size), got {devs_per_chunk}"

    chunk_durations = [max(durations[s * devs_per_chunk : (s + 1) * devs_per_chunk]) for s in range(num_profiled)]
    chunk_core_counts = [
        max(int(c) for c in core_counts[s * devs_per_chunk : (s + 1) * devs_per_chunk]) for s in range(num_profiled)
    ]

    q_per_dev = chunk_size // ring_size
    # model.nhq is PER RING, and heads-per-ring == heads-per-device (heads shard across tp_axis).
    nh_per_dev = model.nhq
    d_q, d_v = model.d_q, model.d_v
    constants = ARCH_CONSTANTS["blackhole"]
    clock_ghz = constants["clock_ghz"]
    # ARCH_CONSTANTS uses a HiFi2 baseline; LoFi has twice the modeled matmul peak throughput.
    flops_per_cycle_per_core = constants["mm_flops_per_cycle_per_core"] * get_matmul_peak_multiplier(model)

    def useful_chunk_flops(i):
        if model.sliding_window_size is None:
            # Rectangle: Q_chunk (q_per_dev rows on this device) vs prefix K/V (i * chunk_size rows), non-causal.
            rect_flops = 2 * q_per_dev * i * chunk_size * (d_q + d_v) * nh_per_dev
            # Triangle: Q_chunk vs current chunk K/V, causal => c*c/2 valid (q,k) pairs.
            tri_flops = q_per_dev * chunk_size * (d_q + d_v) * nh_per_dev
            return rect_flops + tri_flops
        effective_kv = min(model.sliding_window_size, (i + 1) * chunk_size)
        return 2 * q_per_dev * effective_kv * (d_q + d_v) * nh_per_dev

    per_chunk_rows = []
    for slot, (dur_ns, ccount) in enumerate(zip(chunk_durations, chunk_core_counts)):
        i = chunk_indices[slot]
        prefix_k = i * chunk_size
        chunk_flops = useful_chunk_flops(i)

        # Strip CCL contribution: round measured core count down to multiple of grid_rows.
        effective_cores = (ccount // mesh_config.grid_rows) * mesh_config.grid_rows
        cycles = dur_ns * clock_ghz
        theoretical_flops = effective_cores * cycles * flops_per_cycle_per_core
        util = (chunk_flops / theoretical_flops) * 100 if theoretical_flops > 0 else 0.0

        per_chunk_rows.append(
            {
                "chunk": i,
                "logical_n": (i + 1) * chunk_size,
                "prefix_k": prefix_k,
                "duration_ns": int(dur_ns),
                "cores": effective_cores,
                "chunk_flops": chunk_flops,
                "util": util,
            }
        )

    print(f"\n{'='*130}")
    print(
        f"{label} Per-Chunk Math Util: model={model_name}, "
        f"q_chunk={q_chunk_size}, k_chunk={k_chunk_size}, chunk_size={chunk_size}, total_seq={total_seq}"
    )
    print(f"Architecture: {mesh_config.arch_type}, Ring size: {ring_size}, TP size: {mesh_config.tp_size}")
    print(f"Per-device per-chunk Q rows: {q_per_dev}, heads/device: {nh_per_dev}, d_q={d_q}, d_v={d_v}")
    print(f"{'='*130}")
    header = "| Chunk | logical_n | prefix_K | Duration (ms) | Cores | Chunk FLOPs (G) | Math Util |"
    sep = "|-------|-----------|----------|---------------|-------|-----------------|-----------|"
    print(header)
    print(sep)
    for row in per_chunk_rows:
        print(
            f"| {row['chunk']:5d} | {row['logical_n']:9d} | {row['prefix_k']:8d} | "
            f"{row['duration_ns']/1e6:13.3f} | {row['cores']:5d} | {row['chunk_flops']/1e9:15.2f} | "
            f"{row['util']:8.1f}% |"
        )

    # The whole prefill: total time, and math util as total useful FLOPs over what the cores could do in that time
    # (each chunk weighted by its duration). Useful FLOPs are exact for every chunk; when only a subset spanning the
    # first and last chunk was profiled, the other chunks' durations come from linear interpolation, chunk duration
    # being close to linear in the chunk index.
    profiled = {row["chunk"]: row for row in per_chunk_rows}
    spans_prefill = chunk_indices[0] == 0 and chunk_indices[-1] == n_chunks - 1 and num_profiled > 1
    total_ns = prefill_util = None
    if print_prefill_summary and (num_profiled == n_chunks or spans_prefill):
        total_ns = 0.0
        possible_flops = 0.0
        for lo, hi in zip(chunk_indices, chunk_indices[1:] + [n_chunks]):
            # Chunks lo..hi-1, interpolated toward the next profiled chunk (the last chunk stands alone).
            for c in range(lo, hi):
                dur_ns = profiled[lo]["duration_ns"]
                if hi < n_chunks:
                    dur_ns += (profiled[hi]["duration_ns"] - profiled[lo]["duration_ns"]) * (c - lo) / (hi - lo)
                total_ns += dur_ns
                possible_flops += profiled[lo]["cores"] * dur_ns * clock_ghz * flops_per_cycle_per_core
        prefill_util = sum(useful_chunk_flops(c) for c in range(n_chunks)) / possible_flops * 100
        how = (
            f"measured over all {n_chunks} chunks"
            if num_profiled == n_chunks
            else f"estimated from {num_profiled} of {n_chunks} chunks by linear interpolation"
        )
        print(f"\nPrefill total: {total_ns / 1e6:.3f} ms, math util {prefill_util:.1f}% ({how})")
    elif print_prefill_summary:
        print("\nPrefill total: not estimated; it needs the first and last chunk among the profiled ones")

    if len(fpu_util_col) > 0:
        print(
            f"\nTracy PM FPU UTIL range across all SDPA cores/chunks: "
            f"{float(fpu_util_col.min()):.1f}% - {float(fpu_util_col.max()):.1f}%"
        )

    utils = [row["util"] for row in per_chunk_rows]
    assert all(0.0 <= u <= 100.0 for u in utils), f"Math util out of [0, 100]: {[f'{u:.1f}' for u in utils]}"
    if num_profiled > 1 and model.sliding_window_size is None:
        assert utils[-1] > utils[0], (
            f"Expected last chunk util ({utils[-1]:.1f}%) > first chunk util ({utils[0]:.1f}%) "
            f"— prefix grows with chunk index, so util should increase."
        )
    return {"chunks": per_chunk_rows, "prefill_ns": total_ns, "prefill_util": prefill_util}


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,q_chunk_size,k_chunk_size",
    CHUNKED_CONFIGS,
    ids=CHUNKED_CONFIG_IDS,
)
def test_ring_joint_attention_create_chunked_perf_table(model_name, q_chunk_size, k_chunk_size, chunk_size):
    """Per-chunk math-util + duration table for the classic separate-K/V chunked-prefill path,
    profiling the reuse_kv variant (one oversized cache reused across chunks). Per-chunk device time
    tracks the logical_n-bounded gather, exposing whether the gather honours that bound."""
    _run_chunked_perf_table(
        MESH_CONFIG,
        CHUNKED_PREFILL_MODEL_CONFIGS[model_name],
        model_name,
        q_chunk_size,
        k_chunk_size,
        chunk_size,
        accuracy_test_name="test_ring_joint_attention_chunked_perf_impl",
        subdir="ttnn_ring_joint_sdpa_chunked_performance",
        label="Ring Joint Chunked-Prefill (reuse KV buffer)",
        id_suffix="-reuse_kv",
    )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,q_chunk_size,k_chunk_size",
    MINIMAX3_GQA_CHUNKED_CONFIGS,
    ids=MINIMAX3_GQA_CHUNKED_CONFIG_IDS,
)
def test_ring_joint_attention_minimax3_gqa_create_chunked_perf_table(
    model_name, q_chunk_size, k_chunk_size, chunk_size
):
    """Per-chunk math-util + duration table for Minimax3 GQA chunked prefill."""
    _run_chunked_perf_table(
        MESH_CONFIG,
        MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS[model_name],
        model_name,
        q_chunk_size,
        k_chunk_size,
        chunk_size,
        accuracy_test_name="test_ring_joint_attention_minimax3_gqa_chunked_perf_impl",
        subdir="ttnn_ring_joint_sdpa_minimax3_gqa_chunked_performance",
        label="Ring Joint Minimax3 GQA Chunked-Prefill (reuse KV buffer)",
        id_suffix="-reuse_kv",
    )


def compute_chunked_prefill_perf_check_utilization(
    mesh_config, model, chunk_size, perf_chunk, duration_ns, measured_core_count
):
    # Chunk geometry: q_per_dev Q rows attend to the full prefix (non-causal rectangle) plus
    # the current chunk's causal triangle. Folding the triangle into an effective K/V length
    # (prefix + chunk_size/2) makes compute_ring_joint_utilization's non-causal FLOPs exact.
    q_per_dev = chunk_size // mesh_config.sp_size
    prefix_k = perf_chunk * chunk_size
    effective_kv = prefix_k + chunk_size // 2

    # Match perf-table effective_cores rounding (ignore non-multiple-of-grid-row CCL strays).
    effective_cores = measured_core_count - measured_core_count % mesh_config.grid_rows
    assert (
        effective_cores > 0
    ), f"effective_cores=0 (measured_core_count={measured_core_count}) - profiler output incomplete"

    utilization = compute_ring_joint_utilization(
        q_per_dev, effective_kv, model.d_q, model.d_v, model.nhq, duration_ns, effective_cores, is_causal=False
    )
    return utilization, effective_cores


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("chunk_size", [CHUNKED_PREFILL_CHUNK_SIZE], ids=[f"chunk{CHUNKED_PREFILL_CHUNK_SIZE}"])
@pytest.mark.parametrize(
    "model_name,q_chunk_size,k_chunk_size",
    RING_MLA_CHUNKED_CONFIGS,
    ids=RING_MLA_CHUNKED_CONFIG_IDS,
)
def test_ring_mla_create_chunked_perf_table(model_name, q_chunk_size, k_chunk_size, chunk_size):
    """Per-chunk math-util + duration table for the ring_mla chunked-prefill path, profiling the
    reuse_kv variant (one oversized cache reused across chunks). Per-chunk device time tracks the
    logical_n-bounded gather, exposing whether the gather honours that bound."""
    _run_chunked_perf_table(
        MESH_CONFIG,
        RING_MLA_CHUNKED_MODEL_CONFIGS[model_name],
        model_name,
        q_chunk_size,
        k_chunk_size,
        chunk_size,
        accuracy_test_name="test_ring_mla_chunked_perf_impl",
        subdir="ttnn_ring_mla_chunked_performance",
        label="Ring MLA Chunked-Prefill (reuse KV buffer)",
        id_suffix="-reuse_kv",
    )


# === TEST 9: CHUNKED-PREFILL ring_mla PERF CHECK ===
# Profiles each ring_mla model's 50k+5k chunk (final, most compute-bound chunk of its chunked
# prefill): natively on Galaxy (sp=8, tp=4) and simulated on the 4-device QuietBox (sp=4, tp=1).
# Symmetric +/- band, same as the ring joint perf check.
if MESH_CONFIG.is_galaxy:
    RING_MLA_CHUNKED_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util, margin)
        # 8-device ring (Galaxy, sp=8 tp=4)
        # Three-run medians: 5.576 / 8.489 ms. kimi50k runs ~1.6% hotter on the CI host
        # (71.77% vs a 70.49-70.85% local span), so center it on the span and widen to +/-1.5%.
        ("kimi50k", 32, 640, 8, 71.2, 0.015),
        ("kimi_k3", 32, 640, 8, 69.59, DEFAULT_PERF_MARGIN),
    ]
else:
    RING_MLA_CHUNKED_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util, margin)
        # 4-device ring (QuietBox, 100 SDPA cores)
        # Three-run median with compute optimizations and blocking K multicast: 2.726 ms.
        ("kimi50k", 32, 640, 4, 69.54, DEFAULT_PERF_MARGIN),
        # After the Blackhole NoC MID-address write skip (#56023): 4.567-4.591 ms (70.77-71.15% util)
        # across QB and QB2 runs, so the earlier bimodal spread no longer needs a wider band.
        ("kimi_k3", 32, 640, 4, 71.0, DEFAULT_PERF_MARGIN),
    ]


if MESH_CONFIG.is_galaxy:
    MINIMAX3_GQA_CHUNKED_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util)
        # 8-device ring (Galaxy, sp=8 tp=4): production 5k Q chunk attending to 50k K/V prefix.
        ("minimax3_55k", 128, 512, 8, 47.64),
    ]
else:
    MINIMAX3_GQA_CHUNKED_PERF_CHECK_CONFIGS = [
        # (model_name, q_chunk_size, k_chunk_size, ring_size, expected_util)
        # 4-device ring (QuietBox): same per-device Q rows and 16Q/1KV local GQA shape.
        ("minimax3_55k", 128, 512, 4, 47.85),
    ]


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util, margin",
    RING_MLA_CHUNKED_PERF_CHECK_CONFIGS,
    ids=[f"{cfg[0]}-q{cfg[1]}-k{cfg[2]}-ring{cfg[3]}" for cfg in RING_MLA_CHUNKED_PERF_CHECK_CONFIGS],
)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
# Galaxy only: the gate guards the exabox.tenstorrent.com/power=14kw label. QuietBox reports a
# sub-130W TDP, so an unconditional gate skipped every ring-4 entry below on every CI run.
@pytest.mark.skipif(
    MESH_CONFIG.is_galaxy and not is_high_power(),
    reason="galaxy perf job requires a high-power (>=130W TDP) host; guards the exabox.tenstorrent.com/power=14kw label",
)
def test_ring_mla_chunked_perf_check(model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util, margin):
    """Measure ring_mla chunked-prefill math utilization for the kimi 50k+5k galaxy chunk (a 5k Q
    chunk against a 50k K/V prefix), simulated on the 4-device QuietBox, via realtime profiler and assert
    within +/- its margin.

    RING_JOINT_CHUNKED_CHUNK_ID isolates the final chunk so only its iteration is profiled;
    each chunk rebuilds its K/V cache from scratch, so it reproduces the full-sequence kernel.
    """
    if MESH_CONFIG.sp_size != ring_size_expected:
        pytest.skip(f"Expected ring size {ring_size_expected}, current topology has ring size {MESH_CONFIG.sp_size}")

    model = RING_MLA_CHUNKED_MODEL_CONFIGS[model_name]
    chunk_size = CHUNKED_PREFILL_CHUNK_SIZE
    n_chunks = CHUNKED_PREFILL_TOTAL_SEQ // chunk_size
    perf_chunk = n_chunks - 1  # final chunk: largest K/V prefix + current chunk (simulates galaxy 50k+5k)

    config_id = f"{get_test_case_id(model, q_chunk_size, k_chunk_size)}-chunk{chunk_size}-fresh_kv"
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(perf_chunk)}):
            duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    chunk_size=chunk_size,
                    qk_configs=[(q_chunk_size, k_chunk_size)],
                    persistent_buffer_mode="reuse_max",
                    use_ring_mla=True,
                    do_check=False,
                    reuse_kv_buffer=False,
                    runtime=runtime,
                ),
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    utilization, _ = compute_chunked_prefill_perf_check_utilization(
        MESH_CONFIG, model, chunk_size, perf_chunk, duration_ns, MESH_CONFIG.sdpa_cores
    )

    lower = expected_util * (1 - margin)
    upper = expected_util * (1 + margin)

    logger.info(
        f"ring_mla chunked 50k+5k perf check {config_id}: "
        f"duration={duration_ns/1e6:.3f} ms, math_util={utilization:.2f}% "
        f"(expected {expected_util:.2f}%, band [{lower:.2f}, {upper:.2f}]), "
        f"profiler_records={len(perf_records)}"
    )

    assert_perf_gate(
        lower <= utilization <= upper,
        (
            f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
            f"(expected {expected_util:.2f}%, margin +/- {margin*100:.1f}%)"
        ),
    )


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util",
    MINIMAX3_GQA_CHUNKED_PERF_CHECK_CONFIGS,
    ids=[f"{cfg[0]}-q{cfg[1]}-k{cfg[2]}-ring{cfg[3]}" for cfg in MINIMAX3_GQA_CHUNKED_PERF_CHECK_CONFIGS],
)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_ring_joint_attention_minimax3_gqa_chunked_perf_check(
    model_name, q_chunk_size, k_chunk_size, ring_size_expected, expected_util
):
    """Measure Minimax3 GQA chunked-prefill math utilization for the production-style final chunk.

    RING_JOINT_CHUNKED_CHUNK_ID isolates the final chunk so only its iteration is profiled; the
    inner perf_impl uses reuse_kv mode so kv_actual_isl models the long prefix with a stable cache shape.
    """
    if MESH_CONFIG.sp_size != ring_size_expected:
        pytest.skip(f"Expected ring size {ring_size_expected}, current topology has ring size {MESH_CONFIG.sp_size}")

    model = MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS[model_name]
    chunk_size = CHUNKED_PREFILL_CHUNK_SIZE
    n_chunks = CHUNKED_PREFILL_TOTAL_SEQ // chunk_size
    perf_chunk = n_chunks - 1

    config_id = f"{get_test_case_id(model, q_chunk_size, k_chunk_size)}-chunk{chunk_size}-reuse_kv"
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(perf_chunk)}):
            duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    chunk_size=chunk_size,
                    qk_configs=[(q_chunk_size, k_chunk_size)],
                    persistent_buffer_mode="reuse_max",
                    do_check=False,
                    reuse_kv_buffer=True,
                    runtime=runtime,
                ),
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    utilization, _ = compute_chunked_prefill_perf_check_utilization(
        MESH_CONFIG, model, chunk_size, perf_chunk, duration_ns, MESH_CONFIG.sdpa_cores
    )

    lower = expected_util * (1 - DEFAULT_PERF_MARGIN)
    upper = expected_util * (1 + DEFAULT_PERF_MARGIN)

    logger.info(
        f"Minimax3 GQA chunked final-chunk perf check {config_id}: "
        f"duration={duration_ns/1e6:.3f} ms, math_util={utilization:.2f}% "
        f"(expected {expected_util:.2f}%, band [{lower:.2f}, {upper:.2f}]), "
        f"profiler_records={len(perf_records)}"
    )

    assert lower <= utilization <= upper, (
        f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
        f"(expected {expected_util:.2f}%, margin +/- {DEFAULT_PERF_MARGIN*100:.1f}%)"
    )


@pytest.mark.timeout(600)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_ring_joint_attention_minimax3_gqa_rotated_q_perf():
    """Guard the GQA rotated-Q speedup for Minimax3 q32/k512 on QuietBox.

    The matching accuracy test checks the same Q/K chunk sizes. Here the final
    chunk uses the existing Minimax3 perf check's oversized reusable KV cache.
    """
    if MESH_CONFIG.is_galaxy or MESH_CONFIG.sp_size != 4 or MESH_CONFIG.sdpa_cores != 100:
        pytest.skip("GQA rotated-Q performance threshold is calibrated for QuietBox ring-4 with 100 SDPA cores")

    expected_util = 33.26
    model = MINIMAX3_GQA_CHUNKED_MODEL_CONFIGS["minimax3_55k"]
    chunk_size = CHUNKED_PREFILL_CHUNK_SIZE
    perf_chunk = CHUNKED_PREFILL_N_CHUNKS - 1
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(perf_chunk)}):
            duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    chunk_size=chunk_size,
                    qk_configs=[(32, 512)],
                    persistent_buffer_mode="reuse_max",
                    do_check=False,
                    reuse_kv_buffer=True,
                    runtime=runtime,
                ),
            )
        assert len(perf_records) == runtime.mesh_device.get_num_devices(), "Incomplete per-device profiler records"
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    utilization, _ = compute_chunked_prefill_perf_check_utilization(
        MESH_CONFIG, model, chunk_size, perf_chunk, duration_ns, MESH_CONFIG.sdpa_cores
    )
    lower = expected_util * (1 - DEFAULT_PERF_MARGIN)
    upper = expected_util * (1 + DEFAULT_PERF_MARGIN)
    logger.info(
        f"Minimax3 GQA rotated-Q perf q32-k512: "
        f"ring={MESH_CONFIG.sp_size}, sdpa_cores={MESH_CONFIG.sdpa_cores}, "
        f"duration={duration_ns / 1e6:.3f} ms, math_util={utilization:.2f}% "
        f"(expected {expected_util:.2f}%, band [{lower:.2f}, {upper:.2f}]), "
        f"profiler_records={len(perf_records)}"
    )

    assert lower <= utilization <= upper, (
        f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
        f"(expected {expected_util:.2f}%, margin +/- {DEFAULT_PERF_MARGIN*100:.1f}%)"
    )


# === GEMMA 4 CHUNKED-PREFILL PERF ===
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("reuse_kv_buffer", [False, True], ids=["fresh_kv", "reuse_kv"])
@pytest.mark.parametrize("perf_config", GEMMA4_CHUNKED_PERF_SWEEP_CONFIGS, ids=lambda config: config.id)
def test_ring_joint_attention_gemma4_chunked_perf_impl(perf_config, reuse_kv_buffer):
    """Gemma 4 chunked prefill without the CPU reference (profiled by
    test_ring_joint_attention_gemma4_create_chunked_perf_table). Honours the GEMMA4_PERF_SWEEP* options."""
    check_gemma4_perf_sweep_options()
    model = perf_config.model
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        model,
        chunk_size=perf_config.chunk_size,
        total_seq=model.total_seq,
        qk_configs=[(perf_config.q_chunk_size, perf_config.k_chunk_size)],
        persistent_buffer_mode="reuse_max",
        do_check=False,
        reuse_kv_buffer=reuse_kv_buffer,
        reuse_kv_upload_once=reuse_kv_buffer,
        # A single profiled chunk only needs its own Q rows resident.
        use_compact_single_chunk_q=get_chunked_only_chunk_id(model.total_seq // perf_config.chunk_size) is not None,
        sliding_window_size=model.sliding_window_size,
        use_ring_mla=model.use_ring_mla,
        matmul_math_fidelity=model.matmul_math_fidelity,
        nd_sharded_kv_cache=model.nd_sharded_kv_cache,
        k_splits=perf_config.k_splits,
        segmented_accumulation=perf_config.segmented_accumulation,
        chunk_indices=GEMMA4_PERF_SWEEP_CHUNK_INDICES[perf_config.chunk_size],
    )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("perf_config", GEMMA4_CHUNKED_PERF_SWEEP_CONFIGS, ids=lambda config: config.id)
def test_ring_joint_attention_gemma4_create_chunked_perf_table(perf_config, gemma4_perf_sweep_report):
    """Math util + duration table for one Gemma 4 perf case at the chosen prefill positions, profiling its reuse_kv
    variant, with the whole prefill's time and util estimated from them.

    Environment options (details next to GEMMA4_PERF_SWEEP_ISL_ENV):
      GEMMA4_PERF_SWEEP_CHUNK_SIZES=<production's>     prefill chunk sizes c
      GEMMA4_PERF_SWEEP_ISL=262144                     tokens the prefill reaches
      GEMMA4_PERF_SWEEP_PREFIXES=0,c,isl/2,isl-c       where to profile, as prefix lengths in tokens
      GEMMA4_PERF_SWEEP_REPORT=generated/gemma4_perf_sweep/report.csv   one row per case, summarized at the end
    Every distinct program is swept; narrow a run with pytest -k, e.g.
      GEMMA4_PERF_SWEEP_CHUNK_SIZES=8192 GEMMA4_PERF_SWEEP_ISL=131072 pytest <this test> -k "q96 or q128"
    """
    check_gemma4_perf_sweep_options()
    result = _run_chunked_perf_table(
        MESH_CONFIG,
        perf_config.model,
        perf_config.model.name,
        perf_config.q_chunk_size,
        perf_config.k_chunk_size,
        perf_config.chunk_size,
        accuracy_test_name="test_ring_joint_attention_gemma4_chunked_perf_impl",
        subdir="ttnn_ring_joint_sdpa_gemma4_chunked_performance",
        label=(
            f"Ring Joint Gemma 4 Chunked-Prefill (reuse KV buffer, k_splits={perf_config.k_splits}, "
            f"segmented_accumulation={perf_config.segmented_accumulation})"
        ),
        id_suffix=f"-{perf_config.tuning_id}-reuse_kv",
        chunk_indices=GEMMA4_PERF_SWEEP_CHUNK_INDICES[perf_config.chunk_size],
        print_prefill_summary=True,
    )
    record_gemma4_perf_sweep_result(perf_config, result)


# Global chunks 2048 and 4096 spread ~1.5% run to run, with occasional runs 2-3% slower.
GEMMA4_GLOBAL_PERF_MARGIN = 0.03
# Sliding-window kernels run ~0.25-0.5 ms and each device open lands in one of two modes ~55 us apart,
# so the band absorbs both modes as well as quantization and host noise.
GEMMA4_SWA_PERF_MARGIN = 0.25
# Mid-points of the range measured on the 4x8 Blackhole Galaxy (SP=8, TP=4) over cold- and warm-cache runs.
# Global values use LoFi peak throughput.
GEMMA4_CHUNKED_PERF_CHECK_CONFIGS = {
    # (model_name, chunk_size): (expected_util, margin)
    ("gemma4_global", 2048): (31.85, GEMMA4_GLOBAL_PERF_MARGIN),
    ("gemma4_global", 4096): (48.61, GEMMA4_GLOBAL_PERF_MARGIN),
    ("gemma4_global", 8192): (43.91, GEMMA4_GLOBAL_PERF_MARGIN),
    ("gemma4_swa", 2048): (2.60, GEMMA4_SWA_PERF_MARGIN),
    ("gemma4_swa", 4096): (4.45, GEMMA4_SWA_PERF_MARGIN),
    ("gemma4_swa", 8192): (6.28, GEMMA4_SWA_PERF_MARGIN),
}


@pytest.mark.timeout(600)
@pytest.mark.parametrize("perf_config", GEMMA4_CHUNKED_PRODUCTION_PERF_CONFIGS, ids=gemma4_built_tuning_id)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.skipif(
    MESH_CONFIG.is_galaxy and not is_high_power(),
    reason="galaxy perf job requires a high-power (>=130W TDP) host; guards the exabox.tenstorrent.com/power=14kw label",
)
def test_ring_joint_attention_gemma4_chunked_perf_check(perf_config):
    """Measure Gemma 4's final production chunk against the full 256K cache capacity."""
    if MESH_CONFIG.sp_size != 8:
        pytest.skip(f"Expected ring size 8, current topology has ring size {MESH_CONFIG.sp_size}")

    model = perf_config.model
    chunk_size = perf_config.chunk_size
    assert model.total_seq % chunk_size == 0
    perf_chunk = model.total_seq // chunk_size - 1
    expected_util, margin = GEMMA4_CHUNKED_PERF_CHECK_CONFIGS[(model.name, chunk_size)]

    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, topology=model.topology)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(perf_chunk)}):
            duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    MESH_CONFIG,
                    model,
                    chunk_size=chunk_size,
                    total_seq=model.total_seq,
                    qk_configs=[(perf_config.q_chunk_size, perf_config.k_chunk_size)],
                    persistent_buffer_mode="reuse_max",
                    do_check=False,
                    reuse_kv_buffer=True,
                    reuse_kv_upload_once=True,
                    use_compact_single_chunk_q=True,
                    sliding_window_size=model.sliding_window_size,
                    use_ring_mla=model.use_ring_mla,
                    matmul_math_fidelity=model.matmul_math_fidelity,
                    nd_sharded_kv_cache=model.nd_sharded_kv_cache,
                    k_splits=perf_config.k_splits,
                    segmented_accumulation=perf_config.segmented_accumulation,
                    runtime=runtime,
                ),
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    effective_cores = MESH_CONFIG.sdpa_cores
    if model.sliding_window_size is None:
        utilization, effective_cores = compute_chunked_prefill_perf_check_utilization(
            MESH_CONFIG, model, chunk_size, perf_chunk, duration_ns, effective_cores
        )
    else:
        utilization = compute_ring_joint_utilization(
            chunk_size // MESH_CONFIG.sp_size,
            model.sliding_window_size,
            model.d_q,
            model.d_v,
            model.nhq,
            duration_ns,
            effective_cores,
            is_causal=False,
        )
    # The utilization helpers use the HiFi2 peak; normalize LoFi against its 2x modeled peak.
    utilization /= get_matmul_peak_multiplier(model)

    lower = expected_util * (1 - margin)
    upper = expected_util * (1 + margin)
    logger.info(
        f"Gemma 4 chunked perf check {perf_config.id}: duration={duration_ns/1e6:.3f} ms, "
        f"math_util={utilization:.2f}% (expected {expected_util:.2f}%, band [{lower:.2f}, {upper:.2f}]), "
        f"profiler_records={len(perf_records)}, effective_cores={effective_cores}, "
        f"matmul_math_fidelity={model.matmul_math_fidelity}"
    )
    assert_perf_gate(
        lower <= utilization <= upper,
        (
            f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
            f"(expected {expected_util:.2f}%, margin +/- {margin*100:.1f}%)"
        ),
    )


# Calibrated on the 8-chip single-ring CI target. Keep this separate from Minimax: GPT-OSS uses
# D=64, 8Q:1KV per chip, a 128-token window, and an attention sink. Direct per-core K/V reads
# measure about 35 us / 1.75% median utilization; the wider band reflects quantization and host
# noise at this very short duration.
GPT_OSS_CHUNKED_PERF_MARGIN = 0.10
GPT_OSS_CHUNKED_PERF_CHECK_CONFIGS = [
    # (q_chunk_size, k_chunk_size, expected_util, margin)
    (128, 128, 1.75, GPT_OSS_CHUNKED_PERF_MARGIN),
]


@pytest.mark.timeout(600)
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance gate is not part of CI correctness coverage")
@pytest.mark.parametrize(
    "q_chunk_size,k_chunk_size,expected_util,margin",
    GPT_OSS_CHUNKED_PERF_CHECK_CONFIGS,
    ids=[f"gpt-oss-55k-q{q}-k{k}" for q, k, _, _ in GPT_OSS_CHUNKED_PERF_CHECK_CONFIGS],
)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_ring_joint_attention_gpt_oss_chunked_sliding_perf_check(q_chunk_size, k_chunk_size, expected_util, margin):
    """Measure the final 5K GPT-OSS Q chunk against its 55K sliding KV cache on the CI target."""
    if MESH_CONFIG.num_devices != 8:
        pytest.skip(f"GPT-OSS sliding perf target is calibrated for the 8-chip CI ring, got {MESH_CONFIG.num_devices}")
    mesh_config = gpt_oss_chunked_mesh_config()
    final_chunk = GPT_OSS_CHUNKED_TOTAL_SEQ // GPT_OSS_CHUNKED_CHUNK_SIZE - 1
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: str(final_chunk)}):
            duration_ns, perf_records = profile_ring_joint_runtime_duration_ns(
                runtime.mesh_device,
                lambda: run_ring_joint_sdpa_chunked(
                    mesh_config,
                    GPT_OSS_CHUNKED_MODEL,
                    chunk_size=GPT_OSS_CHUNKED_CHUNK_SIZE,
                    total_seq=GPT_OSS_CHUNKED_TOTAL_SEQ,
                    qk_configs=[(q_chunk_size, k_chunk_size)],
                    persistent_buffer_mode="reuse_max",
                    do_check=False,
                    reuse_kv_buffer=True,
                    sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
                    use_attention_sink=True,
                    runtime=runtime,
                ),
            )
    finally:
        close_ring_joint_sdpa_runtime(runtime)

    q_per_device = GPT_OSS_CHUNKED_CHUNK_SIZE // mesh_config.sp_size
    utilization = compute_ring_joint_utilization(
        q_per_device,
        GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
        GPT_OSS_RING_SINK_CONFIG.head_dim,
        GPT_OSS_RING_SINK_CONFIG.head_dim,
        GPT_OSS_CHUNKED_MODEL.nhq,
        duration_ns,
        mesh_config.sdpa_cores,
        is_causal=False,
    )
    lower = expected_util * (1 - margin)
    upper = expected_util * (1 + margin)
    logger.info(
        f"GPT-OSS sliding 5K-on-55K perf: q={q_chunk_size}, k={k_chunk_size}, "
        f"duration={duration_ns/1e6:.3f} ms, math_util={utilization:.2f}%, "
        f"expected={expected_util:.2f}% [{lower:.2f}, {upper:.2f}], "
        f"profiler_records={len(perf_records)}"
    )

    assert lower <= utilization <= upper, (
        f"Math utilization {utilization:.2f}% outside band [{lower:.2f}, {upper:.2f}] "
        f"(expected {expected_util:.2f}%, margin +/- {margin*100:.1f}%)"
    )


# ============================================================================
# NON-CAUSAL CROSS-ATTENTION VALIDATION (is_cross)
# ============================================================================
CROSS_PCC_THRESHOLD = 0.99
CROSS_RMSE_THRESHOLD = DEFAULT_RMSE_THRESHOLD

# (nhq_total, head_dim, q_global, kv_global, logical_n) — LTX-2 V2A production shapes.
CROSS_SHAPE_CONFIGS = [
    pytest.param(32, 64, 256, 9728, 9690, id="ltx_v2a_stage1_6s"),
    pytest.param(32, 64, 256, 38784, 38760, id="ltx_v2a_stage2_1080p_6s"),
    pytest.param(32, 64, 384, 87808, 87720, id="ltx_v2a_stage2_1080p_14s"),
]
CROSS_MESH_PARAMS = [
    pytest.param(2, 4, Topology.Linear, id="bh_2x4sp1tp0"),
    pytest.param(4, 8, Topology.Ring, id="bh_4x8sp1tp0_ring"),
]


def run_ring_joint_sdpa_cross(
    mesh_config,
    nhq_total,
    head_dim,
    q_global,
    kv_global,
    logical_n,
    q_chunk_sizes,
    k_chunk_size=512,
    tp_size=2,
    sp_size=4,
    topology=Topology.Linear,
    pcc_threshold=CROSS_PCC_THRESHOLD,
    rmse_threshold=CROSS_RMSE_THRESHOLD,
):
    """Validate is_cross ring SDPA (short Q, long K/V) against a non-causal torch oracle over the
    first logical_n keys."""
    if mesh_config.num_devices < tp_size * sp_size:
        pytest.skip(f"cross ring SDPA needs a {tp_size}x{sp_size} mesh ({tp_size * sp_size} chips)")
    assert nhq_total % tp_size == 0, f"nhq_total {nhq_total} must divide TP {tp_size}"
    for nm, g in (("q_global", q_global), ("kv_global", kv_global)):
        if g % (sp_size * 32) != 0:
            pytest.skip(f"{nm}={g} not SP/tile-aligned for SP={sp_size}")

    torch.manual_seed(1234)

    sp_axis = 1
    tp_axis = 0
    num_links = 2
    fabric_config = ttnn.FabricConfig.FABRIC_1D_RING if topology == Topology.Ring else ttnn.FabricConfig.FABRIC_1D

    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
    )

    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(tp_size, sp_size))
    try:
        full_compute_grid = mesh_device.compute_with_storage_grid_size()
        sdpa_compute_grid = (full_compute_grid.x - 1, full_compute_grid.y)
        ccl_column = full_compute_grid.x - 1

        ccl_sub_device_crs = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_compute_grid.x - 1, full_compute_grid.y - 1))}
        )
        worker_sub_device = ttnn.SubDevice([ccl_sub_device_crs])
        worker_sub_device_id = ttnn.SubDeviceId(0)
        sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
        mesh_device.load_sub_device_manager(sub_device_manager)
        mesh_device.set_sub_device_stall_group([worker_sub_device_id])
        ccl_semaphore_handles = create_global_semaphores(mesh_device, ccl_sub_device_crs, 0)

        Q = fa_rand(BATCH_SIZE, nhq_total, q_global, head_dim)
        K = fa_rand(BATCH_SIZE, nhq_total, kv_global, head_dim)
        V = fa_rand(BATCH_SIZE, nhq_total, kv_global, head_dim)

        sdpa_input_shard_dims = [None, None]
        sdpa_input_shard_dims[sp_axis] = 2
        sdpa_input_shard_dims[tp_axis] = 1
        persistent_kv_shard_dims = [None, None]
        persistent_kv_shard_dims[tp_axis] = 1

        def shard_to_device(tensor, dims):
            return ttnn.from_torch(
                tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        tt_Q = shard_to_device(Q, sdpa_input_shard_dims)
        tt_K = shard_to_device(K, sdpa_input_shard_dims)
        tt_V = shard_to_device(V, sdpa_input_shard_dims)
        persistent_output_buffer_k = shard_to_device(
            torch.zeros(BATCH_SIZE, nhq_total, kv_global, head_dim), persistent_kv_shard_dims
        )
        persistent_output_buffer_v = shard_to_device(
            torch.zeros(BATCH_SIZE, nhq_total, kv_global, head_dim), persistent_kv_shard_dims
        )
        fence_persistent_buffers(mesh_device)

        compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        main_row_dim = sdpa_input_shard_dims[0] if sdpa_input_shard_dims[0] is not None else -1
        main_col_dim = sdpa_input_shard_dims[1] if sdpa_input_shard_dims[1] is not None else -1
        gt_main = torch_sdpa_reference(Q, K[:, :, :logical_n, :], V[:, :, :logical_n, :], is_causal=False)

        # Run every q_chunk config against the same mesh, uploads, and reference (one CI item).
        for q_chunk_size in q_chunk_sizes:
            program_config = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=sdpa_compute_grid,
                q_chunk_size=q_chunk_size,
                k_chunk_size=k_chunk_size,
                exp_approx_mode=False,
            )
            tt_out = call_sdpa(
                tt_Q,
                tt_K,
                tt_V,
                logical_n,
                is_causal=False,
                is_balanced=False,
                is_cross=True,
                p_buf_k=persistent_output_buffer_k,
                p_buf_v=persistent_output_buffer_v,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                ccl_semaphore_handles=ccl_semaphore_handles,
                num_links=num_links,
                sp_axis=sp_axis,
                mesh_device=mesh_device,
                topology=topology,
                worker_sub_device_id=worker_sub_device_id,
                ccl_column=ccl_column,
            )
            tt_out_torch = ttnn.to_torch(
                tt_out,
                mesh_composer=ttnn.create_mesh_composer(
                    mesh_device, ttnn.MeshComposerConfig(main_row_dim, main_col_dim)
                ),
            )[:, :, :q_global, :]

            out_pass_main, out_pcc_main = comp_pcc(gt_main, tt_out_torch, pcc_threshold)
            rmse_main = torch.sqrt(((gt_main - tt_out_torch) ** 2).mean()).item()
            logger.info(f"Cross output (q_chunk={q_chunk_size}) - PCC: {out_pcc_main}, RMSE: {rmse_main:.6f}")
            assert (
                rmse_main < rmse_threshold
            ), f"Cross RMSE {rmse_main:.6f} >= {rmse_threshold} (q_chunk={q_chunk_size})"
            assert out_pass_main, f"Cross PCC {out_pcc_main} below {pcc_threshold} (q_chunk={q_chunk_size})"

    finally:
        ttnn.close_mesh_device(mesh_device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# === TEST: NON-CAUSAL CROSS-ATTENTION ACCURACY ===
@pytest.mark.timeout(600)
@pytest.mark.parametrize("tp_size, sp_size, topology", CROSS_MESH_PARAMS)
@pytest.mark.parametrize("nhq_total, head_dim, q_global, kv_global, logical_n", CROSS_SHAPE_CONFIGS)
def test_ring_joint_attention_sdpa_cross_accuracy(
    nhq_total, head_dim, q_global, kv_global, logical_n, tp_size, sp_size, topology
):
    """is_cross=True accuracy at the LTX-2 V2A shapes; must match the non-causal cross reference."""
    run_ring_joint_sdpa_cross(
        MESH_CONFIG,
        nhq_total,
        head_dim,
        q_global,
        kv_global,
        logical_n,
        q_chunk_sizes=[64, 128],
        tp_size=tp_size,
        sp_size=sp_size,
        topology=topology,
    )


# Gemma4-31B global attention per ring: 32 Q heads and 4 tied K/V heads over TP=4, head dim 512.
GEMMA4_GLOBAL_CHUNKED_MODEL = ModelConfig(
    name="gemma4_global",
    nhq=8,
    nhk=1,
    nhv=1,
    d_q=512,
    d_k=512,
    d_v=512,
    is_causal=True,
    q_dtype=ttnn.bfloat16,
    kv_dtype=ttnn.bfloat8_b,
    q_chunk_sizes=[64],
    k_chunk_sizes=[256],
    seq_len=CHUNKED_PREFILL_CHUNK_SIZE,
)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("packed_kv", [False, True], ids=["separate_kv", "packed_kv"])
@pytest.mark.parametrize("k_splits", [1, 3], ids=["unsplit", "ksplit"])
@pytest.mark.parametrize(
    "tokens_per_device,q_chunk_size", [(256, 64), (512, 128)], ids=["chunk2048-q64", "chunk4096-q128"]
)
def test_ring_joint_attention_gemma4_global_ksplit_accuracy(tokens_per_device, q_chunk_size, k_splits, packed_kv):
    """Chunked global attention at Gemma4 prefill shapes. Both give 32 (head, Q chunk) units, three bands; the five
    chunks cover a split slice empty on every ring iteration (chunk 0), one empty on some, and uneven slices.
    packed_kv runs Gemma4's cache layout: one 640-wide K/V row, K its first 512 columns and V its last 512."""
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    k_splits = fitting_k_splits(k_splits, GEMMA4_GLOBAL_CHUNKED_MODEL.nhq * tokens_per_device // q_chunk_size)
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        replace(GEMMA4_GLOBAL_CHUNKED_MODEL, d_k=640) if packed_kv else GEMMA4_GLOBAL_CHUNKED_MODEL,
        chunk_size=chunk_size,
        total_seq=5 * chunk_size,
        qk_configs=[(q_chunk_size, 256)],
        k_splits=k_splits,
        use_ring_mla=packed_kv,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "tokens_per_device,q_chunk_size,k_splits",
    [(256, 64, 3), (512, 128, 3), (1024, 96, 1)],
    ids=["chunk2048-q64-ksplit", "chunk4096-q128-ksplit", "chunk8192-q96-unsplit"],
)
def test_ring_joint_attention_gemma4_global_lofi_matmul_accuracy(tokens_per_device, q_chunk_size, k_splits):
    """Gemma4's global attention with its matmuls at LoFi, on the packed K/V cache at the K-split and unsplit configs."""
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    k_splits = fitting_k_splits(k_splits, GEMMA4_GLOBAL_CHUNKED_MODEL.nhq * tokens_per_device // q_chunk_size)
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        replace(GEMMA4_GLOBAL_CHUNKED_MODEL, d_k=640),
        chunk_size=chunk_size,
        total_seq=5 * chunk_size,
        qk_configs=[(q_chunk_size, 256)],
        k_splits=k_splits,
        use_ring_mla=True,
        matmul_math_fidelity=ttnn.MathFidelity.LoFi,
    )


@pytest.mark.timeout(900)
def test_ring_joint_attention_hifi_matmul_on_lofi_compute_config():
    """A HiFi2 matmul override on a LoFi compute config. On the last K chunk normalize_row records a LoFi matmul
    image between two P.V setups, so P.V must fully re-init rather than reuse it (it hung or went wrong from three
    row groups). q192 gives three; the default inline normalize is the path that hits it. Head dim 128, since q192
    with Gemma4's 512 overflows L1."""
    tokens_per_device = 768
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        replace(GEMMA4_GLOBAL_CHUNKED_MODEL, name="lofi_hifi2_d128", d_q=128, d_k=128, d_v=128),
        chunk_size=chunk_size,
        total_seq=2 * chunk_size,
        qk_configs=[(192, 256)],
        math_fidelity=ttnn.MathFidelity.LoFi,
        matmul_math_fidelity=ttnn.MathFidelity.HiFi2,
    )


def test_ring_joint_attention_segmented_accumulation_rejects_several_q_chunks_per_core(expect_error):
    """A core holding two Q chunks would run them unsegmented, silently losing the accuracy the caller asked for (Gemma4
    at chunk 12288 with q 96: 128 Q chunks on 110 cores). The op must refuse instead and name the fix."""
    q_chunk_size = 64
    # Enough Q chunks that some core gets two, on any mesh.
    tokens_per_device = q_chunk_size * (MESH_CONFIG.sdpa_cores // GEMMA4_GLOBAL_CHUNKED_MODEL.nhq + 2)
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    # run_ring_joint_sdpa_chunked reports a raising op call through pytest.fail, keeping the op's message.
    with expect_error(pytest.fail.Exception, "segmented_accumulation needs one Q chunk per core"):
        run_ring_joint_sdpa_chunked(
            MESH_CONFIG,
            replace(GEMMA4_GLOBAL_CHUNKED_MODEL, d_k=640),
            chunk_size=chunk_size,
            # Chunk 0 is not chunked prefill (options ignored); chunk 1 raises.
            total_seq=2 * chunk_size,
            qk_configs=[(q_chunk_size, 256)],
            use_ring_mla=True,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi,
            segmented_accumulation=True,
            do_check=False,
        )


@pytest.mark.parametrize(
    "nhk, k_splits, segmented, message",
    [
        # The kernel holds at most four bands, whatever the grid.
        (1, 5, False, "k_splits=5, but at most"),
        (2, 2, False, "k_splits=2 cannot be applied: dense attention needs one grouped K/V head, but there are 2"),
        # Two bands fit Galaxy and QuietBox grids alike, so the segmented check is what raises.
        (1, 2, True, "segmented_accumulation is not supported with K split"),
    ],
    ids=["ksplit-over-kernel-cap", "ksplit-two-kv-heads", "segmented-with-ksplit"],
)
def test_ring_joint_attention_rejects_inapplicable_ksplit_and_segmented(
    expect_error, nhk, k_splits, segmented, message
):
    """The op must refuse a k_splits or segmented_accumulation it cannot apply and name the cause. Gemma4's
    chunk-2048 global shape (32 units) is otherwise eligible for both."""
    tokens_per_device = 256
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    with expect_error(pytest.fail.Exception, message):
        run_ring_joint_sdpa_chunked(
            MESH_CONFIG,
            replace(GEMMA4_GLOBAL_CHUNKED_MODEL, nhk=nhk, nhv=nhk),
            chunk_size=chunk_size,
            # Chunk 0 is not chunked prefill (options ignored); chunk 1 raises.
            total_seq=2 * chunk_size,
            qk_configs=[(64, 256)],
            k_splits=k_splits,
            segmented_accumulation=segmented,
            do_check=False,
        )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "chunk_size, config",
    sorted((chunk, config) for chunk, config in ring_prefill._load_global_ring_sdpa_configs().items() if config[2] > 1),
    ids=lambda v: f"chunk{v}" if isinstance(v, int) else None,
)
def test_ring_joint_attention_gemma4_tuned_configs_apply(chunk_size, config):
    """The op applies every tuned Gemma4 global K split (ring_sdpa_configs.json) as requested, so none is refused."""
    if MESH_CONFIG.sp_size != 8 or (MESH_CONFIG.sdpa_cols, MESH_CONFIG.grid_rows) != (11, 10):
        pytest.skip("The tuned table is for CP8 on an 11x10 SDPA grid")
    q_chunk_size, k_chunk_size, k_splits, segmented = config
    # Chunk 0 is not chunked prefill (options ignored); run chunk 1.
    with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: "1"}):
        run_ring_joint_sdpa_chunked(
            MESH_CONFIG,
            replace(GEMMA4_GLOBAL_CHUNKED_MODEL, d_k=640),
            chunk_size=chunk_size,
            total_seq=2 * chunk_size,
            qk_configs=[(q_chunk_size, k_chunk_size)],
            use_ring_mla=True,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi,
            k_splits=k_splits,
            segmented_accumulation=segmented,
            do_check=False,
        )


@pytest.mark.parametrize(
    "k_splits, segmented, message",
    [
        (2, False, "k_splits=2, but at most 1 can be applied: .* sliding window 128 allows 1"),
        (1, True, "segmented_accumulation is not supported with a sliding window"),
    ],
    ids=["ksplit-over-window-cap", "segmented-with-sliding-window"],
)
def test_ring_joint_attention_rejects_inapplicable_sliding_ksplit_and_segmented(
    expect_error, k_splits, segmented, message
):
    """GPT-OSS's 128-token window holds one halo K chunk, too few for a second K-split band."""
    chunk_size = 1024
    # Sliding attention refuses a call that is not chunked prefill, which chunk 0 is; run only the last chunk.
    with mock.patch.dict(os.environ, {CHUNKED_PREFILL_CHUNK_ID_ENV: "2"}), expect_error(pytest.fail.Exception, message):
        run_ring_joint_sdpa_chunked(
            MESH_CONFIG,
            replace(GPT_OSS_CHUNKED_MODEL, q_chunk_sizes=[64], seq_len=chunk_size),
            chunk_size=chunk_size,
            total_seq=3 * chunk_size,
            qk_configs=[(64, 128)],
            sliding_window_size=GPT_OSS_RING_SINK_CONFIG.sliding_window_size,
            k_splits=k_splits,
            segmented_accumulation=segmented,
            do_check=False,
        )


@pytest.mark.timeout(1800)
def test_ring_joint_attention_gemma4_global_segmented_accuracy():
    """Gemma4's unsplit global attention (chunk 8192, q96, packed K/V, LoFi) over a 64k prefix whose K/V rows share
    a mean direction, so the running output grows with the prefix. Segmented, RMSE stays near 0.03 at every chunk;
    unsegmented it passes the bound at the fifth chunk and reaches 0.07 at the eighth."""
    tokens_per_device = 1024
    chunk_size = tokens_per_device * MESH_CONFIG.sp_size
    run_ring_joint_sdpa_chunked(
        MESH_CONFIG,
        replace(GEMMA4_GLOBAL_CHUNKED_MODEL, d_k=640),
        chunk_size=chunk_size,
        total_seq=8 * chunk_size,
        qk_configs=[(96, 256)],
        use_ring_mla=True,
        matmul_math_fidelity=ttnn.MathFidelity.LoFi,
        segmented_accumulation=True,
        kv_mean_offset=1.0,
        rmse_threshold=0.05,
    )


# Dynamic per-chip length (MiniMax-H3 DiT on the 4x8 Galaxy): dynamic_local_n=True makes the padded length a
# runtime word the hash ignores, so one program per length class serves 74..470 tile rows per chip.
H3_DYNAMIC_HEADS_PER_CHIP = 14
H3_DYNAMIC_HEAD_DIM = 128
# The model's chunk pair per length class (DYNAMIC_RING_SDPA_CHUNKS).
H3_DYNAMIC_QK_CHUNKS = {"short": (320, 384), "long": (256, 512)}
H3_DYNAMIC_CAPACITY_TILES = 470  # 120320 rows / SP 8 / 32
H3_DYNAMIC_PCC_THRESHOLD = 0.99


def _h3_dynamic_mesh_config():
    if not MESH_CONFIG.is_galaxy:
        pytest.skip("dynamic_local_n tests use the 4x8 Galaxy geometry (TP=4, SP=8)")
    return MESH_CONFIG


def _blocked_sdpa_reference(q, k, v, block_rows=4096):
    """fp32 attention for one head, one Q row block at a time, so a 120k x 120k score matrix never materializes."""
    scale = q.shape[-1] ** -0.5
    k_t = k.float().transpose(-1, -2)
    v32 = v.float()
    out = torch.empty(q.shape[0], v.shape[-1], dtype=torch.float32)
    for start in range(0, q.shape[0], block_rows):
        end = min(start + block_rows, q.shape[0])
        scores = torch.matmul(q[start:end].float(), k_t) * scale
        out[start:end] = torch.matmul(torch.softmax(scores, dim=-1), v32)
    return out


def _h3_dynamic_semaphores(runtime):
    grid = runtime.mesh_device.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return create_global_semaphores(runtime.mesh_device, crs, 0, count=3)


def _h3_dynamic_shard_dims(runtime):
    dims = [None, None]
    dims[runtime.tp_axis] = 1
    dims[runtime.sp_axis] = 2
    return dims


def _h3_dynamic_gather_buffers(
    runtime, mesh_config, head_dim, heads_per_chip=H3_DYNAMIC_HEADS_PER_CHIP, capacity_tiles=H3_DYNAMIC_CAPACITY_TILES
):
    """Capacity-sized persistent K/V gather pair, sharded over TP heads and replicated along the SP ring."""
    mesh = runtime.mesh_device
    heads = heads_per_chip * mesh_config.tp_size
    capacity = capacity_tiles * 32 * mesh_config.sp_size
    dims = [None, None]
    dims[runtime.tp_axis] = 1
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)
    zeros = torch.zeros(1, heads, capacity, head_dim, dtype=torch.bfloat16)
    buffers = tuple(
        ttnn.from_torch(zeros, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)
        for _ in range(2)
    )
    fence_persistent_buffers(mesh)
    return buffers


def _h3_dynamic_device_inputs(runtime, q, k, v, logical_n):
    mesh = runtime.mesh_device
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=_h3_dynamic_shard_dims(runtime))
    tt_tensors = [
        ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)
        for t in (q, k, v)
    ]
    logical_n_tensor = ttnn.from_torch(
        torch.tensor([logical_n], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return (*tt_tensors, logical_n_tensor)


def _h3_dynamic_op(
    runtime, tt_q, tt_k, tt_v, logical_n_tensor, gather_k, gather_v, semaphores, *, qk_chunks, **overrides
):
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=runtime.sdpa_compute_grid,
        q_chunk_size=qk_chunks[0],
        k_chunk_size=qk_chunks[1],
        exp_approx_mode=False,
    )
    out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
        tt_q,
        tt_k,
        tt_v,
        None,
        None,
        None,
        persistent_output_buffer_k=gather_k,
        persistent_output_buffer_v=gather_v,
        joint_strategy="rear",
        logical_n=logical_n_tensor,
        program_config=program_config,
        compute_kernel_config=runtime.compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=semaphores,
        num_links=runtime.num_links,
        cluster_axis=runtime.sp_axis,
        mesh_device=runtime.mesh_device,
        topology=runtime.topology,
        subdevice_id=runtime.worker_sub_device_id,
        ccl_core_grid_offset=(runtime.ccl_column, 0),
        use_column_major_ccl=True,
        dynamic_local_n=True,
        **overrides,
    )
    return out


def _h3_dynamic_to_torch(runtime, out):
    dims = _h3_dynamic_shard_dims(runtime)
    composer = ttnn.create_mesh_composer(runtime.mesh_device, ttnn.MeshComposerConfig(dims[0], dims[1]))
    return ttnn.to_torch(out, mesh_composer=composer)


def _h3_dynamic_check(q, k, v, out, logical_n, heads, label):
    """Live rows only: finite everywhere, and PCC against the fp32 reference on the checked heads."""
    live = out[:, :, :logical_n].float()
    assert torch.isfinite(live).all(), f"{label}: pad rows leaked into live rows (non-finite output)"
    for h in heads:
        ref = _blocked_sdpa_reference(q[0, h, :logical_n], k[0, h, :logical_n], v[0, h, :logical_n])
        pcc, rmse = compute_pcc_rmse(ref, live[0, h])
        logger.info(f"{label} head {h}: PCC={pcc:.5f} RMSE={rmse:.5f}")
        assert pcc >= H3_DYNAMIC_PCC_THRESHOLD, f"{label} head {h}: PCC {pcc} below {H3_DYNAMIC_PCC_THRESHOLD}"


# Two heads per chip and a 40-tile capacity with the "long" chunks (q_chunk = 8 tiles): at 8 tile rows every
# head sits on one core (no multi-core K/V chain), from 16 rows the chains span several cores.
H3_DYNAMIC_CHAIN_HEADS_PER_CHIP = 2
H3_DYNAMIC_CHAIN_CAPACITY_TILES = 40
# (per-chip tile rows, pad rows below the padded total); the first entry is the warm point.
H3_DYNAMIC_CHAIN_ORDERS = {
    "chain_free_first": [(8, 0), (16, 100), (40, 0), (8, 0)],
    "capacity_first": [(40, 0), (8, 100), (16, 0), (40, 0)],
}


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("order", list(H3_DYNAMIC_CHAIN_ORDERS))
def test_ring_joint_attention_dynamic_local_n_chain_lengths(order):
    """The K/V chain words are rebuilt per length on the cached program: a program warmed at a chain-free
    length serves the chain-bearing ones and the mirror order. The reader's multicast flag is compile-time;
    chain_free_first hangs if a later length rebuilds its chains multicast."""
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        heads = H3_DYNAMIC_CHAIN_HEADS_PER_CHIP * tp
        capacity = H3_DYNAMIC_CHAIN_CAPACITY_TILES * 32 * sp
        torch.manual_seed(4321)
        q_cap, k_cap, v_cap = (
            torch.randn(1, heads, capacity, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16) for _ in range(3)
        )
        gather_k, gather_v = _h3_dynamic_gather_buffers(
            runtime,
            mesh_config,
            H3_DYNAMIC_HEAD_DIM,
            heads_per_chip=H3_DYNAMIC_CHAIN_HEADS_PER_CHIP,
            capacity_tiles=H3_DYNAMIC_CHAIN_CAPACITY_TILES,
        )

        def run(variant):
            tile_rows, pad_rows = variant
            sq = tile_rows * 32 * sp
            logical_n = sq - pad_rows
            q, k, v = (t[:, :, :sq].clone() for t in (q_cap, k_cap, v_cap))
            tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, logical_n)
            out = _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
            )
            _h3_dynamic_check(q, k, v, _h3_dynamic_to_torch(runtime, out), logical_n, range(heads), f"{variant}")

        assert_program_cache_flat(mesh, run, H3_DYNAMIC_CHAIN_ORDERS[order])
        assert mesh.num_program_cache_entries() == 1
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("q_heads_per_chip", [1, 8], ids=["mha", "gqa"])
def test_ring_joint_attention_dynamic_local_n_rejects_single_head(expect_error, q_heads_per_chip):
    """One K head per chip is refused before any program is built: for MHA it selects the shared-K batch chain,
    host-built per length and never rewritten on a cache hit; one-head GQA builds no chain but is untested."""
    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        gather_k, gather_v = _h3_dynamic_gather_buffers(runtime, mesh_config, H3_DYNAMIC_HEAD_DIM, heads_per_chip=1)
        sq = 148 * 32 * sp
        torch.manual_seed(7)
        q, k, v = (
            torch.randn(1, heads * tp, sq, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16)
            for heads in (q_heads_per_chip, 1, 1)
        )
        tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, sq - 100)
        mesh.disable_and_clear_program_cache()
        mesh.enable_program_cache()
        with expect_error(RuntimeError, "dynamic_local_n requires more than one K head per chip"):
            _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
            )
        assert mesh.num_program_cache_entries() == 0
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


# (per-chip tile rows, pad rows below the padded total, semaphore set) per length class; every pad stays
# inside the last shard, and the first variant of each class is the warm point.
H3_DYNAMIC_VARIANTS = {
    "short": [(148, 0, 0), (74, 1000, 1), (148, 2368, 0)],
    "long": [(287, 33, 0), (427, 5000, 1), (470, 777, 0), (287, 0, 1)],
}


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("length_class", list(H3_DYNAMIC_VARIANTS))
def test_ring_joint_attention_dynamic_local_n_flat_cache(length_class):
    """One cached program per length class serves every H3 per-chip length of the class: logical_n at and below
    the padded total, NaN in every fully padded row of Q/K/V, the two semaphore sets alternating."""
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        heads = H3_DYNAMIC_HEADS_PER_CHIP * tp
        capacity = H3_DYNAMIC_CAPACITY_TILES * 32 * sp
        torch.manual_seed(1234)
        q_cap, k_cap, v_cap = (
            torch.randn(1, heads, capacity, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16) for _ in range(3)
        )
        gather_k, gather_v = _h3_dynamic_gather_buffers(runtime, mesh_config, H3_DYNAMIC_HEAD_DIM)
        semaphore_sets = [runtime.ccl_semaphore_handles, _h3_dynamic_semaphores(runtime)]
        # First and last head of every TP shard.
        checked_heads = sorted(
            {h for d in range(tp) for h in (d * H3_DYNAMIC_HEADS_PER_CHIP, (d + 1) * H3_DYNAMIC_HEADS_PER_CHIP - 1)}
        )

        def run(variant):
            tile_rows, pad_rows, semaphore_set = variant
            sq = tile_rows * 32 * sp
            logical_n = sq - pad_rows
            poison_from = -(-logical_n // 32) * 32  # whole pad tiles only; the partial tile keeps finite keys
            q, k, v = (t[:, :, :sq].clone() for t in (q_cap, k_cap, v_cap))
            for t in (q, k, v):
                t[:, :, poison_from:] = float("nan")
            tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, logical_n)
            out = _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                semaphore_sets[semaphore_set],
                qk_chunks=H3_DYNAMIC_QK_CHUNKS[length_class],
            )
            _h3_dynamic_check(q, k, v, _h3_dynamic_to_torch(runtime, out), logical_n, checked_heads, f"{variant}")

        assert_program_cache_flat(mesh, run, H3_DYNAMIC_VARIANTS[length_class])
        assert mesh.num_program_cache_entries() == 1
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
def test_ring_joint_attention_dynamic_local_n_rehashes_on_width_change():
    """The row-free hash still keys everything else: a head-dim change adds a program, a length change does not."""
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        heads = H3_DYNAMIC_HEADS_PER_CHIP * tp
        gather_buffers = {}
        checked_heads = [0, heads - 1]

        def run(variant):
            tile_rows, head_dim = variant
            if head_dim not in gather_buffers:
                gather_buffers[head_dim] = _h3_dynamic_gather_buffers(runtime, mesh_config, head_dim)
            gather_k, gather_v = gather_buffers[head_dim]
            sq = tile_rows * 32 * sp
            logical_n = sq - 100
            torch.manual_seed(tile_rows + head_dim)
            q, k, v = (torch.randn(1, heads, sq, head_dim, dtype=torch.bfloat16) for _ in range(3))
            tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, logical_n)
            out = _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
            )
            _h3_dynamic_check(q, k, v, _h3_dynamic_to_torch(runtime, out), logical_n, checked_heads, f"{variant}")

        assert_program_cache_flat(mesh, run, [(74, 128), (148, 128), (74, 64)], miss_indices=(2,))
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
def test_ring_joint_attention_dynamic_local_n_rehashes_on_output_concat_heads():
    """The dynamic-length program hash keys output_concat_heads: the same inputs with the heads written side by side
    build a new program (a reused one would write the default head layout), and their output is the default's heads
    side by side."""
    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        heads = H3_DYNAMIC_CHAIN_HEADS_PER_CHIP * mesh_config.tp_size
        rows = 16 * 32 * mesh_config.sp_size
        torch.manual_seed(1234)
        q, k, v = (torch.randn(1, heads, rows, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16) for _ in range(3))
        tt_q, tt_k, tt_v, logical_n = _h3_dynamic_device_inputs(runtime, q, k, v, rows)
        gather_k, gather_v = _h3_dynamic_gather_buffers(
            runtime,
            mesh_config,
            H3_DYNAMIC_HEAD_DIM,
            heads_per_chip=H3_DYNAMIC_CHAIN_HEADS_PER_CHIP,
            capacity_tiles=H3_DYNAMIC_CHAIN_CAPACITY_TILES,
        )
        semaphores = _h3_dynamic_semaphores(runtime)

        def run(**overrides):
            return _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n,
                gather_k,
                gather_v,
                semaphores,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
                **overrides,
            )

        mesh.disable_and_clear_program_cache()
        mesh.enable_program_cache()
        default = _h3_dynamic_to_torch(runtime, run())
        entries = mesh.num_program_cache_entries()
        out = run(output_concat_heads=True)
        assert mesh.num_program_cache_entries() == entries + 1, "output_concat_heads reused the default program"
        dims = [None, None]
        dims[runtime.tp_axis] = 3
        dims[runtime.sp_axis] = 2
        composer = ttnn.create_mesh_composer(mesh, ttnn.MeshComposerConfig(dims[0], dims[1]))
        side_by_side = default.permute(0, 2, 1, 3).reshape(1, 1, rows, heads * H3_DYNAMIC_HEAD_DIM)
        assert torch.equal(ttnn.to_torch(out, mesh_composer=composer), side_by_side), "output_concat_heads layout"
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


# Causal dynamic_local_n. The gqa variants are the MiniMax-H3 prompt encoder's call on the 4x8: 16 Q / 2 K / 2 V
# heads per chip, 1..20 tile rows per chip. Per variant: (Q heads, K/V heads) per chip, (q_chunk, k_chunk).
H3_CAUSAL_DYNAMIC_VARIANTS = {
    "gqa_k128": ((16, 2), (128, 128)),
    "gqa_k512": ((16, 2), (128, 512)),
    "mha_k512": ((4, 4), (128, 512)),
}
H3_CAUSAL_DYNAMIC_CAPACITY_TILES = 20
# Every per-chip tile-row count, long and short alternating from the capacity warm point, then both ends again.
H3_CAUSAL_DYNAMIC_TILE_ROWS = [t for pair in zip(range(20, 10, -1), range(1, 11)) for t in pair] + [20, 1]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_acc", "fp32_acc"])
@pytest.mark.parametrize("variant", list(H3_CAUSAL_DYNAMIC_VARIANTS))
@pytest.mark.parametrize("topology", [Topology.Ring, Topology.Linear], ids=["ring", "line"])
def test_ring_joint_attention_dynamic_local_n_causal_flat_cache(topology, variant, fp32_dest_acc_en):
    """Unbalanced causal attention, MHA and grouped GQA, on both compute paths and both fabrics: one cached program
    serves every per-chip length in either direction, with a pinned chunk pair wider than the short shards. A hang
    fails the test through its timeout. Causal is checked at the padded total only, which is the encoder's call."""
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    (q_heads_per_chip, kv_heads_per_chip), qk_chunks = H3_CAUSAL_DYNAMIC_VARIANTS[variant]
    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config, topology=topology)
    try:
        mesh = runtime.mesh_device
        runtime.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
        )
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        q_heads, kv_heads = q_heads_per_chip * tp, kv_heads_per_chip * tp
        group = q_heads // kv_heads
        capacity = H3_CAUSAL_DYNAMIC_CAPACITY_TILES * 32 * sp
        torch.manual_seed(1234)
        q_cap = torch.randn(1, q_heads, capacity, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16)
        k_cap, v_cap = (torch.randn(1, kv_heads, capacity, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16) for _ in range(2))
        gather_k, gather_v = _h3_dynamic_gather_buffers(
            runtime,
            mesh_config,
            H3_DYNAMIC_HEAD_DIM,
            heads_per_chip=kv_heads_per_chip,
            capacity_tiles=H3_CAUSAL_DYNAMIC_CAPACITY_TILES,
        )
        # First and last Q head of every K/V head.
        checked_heads = sorted({h for kv in range(kv_heads) for h in (kv * group, (kv + 1) * group - 1)})
        pcc_threshold = DEFAULT_PCC_THRESHOLD_FP32 if fp32_dest_acc_en else DEFAULT_PCC_THRESHOLD

        def run(tile_rows):
            rows = tile_rows * 32
            sq = rows * sp
            q, k, v = (t[:, :, :sq].clone() for t in (q_cap, k_cap, v_cap))
            tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, sq)
            out = _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=qk_chunks,
                is_causal=True,
            )
            got = _h3_dynamic_to_torch(runtime, out).float()
            assert torch.isfinite(got).all(), f"{tile_rows} tile rows: non-finite output"
            ref = torch_sdpa_reference(q.float(), k.float(), v.float(), is_causal=True)
            worst = 1.0
            for h in checked_heads:
                # Per chip shard: one chip's wrong mask would be diluted over the whole sequence.
                for chip in range(sp):
                    shard = slice(chip * rows, (chip + 1) * rows)
                    pcc, _ = compute_pcc_rmse(ref[0, h, shard], got[0, h, shard])
                    worst = min(worst, pcc)
                    assert pcc >= pcc_threshold, f"{tile_rows} tile rows, head {h}, chip {chip}: PCC {pcc}"
            logger.info(f"{variant} {tile_rows} tile rows: min PCC={worst:.6f}")

        assert_program_cache_flat(mesh, run, H3_CAUSAL_DYNAMIC_TILE_ROWS)
        assert mesh.num_program_cache_entries() == 1
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
def test_ring_joint_attention_dynamic_local_n_rejects_unsupported_features(expect_error):
    """With the dynamic program cached, a call adding a feature the path does not serve (balanced causal or cross
    attention, an attention sink) or Q/K/V padded beyond their logical rows must raise from validation, never
    dispatch the cached program or add one."""
    mesh_config = _h3_dynamic_mesh_config()
    runtime = open_ring_joint_sdpa_runtime(mesh_config)
    try:
        mesh = runtime.mesh_device
        sp, tp = mesh_config.sp_size, mesh_config.tp_size
        heads = H3_DYNAMIC_HEADS_PER_CHIP * tp
        gather_k, gather_v = _h3_dynamic_gather_buffers(runtime, mesh_config, H3_DYNAMIC_HEAD_DIM)
        sq = 148 * 32 * sp
        torch.manual_seed(7)
        q, k, v = (torch.randn(1, heads, sq, H3_DYNAMIC_HEAD_DIM, dtype=torch.bfloat16) for _ in range(3))
        tt_q, tt_k, tt_v, logical_n_tensor = _h3_dynamic_device_inputs(runtime, q, k, v, sq - 100)
        sink = ttnn.from_torch(
            torch.zeros(1, H3_DYNAMIC_HEADS_PER_CHIP, 32, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        mesh.disable_and_clear_program_cache()
        mesh.enable_program_cache()

        def call(**overrides):
            return _h3_dynamic_op(
                runtime,
                tt_q,
                tt_k,
                tt_v,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
                **overrides,
            )

        out = call()
        _h3_dynamic_check(q, k, v, _h3_dynamic_to_torch(runtime, out), sq - 100, [0, heads - 1], "warm")
        entries = mesh.num_program_cache_entries()
        for overrides in ({"is_causal": True, "is_balanced": True}, {"is_cross": True}, {"attention_sink": sink}):
            with expect_error(RuntimeError, "dynamic_local_n"):
                call(**overrides)
        # The same buffers viewed one tile row shorter: the padded rows would be computed and written past the
        # output, so the shared miss/hit validator refuses them.
        shorter = list(tt_q.shape)
        shorter[2] -= 32
        padded = [ttnn.reshape(t, ttnn.Shape(shorter), t.padded_shape) for t in (tt_q, tt_k, tt_v)]
        with expect_error(RuntimeError, "dynamic_local_n requires Q/K/V without padding"):
            _h3_dynamic_op(
                runtime,
                *padded,
                logical_n_tensor,
                gather_k,
                gather_v,
                runtime.ccl_semaphore_handles,
                qk_chunks=H3_DYNAMIC_QK_CHUNKS["long"],
            )
        assert mesh.num_program_cache_entries() == entries
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.parametrize("sliding", [False, True], ids=["nonslide", "slide"])
def test_ring_joint_sdpa_cache_hit_uses_new_semaphores(sliding):
    """A program-cache hit must use the all-gather semaphores passed to that call (#62923).

    The global semaphores are not part of the program hash, so a second call with fresh semaphores
    hits the cache. Its override must re-point the fused all-gather at them. If it keeps the first
    call's semaphores instead, it wipes whatever that slot holds by then; in H3 that was another
    all-gather's in-flight increments, and that all-gather then waited forever.

    Call 1 runs on set A. A sentinel then goes into A on every checked core; the reader waits with
    >=, so a stale use of A cannot hang on it. Call 2 runs on set B and must not touch A.
    The sliding case runs the cache hit through the neighbor-halo exchange (semaphore 2). The halo
    reader subtracts the arrivals it waited for, so a stale halo semaphore leaves A as it found it and
    the sentinel check cannot see it. Instead, the halo receive buffers are filled with garbage after
    call 1: a halo reader still on A finds the sentinel already there, lets the SDPA start before the
    neighbor's halo lands, and call 2's output differs from call 1's.
    """
    sentinel = 0x5E5E
    mesh_config = gpt_oss_chunked_mesh_config() if sliding else MESH_CONFIG
    runtime = open_ring_joint_sdpa_runtime(mesh_config, num_global_semaphores=3)
    mesh_device = runtime.mesh_device
    sem_a = runtime.ccl_semaphore_handles
    try:
        grid = mesh_device.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        sem_b = create_global_semaphores(mesh_device, all_cores, 0, count=len(sem_a))
        # Halo readers and writers run on SDPA worker cores, so the sliding case checks the whole grid.
        first_column = 0 if sliding else runtime.ccl_column
        ag_cores = [ttnn.CoreCoord(x, y) for x in range(first_column, grid.x) for y in range(grid.y)]
        coords = [ttnn.MeshCoordinate(r, c) for r in range(mesh_device.shape[0]) for c in range(mesh_device.shape[1])]
        addrs_a = [ttnn.get_global_semaphore_address(s) for s in sem_a]

        sp_dims = [None, None]
        sp_dims[runtime.sp_axis] = 2
        if mesh_config.tp_size > 1:
            sp_dims[runtime.tp_axis] = 1
        buf_dims = [None, None]
        if mesh_config.tp_size > 1:
            buf_dims[runtime.tp_axis] = 1

        def to_mesh(t, dims, dtype=ttnn.bfloat16):
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        if sliding:
            cfg = GPT_OSS_RING_SINK_CONFIG
            b, d, chunk_size_local, window, k_chunk = 1, cfg.head_dim, 128, 128, 128
            nhq, nhk = 8 * mesh_config.tp_size, 1 * mesh_config.tp_size
            sq = chunk_size_local * mesh_config.sp_size
            q_new, k_new, v_new = fa_rand(b, nhq, sq, d), fa_rand(b, nhk, sq, d), fa_rand(b, nhk, sq, d)
            empty = torch.zeros(b, nhk, 0, d)
            q_host, k_host, v_host, _, _ = build_kv_pad_rotation_inputs(
                empty, empty, q_new, k_new, v_new, 0, mesh_config.sp_size, chunk_size_local
            )
            tt_q = to_mesh(q_host, sp_dims, cfg.q_dtype)
            tt_k = to_mesh(k_host, sp_dims, cfg.kv_dtype)
            tt_v = to_mesh(v_host, sp_dims, cfg.kv_dtype)
            buf_seq = max(math.ceil((window - 1) / k_chunk) * k_chunk, ttnn.TILE_SIZE)
            p_buf_k = to_mesh(torch.zeros(b, nhk, buf_seq, d), buf_dims, cfg.kv_dtype)
            p_buf_v = to_mesh(torch.zeros(b, nhk, buf_seq, d), buf_dims, cfg.kv_dtype)
            q_chunk, extra = 64, dict(kv_actual_isl=0, sliding_window_size=window)
            is_causal = True
        else:
            b, nh, d = 1, 4 * mesh_config.tp_size, 128
            sq = 256 * mesh_config.sp_size
            tt_q, tt_k, tt_v = (to_mesh(fa_rand(b, nh, sq, d), sp_dims) for _ in range(3))
            p_buf_k = to_mesh(torch.zeros(b, nh, sq, d), buf_dims)
            p_buf_v = to_mesh(torch.zeros(b, nh, sq, d), buf_dims)
            q_chunk, k_chunk, extra = 128, 128, {}
            is_causal = False
        fence_persistent_buffers(mesh_device)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )

        def run(sems):
            out = call_sdpa(
                tt_q,
                tt_k,
                tt_v,
                sq,
                is_causal=is_causal,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=p_buf_v,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=sems,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
                **extra,
            )
            ttnn.synchronize_device(mesh_device)
            return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]

        out_a = run(sem_a)
        if sliding:
            # Garbage halo: the SDPA reads it unless it waits for the neighbor's halo to land.
            for buf in (p_buf_k, p_buf_v):
                garbage = ttnn.from_torch(
                    torch.full(tuple(buf.shape), 1000.0),
                    dtype=buf.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                )
                ttnn.copy_host_to_device_tensor(garbage, buf)
            fence_persistent_buffers(mesh_device)
        entries = mesh_device.num_program_cache_entries()
        for addr in addrs_a:
            for coord in coords:
                for core in ag_cores:
                    ttnn.experimental.reload.write_core_l1(mesh_device, core, addr, [sentinel], coord)

        out_b = run(sem_b)
        assert mesh_device.num_program_cache_entries() == entries, "second call must be a program-cache hit"

        changed = {}
        for addr in addrs_a:
            for coord in coords:
                for core in ag_cores:
                    word = list(ttnn.experimental.reload.read_core_l1(mesh_device, core, addr, 4, coord))[0]
                    if word != sentinel:
                        changed[(hex(addr), coord[0], coord[1], core.x, core.y)] = word
        for sem in sem_a:
            ttnn.reset_global_semaphore_value(sem, 0)
        assert not changed, (
            f"cache hit reused the first call's all-gather semaphores: {len(changed)} slots changed, "
            f"e.g. {sorted(changed.items())[:4]}"
        )
        differ = [i for i, (a, b) in enumerate(zip(out_a, out_b)) if not torch.equal(a, b)]
        assert not differ, (
            f"cache hit ran the SDPA before the halo landed on devices {differ}: "
            f"max |call 2 - call 1| = {max((out_b[i] - out_a[i]).abs().max().item() for i in differ)}"
        )
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.parametrize("topology", [Topology.Ring, Topology.Linear], ids=["ring", "linear"])
def test_ring_joint_sdpa_cache_hit_after_aliased_first_call(topology, expect_error):
    """A first call that passes one buffer as both Q and K builds an entry whose buffer bindings cannot be re-patched
    (the binding resolver bails on the alias). A same-shape hit with distinct tensors must then raise, as the
    descriptor adapter does for an op without an override, instead of running on the first call's addresses."""
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, topology=topology, num_global_semaphores=3)
    mesh_device = runtime.mesh_device
    try:
        sp_dims = [None, None]
        sp_dims[runtime.sp_axis] = 2
        buf_dims = [None, None]
        if MESH_CONFIG.tp_size > 1:
            sp_dims[runtime.tp_axis] = 1
            buf_dims[runtime.tp_axis] = 1

        def to_mesh(t, dims):
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
            )

        b, nh, d = 1, 4 * MESH_CONFIG.tp_size, 128
        sq = 256 * MESH_CONFIG.sp_size
        tt_q, tt_k, tt_v = (to_mesh(fa_rand(b, nh, sq, d), sp_dims) for _ in range(3))
        p_buf_k = to_mesh(torch.zeros(b, nh, sq, d), buf_dims)
        p_buf_v = to_mesh(torch.zeros(b, nh, sq, d), buf_dims)
        fence_persistent_buffers(mesh_device)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
        )

        def run(q, k):
            call_sdpa(
                q,
                k,
                tt_v,
                sq,
                is_causal=False,
                is_balanced=False,
                p_buf_k=p_buf_k,
                p_buf_v=p_buf_v,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                ccl_semaphore_handles=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                sp_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                worker_sub_device_id=runtime.worker_sub_device_id,
                ccl_column=runtime.ccl_column,
            )
            ttnn.synchronize_device(mesh_device)

        run(tt_q, tt_q)
        entries = mesh_device.num_program_cache_entries()
        with expect_error(RuntimeError, "passed the same buffer in more than one tensor slot"):
            run(tt_q, tt_k)
        assert mesh_device.num_program_cache_entries() == entries, "the second call must be a program-cache hit"
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("topology", [Topology.Ring, Topology.Linear], ids=["ring", "linear"])
@pytest.mark.parametrize("joint_seq_len", [0, 128], ids=["no_joint", "joint"])
def test_ring_joint_sdpa_cache_hit_moved_buffers(topology, joint_seq_len):
    """Program-cache hits whose tensors sit at new addresses with new contents. A hit re-patches every buffer binding;
    the calls move every tensor (A -> B), move them back (B -> A), move one tensor at a time (Ring with a joint sequence
    only, which has every slot), and finally run on reallocated tensors. Each output must match torch and, byte for
    byte, a fresh-cache run of the same inputs. Ring merges the per-chip programs into one; on Linear the ends'
    runtime-arg counts differ, the merge declines and the hits patch per-chip programs."""
    runtime = open_ring_joint_sdpa_runtime(MESH_CONFIG, topology=topology)
    mesh_device = runtime.mesh_device
    try:
        b, nh, d = 1, 4 * MESH_CONFIG.tp_size, 128
        sq = 256 * MESH_CONFIG.sp_size
        sp_dims, buf_dims, joint_dims = [None, None], [None, None], [None, None]
        sp_dims[runtime.sp_axis] = 2
        if MESH_CONFIG.tp_size > 1:
            for dims in (sp_dims, buf_dims, joint_dims):
                dims[runtime.tp_axis] = 1
        slot_dims = {"q": sp_dims, "k": sp_dims, "v": sp_dims, "buf_k": buf_dims, "buf_v": buf_dims}
        slot_seq = {"q": sq, "k": sq, "v": sq, "buf_k": sq, "buf_v": sq}
        if joint_seq_len:
            slot_dims.update(joint_q=joint_dims, joint_k=joint_dims, joint_v=joint_dims)
            slot_seq.update(joint_q=joint_seq_len, joint_k=joint_seq_len, joint_v=joint_seq_len)

        def tensor_set():
            host = {name: torch.randn(b, nh, seq, d) for name, seq in slot_seq.items()}
            dev = {
                name: ttnn.from_torch(
                    t,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        mesh_device, mesh_shape=tuple(mesh_device.shape), dims=slot_dims[name]
                    ),
                )
                for name, t in host.items()
            }
            return host, dev

        torch.manual_seed(1234)
        sets = {"A": tensor_set(), "B": tensor_set()}
        fence_persistent_buffers(mesh_device)
        shared = [n for n in slot_dims if sets["A"][1][n].buffer_address() == sets["B"][1][n].buffer_address()]
        assert not shared, f"sets A and B share addresses for {shared}"
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
        )

        def run(pick):
            dev = {name: sets[pick[name]][1][name] for name in slot_dims}
            out, joint_out, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                dev["q"],
                dev["k"],
                dev["v"],
                dev.get("joint_q"),
                dev.get("joint_k"),
                dev.get("joint_v"),
                persistent_output_buffer_k=dev["buf_k"],
                persistent_output_buffer_v=dev["buf_v"],
                joint_strategy="rear",
                logical_n=sq,
                is_causal=False,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
            )
            ttnn.synchronize_device(mesh_device)
            return out, joint_out

        def per_device(outs):
            return [[ttnn.to_torch(t) for t in ttnn.get_device_tensors(o)] for o in outs if o is not None]

        out_dims, joint_out_dims = [None, None], [None, None]
        out_dims[runtime.sp_axis] = 2
        joint_out_dims[runtime.sp_axis] = 0  # the joint output is replicated over the ring: stack the copies on batch
        if MESH_CONFIG.tp_size > 1:
            out_dims[runtime.tp_axis] = joint_out_dims[runtime.tp_axis] = 1

        def composer(dims):
            return ttnn.create_mesh_composer(
                mesh_device, ttnn.MeshComposerConfig(*[-1 if d is None else d for d in dims])
            )

        def fresh_run(pick, label):
            """A fresh-cache run of `pick`, checked against torch; returns its per-device outputs."""
            mesh_device.disable_and_clear_program_cache()
            mesh_device.enable_program_cache()
            out, joint_out = run(pick)
            host = {name: sets[pick[name]][0][name] for name in slot_dims}

            def sequence(name):
                return torch.cat([host[name]] + ([host[f"joint_{name}"]] if joint_seq_len else []), dim=2)

            reference = torch_sdpa_reference(sequence("q"), sequence("k"), sequence("v"), is_causal=False)
            tt_out = ttnn.to_torch(out, mesh_composer=composer(out_dims))[:, :, :sq]
            assert_pcc_rmse(reference[:, :, :sq], tt_out, DEFAULT_PCC_THRESHOLD, DEFAULT_RMSE_THRESHOLD, label)
            if joint_seq_len:
                for copy in ttnn.to_torch(joint_out, mesh_composer=composer(joint_out_dims))[:, :, :joint_seq_len]:
                    assert_pcc_rmse(
                        reference[0, :, sq:], copy, DEFAULT_PCC_THRESHOLD, DEFAULT_RMSE_THRESHOLD, f"{label} joint"
                    )
            return per_device((out, joint_out))

        def assert_matches_fresh(got, fresh, label):
            differ = [
                (o, dev)
                for o in range(len(fresh))
                for dev in range(len(fresh[o]))
                if not torch.equal(got[o][dev], fresh[o][dev])
            ]
            assert not differ, f"{label}: (output, device) pairs differ from a fresh-cache run: {differ[:8]}"

        all_a = {name: "A" for name in slot_dims}
        picks = [all_a, {name: "B" for name in slot_dims}, all_a]
        if topology == Topology.Ring and joint_seq_len:
            picks += [{**all_a, name: "B"} for name in slot_dims]
        fresh = [fresh_run(pick, f"call {i} {pick}") for i, pick in enumerate(picks)]

        def hit(pick):
            entries = mesh_device.num_program_cache_entries()
            outs = run(pick)
            assert mesh_device.num_program_cache_entries() == entries, f"{pick} was not a program-cache hit"
            return outs

        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        hit_outs = [run(picks[0])] + [hit(pick) for pick in picks[1:]]  # all kept alive: each output at a new address
        for i, (pick, outs) in enumerate(zip(picks, hit_outs)):
            assert_matches_fresh(per_device(outs), fresh[i], f"call {i} {pick}")

        sets["C"] = tensor_set()  # allocated before A is freed, so no slot can land on an address it held
        fence_persistent_buffers(mesh_device)
        old = {sets[k][1][n].buffer_address() for k in "AB" for n in slot_dims}
        reused = [n for n in slot_dims if sets["C"][1][n].buffer_address() in old]
        assert not reused, f"the reallocated set reuses earlier addresses for {reused}"
        for t in sets.pop("A")[1].values():
            ttnn.deallocate(t)
        all_c = {name: "C" for name in slot_dims}
        realloc_hit = per_device(hit(all_c))
        assert_matches_fresh(realloc_hit, fresh_run(all_c, "reallocated"), "reallocated")
    finally:
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)


@pytest.mark.timeout(1800)
def test_ring_joint_sdpa_cache_hit_after_trace_and_sub_device_change():
    """A hit re-patches the merged program's buffer addresses, and dispatch retargets runtime args at the first
    enqueue, in a trace capture and when cached command sequences are rebuilt. So the hits here alternate the tensor
    sets around a trace capture + replay, under another sub-device manager (its own command sequences) and after
    switching back. Every output (the replay's too) must equal, byte for byte, a fresh-cache run of the same inputs."""
    runtime = open_ring_joint_sdpa_runtime(
        MESH_CONFIG, topology=Topology.Ring, trace_region_size=RING_JOINT_TRACE_REGION_SIZE
    )
    mesh_device = runtime.mesh_device
    trace_id = None
    try:
        b, nh, d = 1, 4 * MESH_CONFIG.tp_size, 128
        sq = 256 * MESH_CONFIG.sp_size
        sp_dims, buf_dims = [None, None], [None, None]
        sp_dims[runtime.sp_axis] = 2
        if MESH_CONFIG.tp_size > 1:
            sp_dims[runtime.tp_axis] = buf_dims[runtime.tp_axis] = 1
        slot_dims = {"q": sp_dims, "k": sp_dims, "v": sp_dims, "buf_k": buf_dims, "buf_v": buf_dims}

        def tensor_set():
            return {
                name: ttnn.from_torch(
                    torch.randn(b, nh, sq, d),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
                )
                for name, dims in slot_dims.items()
            }

        torch.manual_seed(1234)
        sets = {"A": tensor_set(), "B": tensor_set()}
        fence_persistent_buffers(mesh_device)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
        )

        def launch(name):
            t = sets[name]
            out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                t["q"],
                t["k"],
                t["v"],
                None,
                None,
                None,
                persistent_output_buffer_k=t["buf_k"],
                persistent_output_buffer_v=t["buf_v"],
                joint_strategy="rear",
                logical_n=sq,
                is_causal=False,
                is_balanced=False,
                program_config=program_config,
                compute_kernel_config=runtime.compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=runtime.ccl_semaphore_handles,
                num_links=runtime.num_links,
                cluster_axis=runtime.sp_axis,
                mesh_device=mesh_device,
                topology=runtime.topology,
                subdevice_id=runtime.worker_sub_device_id,
                ccl_core_grid_offset=(runtime.ccl_column, 0),
                use_column_major_ccl=True,
            )
            return out

        def per_device(out):
            return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]

        def run(name):
            out = launch(name)
            ttnn.synchronize_device(mesh_device)
            return per_device(out)

        fresh = {}
        for name in sets:
            mesh_device.disable_and_clear_program_cache()
            mesh_device.enable_program_cache()
            fresh[name] = run(name)
        assert any(not torch.equal(x, y) for x, y in zip(fresh["A"], fresh["B"])), "sets A and B give equal outputs"

        def check(got, name, label):
            differ = [dev for dev, (x, y) in enumerate(zip(got, fresh[name])) if not torch.equal(x, y)]
            assert not differ, f"{label}: devices {differ[:8]} differ from a fresh-cache run of set {name}"

        def hit(name, label):
            entries = mesh_device.num_program_cache_entries()
            got = run(name)
            assert mesh_device.num_program_cache_entries() == entries, f"{label} was not a program-cache hit"
            check(got, name, label)

        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        check(run("A"), "A", "miss")
        hit("B", "hit before the trace")

        entries = mesh_device.num_program_cache_entries()
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        traced = launch("A")
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        assert mesh_device.num_program_cache_entries() == entries, "the trace capture was not a program-cache hit"
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        check(per_device(traced), "A", "trace replay")
        hit("B", "hit after the trace capture")
        hit("A", "second hit after the trace capture")
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        check(per_device(traced), "A", "trace replay after eager hits")
        ttnn.release_trace(mesh_device, trace_id)
        trace_id = None

        full_grid = mesh_device.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_grid.x - 1, full_grid.y - 1))}
        )
        other = mesh_device.create_sub_device_manager([ttnn.SubDevice([crs])], 0)
        mesh_device.load_sub_device_manager(other)
        mesh_device.set_sub_device_stall_group([ttnn.SubDeviceId(0)])
        hit("B", "hit under another sub-device manager")
        hit("A", "second hit under another sub-device manager")
        mesh_device.load_sub_device_manager(runtime.sub_device_manager_id)
        mesh_device.set_sub_device_stall_group([runtime.worker_sub_device_id])
        mesh_device.remove_sub_device_manager(other)
        hit("B", "hit after a sub-device manager change")
        hit("A", "second hit after a sub-device manager change")
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)
        close_ring_joint_sdpa_runtime(runtime, clear_program_cache=True)

