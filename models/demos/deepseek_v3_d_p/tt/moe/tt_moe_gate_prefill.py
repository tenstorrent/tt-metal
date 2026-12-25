# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.reference.deepseek_v4_flash_config import DeepSeekV4FlashConfig
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.gpt_oss_120b_config import GptOss120BConfig
from models.demos.deepseek_v3_d_p.reference.kimi_k2_7_config import KimiK27Config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.reference.minimax_m2_7_config import MiniMaxM27Config
from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import MistralSmall4Config
from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_real_token_counts
from models.demos.deepseek_v3_d_p.tt.moe.debug_logging import DEBUG_LOGGING_ENABLED
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import get_sp_mesh_composer, mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import resolve_cache_dump_mode

# The noaux_tc correction bias only ranks experts (score + bias); the routing weights use the raw scores. Some
# checkpoints put it on a large per-layer offset with a small spread (GLM-5.3: ~34 +- 0.14 at layer 3), and bf16's
# spacing at that magnitude (0.0625-0.25) leaves each layer only a handful of distinct values, i.e. it erases the
# bias. Every top-k and every group score (a sum of top-2 of score + bias) is invariant to a constant shift, so a
# model that sets MOE_GATE_BIAS_CENTERED stores bias - mean(bias) instead: the same selection in exact arithmetic,
# with bf16 resolution of ~1e-3. The centred tensor has its own cache name, so an uncentred file is never loaded in
# its place.
GATE_BIAS_CACHE_NAME = "e_score_correction_bias"
GATE_BIAS_CENTERED_CACHE_NAME = "e_score_correction_bias_centered"


def gate_bias_cache_name(centered: bool) -> str:
    return GATE_BIAS_CENTERED_CACHE_NAME if centered else GATE_BIAS_CACHE_NAME


def gate_bias_centered(model_cfg) -> bool:
    """Whether a model caches its gate bias mean-centred (MOE_GATE_BIAS_CENTERED; off unless a config names it)."""
    return bool(getattr(model_cfg, "MOE_GATE_BIAS_CENTERED", False))


def centre_gate_bias(bias: torch.Tensor) -> torch.Tensor:
    """bias - mean(bias), in fp32. Pass the checkpoint's fp32 bias: centring after a bf16 cast is too late."""
    bias = bias.float()
    return bias - bias.mean()


class GateComputeMode(Enum):
    """Controls which parts of the gate computation fall back to host (torch).

    The gate has two stages: matmul (x @ W_gate) and grouped_gate (topk routing).
    Each can independently run on device (TTNN) or host (torch).
    The device gate has one precision variant (fp32).

    The device gate routing rule is selected from the model config: the grouped-topk
    op handles both cases, collapsing to a plain top-k when there is a single expert
    group (n_expert_groups == 1, e.g. Kimi) and using grouped routing otherwise.
    """

    DEVICE_FP32 = "device_fp32"  # matmul device, gate device (fp32)
    HOST_ALL = "host_all"  # matmul host, grouped gate host
    # DeepSeek-V4 hash routing: expert indices come from a static tid2eid[input_ids] table
    # (not top-k); weights are still score_func(x@W) gathered at those indices, normalized, scaled.
    # Host-first implementation reusing the V4 reference HashRouter.
    HASH_HOST = "hash_host"
    # DeepSeek-V4 hash routing fully on device: matmul device, moe_hash_gate device. The tid2eid[input_ids]
    # lookup is fused into the op's reader kernel; weights reuse the shared activation/normalize/scale path.
    HASH_DEVICE = "hash_device"
    # GPT-OSS routing: top-k on (x@W + bias) raw logits, then softmax over the selected top-k.
    GPT_HOST = "gpt_host"  # matmul device, topk+softmax on host
    GPT_DEVICE = "gpt_device"  # matmul device, ttnn.topk + ttnn.softmax on device


# Routing-math family: modes in the same family are mutually substitutable (they only trade off
# where the compute runs), but crossing families silently applies the wrong affinity function --
# moe_grouped_topk.cpp implements only sigmoid/sqrtsoftplus, never softmax, so a GPT-style router
# (Mistral) run under a "sigmoid" mode produces plausible-looking, wrong-expert routing with no error.
GATE_MODE_FAMILY = {
    GateComputeMode.DEVICE_FP32: "sigmoid",
    GateComputeMode.HOST_ALL: "sigmoid",
    GateComputeMode.HASH_HOST: "hash",
    GateComputeMode.HASH_DEVICE: "hash",
    GateComputeMode.GPT_HOST: "gpt",
    GateComputeMode.GPT_DEVICE: "gpt",
}


def assert_gate_mode_matches_adapter(variant, gate_fallback_mode: GateComputeMode) -> None:
    """The only other reader of ``adapter.default_gate_mode`` is prefill_runner.py's env-var
    fallback -- nothing ties a test's chosen mode back to it, so the adapter and the test suite can
    silently drift onto different routing families (this is how a wrong manifest gate mode survived
    review once already). Checked by family, not exact value: HOST_ALL/DEVICE_FP32 rows
    intentionally diverge from each other to exercise host-fallback paths, and must keep passing.
    """
    # A dense row drives no MoE gate and passes None: there is no chosen mode to cross-check, and
    # looking it up raises KeyError(None). Return rather than assert -- the check exists to catch a
    # row on the wrong routing FAMILY, and a row with no routing at all cannot be on the wrong one.
    if gate_fallback_mode is None:
        return
    default_mode = GateComputeMode[variant.default_gate_mode]
    expected_family = GATE_MODE_FAMILY[default_mode]
    actual_family = GATE_MODE_FAMILY[gate_fallback_mode]
    assert actual_family == expected_family, (
        f"{variant.name}: test row uses {gate_fallback_mode.name} ({actual_family} routing) but the "
        f"adapter declares default_gate_mode={variant.default_gate_mode!r} ({expected_family} routing) -- "
        "one of the two is wrong, and the model's affinity function would silently differ from what "
        "this test measures"
    )


# Per-chip prefill sequence the production deployment runs at, and the depth the MoE/gate tests
# drive. Every tuned matmul entry is keyed to it; other depths fall back to TTNN's default tiling.
GATE_PRODUCTION_SP_DIM = PREFILL_CHUNK_TOKENS_PER_CHIP


def gate_mm_config_key(sp_dim: int, per_device_emb_dim: int, n_routed_experts: int) -> tuple[int, int, int]:
    """Key one gate matmul shape into mm_configs / mm_configs_interleaved.

    The width is rounded up to a whole tile because that is the K the matmul contracts: a TILE_LAYOUT
    tensor's K comes from its padded shape, so a per-device width that is not tile-aligned runs the
    same matmul -- same K tiles, same L1 footprint -- as the next multiple of 32. GPT-OSS is the only
    model where that bites: 2880 over TP 4 is 720, i.e. 22.5 tiles. Rounding here is what keeps that
    production width and the 736 a height-sharded test's adjust_shapes_for_testing rounds it to (an
    L1 shard width must be whole tiles) on one tuned entry, instead of the production key missing.
    """
    k_tiles = (per_device_emb_dim + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE
    return (sp_dim, k_tiles * ttnn.TILE_SIZE, n_routed_experts)


def gate_mesh_axes(config) -> tuple[int, int]:
    """(sp_axis, tp_axis) from the gate config's ccl_config ("DISPATCH_AXIS" / "TP_AXIS")."""
    sp_axis = config.ccl_config.get("DISPATCH_AXIS", 0)
    tp_axis = config.ccl_config.get("TP_AXIS", 1)
    assert {sp_axis, tp_axis} == {0, 1}, f"gate DISPATCH_AXIS / TP_AXIS must be 0 and 1, got {sp_axis}, {tp_axis}"
    return sp_axis, tp_axis


def padding_config_tensor(mesh_device, padding_config: list, *, sp_axis: int) -> ttnn.Tensor:
    """[sp, 2] (local_real_tokens, pad_side) rows -> the MoE padding config device tensor, one row per SP shard
    (sharded over mesh axis ``sp_axis``, replicated over TP)."""
    return ttnn.from_torch(
        torch.tensor(padding_config, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=mesh_shard_dims(0, sp_axis), mesh_shape=mesh_device.shape),
    )


def real_row_mask_host(row_mask: tuple, n_activated_experts: int) -> torch.Tensor:
    """[sp * rows, n_activated_experts] 0/1 from packed_real_row_mask's per-chip row flags, laid out as the gate's top-k
    indices are (one row per token, one column per pick), SP chips stacked on dim 0."""
    flags = torch.tensor(row_mask, dtype=torch.int32).reshape(-1, 1)
    return flags.expand(-1, n_activated_experts).contiguous()


@dataclass
class PackedPadding:
    """A packed forward's MoE padding, shared by every MoE layer of the forward.

    ``config``: the [sp, 2] padding config from packed_real_rows. The gate's top-k and the dispatch read one leading
    real-row count per chip from it, so it masks the pad rows after a chip's last real row; None when there are none.
    ``row_mask``: packed_real_row_mask, for the pad rows ``config`` cannot mask: a partial chunk's, ahead of a
    non-empty chunk. The first MoE layer builds ``real_rows`` from it (TtMoEGatePrefill.real_rows_tensor), and every
    layer's gate turns those rows' top-k ids into the sentinel (TtMoEGatePrefill.mask_pad_rows), which
    masked_bincount, dispatch and combine skip as they skip ``config``'s pad rows. None when ``config`` masks every
    pad row (eager). A traced forward always masks: the runtime keeps one persistent PackedPadding and refreshes
    ``config`` and ``real_rows`` in place before every replay."""

    config: Optional[ttnn.Tensor] = None
    row_mask: Optional[tuple] = None
    real_rows: Optional[ttnn.Tensor] = None

    def deallocate(self) -> None:
        for t in (self.config, self.real_rows):
            if t is not None:
                ttnn.deallocate(t)
        self.config = self.real_rows = None


def packed_padding(mesh_device, chunks, sp: int, chunk_local: int, *, sp_axis: int) -> Optional[PackedPadding]:
    """An eager packed forward's PackedPadding, built once for every MoE layer of the forward; None when every row is
    real. The caller owns it (PackedPadding.deallocate).

    A partial chunk ahead of a full one leaves every chip's last row real, so packed_real_rows counts every row and
    only the row mask has pad rows to mask: the config is still built then (all rows counted), as the traced forward's
    always is."""
    from models.demos.minimax_m3.tt.packed_rows import packed_real_row_mask, packed_real_rows, packed_routed_pad_rows

    real_rows = packed_real_rows(chunks, sp, chunk_local)
    rows_per_chip = len(chunks) * chunk_local
    routed = packed_routed_pad_rows(chunks, sp, chunk_local)
    if not routed and all(r == rows_per_chip for r in real_rows):
        return None
    config = padding_config_tensor(mesh_device, [[r, 0] for r in real_rows], sp_axis=sp_axis)
    return PackedPadding(config, packed_real_row_mask(chunks, sp, chunk_local) if routed else None)


@dataclass
class TtMoEGateConfig:
    # gate_params

    ccl_config: dict = field(
        default_factory=lambda: {
            "DISPATCH_AXIS": 0,
            "TP_AXIS": 1,
            "NUM_LINKS": 2,
            # CCL topology for the TP-axis gate all-reduce. Ring requires the TP axis to be physically
            # wrapped (FABRIC_2D_TORUS_X / _XY); set from TtMoe's tp_topology. Defaults to Linear.
            "TOPOLOGY": ttnn.Topology.Linear,
        }
    )
    mm_configs: dict = field(
        default_factory=lambda: {
            # Keyed by gate_mm_config_key(sp_dim, per_device_emb_dim, n_routed_experts): __post_init__
            # re-keys every entry through it and _device_matmul looks the tuple up through it too.
            # An entry applies only at the depth it is keyed to; a missing key → TTNN auto-picks.
            # per_core_N = n_routed_experts / 32 (tile width).
            #
            # per_core_M is not free: it must equal max(1, ceil(sp_dim / (32 * num_cores))), below
            # which the 1D matmul wants more blocks than the grid has cores ("num_blocks_total <=
            # num_cores"), and a height-sharded in0 additionally pins it to shard_shape[0] / 32.
            # out_block_h follows it, and at 640 tokens it is 1: one M-tile per block.
            #
            # The other three are measured, and none takes the value a first reading suggests:
            #   in0_block_w wants roughly a QUARTER of K: one K block leaves no weight read to overlap
            #   with math, and its L1 footprint caps out_block_w -- the two couple through L1, so they
            #   are swept as a pair, and the widest that fits is not the fastest.
            #   out_subblock_w=1 wins only at a full-K in0_block_w; TTNN's area-first SUBBLOCK_HW_CHOICES
            #   (widest the dest allows) is right only for the 12-wide out_block_w.
            (GATE_PRODUCTION_SP_DIM, DeepSeekV3Config.EMB_SIZE // 4, DeepSeekV3Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=14,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=1,
                    out_block_w=8,
                    per_core_M=1,
                    per_core_N=8,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, KimiK27Config.EMB_SIZE // 4, KimiK27Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=14,
                    out_subblock_h=1,
                    out_subblock_w=4,
                    out_block_h=1,
                    out_block_w=12,
                    per_core_M=1,
                    per_core_N=12,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, KimiK3Config.EMB_SIZE // 4, KimiK3Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=14,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=1,
                    out_block_w=14,
                    per_core_M=1,
                    per_core_N=28,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, GLM53Config.EMB_SIZE // 4, GLM53Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=12,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=1,
                    out_block_w=8,
                    per_core_M=1,
                    per_core_N=8,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, MiniMaxM27Config.EMB_SIZE // 4, MiniMaxM27Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=1,
                    out_block_w=8,
                    per_core_M=1,
                    per_core_N=8,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            (
                GATE_PRODUCTION_SP_DIM,
                DeepSeekV4FlashConfig.EMB_SIZE // 4,
                DeepSeekV4FlashConfig.NUM_ROUTED_EXPERTS,
            ): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=1,
                    out_block_w=8,
                    per_core_M=1,
                    per_core_N=8,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            # 2880 // 4 is 720, i.e. 22.5 tiles, which gate_mm_config_key keys at 736: in0_block_w=23
            # is the full K, and out_block_w=4 the whole 128-expert N.
            (GATE_PRODUCTION_SP_DIM, GptOss120BConfig.EMB_SIZE // 4, GptOss120BConfig.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=23,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=1,
                    out_block_w=4,
                    per_core_M=1,
                    per_core_N=4,
                    fuse_batch=True,
                    mcast_in0=False,
                )
            ),
            "COMPUTE_CONFIG": ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
        }
    )

    # 2D program configs for an INTERLEAVED in0 (what TtMoe feeds); keyed like mm_configs, and a miss
    # falls back to the 1D entry there. The pick is by layout, not tuning: a height-sharded in0 also
    # requires K == in0_block_w and a single-column shard grid, which the gate's 11-wide grid is not.
    #
    # The op only requires ceil(N_tiles / per_core_N) <= grid.x and ceil(M_tiles / per_core_M) <=
    # grid.y, so per_core_N need NOT divide N_tiles: 896 experts' 28 N-tiles reach 10 columns at
    # per_core_N=3 (the last padded) where exact division stops at 7. The usable grid is 11x10, and 20
    # M-tiles over 10 rows forces per_core_M=2, so only the column count varies.
    #
    # The block sizes are swept, not derived: in0_block_w does NOT follow the 1D table's quarter-of-K
    # rule (that one belongs to a 1D core owning all of N), it must be swept jointly with out_subblock_w
    # because the ranking inverts once the subblock is free, and neither mcast knob is free -- trading
    # grid columns for a wider per_core_N and transpose_mcast=True both lose.
    mm_configs_interleaved: dict = field(
        default_factory=lambda: {
            (GATE_PRODUCTION_SP_DIM, DeepSeekV3Config.EMB_SIZE // 4, DeepSeekV3Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, KimiK27Config.EMB_SIZE // 4, KimiK27Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(6, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    out_block_h=2,
                    out_block_w=2,
                    per_core_M=2,
                    per_core_N=2,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, KimiK3Config.EMB_SIZE // 4, KimiK3Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(10, 10),
                    in0_block_w=14,
                    out_subblock_h=1,
                    out_subblock_w=3,
                    out_block_h=2,
                    out_block_w=3,
                    per_core_M=2,
                    per_core_N=3,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, GLM53Config.EMB_SIZE // 4, GLM53Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, MiniMaxM27Config.EMB_SIZE // 4, MiniMaxM27Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, DeepSeekV4FlashConfig.EMB_SIZE // 4, DeepSeekV4FlashConfig.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, GptOss120BConfig.EMB_SIZE // 4, GptOss120BConfig.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(4, 10),
                    in0_block_w=23,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
            (GATE_PRODUCTION_SP_DIM, MistralSmall4Config.EMB_SIZE // 4, MistralSmall4Config.NUM_ROUTED_EXPERTS): (
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(4, 10),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=1,
                    out_block_h=2,
                    out_block_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=True,
                )
            ),
        }
    )

    dim: int = DeepSeekV3Config.EMB_SIZE
    sp_dim: int = 4096  # ISL per chip
    # Enforced in __post_init__. At high expert counts moe_grouped_topk's circular buffers stop
    # fitting L1 alongside the height-sharded scores, and the clash names nothing useful.
    max_sp_dim: int | None = None
    n_routed_experts: int = DeepSeekV3Config.NUM_ROUTED_EXPERTS
    n_shared_experts: int = DeepSeekV3Config.NUM_SHARED_EXPERTS  # PREVIOUS VALUE: 2 @ddjekic to check
    n_activated_experts: int = DeepSeekV3Config.NUM_EXPERTS_PER_TOKEN
    n_expert_groups: int = DeepSeekV3Config.NUM_EXPERT_GROUPS
    n_limited_groups: int = DeepSeekV3Config.NUM_LIMITED_GROUPS  # = topk_groups
    route_scale: float = DeepSeekV3Config.ROUTE_SCALE  # PREVIOUS VALUE: 1.0 @ddjekic to check
    score_func: str = "sigmoid"
    # Cache and use the correction bias mean-centred (see centre_gate_bias / MOE_GATE_BIAS_CENTERED).
    bias_centered: bool = False

    # grid_config
    core_grid: ttnn.CoreRangeSet = field(
        default_factory=lambda: (
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))})
            if is_blackhole()
            else ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
        )
    )

    def __post_init__(self):
        if self.max_sp_dim is not None and self.sp_dim > self.max_sp_dim:
            raise ValueError(
                f"sp_dim={self.sp_dim} exceeds this model's gate ceiling max_sp_dim={self.max_sp_dim} "
                f"({self.n_routed_experts} experts). moe_grouped_topk's circular buffers scale with "
                f"experts/32 and will fail L1 allocation above it. Raise the ceiling only alongside "
                f"the op-side CB work that makes it true."
            )

        # Drop the tuned entries authored at other depths, so _device_matmul's lookup either hits an
        # entry tuned at the depth in use or misses and falls back to TTNN's default tiling. per_core_M
        # encodes the depth, so a foreign-depth entry is not merely mistuned -- the matmul rejects it
        # against a sharded in0. The surviving keys are normalized through gate_mm_config_key, the same
        # call _device_matmul forms its lookup with. The entries are Blackhole grids; Wormhole keeps those its 8x9 grid
        # holds.
        def fits(value):
            grid = value.compute_with_storage_grid_size
            return is_blackhole() or (grid.x <= 8 and grid.y <= 9)

        def resolve(configs):
            resolved = {}
            for key, value in configs.items():
                if not isinstance(key, tuple):
                    resolved[key] = value
                elif key[0] == self.sp_dim and fits(value):
                    resolved[gate_mm_config_key(*key)] = value
            return resolved

        self.mm_configs = resolve(self.mm_configs)
        self.mm_configs_interleaved = resolve(self.mm_configs_interleaved)

    @property
    def num_cores(self):
        return self.core_grid.num_cores()

    @classmethod
    def from_model_cfg(cls, model_cfg: type, **overrides) -> "TtMoEGateConfig":
        """Build from a TestVariant.model_config class. Extra kwargs override per-instance."""
        # Merged under **overrides so an explicit kwarg still wins.
        model_defaults = {
            "score_func": getattr(model_cfg, "SCORE_FUNC", cls.score_func),
            # Serves as both the default depth and the ceiling an explicit sp_dim cannot exceed.
            "sp_dim": getattr(model_cfg, "MAX_GATE_SEQ_LEN_PER_CHIP", cls.sp_dim),
            "max_sp_dim": getattr(model_cfg, "MAX_GATE_SEQ_LEN_PER_CHIP", None),
            "bias_centered": gate_bias_centered(model_cfg),
        }
        return cls(
            dim=model_cfg.EMB_SIZE,
            n_routed_experts=model_cfg.NUM_ROUTED_EXPERTS,
            n_shared_experts=model_cfg.NUM_SHARED_EXPERTS,
            n_activated_experts=model_cfg.NUM_EXPERTS_PER_TOKEN,
            n_expert_groups=model_cfg.NUM_EXPERT_GROUPS,
            n_limited_groups=model_cfg.NUM_LIMITED_GROUPS,
            route_scale=model_cfg.ROUTE_SCALE,
            **{**model_defaults, **overrides},
        )


class TtMoEGatePrefill(LightweightModule):
    """MoE gate module from DeepSeek-R1."""

    @staticmethod
    def check_cache_complete(cache_path: Path, cache_name_prefix: str, bias_centered: bool = False) -> bool:
        """Check if gate weight and bias cache files exist. ``bias_centered`` picks the bias file (see
        gate_bias_centered); a cache holding only the other one is incomplete."""
        from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import pattern_exists

        if not pattern_exists(f"{cache_name_prefix}.weight*.tensorbin", "MoEGate"):
            logger.debug(f"TTNN cache missing: {cache_name_prefix}.weight")
            return False
        bias_name = gate_bias_cache_name(bias_centered)
        # The trailing "_dtype" keeps e_score_correction_bias from also matching the _centered file.
        if not pattern_exists(f"{cache_name_prefix}.{bias_name}_dtype*.tensorbin", "MoEGate"):
            logger.debug(f"TTNN cache missing: {cache_name_prefix}.{bias_name}")
            return False
        return True

    @staticmethod
    def _convert_and_cache_gate_weights(
        torch_weight: torch.Tensor,  # (n_experts, dim) - HF format
        torch_bias: torch.Tensor,  # (n_experts,)
        config: TtMoEGateConfig,
        mesh_device: ttnn.MeshDevice,
        cache_path: Path | None,
        cache_name_prefix: str | None,
        device: ttnn.MeshDevice | None = None,  # None=cache, mesh_device=load
        *,
        cache_dump_mode: Optional[ttnn.DumpTensorMode] = None,
    ) -> dict | None:
        """
        Shared logic for converting gate weights to TTNN with caching.

        Bias handling: Cache stores unbroadcasted (n_experts,) format. On load,
        returns unbroadcasted bias for caller to broadcast to (sp_dim, n_experts).
        This is required by the moe_grouped_topk kernel.

        Returns:
            If device=None (cache mode): None
            If device=mesh_device (load mode): Dict with:
                - "weight": ttnn.Tensor on device
                - "bias_unbroadcasted": ttnn.Tensor on host (needs broadcasting)
                - "torch_weight": torch.Tensor in HF format (for fallback)
                - "torch_bias": torch.Tensor (for fallback)
        """

        def _cache_name(name):
            if cache_path is None or cache_name_prefix is None:
                return None
            return str(cache_path / f"{cache_name_prefix}.{name}")

        # Transpose weight from HF (n_experts, dim) to TTNN (dim, n_experts)
        if torch_weight is not None:
            weight_for_ttnn = torch_weight.T
        else:
            weight_for_ttnn = torch.empty(config.dim, config.n_routed_experts)

        bias_name = gate_bias_cache_name(config.bias_centered)
        if torch_bias is None:
            # Cache-only load. as_tensor DUMPS this placeholder on a miss, so refuse rather than cache garbage
            # under the centred name (an uncentred-only cache is the case this catches).
            bias_file = _cache_name(bias_name)
            if config.bias_centered and bias_file is not None:
                if not list(Path(bias_file).parent.glob(f"{Path(bias_file).name}_dtype*.tensorbin")):
                    raise FileNotFoundError(
                        f"{bias_file}*.tensorbin missing and no checkpoint bias supplied: rebuild it from the "
                        "checkpoint's fp32 bias (this model caches it mean-centred, see centre_gate_bias)"
                    )
            torch_bias = torch.empty(config.n_routed_experts)
        elif config.bias_centered:
            torch_bias = centre_gate_bias(torch_bias)

        _, tp_axis = gate_mesh_axes(config)

        # Convert weight
        weight_tt = ttnn.as_tensor(
            weight_for_ttnn,
            device=device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device else None,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device,
                dims=mesh_shard_dims(0, tp_axis),  # emb dim sharded over TP, replicated over SP
                mesh_shape=mesh_device.shape,
            ),
            cache_file_name=_cache_name("weight"),
            cache_dump_mode=resolve_cache_dump_mode(cache_dump_mode),
        )

        # Cache bias unbroadcasted (required by moe_grouped_topk)
        bias_tt = ttnn.as_tensor(
            torch_bias,
            device=None,  # Always load to host first
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=_cache_name(bias_name),
            cache_dump_mode=resolve_cache_dump_mode(cache_dump_mode),
        )

        if device is None:
            # Cache-only mode
            del weight_tt, bias_tt
            return None
        else:
            # Load mode - return tensors for __init__
            # For host fallback modes, we need actual torch tensors (not dummy zeros)
            # Convert loaded TTNN tensors back to torch format
            weight_torch_loaded = ttnn.to_torch(
                weight_tt,
                mesh_composer=ttnn.create_mesh_composer(
                    mesh_device,
                    # Concat the TP shards on tensor dim 0 and take one SP replica.
                    config=ttnn.MeshComposerConfig(
                        dims=(-1, 0) if tp_axis == 1 else (0, -1),
                        mesh_shape_override=(
                            ttnn.MeshShape(1, mesh_device.shape[1])
                            if tp_axis == 1
                            else ttnn.MeshShape(mesh_device.shape[0], 1)
                        ),
                    ),
                ),
            )
            torch_weight_hf = weight_torch_loaded.T  # Transpose to HF format: (n_experts, dim)

            # Convert bias: already on host as unbroadcasted (n_experts,)
            bias_torch_loaded = ttnn.to_torch(bias_tt)

            return {
                "weight": weight_tt,
                "bias_unbroadcasted": bias_tt,
                "torch_weight": torch_weight_hf,  # Converted from cache (not dummy!)
                "torch_bias": bias_torch_loaded,  # Converted from cache (not dummy!)
            }

    @staticmethod
    def build_ttnn_cache(
        torch_weight: torch.Tensor,
        torch_bias: torch.Tensor,
        config: TtMoEGateConfig,
        mesh_device: ttnn.MeshDevice,
        cache_path: Path,
        cache_name_prefix: str,
        cache_dump_mode: Optional[ttnn.DumpTensorMode] = None,
    ):
        """Build TTNN cache for gate weights without device copy."""
        TtMoEGatePrefill._convert_and_cache_gate_weights(
            torch_weight,
            torch_bias,
            config,
            mesh_device,
            cache_path,
            cache_name_prefix,
            device=None,
            cache_dump_mode=resolve_cache_dump_mode(cache_dump_mode),
        )

    def __init__(
        self,
        config,
        mesh_device,
        weight: torch.Tensor = None,
        bias: torch.Tensor = None,
        fallback_mode: GateComputeMode = GateComputeMode.DEVICE_FP32,
        weight_cache_path: Optional[Path] = None,
        cache_name_prefix: Optional[str] = None,
        is_balanced: bool = False,
        hash_table: torch.Tensor = None,
        cache_dump_mode: Optional[ttnn.DumpTensorMode] = None,
    ):
        """
        Args:
            weight: Gate weight in HF convention: (n_routed_experts, dim).
                    Transposed internally to (dim, n_routed_experts) for the TTNN matmul path.
            cache_dump_mode: How a weight-cache miss is written (see ttnn.as_tensor). None (default)
                follows utils/weight_cache_dump.py, which TtPrefillRuntime sets to LOCAL for a
                pipeline-parallel build, where each rank builds different layers.
            is_balanced: If True, uses zigzag (balanced) sequence placement across SP devices.
                Affects per-device real token count computation for padding awareness.
            hash_table: DeepSeek-V4 hash routing tid2eid table, shape (vocab_size, n_activated_experts).
                Required for GateComputeMode.HASH_HOST and GateComputeMode.HASH_DEVICE; ignored otherwise.
        """
        self.config = config
        self.mesh_device = mesh_device
        # SP / TP mesh axes come from the config (TtMoe sets them); default SP=0, TP=1.
        self.sp_axis, self.tp_axis = gate_mesh_axes(config)
        # Shared per-mesh CCL singleton: provides persistent global semaphores for the gate's TP
        # all-reduce so the op reuses them instead of allocating fresh L1 semaphores every layer
        # (those leaked, pinning the L1 floor and clashing with the next layer's ring_mla CBs).
        self.tt_ccl = get_tt_ccl(mesh_device)
        self._gather_reduce_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._tp_gather_semaphores = {}
        self._gate_logits_partials = None
        tp = mesh_device.shape[self.tp_axis]
        if tp > 1:
            ready_semaphore, data_valid_semaphore = self.tt_ccl.get_mla_high_bw_gather_semaphores()
            self._tp_gather_semaphores = dict(
                ready_semaphore=ready_semaphore, data_valid_semaphore=data_valid_semaphore
            )
            self._gate_logits_partials = self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                name="gate_logits_partials",
                shape=[1, tp, config.sp_dim, config.n_routed_experts],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
        self.fallback_mode = fallback_mode
        self.is_balanced = is_balanced
        # Memoization of the per-(actual_isl, padding_side, actual_start) padding_config built on HOST.
        # build_padding_config ends in a ttnn.from_torch, so re-issuing it per chunk costs a host
        # transfer; caching the device tensor avoids that. Owned here => callers must NOT deallocate it.
        self._padding_config_cache: dict = {}
        # Persistent output row for the DEVICE-built padding config (build_padding_config_device). A
        # host from_torch is illegal inside a trace capture, so the traced path derives the config
        # on-device instead and refreshes THIS buffer in place — a stable address the capture can keep
        # writing across replays. Allocated lazily on first use (warm-up, before any capture).
        self._padding_config_device: Optional[ttnn.Tensor] = None
        # Row-index / sentinel masks for _sentinel_padded_rows, keyed on the indices shape.
        self._row_masks: dict = {}

        if weight is not None and bias is not None:
            weights = self._convert_and_cache_gate_weights(
                weight,
                bias,
                config,
                mesh_device,
                weight_cache_path,
                cache_name_prefix,
                device=mesh_device,
                cache_dump_mode=resolve_cache_dump_mode(cache_dump_mode),
            )
        elif weight_cache_path is not None:
            weights = self._convert_and_cache_gate_weights(
                None,
                None,
                config,
                mesh_device,
                weight_cache_path,
                cache_name_prefix,
                device=mesh_device,
                cache_dump_mode=resolve_cache_dump_mode(cache_dump_mode),
            )
        else:
            weights = self._convert_and_cache_gate_weights(
                torch.zeros([config.n_routed_experts, config.dim]),
                torch.zeros([config.n_routed_experts]),
                config,
                mesh_device,
                None,
                None,
                device=mesh_device,
            )

        self.weight = weights["weight"]
        bias_tt = weights["bias_unbroadcasted"]
        torch_weight_fallback = weights["torch_weight"]
        torch_bias_fallback = weights["torch_bias"]

        # Broadcast bias for moe_grouped_topk kernel
        bias_torch = ttnn.to_torch(bias_tt)
        del bias_tt
        bias_broadcasted = bias_torch.repeat(config.sp_dim).view(config.sp_dim, -1)
        self.bias = ttnn.from_torch(
            bias_broadcasted,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
        )

        # Torch copies for host fallback paths — keep in HF convention (n_experts, dim)
        if fallback_mode != GateComputeMode.DEVICE_FP32:
            self.torch_weight = torch_weight_fallback  # (n_experts, dim) - HF format
            self.torch_bias = torch_bias_fallback  # (n_experts,)

        # Reference model for host grouped-gate paths
        if fallback_mode == GateComputeMode.HOST_ALL:
            from models.demos.deepseek_v3.reference.modeling_deepseek import MoEGate as ReferenceMoEGate

            self.ref_config = SimpleNamespace(
                num_experts_per_tok=config.n_activated_experts,
                n_routed_experts=config.n_routed_experts,
                routed_scaling_factor=config.route_scale,
                scoring_func=config.score_func,
                topk_method="noaux_tc",
                n_group=config.n_expert_groups,
                topk_group=config.n_limited_groups,
                norm_topk_prob=True,
                hidden_size=config.dim,
            )
            self.reference_model = ReferenceMoEGate(self.ref_config, use_bitonic_sort=True)
            self.reference_model.weight.data = self.torch_weight  # (n_experts, dim)
            self.reference_model.e_score_correction_bias.data = self.torch_bias  # (n_experts,)

        # DeepSeek-V4 hash routing: reuse the V4 reference HashRouter on host (indices via tid2eid
        # lookup; weights via score_func(x@W) gathered/normalized/scaled). No bespoke gate math here.
        if fallback_mode == GateComputeMode.HASH_HOST:
            from models.demos.deepseek_v3_d_p.reference.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HashRouter

            if hash_table is None:
                raise ValueError("GateComputeMode.HASH_HOST requires a hash_table (tid2eid).")
            self.hash_ref_config = SimpleNamespace(
                num_experts_per_tok=config.n_activated_experts,
                num_local_experts=config.n_routed_experts,
                hidden_size=config.dim,
                scoring_func=config.score_func,
                routed_scaling_factor=config.route_scale,
                vocab_size=hash_table.shape[0],
            )
            self.hash_router = DeepseekV4HashRouter(self.hash_ref_config)
            self.hash_router.eval()
            self.hash_router.weight.data = self.torch_weight  # (n_experts, dim), HF convention
            self.hash_router.tid2eid.data = hash_table.to(torch.long)

        # DeepSeek-V4 hash routing on device: ship the tid2eid table (replicated across the mesh) so the
        # moe_hash_gate reader can fuse tid2eid[input_ids]. Rows are padded to 16 uint16 (32-byte aligned)
        # for NoC page reads; the first n_activated_experts columns hold the expert ids.
        if fallback_mode == GateComputeMode.HASH_DEVICE:
            if hash_table is None:
                raise ValueError("GateComputeMode.HASH_DEVICE requires a hash_table (tid2eid).")
            self.tid2eid_dev = self._prepare_tid2eid_device(hash_table)

    # ------------------------------------------------------------------
    # Helpers: compose / shard patterns reused across fallback modes
    # ------------------------------------------------------------------

    def _compose_x_to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        """Compose TP+SP sharded x back to a single host tensor (tokens, dim)."""
        return ttnn.to_torch(
            x,
            mesh_composer=ttnn.create_mesh_composer(
                self.mesh_device,
                # Tokens (dim 0) concat over the SP axis, emb dim (-1) over the TP axis.
                config=ttnn.MeshComposerConfig(
                    dims=(0, -1) if self.sp_axis == 0 else (-1, 0),
                ),
            ),
        )

    def _compose_logits_to_host(self, logits: ttnn.Tensor) -> torch.Tensor:
        """Compose SP-sharded logits (TP-replicated after all_reduce) to host."""
        # Concat the SP shards on tensor dim 0 and collapse the TP replicas.
        return ttnn.to_torch(logits, mesh_composer=get_sp_mesh_composer(self.mesh_device, self.sp_axis))

    def _host_logits_to_device(self, host_logits: torch.Tensor) -> ttnn.Tensor:
        """Shard host logits (tokens, n_experts) back to device: SP-sharded, TP-replicated."""
        return ttnn.from_torch(
            host_logits,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device,
                dims=mesh_shard_dims(0, self.sp_axis),  # shard SP, replicate TP
                mesh_shape=self.mesh_device.shape,
            ),
        )

    def _host_scores_to_device(self, host_scores: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            host_scores,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device,
                dims=mesh_shard_dims(0, self.sp_axis),
                mesh_shape=self.mesh_device.shape,
            ),
        )

    def _prepare_tid2eid_device(self, hash_table: torch.Tensor) -> ttnn.Tensor:
        """Ship the tid2eid table replicated to all devices for the device hash gate.

        hash_table is (vocab_size, n_activated_experts). Rows are padded to 16 uint16 columns so each
        table row is a 32-byte NoC page (the moe_hash_gate reader indexes it by token id). Expert ids
        fit exactly in uint16 (unlike bf16, which cannot represent ids > 256 -> matters for dsv4_pro's
        384 experts), so this stays exact for any expert count.
        """
        vocab_size, n_act = hash_table.shape
        padded_cols = 16
        # int16 (not int32) host source: ttnn.from_torch does not narrow int32 -> uint16, so an int32
        # source leaves each expert id as 4 bytes (id, 0) and the uint16 reader reads every other slot
        # as 0. int16 matches the on-device uint16 element width (expert ids fit in int16).
        padded = torch.zeros((vocab_size, padded_cols), dtype=torch.int16)
        padded[:, :n_act] = hash_table.to(torch.int16)
        return ttnn.from_torch(
            padded,
            device=self.mesh_device,
            dtype=ttnn.uint16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def _input_ids_to_device(self, input_ids: torch.Tensor) -> ttnn.Tensor:
        """Shard host input_ids to device to match x's SP token order.

        input_ids (any shape, flattened to [total_tokens]) is reshaped to [total_tokens/32, 32] and
        SP-sharded / TP-replicated, so device d holds the same tokens as its logits rows.
        One ROW_MAJOR page = 32 uint32 token ids = one score height tile. (Assumes sequential SP
        placement; balanced/zigzag would need a matching token permutation.)
        """
        ids = input_ids.reshape(-1)
        total_tokens = ids.shape[0]
        assert total_tokens % 32 == 0, f"input_ids length ({total_tokens}) must be a multiple of 32"
        ids = ids.reshape(total_tokens // 32, 32)
        return ttnn.from_torch(
            ids.to(torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device,
                dims=mesh_shard_dims(0, self.sp_axis),  # shard tokens across SP, replicate across TP
                mesh_shape=self.mesh_device.shape,
            ),
        )

    def _host_indices_to_device(self, host_indices: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            host_indices.to(torch.int16),
            device=self.mesh_device,
            dtype=ttnn.uint16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device,
                dims=mesh_shard_dims(0, self.sp_axis),
                mesh_shape=self.mesh_device.shape,
            ),
        )

    def _device_matmul(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Gate matmul + TP all-reduce on device."""
        per_device_dim = x.shape[-1]
        n_tp_devices = self.mesh_device.shape[self.tp_axis]
        assert (
            per_device_dim * n_tp_devices == self.config.dim
        ), f"Expected per-device dim {self.config.dim // n_tp_devices}, got {per_device_dim}"
        config_key = gate_mm_config_key(self.config.sp_dim, per_device_dim, self.config.n_routed_experts)
        program_config = None
        if x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            program_config = self.config.mm_configs_interleaved.get(config_key)
        if program_config is None:
            program_config = self.config.mm_configs.get(config_key)
        if program_config is None:
            logger.warning(f"[MoeGate] No matmul program config for {config_key}, using TTNN default")

        tp_axis = self.tp_axis
        tp = self.mesh_device.shape[tp_axis]
        partials = self._gate_logits_partials
        use_gather_reduce = (
            partials is not None and len(x.shape) == 2 and x.shape[0] == partials.shape[2] and x.dtype == partials.dtype
        )
        logits = ttnn.matmul(
            x,
            self.weight,
            compute_kernel_config=self.config.mm_configs["COMPUTE_CONFIG"],
            program_config=program_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if use_gather_reduce else ttnn.L1_MEMORY_CONFIG,
        )
        if use_gather_reduce:
            rows, n = logits.shape[-2], logits.shape[-1]
            gathered = ttnn.experimental.high_bw_all_gather(
                ttnn.reshape(logits, (1, 1, rows, n)),
                dim=1,
                output_tensor=partials,
                cluster_axis=tp_axis,
                num_links=self.config.ccl_config["NUM_LINKS"],
                **self._tp_gather_semaphores,
            )
            ttnn.deallocate(logits)
            summed = ttnn.experimental.fast_reduce_nc(
                gathered,
                dims=[1],
                memory_config=ttnn.L1_MEMORY_CONFIG,
                compute_kernel_config=self._gather_reduce_kernel_config,
            )
            return ttnn.reshape(summed, (rows, n))
        if tp > 1:
            # Pass persistent CCL semaphores (created once in TT_CCL) so all_reduce_async reuses them
            # instead of internally allocating+leaking global semaphores in main L1 every call. The
            # composite all-reduce needs barrier_semaphores of size 2 ([0]=reduce-scatter, [1]=all-gather),
            # plus the reduce-scatter (3) and all-gather (2) semaphore vectors.
            logits = ttnn.experimental.all_reduce_async(
                logits,
                cluster_axis=tp_axis,
                mesh_device=self.mesh_device,
                barrier_semaphores=self.tt_ccl.barrier_semaphore_handles[tp_axis],
                rs_global_semaphores=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=tp_axis),
                ag_global_semaphores=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=tp_axis),
                num_links=self.config.ccl_config["NUM_LINKS"],
                math_op=ttnn.ReduceType.Sum,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                topology=self.config.ccl_config.get("TOPOLOGY", ttnn.Topology.Linear),
            )
        return logits

    def _host_matmul(self, x: ttnn.Tensor) -> torch.Tensor:
        """Compose x to host, run gate matmul in torch, return host logits."""
        host_x = self._compose_x_to_host(x)
        return F.linear(host_x.float(), self.torch_weight.float())

    def build_padding_config(self, actual_isl: int, padding_side: str = "right", actual_start: int = 0) -> ttnn.Tensor:
        """Create the per-SP-shard [local_num_real_tokens, pad_side] config for moe_grouped_topk.

        Public so callers (TtMoe) can build the config once and share the same tensor between
        the gate topk and the dispatch op.

        ``actual_start`` is the chunked-prefill absolute KV position of this chunk's first real
        token (0 for single-shot / non-chunked). It is REQUIRED to get the per-chip counts right:
        chunked prefill hands the MoE the KV-pad-aware ROTATED block-cyclic layout, in which chip c
        does NOT hold global tokens [c*seq_len_per_chip, (c+1)*seq_len_per_chip). Deriving the count
        as min(seq_len_per_chip, actual_isl - c*seq_len_per_chip) there sentinel-marks real tokens
        (dropping them from MoE entirely) while dispatching pad rows as real. The rotated layout is
        the identity exactly when actual_start is slab-aligned, so actual_start=0 reproduces the
        sequential result bit-for-bit and every pre-existing caller is unaffected.

        When is_balanced=True, the sequence uses zigzag placement: the original sequence
        is split into 2*sp_factor chunks and device d holds chunks d and (2*sp_factor-1-d),
        early chunk first. Padding remains contiguous on the expected side within each
        device's local buffer because early chunks always precede late chunks locally.
        Only the per-device real token count changes relative to the sequential case.
        """
        if padding_side not in ("right", "left"):
            raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")

        # actual_start MUST be part of the key: under rotated chunked prefill the per-chip real-token
        # counts are derived from it (rotated_chip_real_token_counts below), so two chunks with the same
        # actual_isl but different starts need different configs. Keying on (actual_isl, padding_side)
        # alone returned the first chunk's config for every later chunk of equal length, sentinel-marking
        # real tokens and dispatching pad rows as real.
        cache_key = (actual_isl, padding_side, actual_start or 0)
        cached = self._padding_config_cache.get(cache_key)
        if cached is not None:
            return cached

        sp_factor = self.mesh_device.shape[self.sp_axis]
        seq_len_per_chip = self.config.sp_dim
        total_tokens = sp_factor * seq_len_per_chip
        pad_side = 0 if padding_side == "right" else 1

        padding_config = []

        if actual_start:
            # Rotated chunked prefill. Both branches below assume the sequential layout, so neither
            # is valid here; fail loudly rather than silently drop tokens. Rotation implies
            # is_balanced=False (ttMLA._chunked_attn asserts it) and produces right-padding WITHIN
            # each chip by construction, so those two combinations are unreachable, not merely
            # unsupported.
            if self.is_balanced:
                raise ValueError("rotated chunked prefill (actual_start != 0) does not support is_balanced=True")
            if padding_side != "right":
                raise ValueError(
                    f"rotated chunked prefill (actual_start != 0) is right-padded by construction; "
                    f"got padding_side={padding_side!r}"
                )
            for local_real_tokens in rotated_chip_real_token_counts(
                actual_start, actual_isl, sp_factor, seq_len_per_chip
            ):
                padding_config.append([local_real_tokens, pad_side])
        elif self.is_balanced:
            num_chunks = 2 * sp_factor
            chunk_size = total_tokens // num_chunks

            for sp_idx in range(sp_factor):
                chunk_a = sp_idx
                chunk_b = num_chunks - 1 - sp_idx

                if padding_side == "right":
                    real_a = min(chunk_size, max(0, actual_isl - chunk_a * chunk_size))
                    real_b = min(chunk_size, max(0, actual_isl - chunk_b * chunk_size))
                else:
                    total_padded = max(0, total_tokens - actual_isl)
                    pad_a = min(chunk_size, max(0, total_padded - chunk_a * chunk_size))
                    pad_b = min(chunk_size, max(0, total_padded - chunk_b * chunk_size))
                    real_a = chunk_size - pad_a
                    real_b = chunk_size - pad_b

                padding_config.append([real_a + real_b, pad_side])
        else:
            for sp_idx in range(sp_factor):
                if padding_side == "right":
                    local_real_tokens = min(seq_len_per_chip, max(0, actual_isl - sp_idx * seq_len_per_chip))
                else:
                    total_padded_tokens = max(0, total_tokens - actual_isl)
                    local_padded_tokens = min(seq_len_per_chip, max(0, total_padded_tokens - sp_idx * seq_len_per_chip))
                    local_real_tokens = seq_len_per_chip - local_padded_tokens

                padding_config.append([local_real_tokens, pad_side])

        config_tensor = self._padding_config_tensor(padding_config)
        self._padding_config_cache[cache_key] = config_tensor
        return config_tensor

    def _padding_config_tensor(self, padding_config: list) -> ttnn.Tensor:
        """[sp, 2] (local_real_tokens, pad_side) rows -> the device tensor, one row per SP shard."""
        return padding_config_tensor(self.mesh_device, padding_config, sp_axis=self.sp_axis)

    def build_padding_config_device(self, metadata, padding_side: str = "right") -> ttnn.Tensor:
        """Trace-safe twin of build_padding_config: derive the per-device
        ``[local_real_tokens, pad_side]`` row ON DEVICE from this chunk's metadata tensors.

        The host builder ends in a ``ttnn.from_torch``, which is an illegal host->device write inside a
        trace capture, so a captured program can only ever replay the config of the chunk it was
        captured with. This path instead hands the op the two 1-element uint32 tensors the runtime
        already advances per chunk, and the kernel recomputes the row on-device — so one capture
        replays correctly across chunks with padding awareness left ON.

        ``metadata`` is the runtime's ``(slot_id, actual_start, actual_end)`` tuple; only actual_start
        and actual_end are read (the count needs no separate ISL — valid_end == actual_end).

        The output is a persistent buffer allocated once here and refreshed in place, so its address is
        stable across replays. Owned here => callers must NOT deallocate it.

        is_balanced=True is rejected: the zigzag per-device count is not expressible in the op's
        closed form. Rotated chunked prefill implies is_balanced=False (ttMLA._chunked_attn asserts
        it), so a traced run can never legitimately need it — fail loudly rather than silently
        compute a wrong config.
        """
        if padding_side not in ("right", "left"):
            raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
        if self.is_balanced:
            raise ValueError(
                "build_padding_config_device (the traced padding-config path) does not support "
                "is_balanced=True: the zigzag placement's per-device real-token count is not "
                "expressible in the device op's closed form. Run with is_balanced=False, or run "
                "untraced so the host builder (build_padding_config) handles the balanced layout."
            )

        sp_factor = self.mesh_device.shape[self.sp_axis]
        if self._padding_config_device is None:
            # Allocate the persistent row once. Same spec the host builder produces, so the consumers
            # (moe_grouped_topk / dispatch) see an identical tensor either way.
            self._padding_config_device = ttnn.from_torch(
                torch.zeros((sp_factor, 2), dtype=torch.int32),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh_device,
                    dims=mesh_shard_dims(0, self.sp_axis),
                    mesh_shape=self.mesh_device.shape,
                ),
            )

        # Index, do not unpack: ChunkMetadata carries an optional 4th field (tt/mla/rope.py), so a
        # strict 3-way unpack breaks as soon as a variant sets one. Fields 0-2 are the stable contract.
        actual_start, actual_end = metadata[1], metadata[2]
        return ttnn.experimental.deepseek_prefill.moe_padding_config(
            self._padding_config_device,
            actual_start,
            actual_end,
            tokens_per_chip=self.config.sp_dim,
            pad_side=0 if padding_side == "right" else 1,
            # The SP axis — the same axis sp_factor is read from above and that the config is sharded
            # along, so the op's per-chip coordinate matches the host builder's row order.
            cluster_axis=self.sp_axis,
        )

    def _device_grouped_gate_fp32(
        self,
        logits: ttnn.Tensor,
        actual_isl: int = None,
        padding_side: str = "right",
        padding_config: ttnn.Tensor = None,
        actual_start: int = 0,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Run moe_grouped_topk on device.

        The (bf16) logits and bias are fed directly to the op, which upcasts them to fp32 inside
        the kernel; no host-side fp32 typecast is needed (the method name is kept for the DEVICE_FP32
        gate mode it serves).

        When actual_isl is set, padded token rows get sentinel expert
        indices (= n_routed_experts) so downstream masked_bincount/dispatch/
        combine skip them.  For SP > 1, the padding config tensor carries
        per-device local real-token counts.

        A caller-supplied ``padding_config`` is used as-is; otherwise one is fetched from
        build_padding_config. Either way the tensor is owned by build_padding_config's memo cache
        (it is reused across forwards and trace replays), so neither this method nor the caller
        deallocates it.
        """
        owns_padding_config = padding_config is None
        if owns_padding_config:
            padding_config = (
                self.build_padding_config(actual_isl, padding_side, actual_start) if actual_isl is not None else None
            )

        # moe_grouped_topk upcasts the (bf16) logits and bias to fp32 inside the kernel, so the
        # previous host-side ttnn.typecast ops are gone. They were very short (2-5us) and created
        # op-to-op gaps that fast-dispatch could not hide.
        ttnn_scores, ttnn_top_k_experts_indices = ttnn.experimental.deepseek_prefill.moe_grouped_topk(
            logits,
            self.bias,
            n_groups=self.config.n_expert_groups,
            summed_experts_per_group=self.config.n_expert_groups // self.config.n_limited_groups,
            topk_groups=self.config.n_limited_groups,
            n_activated_experts=self.config.n_activated_experts,
            route_scale=self.config.route_scale,
            stable_sort=True,
            epsilon=1e-20,
            score_func=self.config.score_func,
            padding_config=padding_config,
            weights_layout=ttnn.ROW_MAJOR_LAYOUT if self.config.n_activated_experts <= 32 else ttnn.TILE_LAYOUT,
        )
        # padding_config is memoized + owned by build_padding_config (reused across forwards/replays). Do
        # NOT deallocate it here even on the owns_padding_config path — freeing it breaks the next cache hit.
        return ttnn_scores, ttnn_top_k_experts_indices

    def _device_hash_gate(
        self,
        logits: ttnn.Tensor,
        input_ids: torch.Tensor,
        actual_isl: int = None,
        padding_side: str = "right",
        padding_config: ttnn.Tensor = None,
        actual_start: int = 0,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Run moe_hash_gate on device: fused tid2eid[input_ids] routing + score_func/normalize/scale.

        Mirrors _device_grouped_gate_fp32's padding-config ownership, but expert selection comes
        from the hash table instead of top-k. moe_hash_gate still requires an fp32 logits input, so
        this path keeps the host-side typecast (unlike moe_grouped_topk, which upcasts internally).
        """
        if input_ids is None:
            raise ValueError("GateComputeMode.HASH_DEVICE forward requires input_ids for the tid2eid lookup.")

        owns_padding_config = padding_config is None
        if owns_padding_config:
            padding_config = (
                self.build_padding_config(actual_isl, padding_side, actual_start) if actual_isl is not None else None
            )

        logits_f32 = ttnn.typecast(logits, ttnn.float32)
        input_ids_dev = self._input_ids_to_device(input_ids)
        ttnn_scores, ttnn_top_k_experts_indices = ttnn.experimental.deepseek_prefill.moe_hash_gate(
            logits_f32,
            input_ids_dev,
            self.tid2eid_dev,
            n_activated_experts=self.config.n_activated_experts,
            route_scale=self.config.route_scale,
            epsilon=1e-20,
            score_func=self.config.score_func,
            padding_config=padding_config,
        )
        ttnn.deallocate(logits_f32)
        ttnn.deallocate(input_ids_dev)
        # padding_config is memoized + owned by build_padding_config (reused across forwards/replays). Do
        # NOT deallocate it here even on the owns_padding_config path — freeing it breaks the next cache hit.
        return ttnn_scores, ttnn_top_k_experts_indices

    def _host_grouped_gate(self, host_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run grouped_gate_golden on host. Returns (indices, scores)."""
        return self.reference_model.grouped_gate_golden(
            host_logits,
            self.torch_bias,
            self.config.route_scale,
            1e-20,
            self.config.n_expert_groups,
            self.config.n_expert_groups // self.config.n_limited_groups,
            self.config.n_limited_groups,
            self.config.n_activated_experts,
        )

    def _device_gpt_gate(self, logits: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """GPT-OSS routing on device: top-k on (logits + bias), softmax over the selected top-k.

        Unlike the DeepSeek grouped gate, the bias is folded into the logits before selection and the
        weights are a softmax over just the chosen experts (no per-expert activation / sum-normalize).
        ttnn.topk expects a tiled, interleaved input, so the L1 all-reduce output is normalized first.
        """
        logits_tiled = ttnn.to_memory_config(logits, ttnn.DRAM_MEMORY_CONFIG)
        biased = ttnn.add(logits_tiled, self.bias)
        # sorted=True so the top-k order matches torch.topk (descending) in the golden, keeping the
        # element-wise scores PCC aligned.
        values, indices = ttnn.topk(biased, k=self.config.n_activated_experts, dim=-1, sorted=True)
        scores = ttnn.softmax(values, dim=-1, numeric_stable=True)
        ttnn.deallocate(biased)
        ttnn.deallocate(values)
        ttnn.deallocate(logits_tiled)
        return scores, indices

    def _sentinel_padded_rows(self, indices: ttnn.Tensor, padding_config: ttnn.Tensor) -> ttnn.Tensor:
        """Set right-padded rows' expert ids to the n_routed_experts sentinel, as DEVICE_FP32's topk does.

        Right padding only: the caller must reject padding_side != "right" (the config's pad_side is
        not read here). The masks are built lazily on first use of each shape, so that must be
        warm-up, before any trace capture (from_torch is illegal inside a capture).
        """
        key = tuple(indices.shape)
        if key not in self._row_masks:
            rows, k = indices.shape[-2], indices.shape[-1]
            assert rows <= torch.iinfo(torch.int16).max, f"{rows} rows overflow the int16 row index"
            row_index = torch.arange(rows, dtype=torch.int16).reshape(rows, 1).expand(rows, k).reshape(key)
            self._row_masks[key] = tuple(
                ttnn.from_torch(
                    t,
                    device=self.mesh_device,
                    dtype=indices.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                )
                for t in (row_index, torch.full_like(row_index, self.config.n_routed_experts))
            )
        row_index, sentinel = self._row_masks[key]
        real = ttnn.slice(padding_config, [0, 0], [1, 1])
        real = ttnn.typecast(ttnn.to_layout(real, ttnn.TILE_LAYOUT), indices.dtype)
        is_real = ttnn.lt(row_index, real)
        out = ttnn.where(is_real, indices, sentinel)
        for t in (real, is_real, indices):
            ttnn.deallocate(t)
        return out

    def real_rows_tensor(self, row_mask: tuple) -> ttnn.Tensor:
        """packed_real_row_mask on device for mask_pad_rows: uint16 tiles shaped like this gate's top-k indices on every
        chip (sharded over the SP axis, replicated over TP). from_torch: not inside a trace capture."""
        return ttnn.from_torch(
            real_row_mask_host(row_mask, self.config.n_activated_experts),
            device=self.mesh_device,
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, dims=mesh_shard_dims(0, self.sp_axis), mesh_shape=self.mesh_device.shape
            ),
        )

    def mask_pad_rows(self, indices: ttnn.Tensor, real_rows: ttnn.Tensor) -> ttnn.Tensor:
        """Set the top-k ids of every row ``real_rows`` flags 0 to the n_routed_experts sentinel, as the top-k does for
        the padding config's trailing pad rows, so masked_bincount, dispatch and combine skip them: a packed forward's
        pad rows ahead of a later chunk's real rows (PackedPadding.real_rows). Returns new indices and frees the old.

        The sentinel tile is built on the first call per shape, so that must be warm-up, before any trace capture
        (from_torch is illegal inside a capture)."""
        assert tuple(real_rows.shape) == tuple(
            indices.shape
        ), f"real-row mask {tuple(real_rows.shape)} does not match the top-k indices {tuple(indices.shape)}"
        key = ("sentinel", tuple(indices.shape))
        if key not in self._row_masks:
            self._row_masks[key] = ttnn.from_torch(
                torch.full(tuple(indices.shape), self.config.n_routed_experts, dtype=torch.int32),
                device=self.mesh_device,
                dtype=indices.dtype,
                layout=indices.layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        # Through DRAM, then back into the indices' memory config once they are freed: an L1 result allocated
        # while they are alive lands below them and shifts later L1 buffers into ops' static circular buffers.
        memory_config = indices.memory_config()
        out = ttnn.where(real_rows, indices, self._row_masks[key], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(indices)
        if memory_config.buffer_type == ttnn.BufferType.DRAM:
            return out
        moved = ttnn.to_memory_config(out, memory_config)
        ttnn.deallocate(out)
        return moved

    def _host_gpt_gate(self, host_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """GPT-OSS routing on host. Returns (indices, scores).

        Mirrors the reference GptOssTopKRouter: top-k on (logits + bias) raw logits, then softmax over
        the selected top-k values.
        """
        biased = host_logits.float() + self.torch_bias.float()
        top_vals, top_idx = torch.topk(biased, self.config.n_activated_experts, dim=-1)
        scores = torch.softmax(top_vals, dim=-1)
        return top_idx, scores

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: ttnn.Tensor,
        actual_isl: int = None,
        padding_side: str = "right",
        padding_config: ttnn.Tensor = None,
        input_ids: torch.Tensor = None,
        actual_start: int = 0,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        mode = self.fallback_mode
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[MoeGate] fallback_mode={mode.value}")

        # ---- Phase 1: Logits (matmul) ----
        if mode in (
            GateComputeMode.DEVICE_FP32,
            GateComputeMode.HASH_DEVICE,
            GateComputeMode.GPT_HOST,
            GateComputeMode.GPT_DEVICE,
        ):
            logits = self._device_matmul(x)
        elif mode == GateComputeMode.HASH_HOST:
            pass  # the reference HashRouter computes logits from composed host x in Phase 2
        else:  # HOST_ALL
            host_logits = self._host_matmul(x)

        # ---- Phase 2: Grouped gate ----
        # The device gate kernel selects the routing rule from n_expert_groups: with a single expert
        # group (n_expert_groups == 1, e.g. Kimi) the grouped-topk op collapses to a plain top-k.
        if mode == GateComputeMode.DEVICE_FP32:
            ttnn_scores, ttnn_top_k_experts_indices = self._device_grouped_gate_fp32(
                logits,
                actual_isl=actual_isl,
                padding_side=padding_side,
                padding_config=padding_config,
                actual_start=actual_start,
            )

        elif mode == GateComputeMode.HOST_ALL:
            host_indices, host_scores = self._host_grouped_gate(host_logits)
            ttnn_scores = self._host_scores_to_device(host_scores)
            ttnn_top_k_experts_indices = self._host_indices_to_device(host_indices)
            logits = self._host_logits_to_device(host_logits)

        elif mode == GateComputeMode.HASH_HOST:
            if input_ids is None:
                raise ValueError("GateComputeMode.HASH_HOST forward requires input_ids for the tid2eid lookup.")
            host_x = self._compose_x_to_host(x)
            # Reference HashRouter returns (raw logits, weights * route_scale, expert indices).
            host_logits, host_scores, host_indices = self.hash_router(host_x, input_ids)
            ttnn_scores = self._host_scores_to_device(host_scores)
            ttnn_top_k_experts_indices = self._host_indices_to_device(host_indices)
            logits = self._host_logits_to_device(host_logits)

        elif mode == GateComputeMode.HASH_DEVICE:
            ttnn_scores, ttnn_top_k_experts_indices = self._device_hash_gate(
                logits,
                input_ids,
                actual_isl=actual_isl,
                padding_side=padding_side,
                padding_config=padding_config,
                actual_start=actual_start,
            )

        elif mode == GateComputeMode.GPT_DEVICE:
            ttnn_scores, ttnn_top_k_experts_indices = self._device_gpt_gate(logits)
            if padding_config is not None:
                if padding_side != "right":
                    raise ValueError(f"GPT_DEVICE padding awareness is right-padding only, got {padding_side!r}")
                ttnn_top_k_experts_indices = self._sentinel_padded_rows(ttnn_top_k_experts_indices, padding_config)

        elif mode == GateComputeMode.GPT_HOST:
            host_logits = self._compose_logits_to_host(logits)
            host_indices, host_scores = self._host_gpt_gate(host_logits)
            ttnn_scores = self._host_scores_to_device(host_scores)
            ttnn_top_k_experts_indices = self._host_indices_to_device(host_indices)

        return (
            ttnn_scores,
            ttnn_top_k_experts_indices,
            logits,
        )
