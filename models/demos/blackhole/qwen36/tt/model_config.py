# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Config for the Qwen3.5 / 3.6 family on Blackhole (9B single-device, 27B / 35B-A3B TP).

Subclasses tt_transformers.ModelArgs. HF_MODEL env var is canonical (hub id or local dir);
hub ids are snapshot_download'd first (AutoConfig on bare hub id is unreliable here).
Qwen3.5-specific params (GDN, partial RoPE, layer types) come from HF text config.
load_state_dict/weight_cache_path override the base meta-key (wq/wk/wv) scheme.
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from models.tt_transformers.tt.model_config import ModelArgs

# l1_small_size the GDN prefill depthwise ttnn.conv1d requires.
GDN_CONV1D_L1_SMALL_SIZE = 24576

# The TP=8 decode MLP runs on DRAM-sharded matmuls where Qwen36ModelArgs._init_tp_config allows it (mlp_decode_ds).
# False keeps the 1D decode MLP and its interleaved gate and up weights.
MLP_DECODE_DS = True
# Math fidelity of the two DRAM-sharded decode MLP matmuls (a ttnn.MathFidelity name). None: the fidelity of the other
# dense MLP matmuls, args.mlp_math_fidelity (LoFi when that is None).
MLP_DS_MATH_FIDELITY = None


def _init_mlp_decode_ds(args, mesh_device, tp8):
    """Set args.mlp_decode_ds and, when it is True, the configs of the DRAM-sharded decode MLP (Qwen36MLP, at most
    one tile of rows). Part of Qwen36ModelArgs._init_tp_config.

    gate and up are one matmul on the packed per-device [gate | up] weight that reads its activation straight from
    the RES40 width shards (decode_allreduce.RES40_GRID, [32, dim / 40] per core), the layout of the MTP verify's
    norm output. SiLU(gate) * up is written as the down matmul's input shards. Both matmuls run the multicore
    pipeline of the DRAM-sharded program (4 workers next to each DRAM bank), which needs the weight width-sharded
    over every DRAM bank of the device. The op places the output shards by per_core_N (cdiv(N, per_core_N) cores,
    row-major), so the output memory configs below repeat that placement."""
    import ttnn
    from models.demos.blackhole.qwen36.tt import tp_common as tpc
    from models.demos.blackhole.qwen36.tt.decode_allreduce import RES40_GRID

    tile = tpc.TILE_SIZE
    res_cores = RES40_GRID[0] * RES40_GRID[1]
    hidden_tiles = args.hidden_dim // args.num_devices // tile
    grid = mesh_device.compute_with_storage_grid_size()
    args.mlp_decode_ds = (
        MLP_DECODE_DS
        and tp8
        and args.mlp_1d_decode
        and mesh_device.dram_grid_size().x == tpc.DRAM_CORES
        and grid.x >= RES40_GRID[0]
        and grid.y >= RES40_GRID[1]
        and args.dim % (res_cores * tile) == 0
        and args.hidden_dim % (args.num_devices * tile) == 0
        and hidden_tiles % 2 == 0
    )
    if not args.mlp_decode_ds:
        return

    def width_shards(num_cores, shard_tiles):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True),
                (tile, shard_tiles * tile),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )

    def ds_matmul(n_tiles, in0_block_w):
        per_core_n = -(-n_tiles // min(n_tiles, 64))
        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=in0_block_w,
            per_core_M=1,
            per_core_N=per_core_n,
            fused_activation=None,
            num_workers_per_dram_bank=4,
            use_multicore_pipeline=True,
        )
        return pc, width_shards(-(-n_tiles // per_core_n), per_core_n)

    args.mlp_ds_res_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(RES40_GRID[0] - 1, RES40_GRID[1] - 1))}
            ),
            (tile, args.dim // res_cores),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    # gate and up: 136 output tiles at TP=8 -> 46 cores x 3 tiles. down: 160 -> 54 cores x 3 tiles, from 34 cores x
    # 2 tiles of SiLU(gate) * up.
    args.mlp_ds_gateup_progcfg, args.mlp_ds_gateup_out_memcfg = ds_matmul(2 * hidden_tiles, 2)
    args.mlp_ds_down_progcfg, args.mlp_ds_down_out_memcfg = ds_matmul(args.dim // tile, 2)
    args.mlp_ds_down_in_memcfg = width_shards(hidden_tiles // 2, 2)
    args.mlp_ds_gateup_weight_memcfg = tpc.create_dram_sharded_mem_config(
        args.dim, 2 * args.hidden_dim // args.num_devices
    )
    args.mlp_ds_w2_weight_memcfg = tpc.create_dram_sharded_mem_config(args.hidden_dim // args.num_devices, args.dim)
    if MLP_DS_MATH_FIDELITY is not None:
        fidelity = getattr(ttnn.MathFidelity, MLP_DS_MATH_FIDELITY)
    else:
        fidelity = getattr(args, "mlp_math_fidelity", None) or ttnn.MathFidelity.LoFi
    args.mlp_ds_compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity, fp32_dest_acc_en=True, packer_l1_acc=True
    )


@dataclass
class Qwen36PrefillOptions:
    """Prefill options of the tensor-parallel (1, N) path. The defaults are the stock path; set_column_prefill_profile()
    turns on the set measured for Qwen3.5-9B on one (1, 4) Blackhole column.

    exact_norms: RMSNorms of the prefill path at HiFi4 with fp32 accumulation (HiFi2 biases sum(x^2)).
    lm_head_cfg: LM-head compute config (tpc.lm_head_compute_config modes); None keeps QWEN36_LMHEAD_CFG.
    fused_norm_bf8 / gdn_gated_bf8: the fused distributed norm and the GDN gate multiply emit the bf8 their bf8-AGMM
        consumers gather (prefill_agmm_bf8), instead of bf16 + a cast.
    mlp_l1_acc: packer L1 accumulation for the TP prefill MLP matmuls.
    gdn_l1: grouped-prefill GDN in-projection outputs, z and conv outputs in L1.
    """

    exact_norms: bool = False
    lm_head_cfg: Optional[str] = None
    fused_norm_bf8: bool = False
    gdn_gated_bf8: bool = False
    mlp_l1_acc: bool = False
    gdn_l1: bool = False


class Qwen36ModelArgs(ModelArgs):
    """ModelArgs for the Qwen3.5 / 3.6 family on Blackhole (9B / 27B / 35B-A3B; dense + MoE)."""

    # Opt into base ModelArgs TP > n_kv_heads path; attention/tp.py replicates via replicate_kv_weight.
    SUPPORTS_KV_REPLICATION = True

    def __init__(
        self,
        mesh_device=None,
        max_batch_size=1,
        max_seq_len=2048,
        enable_mtp=None,
        **kwargs,
    ):
        # HF_MODEL is canonical (defaults to Qwen/Qwen3.6-27B). Snapshot hub ids unless
        # config.json exists locally (avoids cache-dir false positives).
        hf_model = os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.6-27B")
        if not os.path.isfile(os.path.join(hf_model, "config.json")):
            from huggingface_hub import snapshot_download

            offline = os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("CI") == "true"
            os.environ["HF_MODEL"] = snapshot_download(hf_model, local_files_only=offline)
        super().__init__(mesh_device, max_batch_size=max_batch_size, max_seq_len=max_seq_len, **kwargs)
        if mesh_device is not None:
            self.model_config["SAMPLING_AG_CONFIG"]["allow_force_argmax"] = True

        # Mirror CKPT_DIR -> checkpoint_dir for weight_cache_path / load_state_dict.
        self.checkpoint_dir = self.CKPT_DIR

        # Qwen3.5-specific params from HF text config (base sets dim, heads, layers, etc.).
        text_config = self.hf_config.get_text_config()

        # RoPE: read partial_rotary_factor from rope_parameters first (some configs nest only there).
        # Top-level-only read silently used 1.0 and broke long-context RoPE on 3.5-27B.
        rope_params = getattr(text_config, "rope_parameters", None) or {}
        self.rope_theta = rope_params.get("rope_theta", 10_000_000)
        self.partial_rotary_factor = rope_params.get(
            "partial_rotary_factor", getattr(text_config, "partial_rotary_factor", 1.0)
        )
        self.rope_head_dim = int(self.head_dim * self.partial_rotary_factor)

        # M-RoPE (multimodal rotary). The 3 sections (T, H, W) sum to rope_head_dim // 2 and drive
        # the interleaved-mrope cos/sin (modeling_qwen3_5.Qwen3_5RotaryEmbedding). For the "default"
        # rope type Qwen3.5 uses, attention_scaling is 1.0 (so text cos/sin are unchanged). The
        # spatial_merge_size + image/video token ids let the model derive the 3D position ids on
        # host from input_ids + image_grid_thw (no dependency on mm_token_type_ids from the caller).
        self.mrope_section = rope_params.get("mrope_section", [11, 11, 10])
        self.rope_attention_scaling = 1.0
        vision_config = getattr(self.hf_config, "vision_config", None)
        self.spatial_merge_size = getattr(vision_config, "spatial_merge_size", 2)
        self.image_token_id = getattr(self.hf_config, "image_token_id", None)
        self.video_token_id = getattr(self.hf_config, "video_token_id", None)

        # DeltaNet-specific parameters (base does not know about these)
        self.linear_num_key_heads = getattr(text_config, "linear_num_key_heads", 16)
        self.linear_num_value_heads = getattr(text_config, "linear_num_value_heads", 32)
        self.linear_key_head_dim = getattr(text_config, "linear_key_head_dim", 128)
        self.linear_value_head_dim = getattr(text_config, "linear_value_head_dim", 128)
        self.linear_conv_kernel_dim = getattr(text_config, "linear_conv_kernel_dim", 4)

        # Full layer_types list for DeltaNet vs full-attn dispatch.
        self.attention_type_list = getattr(text_config, "layer_types", None) or (
            ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8
        )

        # Derived
        self.linear_q_dim = self.linear_num_key_heads * self.linear_key_head_dim
        self.linear_k_dim = self.linear_num_key_heads * self.linear_key_head_dim
        self.linear_v_dim = self.linear_num_value_heads * self.linear_value_head_dim

        # MTP (multi-token prediction) head. Every Qwen3.5/3.6 checkpoint ships a single-layer
        # MTP head (mtp.*) that reuses the main embedding + LM head; it is the speculative-decode
        # drafter. mtp_use_dedicated_embeddings=False means it shares tok_embeddings.
        # Loading the head is ON by default for dense checkpoints that ship one (it is the production
        # decode path) and OFF for MoE until validated. QWEN36_MTP=1/0 forces it either way;
        # enable_mtp=False skips its weights, KV cache and construction entirely (plain decode only).
        self.mtp_num_hidden_layers = getattr(text_config, "mtp_num_hidden_layers", 0)
        self.mtp_use_dedicated_embeddings = getattr(text_config, "mtp_use_dedicated_embeddings", False)
        if enable_mtp is None:
            env = os.environ.get("QWEN36_MTP")
            if env is not None:
                enable_mtp = env != "0"
            else:
                # MTP spec decode is validated on the dense checkpoints only; MoE (35B-A3B) stays off unless forced.
                enable_mtp = (getattr(text_config, "num_experts", 0) or 0) == 0
        self.has_mtp = self.mtp_num_hidden_layers > 0 and bool(enable_mtp)
        if self.has_mtp:
            assert (
                self.mtp_num_hidden_layers == 1
            ), f"Only single-layer MTP is supported (got mtp_num_hidden_layers={self.mtp_num_hidden_layers})"
            assert (
                not self.mtp_use_dedicated_embeddings
            ), "mtp_use_dedicated_embeddings=True is unsupported (would need a separate MTP embedding/head)"

        # ------------------------------------------------------------------
        # MoE (Qwen3.5-MoE / Qwen3-Next sparse layers). All read from the parsed
        # HF text config. Absent on the dense 9B/27B, where num_experts defaults
        # to 0 → is_moe_layer() is False everywhere and the validated dense
        # Qwen36MLP path is byte-for-byte unchanged. For the 35B-A3B every layer
        # is MoE (decoder_sparse_step=1, mlp_only_layers=[]) with a gated shared
        # expert; see tt/moe/.
        # ------------------------------------------------------------------
        self.moe_num_experts = getattr(text_config, "num_experts", 0) or 0
        self.moe_top_k = getattr(text_config, "num_experts_per_tok", 0) or 0
        self.moe_intermediate_size = getattr(text_config, "moe_intermediate_size", 0) or 0
        self.moe_shared_intermediate_size = getattr(text_config, "shared_expert_intermediate_size", None)
        self.moe_norm_topk_prob = bool(getattr(text_config, "norm_topk_prob", True))
        self.moe_decoder_sparse_step = getattr(text_config, "decoder_sparse_step", 1) or 1
        self.mlp_only_layers = set(getattr(text_config, "mlp_only_layers", None) or [])

        # Lazy import for CPU-only testing.
        if mesh_device is not None:
            import ttnn

            self.weight_dtype = ttnn.bfloat8_b
            self.act_dtype = ttnn.bfloat16
        else:
            self.weight_dtype = None
            self.act_dtype = None

        # Prefill CCL experiments (default = env, off). A subclass may flip them after super().__init__ (before layers build).
        # prefill_fused_dist_norm: prefill distributed norm = one fused dit_fused_distributed_rmsnorm op (QWEN36_FUSED_DIST_NORM=1).
        # prefill_agmm_bf8: prefill AGMM gathers its activation as bf8, half the fabric bytes (QWEN36_AGMM_BF8=1).
        self.prefill_fused_dist_norm = os.environ.get("QWEN36_FUSED_DIST_NORM", "0") == "1"
        self.prefill_agmm_bf8 = os.environ.get("QWEN36_AGMM_BF8", "0") == "1"
        self.gdn_fused_prefill = os.environ.get("QWEN36_GDN_FUSED_PREFILL", "0") == "1"
        # Per-S prefill tuning hooks (None = the built-in configs). prefill_sdpa_config_fn(S) -> (q_chunk, k_chunk,
        # exp_approx) for the prefill SDPA; prefill_agmm_config_fn(S, shape_name) -> dict | None for the prefill AGMM
        # (shape_name: mlp_gateup | gdn_in | attn_qkv | gdn_out; keys: see tp_common._agmm_launch_config).
        self.prefill_sdpa_config_fn = None
        # (S_total, rows) -> (q_chunk, k_chunk, exp_approx) | dict(q=, k=, exp=[, grid=(x, y)][, variant="paged" |
        # "windowed"]) | None for the sequence-parallel prefill SDPA (S_total = keys = rows * per-row queries); the
        # tuple = paged SDPA on the full grid; "windowed" = plain windowed-causal SDPA on the gathered K/V, no paged
        # cache fill; None or a None return = prefill_sdpa_config_fn(S_total)
        self.prefill_sdpa_sp_config_fn = None
        self.prefill_agmm_config_fn = None
        # prefill_rs_hparams = (chunks_per_sync, num_workers_per_link, num_buffers_per_channel) for the prefill
        # reduce-scatters (tt_all_reduce after attention wo / MLP down / GDN out); None = the tt_all_reduce defaults.
        self.prefill_rs_hparams = None
        # prefill reduce-scatters move bf8 partials (half the fabric bytes); numerics change -- validate calibration
        self.prefill_rs_bf8 = False
        # prefill projections at S <= this use all-gather + 1D matmul instead of the fused all-gather-matmul (which has a
        # ~100 µs floor at short S); 0 = off
        self.prefill_small_m_max = 0
        self.prefill_options = Qwen36PrefillOptions()
        # Dense-MLP precision (tt/mlp.py). QWEN36_MLP_GATEUP_DTYPE unset: BFP8 gate/up + HiFi2 (this branch's default;
        # Qwen3.8-27B accuracy_512 top-1 83.40 -> 95.90 vs BFP4 + LoFi, decode ~4% slower at TP=8). Set (bfp4 | bfp8 |
        # bf16): that gate/up dtype and math fidelity None (LoFi), as on main (strands_agent sets "bfp8", validated with
        # LoFi). Down stays bfp8. None = BFP4 gate/up and LoFi. The tensor cache keys files on dtype, so switching never
        # reuses them. The MoE shared expert always keeps BFP4 + LoFi.
        _gu = os.environ.get("QWEN36_MLP_GATEUP_DTYPE")
        if _gu is not None and _gu not in ("bfp4", "bfp8", "bf16"):
            raise ValueError(f"QWEN36_MLP_GATEUP_DTYPE={_gu!r}: expected one of bfp4, bfp8, bf16")
        self.mlp_gateup_dtype = None
        self.mlp_math_fidelity = None
        if mesh_device is not None:  # ttnn is imported above only with a device (CPU-only tests)
            if _gu is None:
                self.mlp_gateup_dtype = ttnn.bfloat8_b
                self.mlp_math_fidelity = ttnn.MathFidelity.HiFi2
            else:
                self.mlp_gateup_dtype = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[_gu]
        # cap (channels) for the GDN prefill conv's channel_chunk_size (gdn/tp.py kda_channel_chunk_size); smaller chunks
        # spread work over more cores (bit-exact)
        self.kda_conv_chunk_cap = 512

        # TP config (num_devices>1 only). 27B (1,4) sharded dims + DRAM matmul cfgs; see tp_common.py.
        self.num_devices = mesh_device.get_num_devices() if mesh_device is not None else 1
        # On a 2D (rows, tp) mesh TP runs along axis 1 and rows hold replicas or sequence shards: num_devices is the TP
        # degree everywhere in qwen36. is_galaxy would select the TG norm paths, which assume a 4-wide TP axis.
        is_2d = mesh_device is not None and all(d > 1 for d in tuple(mesh_device.shape))
        self.mesh_rows = mesh_device.shape[0] if is_2d else 1
        if is_2d:
            self.num_devices = mesh_device.shape[1]
            self.is_galaxy = False
        if mesh_device is not None and self.num_devices > 1:
            self._init_tp_config(mesh_device)

    def _init_tp_config(self, mesh_device):
        """Per-device sharded dims + DRAM matmul/mem configs for TP (num_devices>1)."""
        import ttnn
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        tp = self.num_devices
        self.cluster_shape = list(mesh_device.shape)

        # GDN dims (match qwen35_27b reference names).
        self.gdn_nk = self.linear_num_key_heads
        self.gdn_dk = self.linear_key_head_dim
        self.gdn_nv = self.linear_num_value_heads
        self.gdn_dv = self.linear_value_head_dim
        self.gdn_program_config = None
        self.gdn_wy_inverse = None
        self.gdn_conv_kernel_size = self.linear_conv_kernel_dim
        self.gdn_key_dim = self.linear_q_dim  # q and k equal
        self.gdn_value_dim = self.linear_v_dim
        self.gdn_qkv_dim = self.linear_q_dim + self.linear_k_dim + self.linear_v_dim
        self.gdn_z_dim = self.linear_v_dim
        self.gdn_chunk_size = 128  # GDN seq kernel requires 128

        # Per-device (sharded) dims
        assert self.n_heads % tp == 0, f"n_heads {self.n_heads} not divisible by TP={tp}"
        assert self.gdn_nk % tp == 0 and self.gdn_nv % tp == 0, "GDN head counts must divide by TP"
        self.n_local_heads = self.n_heads // tp
        self.n_local_kv_heads = max(1, self.n_kv_heads // tp)
        # 35B-A3B has 2 KV heads on 4 devices -> True (each KV head replicated across tp/n_kv_heads
        # devices); dense 27B has n_kv_heads >= tp -> False (even shard).
        self.kv_replication = tp > self.n_kv_heads
        self.gdn_nk_tp = self.gdn_nk // tp
        self.gdn_nv_tp = self.gdn_nv // tp
        self.gdn_qkv_dim_tp = self.gdn_qkv_dim // tp
        self.gdn_z_dim_tp = self.gdn_z_dim // tp
        self.gdn_qkvz_dim_tp = (self.gdn_qkv_dim + self.gdn_z_dim) // tp
        # Per-device width of the [qkv|z|a|b] fused in-projection: folding the tiny a/b (decay/beta)
        # projection into qkvz removes a whole decode matmul while keeping the (good) K=dim. Default
        # (was QWEN36_GDN_FUSE_AB); gdn/tp.py fuses whenever the qkvz weight is DRAM-sharded.
        self.gdn_qkvzab_dim_tp = self.gdn_qkvz_dim_tp + 2 * self.gdn_nv_tp
        self.gdn_value_dim_tp = self.gdn_value_dim // tp
        self.gdn_key_dim_tp = self.gdn_key_dim // tp
        self.attn_out_dim_tp = (self.n_heads * self.head_dim) // tp
        kv_dim_per_device = self.n_local_kv_heads * self.head_dim

        # DRAM-sharded weights: column-parallel [hidden, out_tp]
        self.gdn_qkvz_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, self.gdn_qkvz_dim_tp)
        self.gdn_qkvzab_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, self.gdn_qkvzab_dim_tp)
        self.attn_qg_weight_memcfg = tpc.create_dram_sharded_mem_config(
            self.dim, self.n_local_heads * self.head_dim * 2
        )
        self.attn_k_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, kv_dim_per_device)
        self.attn_v_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, kv_dim_per_device)
        # Fused [q+gate | k | v] in-projection (P4: QWEN36_FUSED_QKV) — one column-parallel matmul.
        self.attn_qkv_fused_dim_tp = self.n_local_heads * self.head_dim * 2 + 2 * kv_dim_per_device
        self.attn_qkv_fused_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, self.attn_qkv_fused_dim_tp)
        self.mlp_w1_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, self.hidden_dim // tp)
        self.mlp_w3_weight_memcfg = tpc.create_dram_sharded_mem_config(self.dim, self.hidden_dim // tp)
        # row-parallel out-projections: DRAM-INTERLEAVED (None -> plain ttnn.linear); DRAM-sharding narrow-K here loses to the interleaved 1D kernel and adds 2 reshards/layer.
        self.gdn_out_weight_memcfg = None
        self.attn_wo_weight_memcfg = None
        self.mlp_w2_weight_memcfg = tpc.create_dram_sharded_mem_config(self.hidden_dim // tp, self.dim)

        # DRAM-sharded matmul progcfgs (decode, M=1)
        M = 1
        self.gdn_qkvz_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, self.gdn_qkvz_dim_tp)
        self.gdn_qkvzab_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, self.gdn_qkvzab_dim_tp)
        self.gdn_out_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.gdn_value_dim_tp, self.dim)
        self.attn_qg_progcfg = tpc.create_dram_sharded_matmul_program_config(
            M, self.dim, self.n_local_heads * self.head_dim * 2
        )
        self.attn_k_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, kv_dim_per_device)
        self.attn_v_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, kv_dim_per_device)
        self.attn_qkv_fused_progcfg = tpc.create_dram_sharded_matmul_program_config(
            M, self.dim, self.attn_qkv_fused_dim_tp
        )
        self.attn_wo_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.attn_out_dim_tp, self.dim)
        self.mlp_w1_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, self.hidden_dim // tp)
        self.mlp_w3_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.dim, self.hidden_dim // tp)
        self.mlp_w2_progcfg = tpc.create_dram_sharded_matmul_program_config(M, self.hidden_dim // tp, self.dim)

        # 1D decode MLP matmuls (DEFAULT): small grids beat the ~80-core DRAM-sharded grid on the
        # bandwidth-bound skinny (M<=1) decode matmuls. Interleaved weights.
        # decode_grid_w = the device worker-grid width (11 on BH P150, 8 on WH). Shaping the 1D-mcast
        # grid WIDE-first (up to this many cols) beats the old cols<=8 shaping by ~2% on this matmul —
        # a wide-short grid shortens the in0 multicast column (test_mlp_matmul_sweep wide1d_* vs
        # forced1d_*). Applied to gate/up ONLY (the swept, verified projections); the others below keep
        # the legacy cols<=8 shaping (grid_w default) until their shapes are swept too.
        grid = mesh_device.compute_with_storage_grid_size()
        # The worker grid, (x, y): _column_agmm_config drops an entry that does not fit it (a harvested P150 is 11 wide).
        self.compute_grid_size = (int(grid.x), int(grid.y))
        self.decode_grid_w = grid.x
        self.mlp_1d_decode = True
        # gate/up: num_cores=44 -> 11x4 on BH, the fastest measured config (wide1d_11x4c, 42.8us vs
        # 43.9us for the old 8x4=forced1d_32c). On WH (decode_grid_w=8) this falls back to 8x6.
        self.mlp_w1_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M,
            self.dim,
            self.hidden_dim // tp,
            num_cores=44,
            fused_activation=ttnn.UnaryOpType.SILU,
            grid_w=self.decode_grid_w,
        )
        self.mlp_w3_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M, self.dim, self.hidden_dim // tp, num_cores=44, grid_w=self.decode_grid_w
        )
        # down: num_cores=33 -> 11x3 on BH, the fastest measured config (wide1d_11x3c, ~63us, +28% vs
        # the old 8x2). On WH (decode_grid_w=8) this falls back to 8x5.
        self.mlp_w2_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M, self.hidden_dim // tp, self.dim, num_cores=33, grid_w=self.decode_grid_w
        )

        # Input-projection 1D decode (DEFAULT): same idea for attn QKV+gate and GDN QKVZAB in-projections.
        # Weights load interleaved (prefill AGMM verified bit-identical); tuned grids per test_mlp_matmul_sweep.
        self.proj_1d_decode = True
        # TP=8 column-parallel outputs are half as wide as TP=4's and want more, wider grids: single-chip trace
        # microbench on the 12x10 BH grid, BFP8 HiFi2, M=32 (us per matmul): attn qkv 5120x2048 64c 8-wide 39.6 ->
        # 60c device-wide 30.2; GDN in 5120x2080 44c 31.7 -> 84c 30.9. K and in0_block_w are unchanged, so every
        # output tile runs the same K loop. TP=4 keeps its tuned grids, and so does a TP=8 grid too narrow for 84
        # cores (8 wide on Wormhole: 11 rows).
        grid_rows = mesh_device.compute_with_storage_grid_size().y
        tp8 = tp == 8 and math.ceil(84 / self.decode_grid_w) <= grid_rows
        self.attn_qkv_decode_1d_progcfg = (
            tpc.create_matmul_1d_decode_progcfg(
                M, self.dim, self.attn_qkv_fused_dim_tp, num_cores=60, grid_w=self.decode_grid_w
            )
            if tp8
            else tpc.create_matmul_1d_decode_progcfg(M, self.dim, self.attn_qkv_fused_dim_tp, num_cores=64)
        )
        # gdn_qkvz: num_cores=44 -> 11x4 on BH, the fastest measured config (wide1d_11x4c, ~59us, +22%
        # vs the old 8x5). On WH (decode_grid_w=8) this falls back to 8x6.
        self.gdn_qkvz_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M, self.dim, self.gdn_qkvzab_dim_tp, num_cores=84 if tp8 else 44, grid_w=self.decode_grid_w
        )
        # Output projections (attn wo, GDN o_proj): already interleaved+auto (no weight relayout, not in
        # the prefill AGMM fusion), so this just swaps ttnn-auto for a tuned ~32-core 1D decode grid.
        # attn_wo: num_cores=33 -> 11x3 on BH, the fastest measured config (wide1d_11x3c, ~24us, +25%
        # vs the old 8x4). On WH (decode_grid_w=8) this falls back to 8x5.
        self.attn_wo_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M, self.attn_out_dim_tp, self.dim, num_cores=33, grid_w=self.decode_grid_w
        )
        # gdn_out: num_cores=33 -> 11x3 on BH, the fastest measured config (wide1d_11x3c, ~24us, +25%
        # vs the old 8x4; same 1536x5120 shape as attn_wo). On WH (decode_grid_w=8) this falls back to 8x5.
        self.gdn_out_decode_1d_progcfg = tpc.create_matmul_1d_decode_progcfg(
            M, self.gdn_value_dim_tp, self.dim, num_cores=33, grid_w=self.decode_grid_w
        )
        _init_mlp_decode_ds(self, mesh_device, tp8)

        # Prefill matmul factory (M = seq_len)
        self._prefill_grid = tpc.prefill_grid_default()
        self.prefill_tuning = tpc.prefill_tuning(tp)
        if self.moe_num_experts > 0:
            # The dense TP=4 tuning picks in0_block_w = min(cap, k_tiles // grid), which the
            # 35B-A3B's attention/GDN prefill K dims don't divide (Kt % in0_block_w != 0). Force
            # the divisor path (largest divisor of k_tiles ≤ cap) so the block always divides;
            # dense 9B/27B keep their tuned block.
            self.prefill_tuning = {**self.prefill_tuning, "in0_block_w_divisor": True}
        self.prefill_progcfg = lambda seq_len, k, n: tpc.create_prefill_matmul_program_config(
            seq_len, k, n, grid_size=self._prefill_grid, tuning=self.prefill_tuning
        )

        # Activation shard configs
        self.act_shard_hidden = tpc.create_activation_shard_config(self.dim)
        self.act_shard_gdn_value = tpc.create_activation_shard_config(self.gdn_value_dim_tp)
        self.act_shard_attn_out = tpc.create_activation_shard_config(self.attn_out_dim_tp)

        # KV-cache height shard for paged_update_cache (one user per core).
        _B = max(1, self.max_batch_size)
        _cols = next(c for c in range(min(8, _B), 0, -1) if _B % c == 0)
        _rows = _B // _cols
        self.kv_update_shard_cfg = ttnn.create_sharded_memory_config(
            shape=(tpc.TILE_SIZE, self.head_dim),
            core_grid=ttnn.CoreGrid(x=_cols, y=_rows),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def _set_hf_params(self, checkpoint_dir):
        # trust_remote_code before base AutoConfig load.
        self.trust_remote_code_hf = True
        super()._set_hf_params(checkpoint_dir)

    def _set_params_from_dict(self, config):
        # Qwen3.5-MoE checkpoints have NO dense `intermediate_size` (every layer is
        # sparse MoE), but the base ModelArgs still requires it (or ffn_dim_multiplier)
        # to derive the dense `hidden_dim`. That hidden_dim is vestigial here — MoE
        # layers route through tt/moe, not the dense MLP memcfgs — so inject the
        # per-expert intermediate as a tile-aligned stand-in purely to satisfy the
        # base. The dense 9B/27B carry a real intermediate_size and are untouched.
        if not config.get("intermediate_size") and config.get("moe_intermediate_size"):
            config = {**config, "intermediate_size": config["moe_intermediate_size"]}
        super()._set_params_from_dict(config)

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.attention_type_list[layer_idx] == "full_attention"

    def is_deltanet_layer(self, layer_idx: int) -> bool:
        return self.attention_type_list[layer_idx] == "linear_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        """True when this layer uses the sparse MoE MLP instead of the dense SwiGLU.

        Follows the HF Qwen3-Next / Qwen3.5-MoE rule: a layer is MoE when there
        are experts, it is not forced dense (mlp_only_layers), and it falls on
        the decoder_sparse_step cadence. On the dense 9B/27B num_experts==0 so
        this is always False and the Qwen36MLP path is byte-for-byte unchanged.
        """
        if self.moe_num_experts <= 0:
            return False
        if layer_idx in self.mlp_only_layers:
            return False
        return (layer_idx + 1) % self.moe_decoder_sparse_step == 0

    # Prefill AGMM launch configs of the column profile, (grid_x, grid_y, workers/link, M_block, N_block) per call site
    # and bucket ("site@S"; rows S = Bg * Tb), measured on a (1, 4) column; a missing site = the qwen36 default.
    _COLUMN_AGMM = {
        "mlp_gateup@128": (12, 9, 6, 1, 8),
        "mlp_gateup@384": (12, 9, 6, 1, 8),
        "mlp_gateup": (12, 9, 6, 4, 12),
        "gdn_in@128": (8, 9, 6, 4, 8),
        "gdn_in@384": (12, 9, 6, 2, 8),
        "gdn_in": (12, 9, 6, 8, 12),
        "attn_qkv@128": (12, 9, 6, 2, 16),
        "attn_qkv@384": (12, 9, 6, 1, 12),
        "attn_qkv": (12, 9, 6, 8, 12),
        "gdn_out@1152": (12, 9, 6, 4, 16),
    }

    def set_column_prefill_profile(self):
        """Prefill settings measured for Qwen3.5-9B (dense, dim 4096) on one (1, 4) Blackhole column, for requests of up
        to ~1.2k new tokens (text, or one image up to 1 MP): BFP8 + HiFi2 dense MLP, exact norms, HiFi4 LM head, bf8
        CCLs, GDN activations in L1, SDPA chunks, small-M projections at 128 rows and per-bucket AGMM launch configs.
        Call before the layers are built (Qwen36Model.from_pretrained(prefill_profile="column") does)."""
        assert (
            self.moe_num_experts <= 0 and self.dim == 4096 and tuple(self.cluster_shape)[0] == 1
        ), "measured for a dense dim-4096 checkpoint on a (1, N) mesh"
        import ttnn

        self.prefill_fused_dist_norm = True
        self.prefill_agmm_bf8 = True
        self.mlp_gateup_dtype = ttnn.bfloat8_b
        self.mlp_math_fidelity = ttnn.MathFidelity.HiFi2
        self.prefill_small_m_max = 128
        self.prefill_sdpa_config_fn = lambda S: (128, 128, True)
        self.prefill_agmm_config_fn = self._column_agmm_config
        self.prefill_options = Qwen36PrefillOptions(
            exact_norms=True,
            lm_head_cfg="hifi4_fp32",
            fused_norm_bf8=True,
            gdn_gated_bf8=True,
            mlp_l1_acc=True,
            gdn_l1=True,
        )

    def _column_agmm_config(self, S, name):
        """The measured launch config of AGMM call site `name` at S rows, or None for the qwen36 default: S of 2048 or
        more, no entry, or an entry that does not fit the device's worker grid (wider than it, or reaching the row the
        fabric muxes take below it, as agmm_tuned_config checks). Args built without a device check no grid."""
        if S >= 2048:  # measured below 2048 rows
            return None
        for key in (f"{name}@{S}", name):
            if key in self._COLUMN_AGMM:
                gx, gy, workers, mb, nb = self._COLUMN_AGMM[key]
                grid = getattr(self, "compute_grid_size", None)
                if grid is not None and (gx > grid[0] or gy >= grid[1]):
                    return None
                return {"grid_x": gx, "grid_y": gy, "num_workers_per_link": workers, "M_block": mb, "N_block": nb}
        return None

    def is_distributed_norm(self, mode):
        """Multi-device prefill always takes the distributed-norm path.

        The prefill norm-all-gather fusion (all_gather_minimal_matmul_async in-proj) needs the norm
        to honor enable_all_gather and leave its output hidden-fractured for the fused matmul to
        gather. The base enables the distributed-norm path only for dim>4096 (an L1 heuristic the
        dense 27B's 5120 hits but the MoE 35B-A3B's 2048 and the dense 9B's 4096 miss) -- on the miss
        it force-gathers the norm output, so the AGMM in-proj double-gathers (K mismatch). Decode
        keeps the base rule.
        """
        from models.tt_transformers.tt.common import Mode

        if self.is_multichip and mode == Mode.PREFILL:
            return True
        return super().is_distributed_norm(mode)

    @property
    def base_model_name(self):
        # get_base_model_name() strips "-A3B" (Qwen3.6-35B-A3B -> Qwen3.6-35B), so the emitted
        # benchmark name misses this checkpoint's perf targets; keep the full name for MoE.
        # getattr: read during base __init__ before moe_num_experts is set.
        if getattr(self, "moe_num_experts", 0) > 0:
            return self.model_name
        return super().base_model_name

    def weight_cache_path(self, dtype=None):
        """Weight tensor cache dir, rooted at model_cache_path (TT_CACHE_PATH + device), NOT the HF
        snapshot (often read-only in CI -> caching there silently never persists); falls back to the
        checkpoint dir. TP caches qualified by mesh shape: per-device layouts differ by mesh and
        as_tensor reloads a cache file as-is, IGNORING mesh_mapper (single device keeps the
        unqualified path so validated 9B behavior is unchanged)."""
        if dtype is None:
            dtype = self.weight_dtype
        import ttnn

        if dtype == ttnn.bfloat8_b:
            suffix = "tensor_cache_bfp8"
        else:
            suffix = "tensor_cache_bf16"
        if self.num_devices > 1:
            suffix += "_mesh" + "x".join(str(d) for d in self.cluster_shape)
        root = getattr(self, "model_cache_path", None) or Path(self.checkpoint_dir)
        return Path(root) / suffix

    def load_state_dict(self):
        """Load + remap weights via the text-only HF Qwen3_5ForCausalLM.
        Overrides base meta-key loader."""
        from models.demos.blackhole.qwen36.tt.weight_mapping import (
            is_fp8_checkpoint,
            load_mtp_tensors,
            load_qwen36_state_dict_fp8,
            remap_qwen36_state_dict,
        )

        # Block FP8 checkpoints: dequant + remap for TP loaders (skip the HF model).
        # The FP8 loader already keeps mtp.* (read raw from safetensors), so no extra merge.
        if is_fp8_checkpoint(self.CKPT_DIR):
            return load_qwen36_state_dict_fp8(self.CKPT_DIR)

        # Import the HF classes directly rather than going through AutoModelForCausalLM.
        # Serving out-of-tree, vllm.transformers_utils.config registers vLLM's OWN
        # Qwen3_5Config for model_type "qwen3_5" into transformers' AutoConfig
        # (AutoConfig.register(..., exist_ok=True)), so AutoConfig hands back vLLM's class.
        # transformers only unwraps a composite config to its text sub-config when
        # `model_class.config_class == config.sub_configs["text_config"]` — an identity
        # check that cannot hold across libraries — so the composite config would reach
        # Qwen3_5ForCausalLM and fail on `config.vocab_size` (which lives one level down,
        # in text_config). Naming the classes here keeps config and model from the same
        # library, matching vision/vision_model_config.py::reference_vision_model.
        #
        # Qwen3_5TextConfig.from_pretrained picks the `text_config` sub-dict on composite
        # (3.6 VLM) checkpoints via base_config_key, and reads a text-only (3.5) config.json
        # as-is, so both checkpoint layouts land on the config Qwen3_5ForCausalLM expects.
        # The 35B-A3B is a Qwen3.5-MoE checkpoint (model_type qwen3_5_moe): its sparse experts and
        # gated shared expert live under the MoE config that the dense Qwen3_5TextConfig silently
        # drops — that class would build a dense mlp.gate_proj and leave mlp.shared_expert/experts
        # unloaded. Pick the MoE text class for MoE configs; the dense/vision path keeps Qwen3_5.
        if self.moe_num_experts > 0:
            from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM as _HFForCausalLM
            from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig as _HFTextConfig
        else:
            from transformers.models.qwen3_5 import Qwen3_5ForCausalLM as _HFForCausalLM
            from transformers.models.qwen3_5 import Qwen3_5TextConfig as _HFTextConfig

        text_config = _HFTextConfig.from_pretrained(self.CKPT_DIR)
        assert text_config.vocab_size == self.vocab_size and text_config.hidden_size == self.dim, (
            f"HF text config disagrees with model args: vocab_size {text_config.vocab_size} vs "
            f"{self.vocab_size}, hidden_size {text_config.hidden_size} vs {self.dim}"
        )
        model = _HFForCausalLM.from_pretrained(self.CKPT_DIR, config=text_config, dtype="auto")
        state_dict = remap_qwen36_state_dict(model.state_dict())
        del model
        # AutoModelForCausalLM drops mtp.* before remap; read the drafter weights directly.
        if getattr(self, "has_mtp", False):
            state_dict.update(load_mtp_tensors(self.CKPT_DIR))
        return state_dict
