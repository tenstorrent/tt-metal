# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

import ttnn
from models.common.utility_functions import is_blackhole

from ....blocks.attention_opt import Attention
from ....layers.linear import ColParallelLinear, RowParallelLinear
from ....layers.module import Module
from ....layers.normalization import DistributedLayerNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils.matmul import FusedMMRSConfig, agmm_shape_configs, get_agmm_config
from ....utils.tensor import prepare_weight_for_concatenated_input

HIDDEN = 3072
HEADS = 24
HEAD_DIM = 128
MLP_RATIO = 3
# Ring SDPA (q, k) chunks by the rows each device holds (image + text), where the shared table keyed by the logical
# length picks badly; other row counts keep the Attention defaults.
# At the 4096 rows on 116 cores (12 x 9 + the CCL row's 8 free cores): 2 rounds of q 224, and 3 rounds of q 160 at
# 4096 + 1 reference (2048-row text bucket), where k 640 divides the shard (14 chunks; larger k do not fit L1).
RING_SDPA_CHUNKS_BY_LOCAL_ROWS: dict[int, tuple[int, int]] = {
    2560: (160, 512),
    2688: (160, 512),
    2816: (160, 512),
    3072: (192, 512),
    8192: (224, 512),
    8320: (224, 512),
    8960: (160, 640),
}
# SP4 x TP2 (DP4 groups) has no key in the shared table, whose default there is a 256 k chunk: twice SP8 x TP4's softmax
# merges, which costs image quality at 4096. A length neither table has takes SP8 x TP4's default k 512 (q 128, Klein's
# cap), and the 4096 image / single-stage rows (each reference and text bucket) take (224, 512).
SP4_TP2_RING_SDPA_CHUNKS = (128, 512)
SP4_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS: dict[int, tuple[int, int]] = {
    rows: (224, 512) for rows in (16384, 16640, 16896, 17408, 17920, 18432, 20736, 20992, 21504)
}
# SP4 x TP2 (DP4 groups): the fastest q per local row count at k 512 (same k; only the reduction order changes)
SP4_TP2_QFAST_RING_SDPA_CHUNKS_BY_LOCAL_ROWS: dict[int, tuple[int, int]] = {
    1280: (160, 512),
    2048: (256, 512),
    2304: (256, 512),
    3328: (192, 512),
    4352: (256, 512),
    5376: (192, 512),
    6400: (224, 512),
    8448: (224, 512),
    10240: (224, 512),
    11520: (160, 512),
    14592: (224, 512),
    18688: (224, 512),
}
# SP4 x TP2: k 256 where a 512 K chunk would be half padding (bit-identical to (128, 512))
SP4_TP2_K256_RING_SDPA_CHUNKS_BY_LOCAL_ROWS: dict[int, tuple[int, int]] = {256: (128, 256)}
# A TP pair without wrap-around (DP8's (2, 2) groups): proj_out runs as the fused matmul + reduce-scatter + gated
# residual on a 2-device Ring with one direction per link, instead of a matmul, a standalone reduce-scatter and an
# addcmul
PAIR_PROJ_OUT_MMRS_CONFIGS: dict[tuple[int, int], FusedMMRSConfig] = {
    (2, 2): FusedMMRSConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(12, 8),
        M_block_size=5,
        K_block_size=8,
        N_block_size=8,
        subblock_h=1,
        subblock_w=4,
        num_buffers_per_channel=None,
        chunk_width_in_mm_blocks=1,
    ),
}
# SP2 x TP2 (DP8 groups): k 256 and a q chunk per local row count so each ring step's work units fit one round of the
# 116 cores (12 x 9 grid + the CCL row's from x 4; 2560 rows: 8 q chunks x 12 heads = 96 units) instead of two. Rows
# past one round (1024 with references, 2048 with 10) keep k 512 with the fastest q (the q changes the reduction order);
# 8192 keeps the shared table's (224, 512)
SP2_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS: dict[int, tuple[int, int]] = {
    2560: (320, 256),
    2048: (256, 256),
    512: (128, 256),
    4608: (256, 512),
    10752: (224, 512),
    20480: (224, 512),
    23040: (224, 512),
    29184: (160, 512),
}
# (SP, TP) splits whose ring SDPA writes the heads side by side and reads V in the QKV layout
HEADS_IN_ROW_SPLITS = {(8, 4), (4, 2), (2, 2)}
# The ring all-gather keeps the CCL row's cores x < 4 with 2 links
RING_SDPA_CCL_ROW_START_X = 4
# linear1 (QKV + MLP-in as one all-gather matmul): N cores of its transposed grid, and the rows from which it runs
LINEAR1_N_CORES = 9
LINEAR1_MIN_ROWS = 8192
# Gather once: at these (SP, TP) splits and per-device row counts a block all-gathers x_norm over TP once, then runs QKV
# (split into q, k, v) and MLP-in (fused SwiGLU) as plain matmuls on the full grid with these (M, K, N, subblock h,
# subblock w) blocks. The two all-gather matmuls it replaces do not overlap their gathers with compute. Same HiFi2 /
# fp32 accumulation; the K order differs from the all-gather matmuls (not bit-identical). K blocks keep the CBs in L1.
GATHER_ONCE_MATMUL_BLOCKS: dict[tuple[int, int], dict[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    (2, 2): {
        2560: ((8, 6, 12, 2, 2), (8, 6, 12, 2, 2)),
        2048: ((7, 6, 12, 1, 4), (7, 6, 12, 1, 4)),
        512: ((2, 8, 12, 2, 2), (2, 8, 12, 2, 2)),
        # 1024 with 1 / 4 / 10 references and 2048 with 10 (each early mode and the single stage): 2560's blocks. 29184
        # (2048 with 10 references) keeps the two gathers
        **{rows: ((8, 6, 12, 2, 2), (8, 6, 12, 2, 2)) for rows in (4608, 8192, 10752, 20480, 23040)},
    },
}

# (SP, TP, worker columns) splits on a die with 11 worker columns (11 x 10 Blackhole, as on QuietBox 2's p300c), where
# the 12-column choices above leave cores idle. Both are byte-identical to the defaults they replace; measured with the
# device profiler on a QuietBox 2 (2, 2) mesh.
# Ring SDPA on every row but the CCL row at every length: the 1024 image stack (2048 rows per device) otherwise takes
# Attention's 4096-length grid, 5 rows fewer, for chunks sized to one round of the full grid (~6 % per block faster).
FULL_GRID_RING_SDPA_SPLITS = {(2, 2, 11)}
# The gather-once all-gather over the 2-device TP axis: 6 workers per link and 32 chunks per sync gather 22-24 % faster
# than CCLManager's large-tensor defaults (3 / 16). [2560, 1536] -> [2560, 3072] 166 -> 129 us, 8704 rows 555 -> 423 us
GATHER_ONCE_ALL_GATHER_PARAMS: dict[tuple[int, int, int], dict[str, int]] = {
    (2, 2, 11): {"num_workers_per_link": 6, "chunks_per_sync": 32},
}
# A Klein pipeline's `precision`. "exact" (default): the images of the code without the option. "reordered": also the
# REORDERED_* tables (same dtypes and math fidelities, another accumulation order), so images move by a few dB.
# "reduced": "reordered" plus lower precision in parts of the late denoise steps (REDUCED_PRECISION_*).
PRECISION_MODES = ("exact", "reordered", "reduced")
# Reordered, on 11 worker columns: blockings where the 12-column ones leave a short second N block, swept with the
# device profiler on a QuietBox 2 (2, 2) mesh (us per call or block, before -> after). 2112 and 8256 are the 128-row text
# bucket's single stage at 1024 / 2048.
# proj_out MMRS by per-device rows: proj_out's 96 output tiles take 9 per column (N block 9) instead of 8 + 1, same K
# block. 8704 2248 -> 1629, 8192 2148 -> 1534, 2560 705 -> 589, 2048 567 -> 494, 8256 2173 -> 1581, 2112 628 -> 546
REORDERED_PAIR_PROJ_OUT_MMRS_CONFIGS_BY_ROWS: dict[tuple[int, int, int], dict[int, FusedMMRSConfig]] = {
    (2, 2, 11): {
        8704: FusedMMRSConfig(ttnn.CoreCoord(11, 9), 4, 8, 9, 1, 3, None, 1),
        8256: FusedMMRSConfig(ttnn.CoreCoord(11, 9), 4, 8, 9, 1, 3, None, 1),
        8192: FusedMMRSConfig(ttnn.CoreCoord(11, 9), 5, 8, 9, 1, 3, None, 1),
        2560: FusedMMRSConfig(ttnn.CoreCoord(11, 9), 3, 8, 9, 1, 3, None, 1),
        2112: FusedMMRSConfig(ttnn.CoreCoord(11, 9), 3, 8, 9, 1, 3, None, 1),
        2048: FusedMMRSConfig(ttnn.CoreCoord(11, 8), 4, 8, 9, 1, 3, None, 1),
    },
}
# Gather-once (QKV, MLP-in) blocks by per-device rows: QKV's 144 and MLP-in's 288 N tiles split 14 / 28 per column, same
# K blocks; 8704 / 8256 rows (2048, single stage) gather once instead of running the two all-gather matmuls. Per block,
# QKV + MLP-in: 2560 1254 -> ~1065, 8704 3972 -> ~3580, 8192 3630 -> ~3380, 2048 1075 -> 979
REORDERED_GATHER_ONCE_MATMUL_BLOCKS: dict[tuple[int, int, int], dict[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    (2, 2, 11): {
        2560: ((4, 6, 16, 2, 2), (4, 6, 14, 2, 2)),
        8704: ((14, 8, 4, 2, 2), (4, 8, 14, 2, 2)),
        8256: ((13, 6, 4, 1, 4), (4, 6, 16, 2, 2)),
        8192: ((13, 6, 4, 1, 4), (4, 6, 16, 2, 2)),
        2112: ((7, 6, 14, 1, 2), (7, 6, 12, 1, 4)),
        2048: ((7, 6, 14, 1, 2), (7, 6, 12, 1, 4)),
    },
}
# Ring SDPA (q, k) chunks by per-device rows, ahead of the split's own table. 8704 (2048, single stage): ~6 % per block
# faster than the (128, 512) default; 8256 q 192 ~1 ms per block faster, 2112 (320, 256) ~47 us
REORDERED_RING_SDPA_CHUNKS: dict[tuple[int, int, int], dict[int, tuple[int, int]]] = {
    (2, 2, 11): {8704: (224, 512), 8256: (192, 512), 2112: (320, 256)},
}

# Precision "reduced": QKV and proj_out weights in BFP8, and the parts of the block `set_reduced_precision` switches:
# "qkv", "mlp" (MLP-in), "out" (proj_out) and "sdpa" (ring SDPA) to LoFi, and "sdpa_inputs" (ring SDPA Q / K / V in
# bfloat8_b). proj_out (the fused matmul + reduce-scatter over [attn | mlp], K 12288) is weight-bandwidth-bound at 1024;
# the ring SDPA's fused K / V all-gather over the SP pair bounds it at small per-device rows (QuietBox 2, us per block:
# 2112 rows 2482 -> 2353, 8256 rows 10988 -> 10781).
REDUCED_PRECISION_WEIGHT_DTYPE = ttnn.bfloat8_b
REDUCED_PRECISION_SLOTS = frozenset({"qkv", "mlp", "out", "sdpa", "sdpa_inputs"})


def split_key(parallel_config: DiTParallelConfig, device: ttnn.MeshDevice) -> tuple[int, int, int]:
    """(SP factor, TP factor, worker columns): the key of the per-die-width tables."""
    grid_x = device.compute_with_storage_grid_size().x
    return parallel_config.sequence_parallel.factor, parallel_config.tensor_parallel.factor, grid_x


class Flux3KleinAttention(Attention):
    """Ring SDPA on the streaming compute path with fp32 dest accumulation (bf16 score block), also on the CCL row's
    cores from RING_SDPA_CCL_ROW_START_X on, with RING_SDPA_CHUNKS_BY_LOCAL_ROWS's chunks where it has the rows. Its
    split's own table comes first: SP4_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS on SP4 (on SP4 x TP2 then the QFAST and
    K256 tables), SP2_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS on SP2 x TP2. A length no table has takes
    SP4_TP2_RING_SDPA_CHUNKS on a split without a shared-table key, else Attention's own config. On SP8 x TP4 the ring
    SDPA writes the heads side by side and reads V in the QKV layout (bit-identical), and so on SP4 x TP2 (DP4 groups)
    and SP2 x TP2 (DP8 groups): no concatenate_heads or V head split per block."""

    @property
    def _heads_in_row(self) -> bool:
        parallel = self.parallel_config
        return (parallel.sequence_parallel.factor, parallel.tensor_parallel.factor) in HEADS_IN_ROW_SPLITS

    ring_sdpa_concat_heads = ring_sdpa_v_in_row = _heads_in_row
    # REORDERED_RING_SDPA_CHUNKS apply (precision "reordered" or "reduced")
    reordered: bool = False

    def get_ring_sdpa_core_grid(self, resolved_seq_len: int) -> ttnn.CoreCoord:
        if split_key(self.parallel_config, self.mesh_device) in FULL_GRID_RING_SDPA_SPLITS:
            full = self.mesh_device.compute_with_storage_grid_size()
            return (full.x, full.y - 1)
        return super().get_ring_sdpa_core_grid(resolved_seq_len)

    def get_ring_sdpa_program_config(self, per_device_seq_len: int) -> ttnn.SDPAProgramConfig:
        sp = self.parallel_config.sequence_parallel.factor
        tp = self.parallel_config.tensor_parallel.factor
        rows = per_device_seq_len // sp
        key = ("local", rows)
        if key not in self.ring_sdpa_program_config:
            chunks = RING_SDPA_CHUNKS_BY_LOCAL_ROWS.get(rows)
            if sp == 4:
                chunks = SP4_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS.get(rows, chunks)
                if tp == 2:
                    chunks = SP4_TP2_QFAST_RING_SDPA_CHUNKS_BY_LOCAL_ROWS.get(rows, chunks)
                    chunks = SP4_TP2_K256_RING_SDPA_CHUNKS_BY_LOCAL_ROWS.get(rows, chunks)
            elif (sp, tp) == (2, 2):
                chunks = SP2_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS.get(rows, chunks)
            if self.reordered:
                tabled = REORDERED_RING_SDPA_CHUNKS.get(split_key(self.parallel_config, self.mesh_device), {})
                chunks = tabled.get(rows, chunks)
            if chunks is None and (True, sp, tp) not in self.ring_sdpa_chunk_size_map:
                chunks = SP4_TP2_RING_SDPA_CHUNKS
            if chunks is None:
                config = super().get_ring_sdpa_program_config(per_device_seq_len)
            else:
                config = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.get_ring_sdpa_core_grid(per_device_seq_len),
                    q_chunk_size=chunks[0],
                    k_chunk_size=chunks[1],
                    exp_approx_mode=self.ring_sdpa_exp_approx,
                    min_blocked_pack_tiles=2,
                )
            config.streaming_fp32_dest = True
            config.ccl_row_sdpa_start_x = RING_SDPA_CCL_ROW_START_X
            self.ring_sdpa_program_config[key] = config
        return self.ring_sdpa_program_config[key]


class Flux3KleinTransformerBlock(Module):
    """Single-stream block: one LayerNorm modulated by (shift, scale + 1), QKV + SwiGLU MLP from the same input,
    and one output projection over [attn | mlp] gated back into the residual.

    ``linear1`` (default off: QKV and MLP-in run as their own ops) runs them as one all-gather matmul over
    [W_qkv | W_mlp] (swiglu_last_chunk, grouped N split) from LINEAR1_MIN_ROWS rows on, where the two resolve the same
    K block: byte-identical to the two ops, which still run below those rows or where the K blocks differ."""

    def __init__(
        self,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        linear1: bool = False,
        precision: str = "exact",
    ) -> None:
        super().__init__()
        if precision not in PRECISION_MODES:
            raise ValueError(f"precision {precision!r} is not one of {PRECISION_MODES}")
        tp_ring = ccl_manager.axis_topology(parallel_config.tensor_parallel.mesh_axis) == ttnn.Topology.Ring
        if linear1 and (is_fsdp or not tp_ring):
            raise ValueError("linear1 needs a ring TP axis and resident (non-FSDP) weights")
        if linear1 and device.compute_with_storage_grid_size().y < LINEAR1_N_CORES:
            raise ValueError(f"linear1 needs {LINEAR1_N_CORES} rows of cores")

        tp_axis = parallel_config.tensor_parallel.mesh_axis
        mlp_hidden_dim = MLP_RATIO * HIDDEN
        fsdp_mesh_axis = parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        self.attn = Flux3KleinAttention(
            query_dim=HIDDEN,
            head_dim=HEAD_DIM,
            heads=HEADS,
            out_dim=HIDDEN,
            added_kv_proj_dim=0,
            pre_only=True,
            proj_bias=False,
            eps=1e-6,
            mesh_device=device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            padding_config=None,
            use_spatial_weights_for_prompt=True,
            per_head_norm=True,
            is_fsdp=is_fsdp,
            shard_prompt=False,
            ring_sdpa_q_chunk_max=128,
            ring_sdpa_exp_approx=True,
            sdpa_fp32_dest_acc=True,
        )
        self.attn.reordered = precision != "exact"
        if precision == "reduced":  # before any load: the weight converts (and caches) in this dtype
            self.attn.to_qkv.weight.dtype = REDUCED_PRECISION_WEIGHT_DTYPE

        self.norm = DistributedLayerNorm(
            HIDDEN,
            norm_eps=1e-6,
            norm_elementwise_affine=False,
            bias=False,
            mesh_axis=tp_axis,
            mesh_device=device,
            ccl_manager=ccl_manager,
        )
        self.proj_mlp = ColParallelLinear(
            HIDDEN,
            mlp_hidden_dim,
            bias=False,
            activation_fn="swiglu",
            mesh_device=device,
            mesh_axis=tp_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )
        self.proj_out = RowParallelLinear(
            HIDDEN + mlp_hidden_dim,
            HIDDEN,
            bias=False,
            dtype=REDUCED_PRECISION_WEIGHT_DTYPE if precision == "reduced" else ttnn.bfloat16,
            mesh_device=device,
            mesh_axis=tp_axis,
            ccl_manager=ccl_manager,
            fsdp_mesh_axis=fsdp_mesh_axis,
        )

        self._mlp_hidden_dim = mlp_hidden_dim
        self._tp_factor = parallel_config.tensor_parallel.factor
        self._ccl_manager = ccl_manager
        self._parallel_config = parallel_config
        self._mesh_device = device
        self._linear1 = linear1
        self._reordered = precision != "exact"
        self._linear1_k_blocks: dict[int, int | None] = {}
        self._linear1_weight = None
        self._barrier_tile = None
        self.register_eviction_hook(self._deallocate_linear1)
        self._precision_slots = {
            "qkv": (self.attn, "mm_compute_kernel_config", True),
            "mlp": (self.proj_mlp, "compute_config", False),
            "out": (self.proj_out, "compute_config", False),
            "sdpa": (self.attn, "sdpa_compute_kernel_config", False),
        }
        self._default_configs = {slot: getattr(owner, attr) for slot, (owner, attr, _) in self._precision_slots.items()}
        self._lofi_configs = {
            slot: ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=ttnn.MathFidelity.LoFi,
                math_approx_mode=approx,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            for slot, (_, _, approx) in self._precision_slots.items()
        }

    def set_reduced_precision(self, slots: frozenset[str]) -> None:
        """Run the REDUCED_PRECISION_SLOTS in `slots` at reduced precision and the others at their defaults."""
        if not slots <= REDUCED_PRECISION_SLOTS:
            raise ValueError(f"unknown precision slots {sorted(slots - REDUCED_PRECISION_SLOTS)}")
        for slot, (owner, attr, _) in self._precision_slots.items():
            setattr(owner, attr, self._lofi_configs[slot] if slot in slots else self._default_configs[slot])
        self.attn.ring_sdpa_qkv_dtype = ttnn.bfloat8_b if "sdpa_inputs" in slots else None

    def _deallocate_linear1(self) -> None:
        for t in (self._linear1_weight, self._barrier_tile):
            if t is not None:
                ttnn.deallocate(t)
        self._linear1_weight = self._barrier_tile = None

    def _tp_barrier(self) -> None:
        """A one-tile all-gather over the TP axis: no device of the group gets past it until every device reached it."""
        if self._barrier_tile is None:
            self._barrier_tile = ttnn.from_torch(
                torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self._mesh_device
            )
        self._ccl_manager.all_gather(
            self._barrier_tile,
            dim=3,
            mesh_axis=self._parallel_config.tensor_parallel.mesh_axis,
            use_hyperparams=False,
            use_persistent_buffer=True,
        )

    def _agmm_config(self, rows: int, n: int, core_grid: ttnn.CoreCoord, **kwargs):
        tp = self._parallel_config.tensor_parallel
        return get_agmm_config(
            rows,
            HIDDEN,
            n,
            full_grid=self._mesh_device.compute_with_storage_grid_size(),
            cluster_size=tp.factor,
            num_links=self._ccl_manager.num_links,
            core_grid=core_grid,
            use_heuristic=True,
            **kwargs,
        )

    def _linear1_k_block(self, rows: int) -> int | None:
        """The K block QKV and MLP-in resolve at this row count, None where they differ (linear1 does not run)."""
        if rows not in self._linear1_k_blocks:
            grid = Attention.get_core_grid(rows, self._mesh_device.compute_with_storage_grid_size())
            _, cfg_q, _ = self._agmm_config(rows, self.attn.to_qkv.weight.data.padded_shape[-1], grid)
            _, cfg_m, _ = self._agmm_config(
                rows, self.proj_mlp.weight.data.padded_shape[-1], grid, fuse_swiglu=self.proj_mlp.fuse_swiglu
            )
            self._linear1_k_blocks[rows] = cfg_q.K_block_size if cfg_q.K_block_size == cfg_m.K_block_size else None
        return self._linear1_k_blocks[rows]

    def _linear1_qkv_mlp(self, x_norm: ttnn.Tensor, k_block: int) -> list[ttnn.Tensor]:
        """[q, k, v, mlp] from one all-gather matmul with QKV's blocking (at the shared K block) and MLP-in's compute
        config, on LINEAR1_N_CORES N cores so the 72 QKV / 144 MLP tiles per device split evenly."""
        attn = self.attn
        if self._linear1_weight is None:
            self._linear1_weight = ttnn.concat([attn.to_qkv.weight.data, self.proj_mlp.weight.data], dim=-1)
        tp = self._parallel_config.tensor_parallel
        n_qkv = attn.to_qkv.weight.data.padded_shape[-1]
        n_mlp = self.proj_mlp.weight.data.padded_shape[-1]
        grid = ttnn.CoreCoord(self._mesh_device.compute_with_storage_grid_size().x, LINEAR1_N_CORES)
        _, cfg, workers = self._agmm_config(x_norm.padded_shape[-2], n_qkv, grid)
        # swiglu_last_chunk: an even N block that divides both groups' per-core widths (8 QKV / 16 MLP tiles), and
        # subblock_w dividing it
        cfg = ttnn.MinimalMatmulConfig(
            M_block_size=cfg.M_block_size,
            K_block_size=k_block,
            N_block_size=cfg.N_block_size if cfg.N_block_size in (4, 8) else 8,
            subblock_h=cfg.subblock_h,
            subblock_w=min(cfg.subblock_w, 4),
            compute_with_storage_grid_size=cfg.compute_with_storage_grid_size,
        )
        entry = agmm_shape_configs.get((int(x_norm.padded_shape[-2]), HIDDEN, n_qkv + n_mlp, tp.factor))
        buffers = 48 if not is_blackhole() else 24  # ColParallelLinear's all-gather default
        if entry is not None:  # this exact shape's grid, blocking (same K block) and buffers per channel
            (grid_x, grid_y), (m_blk, k_blk, n_blk, (sub_h, sub_w)), buffers = entry
            cfg = ttnn.MinimalMatmulConfig(
                M_block_size=m_blk,
                K_block_size=k_blk,
                N_block_size=n_blk,
                subblock_h=sub_h,
                subblock_w=sub_w,
                compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
            )
            workers = -(-grid_x // self._ccl_manager.num_links)
        third = n_qkv // 3
        return list(
            ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=x_norm,
                weight_tensor=self._linear1_weight,
                bias_tensor=None,
                config=cfg,
                compute_kernel_config=self.proj_mlp.compute_config,
                persistent_output_buffer=self._ccl_manager.get_ag_ping_pong_buffer(
                    x_norm.shape, -1, tp.mesh_axis, dtype=x_norm.get_dtype()
                ),
                multi_device_global_semaphore=self._ccl_manager.get_ag_ping_pong_semaphore(tp.mesh_axis),
                num_links=self._ccl_manager.num_links,
                topology=self._ccl_manager.axis_topology(tp.mesh_axis),
                cluster_axis=tp.mesh_axis,
                barrier_semaphore=None,
                force_transpose=True,
                num_workers_per_link=workers,
                num_buffers_per_channel=buffers,
                chunks=4,
                chunk_sizes=[third, third, third, n_mlp],
                swiglu_last_chunk=True,
            )
        )

    def _gather_once_blocks(self, rows: int) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        key = split_key(self._parallel_config, self._mesh_device)
        blocks = REORDERED_GATHER_ONCE_MATMUL_BLOCKS.get(key, {}).get(rows) if self._reordered else None
        return blocks or GATHER_ONCE_MATMUL_BLOCKS.get(key[:2], {}).get(rows)

    def _gather_once_qkv_mlp(
        self, x_norm: ttnn.Tensor, blocks: tuple[tuple[int, ...], tuple[int, ...]]
    ) -> tuple[ttnn.Tensor, ...]:
        """q, k, v and MLP-in from one TP all-gather of x_norm and two plain matmuls on the full grid."""
        gathered = self._ccl_manager.all_gather(
            x_norm,
            dim=-1,
            mesh_axis=self._parallel_config.tensor_parallel.mesh_axis,
            use_hyperparams=True,
            use_persistent_buffer=True,
            **GATHER_ONCE_ALL_GATHER_PARAMS.get(split_key(self._parallel_config, self._mesh_device), {}),
        )
        grid = self._mesh_device.compute_with_storage_grid_size()

        def config(block: tuple[int, ...]) -> ttnn.MinimalMatmulConfig:
            m, k, n, sub_h, sub_w = block
            return ttnn.MinimalMatmulConfig(
                M_block_size=m,
                K_block_size=k,
                N_block_size=n,
                subblock_h=sub_h,
                subblock_w=sub_w,
                compute_with_storage_grid_size=grid,
            )

        q, k, v = ttnn.experimental.minimal_matmul_split(
            gathered,
            self.attn.to_qkv.weight.data,
            chunks=3,
            dim=-1,
            config=config(blocks[0]),
            compute_kernel_config=self.attn.mm_compute_kernel_config,  # as Attention's own QKV call
        )
        mlp = ttnn.experimental.minimal_matmul(
            input_tensor=gathered,
            weight_tensor=self.proj_mlp.weight.data,
            config=config(blocks[1]),
            compute_kernel_config=self.proj_mlp.compute_config,
            fuse_swiglu=True,
        )
        return q, k, v, mlp

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for src, dst in (("q_proj", "attn.to_q"), ("k_proj", "attn.to_k"), ("v_proj", "attn.to_v")):
            state[f"{dst}.weight"] = state.pop(f"{src}.weight")
        for src, dst in (
            ("norm.query_norm.scale", "attn.norm_q.weight"),
            ("norm.key_norm.scale", "attn.norm_k.weight"),
        ):
            state[dst] = state.pop(src)
        w = state.pop("mlp_in.weight")
        state["proj_mlp.weight"] = torch.roll(w, shifts=w.shape[0] // 2, dims=0)
        state["proj_out.weight"] = prepare_weight_for_concatenated_input(
            torch.cat([state.pop("attn_out.weight"), state.pop("mlp_out.weight")], dim=1),
            [HIDDEN, self._mlp_hidden_dim],
            device_count=self._tp_factor,
        )

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        mod: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
        logical_length: int | ttnn.Tensor,
    ) -> ttnn.Tensor:
        shift, scale_plus_one, gate = mod
        x_norm = ttnn.squeeze(self.norm(ttnn.unsqueeze(x, 0), dynamic_weight=scale_plus_one, dynamic_bias=shift), 0)
        rows = int(x_norm.padded_shape[-2])
        k_block = self._linear1_k_block(rows) if self._linear1 and rows >= LINEAR1_MIN_ROWS else None
        if k_block is not None:
            q, k, v, mlp = self._linear1_qkv_mlp(x_norm, k_block)
            attn, _ = self.attn.forward(
                sequence_1=x_norm,
                sequence_1_rope=rope,
                sequence_1_length=logical_length,
                precomputed_qkv_flat=(q, k, v),
            )
            # MLP-in's all-gather now runs before the attention: restore a TP sync point before proj_out's
            # reduce-scatter writes into its peers
            self._tp_barrier()
            return self.proj_out.forward_fused_addcmul([attn, mlp], x, gate, scalar=1.0)
        blocks = self._gather_once_blocks(rows)
        if blocks is not None:
            q, k, v, mlp = self._gather_once_qkv_mlp(x_norm, blocks)
            attn, _ = self.attn.forward(
                sequence_1=x_norm,
                sequence_1_rope=rope,
                sequence_1_length=logical_length,
                precomputed_qkv_flat=(q, k, v),
            )
            # the TP gather ran before the attention: as with linear1, a TP sync point before proj_out's reduce-scatter
            self._tp_barrier()
        else:
            attn, _ = self.attn.forward(sequence_1=x_norm, sequence_1_rope=rope, sequence_1_length=logical_length)
            mlp = self.proj_mlp(
                x_norm,
                parallel_config=self._parallel_config,
                use_heuristic_mmcfg=True,
                core_grid=Attention.get_core_grid(x_norm.shape[-2], self._mesh_device.compute_with_storage_grid_size()),
            )
        if self._ccl_manager.axis_topology(self._parallel_config.tensor_parallel.mesh_axis) == ttnn.Topology.Ring:
            return self.proj_out.forward_fused_addcmul([attn, mlp], x, gate, scalar=1.0)
        pair_config = self.pair_proj_out_mmrs_config
        if pair_config is not None:
            if self._reordered:
                tabled = REORDERED_PAIR_PROJ_OUT_MMRS_CONFIGS_BY_ROWS.get(
                    split_key(self._parallel_config, self._mesh_device), {}
                )
                pair_config = tabled.get(rows, pair_config)
            return self.proj_out.forward_fused_addcmul(
                [attn, mlp], x, gate, scalar=1.0, mmrs_config=pair_config, topology=ttnn.Topology.Ring, num_links=1
            )
        return ttnn.addcmul(x, self.proj_out([attn, mlp]), gate)

    @property
    def pair_proj_out_mmrs_config(self) -> FusedMMRSConfig | None:
        """The fused proj_out's config on a TP pair without wrap-around, None where proj_out stays unfused."""
        parallel = self._parallel_config
        config = PAIR_PROJ_OUT_MMRS_CONFIGS.get((parallel.sequence_parallel.factor, parallel.tensor_parallel.factor))
        if config is None:
            return None
        # the table's grid has 12 columns; a die with fewer worker columns (11 x 10) takes the ones it has
        full, grid = self._mesh_device.compute_with_storage_grid_size(), config.compute_with_storage_grid_size
        if grid.x > full.x or grid.y > full.y:
            clamped = ttnn.CoreCoord(min(grid.x, full.x), min(grid.y, full.y))
            config = config._replace(compute_with_storage_grid_size=clamped)
        return config
