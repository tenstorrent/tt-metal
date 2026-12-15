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
from ....utils.matmul import FusedMMRSConfig, _copy_matmul_config, agmm_shape_buffers, get_agmm_config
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
UNTABLED_SPLIT_RING_SDPA_CHUNKS = (128, 512)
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
PROJ_OUT_MMRS_CONFIG_BY_SPLIT: dict[tuple[int, int], FusedMMRSConfig] = {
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
# fuse_qkv_mlp_in (QKV + MLP-in as one all-gather matmul): N cores of its transposed grid, and the rows from which it
# runs
FUSED_QKV_MLP_IN_GRID_Y = 9
FUSED_QKV_MLP_IN_MIN_LOCAL_ROWS = 8192
# Gather once: at these (SP, TP) splits and per-device row counts a block all-gathers x_norm over TP once, then runs QKV
# (split into q, k, v) and MLP-in (fused SwiGLU) as plain matmuls on the full grid with these (M, K, N, subblock h,
# subblock w) blocks. The two all-gather matmuls it replaces do not overlap their gathers with compute. Same HiFi2 /
# fp32 accumulation; the K order differs from the all-gather matmuls (not bit-identical). K blocks keep the CBs in L1.
SHARED_GATHER_QKV_MLP_IN_BLOCKS: dict[tuple[int, int], dict[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    (2, 2): {
        2560: ((8, 6, 12, 2, 2), (8, 6, 12, 2, 2)),
        2048: ((7, 6, 12, 1, 4), (7, 6, 12, 1, 4)),
        512: ((2, 8, 12, 2, 2), (2, 8, 12, 2, 2)),
        # 1024 with 1 / 4 / 10 references and 2048 with 10 (each early mode and the single stage): 2560's blocks. 29184
        # (2048 with 10 references) keeps the two gathers
        **{rows: ((8, 6, 12, 2, 2), (8, 6, 12, 2, 2)) for rows in (4608, 8192, 10752, 20480, 23040)},
    },
}


class Flux3KleinAttention(Attention):
    """Ring SDPA on the streaming compute path with fp32 dest accumulation (bf16 score block), also on the CCL row's
    cores from RING_SDPA_CCL_ROW_START_X on, with RING_SDPA_CHUNKS_BY_LOCAL_ROWS's chunks where it has the rows. Its
    split's own table comes first: SP4_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS on SP4 (on SP4 x TP2 then the QFAST and K256
    tables), SP2_TP2_RING_SDPA_CHUNKS_BY_LOCAL_ROWS on SP2 x TP2. A length no table has takes
    UNTABLED_SPLIT_RING_SDPA_CHUNKS on a split without a shared-table key, else Attention's own config. On SP8 x TP4 the
    ring SDPA writes the heads side by side and reads V in the QKV layout (bit-identical), and so on SP4 x TP2 (DP4
    groups) and SP2 x TP2 (DP8 groups): no concatenate_heads or V head split per block."""

    @property
    def _heads_in_row(self) -> bool:
        parallel = self.parallel_config
        return (parallel.sequence_parallel.factor, parallel.tensor_parallel.factor) in HEADS_IN_ROW_SPLITS

    ring_sdpa_concat_heads = ring_sdpa_v_in_row = _heads_in_row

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
            if chunks is None and (True, sp, tp) not in self.ring_sdpa_chunk_size_map:
                chunks = UNTABLED_SPLIT_RING_SDPA_CHUNKS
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

    ``fuse_qkv_mlp_in`` (default off: QKV and MLP-in run as their own ops) runs them as one all-gather matmul over
    [W_qkv | W_mlp] (swiglu_last_chunk, grouped N split) from FUSED_QKV_MLP_IN_MIN_LOCAL_ROWS rows on, where the two
    resolve the same K block: byte-identical to the two ops, which still run below those rows or where the K blocks
    differ."""

    def __init__(
        self,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        fuse_qkv_mlp_in: bool = False,
    ) -> None:
        super().__init__()
        tp_ring = ccl_manager.get_topology(parallel_config.tensor_parallel.mesh_axis) == ttnn.Topology.Ring
        if fuse_qkv_mlp_in and (is_fsdp or not tp_ring):
            raise ValueError("fuse_qkv_mlp_in needs a ring TP axis and resident (non-FSDP) weights")
        if fuse_qkv_mlp_in and device.compute_with_storage_grid_size().y < FUSED_QKV_MLP_IN_GRID_Y:
            raise ValueError(f"fuse_qkv_mlp_in needs {FUSED_QKV_MLP_IN_GRID_Y} rows of cores")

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
        self._fuse_qkv_mlp_in = fuse_qkv_mlp_in
        self._fused_qkv_mlp_in_k_blocks: dict[int, int | None] = {}
        self._qkv_mlp_in_weight = None
        self._barrier_tile = None
        self.register_eviction_hook(self._deallocate_fused_buffers)

    def _deallocate_fused_buffers(self) -> None:
        for t in (self._qkv_mlp_in_weight, self._barrier_tile):
            if t is not None:
                ttnn.deallocate(t)
        self._qkv_mlp_in_weight = self._barrier_tile = None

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

    def _fused_qkv_mlp_in_k_block(self, rows: int) -> int | None:
        """The K block QKV and MLP-in resolve at this row count, None where they differ (fuse_qkv_mlp_in does not
        run)."""
        if rows not in self._fused_qkv_mlp_in_k_blocks:
            grid = Attention.get_core_grid(rows, self._mesh_device.compute_with_storage_grid_size())
            _, cfg_q, _ = self._agmm_config(rows, self.attn.to_qkv.weight.data.padded_shape[-1], grid)
            _, cfg_m, _ = self._agmm_config(
                rows, self.proj_mlp.weight.data.padded_shape[-1], grid, fuse_swiglu=self.proj_mlp.fuse_swiglu
            )
            self._fused_qkv_mlp_in_k_blocks[rows] = (
                cfg_q.K_block_size if cfg_q.K_block_size == cfg_m.K_block_size else None
            )
        return self._fused_qkv_mlp_in_k_blocks[rows]

    def _fused_qkv_mlp_in(self, x_norm: ttnn.Tensor, k_block: int) -> list[ttnn.Tensor]:
        """[q, k, v, mlp] from one all-gather matmul with QKV's blocking (at the shared K block) and MLP-in's compute
        config, on FUSED_QKV_MLP_IN_GRID_Y N cores so the 72 QKV / 144 MLP tiles per device split evenly."""
        attn = self.attn
        if self._qkv_mlp_in_weight is None:
            self._qkv_mlp_in_weight = ttnn.concat([attn.to_qkv.weight.data, self.proj_mlp.weight.data], dim=-1)
        tp = self._parallel_config.tensor_parallel
        n_qkv = attn.to_qkv.weight.data.padded_shape[-1]
        n_mlp = self.proj_mlp.weight.data.padded_shape[-1]
        rows = int(x_norm.padded_shape[-2])
        grid = ttnn.CoreCoord(self._mesh_device.compute_with_storage_grid_size().x, FUSED_QKV_MLP_IN_GRID_Y)
        buffers = agmm_shape_buffers(rows, HIDDEN, n_qkv + n_mlp, tp.factor)
        if buffers is not None:  # this exact shape's registered grid, blocking (same K block) and buffers per channel
            _, cfg, workers = self._agmm_config(rows, n_qkv + n_mlp, grid)
        else:
            _, cfg, workers = self._agmm_config(rows, n_qkv, grid)
            # swiglu_last_chunk: an even N block that divides both groups' per-core widths (8 QKV / 16 MLP tiles),
            # and subblock_w dividing it
            cfg = _copy_matmul_config(
                cfg,
                K_block_size=k_block,
                N_block_size=cfg.N_block_size if cfg.N_block_size in (4, 8) else 8,
                subblock_w=min(cfg.subblock_w, 4),
            )
            buffers = 48 if not is_blackhole() else 24  # ColParallelLinear's all-gather default
        third = n_qkv // 3
        return list(
            ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=x_norm,
                weight_tensor=self._qkv_mlp_in_weight,
                bias_tensor=None,
                config=cfg,
                compute_kernel_config=self.proj_mlp.compute_config,
                persistent_output_buffer=self._ccl_manager.get_ag_ping_pong_buffer(
                    x_norm.shape, -1, tp.mesh_axis, dtype=x_norm.get_dtype()
                ),
                multi_device_global_semaphore=self._ccl_manager.get_ag_ping_pong_semaphore(tp.mesh_axis),
                num_links=self._ccl_manager.num_links,
                topology=self._ccl_manager.get_topology(tp.mesh_axis),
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

    def _shared_gather_blocks(self, rows: int) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        parallel = self._parallel_config
        split = (parallel.sequence_parallel.factor, parallel.tensor_parallel.factor)
        return SHARED_GATHER_QKV_MLP_IN_BLOCKS.get(split, {}).get(rows)

    def _shared_gather_qkv_mlp_in(
        self, x_norm: ttnn.Tensor, blocks: tuple[tuple[int, ...], tuple[int, ...]]
    ) -> tuple[ttnn.Tensor, ...]:
        """q, k, v and MLP-in from one TP all-gather of x_norm and two plain matmuls on the full grid."""
        gathered = self._ccl_manager.all_gather(
            x_norm,
            dim=-1,
            mesh_axis=self._parallel_config.tensor_parallel.mesh_axis,
            use_hyperparams=True,
            use_persistent_buffer=True,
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

    def _precomputed_qkv_mlp(self, x_norm: ttnn.Tensor) -> tuple[ttnn.Tensor, ...] | None:
        """(q, k, v, mlp) from fuse_qkv_mlp_in or the gather-once matmuls where this row count takes one, else None: the
        attention projects QKV itself and MLP-in runs as its own op."""
        rows = int(x_norm.padded_shape[-2])
        k_block = (
            self._fused_qkv_mlp_in_k_block(rows)
            if self._fuse_qkv_mlp_in and rows >= FUSED_QKV_MLP_IN_MIN_LOCAL_ROWS
            else None
        )
        if k_block is not None:
            return tuple(self._fused_qkv_mlp_in(x_norm, k_block))
        blocks = self._shared_gather_blocks(rows)
        return None if blocks is None else self._shared_gather_qkv_mlp_in(x_norm, blocks)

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
        qkv_mlp = self._precomputed_qkv_mlp(x_norm)
        attn, _ = self.attn.forward(
            sequence_1=x_norm,
            sequence_1_rope=rope,
            sequence_1_length=logical_length,
            precomputed_qkv_flat=None if qkv_mlp is None else qkv_mlp[:3],
        )
        if qkv_mlp is None:
            mlp = self.proj_mlp(
                x_norm,
                parallel_config=self._parallel_config,
                use_heuristic_mmcfg=True,
                core_grid=Attention.get_core_grid(x_norm.shape[-2], self._mesh_device.compute_with_storage_grid_size()),
            )
        else:
            mlp = qkv_mlp[3]
            # MLP-in's TP gather ran before the attention: a TP sync point before proj_out's reduce-scatter writes
            # into its peers
            self._tp_barrier()
        if self.fuses_proj_out:
            return self.proj_out.forward_fused_addcmul(
                [attn, mlp], x, gate, scalar=1.0, mmrs_config=self.proj_out_mmrs_config
            )
        return ttnn.addcmul(x, self.proj_out([attn, mlp]), gate)

    @property
    def fuses_proj_out(self) -> bool:
        """proj_out runs the fused matmul + reduce-scatter + gated residual on a ringing TP axis and on a TP pair with a
        tuned config (DP8's (2, 2)); on any other pair (DP4's (4, 2)) it runs matmul, reduce-scatter and addcmul, since
        the fused op hangs on that pair."""
        tp = self._parallel_config.tensor_parallel
        return (
            self._ccl_manager.get_topology(tp.mesh_axis) == ttnn.Topology.Ring or self.proj_out_mmrs_config is not None
        )

    @property
    def proj_out_mmrs_config(self) -> FusedMMRSConfig | None:
        """The fused proj_out's config on a TP pair without wrap-around, None where proj_out stays unfused."""
        parallel = self._parallel_config
        return PROJ_OUT_MMRS_CONFIG_BY_SPLIT.get((parallel.sequence_parallel.factor, parallel.tensor_parallel.factor))
