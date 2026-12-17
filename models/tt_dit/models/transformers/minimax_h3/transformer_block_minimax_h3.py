# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Collection

import torch
import torch.nn.functional as F

import ttnn

from ....layers.feedforward import ParallelFeedForward
from ....layers.linear import ColParallelLinear
from ....layers.module import Module
from ....layers.normalization import DistributedRMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils.device_constants import BLACKHOLE_COMPUTE_GRID, compute_grid_key
from ....utils.matmul import get_matmul_core_grid
from ....utils.substate import rename_substate
from ....utils.tensor import bf16_tensor, math_fidelity_from_env
from .agmm_config import AgmmMode, agmm_kwargs, agmm_pins, resolve_agmm_mode
from .attention_minimax_h3 import MiniMaxH3Attention
from .mmrs_config import has_mmrs_config, pinned_mmrs_config, register_mmrs_config
from .vsa_prepass import MiniMaxH3VSAConfig

# Number of modalities the AdaLN table is indexed by: video (0), text (1), audio (2).
# Mirrors `MINIMAX_H3_MODALITY_NUM` in the reference; padding rows (-1) are clamped to 0.
MODALITY_NUM = 3

# Modulation parameters per block, in the reference's chunk order.
NUM_MODULATION_PARAMS = 6
(
    _SHIFT_MSA,
    _SCALE_MSA,
    _GATE_MSA,
    _SHIFT_MLP,
    _SCALE_MLP,
    _GATE_MLP,
) = range(NUM_MODULATION_PARAMS)


def onehot_identity(rows: int, mesh_device: ttnn.MeshDevice) -> ttnn.Tensor:
    """The dynamic-length path's identity table of the one-hot gathers, padded to a tile width and ROW_MAJOR so
    ttnn.embedding (runtime_rows) takes the fused tilized factory and writes TILE output in one launch."""
    width = -(-rows // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    return bf16_tensor(F.pad(torch.eye(rows), (0, width - rows)), device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT)


class MiniMaxH3TransformerBlock(Module):
    """One MiniMax-H3 block: pre-norm self-attention and SwiGLU feed-forward, each modulated by
    AdaLN parameters selected *per row* of the packed sequence.

    The per-row modulation is what sets this apart from Wan. A single projection turns the shared
    timestep embedding into a `(num_slots * MODALITY_NUM, hidden_size)` table for each of the six
    modulation parameters, and every row of the packed sequence indexes that table by
    `timestep_indices * MODALITY_NUM + token_tags`. A slot is one noise level of the packed sequence
    (target video, target audio, a conditioning role; the reference's distinct timesteps), and
    `timestep_indices` holds each row's slot. One forward therefore serves rows at different
    noise levels and of different modalities. Wan, by contrast, broadcasts one modulation over the
    whole sequence, so it needs no gather at all.

    The projection is shared by `norm1` and `norm2` and by all three modalities, so -- unlike
    `AdaLayerNormZero` -- it cannot be folded into either norm and lives as a block-level module,
    named `adaln_proj` after the checkpoint.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rotary_dim: int | None = None,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        adaln_curve: bool = False,
        kv_gather_capacity: int | None = None,
        use_persistent_ccl_buffers: bool = True,
        dynamic_length: bool = False,
        norm_row_capacity: int | None = None,
        agmm_mode: AgmmMode | str | None = None,
        agmm_table_floor_rows: Collection[int] = (),
        agmm_balanced_rows: Collection[int] = (),
        pruned_speed_defaults: bool = True,
        ff1_output_dtype: ttnn.DataType | None = None,
        vsa_config: MiniMaxH3VSAConfig | None = None,
    ) -> None:
        """`dynamic_length` freezes the ff1 / ff2 blockings and the one-hot gathers' blocking at construction, so no
        per-block program depends on the length; `norm_row_capacity` (per-device rows) sizes the fused norms, and
        `agmm_mode` picks the all-gather matmul pins (`resolve_agmm_mode`, with a pruned checkpoint's default under
        `adaln_curve`), read with the block table's floor at the `agmm_table_floor_rows`. `pruned_speed_defaults` False
        leaves a pruned checkpoint the pins and matmul fidelities of a full one, flags aside. `ff1_output_dtype` is the
        dtype of the feed-forward's ff1 -> ff2 intermediate (None: bfloat16)."""
        super().__init__()

        grid = mesh_device.compute_with_storage_grid_size()
        pruned = adaln_curve and pruned_speed_defaults
        agmm_mode = resolve_agmm_mode(agmm_mode, full_grid=grid, pruned=pruned)
        self.agmm_table_floor_rows = agmm_table_floor_rows
        self.balanced_rows_pins = True  # the transformer's `set_balanced_rows_pins`
        # A pruned (10Eros) checkpoint with its speed defaults runs the FF up and to_qkv matmuls at LoFi on Blackhole
        # unless their flags say otherwise: theirs is the only output checked at LoFi on these two. Every other
        # checkpoint keeps HiFi2.
        lofi_default = pruned and compute_grid_key(grid) == BLACKHOLE_COMPUTE_GRID
        ff_up_qkv_fidelity = ttnn.MathFidelity.LoFi if lofi_default else ttnn.MathFidelity.HiFi2

        self.use_persistent_ccl_buffers = use_persistent_ccl_buffers
        self.dynamic_length = dynamic_length
        # ff1's persistent all-gather pair is sized at the norms' row capacity on the dynamic-length path, so every
        # length shares one pair instead of pinning one per length. ff2's fused reduce-scatter output pair is the
        # activation it returns, so it cannot be oversized: on that path ff2 allocates its exact output per call
        # (the op's barrier-semaphore mode, which the 4x8 runs for every collective) instead of pinning a pair per
        # length.
        self.ag_row_capacity = norm_row_capacity if dynamic_length else None
        self.ff2_use_persistent_buffer = use_persistent_ccl_buffers and not dynamic_length
        norm_kwargs = {"row_capacity": norm_row_capacity} if dynamic_length else {}
        self.hidden_size = hidden_size
        self.ffn_dim = ffn_dim
        self.time_embed_dim = time_embed_dim
        # Pruned (ComfyUI) checkpoints: `temb` is the interpolated `adaln_t_table` curve, fed to the
        # projection in float32 with no SiLU (see convert_comfy_minimax_h3).
        self.adaln_curve = adaln_curve

        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        self.tp_mesh_axis = parallel_config.tensor_parallel.mesh_axis
        self.tp_factor = parallel_config.tensor_parallel.factor
        assert hidden_size % self.tp_factor == 0
        self.hidden_local = hidden_size // self.tp_factor

        fsdp_mesh_axis = parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        self.norm1 = DistributedRMSNorm(
            embedding_dim=hidden_size,
            norm_eps=norm_eps,
            norm_elementwise_affine=True,
            mesh_axis=self.tp_mesh_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            **norm_kwargs,
        )
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            qk_norm_eps=qk_norm_eps,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            kv_gather_capacity=kv_gather_capacity,
            use_persistent_ccl_buffers=use_persistent_ccl_buffers,
            dynamic_length=dynamic_length,
            norm_row_capacity=norm_row_capacity,
            agmm_mode=agmm_mode,
            agmm_table_floor_rows=agmm_table_floor_rows,
            agmm_balanced_rows=agmm_balanced_rows,
            # MINIMAX_H3_QKV_MM_FIDELITY sets the to_qkv matmul's fidelity alone, in the DiT blocks only.
            qkv_matmul_fidelity=math_fidelity_from_env("MINIMAX_H3_QKV_MM_FIDELITY", ff_up_qkv_fidelity),
            # Pruned (10Eros) checkpoints with their speed defaults run the ring QK^T / softmax @ V matmuls at LoFi
            # unless MINIMAX_H3_SDPA_MM_FIDELITY says otherwise (slightly softer fine detail for ~16% less denoise
            # time per step). The other checkpoints keep HiFi2.
            sdpa_matmul_fidelity=ttnn.MathFidelity.LoFi if pruned else None,
            vsa_config=vsa_config,
        )
        self.norm2 = DistributedRMSNorm(
            embedding_dim=hidden_size,
            norm_eps=norm_eps,
            norm_elementwise_affine=True,
            mesh_axis=self.tp_mesh_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            **norm_kwargs,
        )
        self.mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # The FF up matmul's own config, so MINIMAX_H3_FF_UP_MM_FIDELITY can set its fidelity alone.
        self.ff1_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=math_fidelity_from_env("MINIMAX_H3_FF_UP_MM_FIDELITY", ff_up_qkv_fidelity),
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.use_fused_agmm = ccl_manager.topology == ttnn.Topology.Ring and self.tp_factor > 1
        # ff1 packs gate and up together for the fused SwiGLU, so its per-device N is 2 * ffn_dim / tp.
        self._ff1_kn = (hidden_size, 2 * ffn_dim // self.tp_factor)
        # Pins (ff1 per length class), resolved once per layer: no table scan per call. The bucketed path has them
        # only where the mode pins it too (`agmm_pins`).
        self._ff1_pins = self._mmrs_pin = None
        if self.use_fused_agmm:
            self._ff1_pins = agmm_pins(
                *self._ff1_kn,
                full_grid=grid,
                num_links=ccl_manager.num_links,
                compute_kernel_config=self.ff1_compute_kernel_config,
                mode=agmm_mode,
                dynamic_length=dynamic_length,
                balanced_rows=agmm_balanced_rows,
            )
        # The built FF up config and pins, and those of each fidelity `set_ff_up_fidelity` is asked for.
        self._ff1_pin_args = dict(
            full_grid=grid,
            num_links=ccl_manager.num_links,
            mode=agmm_mode,
            dynamic_length=dynamic_length,
            balanced_rows=agmm_balanced_rows,
        )
        self._ff1_variants = {None: (self.ff1_compute_kernel_config, self._ff1_pins)}
        if dynamic_length and self.tp_factor > 1 and ccl_manager.topology == ttnn.Topology.Ring:
            self._mmrs_pin = pinned_mmrs_config(ffn_dim // self.tp_factor, hidden_size, grid)
        # The reference's SwiGLU is `up, gate = proj(x).chunk(2); up * silu(gate)`, which is the
        # `gate_is_first=False` layout `ColParallelLinear` already assumes for activation_fn="swiglu".
        self.ff = ParallelFeedForward(
            hidden_size,
            inner_dim=ffn_dim,
            activation_fn="swiglu",
            bias=False,
            mesh_device=mesh_device,
            mesh_axis=self.tp_mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
            ff1_compute_kernel_config=self.ff1_compute_kernel_config,
            ff2_compute_kernel_config=self.mm_compute_kernel_config,
            ff1_output_dtype=ff1_output_dtype,
        )
        self.adaln_proj = ColParallelLinear(
            time_embed_dim,
            NUM_MODULATION_PARAMS * hidden_size * MODALITY_NUM,
            bias=True,
            dtype=ttnn.float32 if adaln_curve else ttnn.bfloat16,
            mesh_device=mesh_device,
            mesh_axis=self.tp_mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )
        self._fold_norm_weight = os.environ.get("MINIMAX_H3_FOLD_NORM_WEIGHT", "1") == "1"
        self._eye_tables: dict[int, ttnn.Tensor] = {}
        # `prepare_modulation`'s projection of every step's temb, row-major [steps * slots, adaLN width].
        self._precomputed_adaln_projections: ttnn.Tensor | None = None
        # The dynamic-length modulation gathers: one-hot [rows, 32] @ table [32, hidden_local] through
        # minimal_matmul, whose program keeps only the M > N bit of the row count (fixed per selector kind).
        self._gather_config = None
        if dynamic_length:
            self._gather_config = ttnn.MinimalMatmulConfig(
                M_block_size=8,
                K_block_size=1,
                N_block_size=6,
                subblock_h=2,
                subblock_w=2,
                compute_with_storage_grid_size=get_matmul_core_grid(mesh_device),
            )

    # ------------------------------------------------------------------ weights

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "ff.net.0.proj", "ff.ff1")
        rename_substate(state, "ff.net.2", "ff.ff2")

        # The reference lays the AdaLN projection's output dim out as
        # [modality][param][hidden], and `hidden` is what TP fractures. Reordering the output dim to
        # [device][modality][param][hidden_local] makes ColParallelLinear's contiguous column split
        # hand each device every (modality, param) pair restricted to its own hidden slice.
        def _reorder_for_tp(t: torch.Tensor) -> torch.Tensor:
            # t is [out, ...] in torch convention; out == 6 * hidden_size * MODALITY_NUM.
            trailing = t.shape[1:]
            t = t.reshape(MODALITY_NUM, NUM_MODULATION_PARAMS, self.tp_factor, self.hidden_local, *trailing)
            t = t.permute(2, 0, 1, 3, *range(4, t.ndim))
            return t.reshape(-1, *trailing)

        weight = state.pop("adaln_proj.linear.weight", None)
        bias = state.pop("adaln_proj.linear.bias", None)
        if weight is not None:
            state["adaln_proj.weight"] = _reorder_for_tp(weight)
        if bias is not None:
            state["adaln_proj.bias"] = _reorder_for_tp(bias.unsqueeze(-1)).squeeze(-1)

    # ------------------------------------------------------------------ modulation

    def _compute_adaln_projection(self, temb: ttnn.Tensor) -> ttnn.Tensor:
        """adaln_proj(silu(temb)) as [1, 1, rows, MODALITY_NUM * 6 * hidden_local], row-major.

        The SiLU runs at `temb`'s own (float32) precision and only its result is cast
        down to the bfloat16 projection, as the reference is explicit about: every block reads the
        same `temb`, so rounding applied before the activation biases every block's modulation
        identically at every sampling step and accumulates over the denoising trajectory.
        """
        # silu at temb's precision, then cast to the projection's dtype -- the reference's
        # `self.linear(silu(temb).to(self.linear.weight.dtype))`. Casting here also keeps the
        # resulting tables bfloat16, so the bf16 one-hot gathers below reproduce their rows exactly.
        if self.adaln_curve:
            # Float32 throughout, as ComfyUI computes it; only the tables are cast for the gather.
            projected = self.adaln_proj(temb)
            projected = ttnn.typecast(projected, ttnn.bfloat16)
        else:
            activated = ttnn.silu(temb)
            if activated.dtype != ttnn.bfloat16:
                activated = ttnn.typecast(activated, ttnn.bfloat16)
            projected = self.adaln_proj(activated, compute_kernel_config=self.mm_compute_kernel_config)
        return ttnn.to_layout(projected, ttnn.ROW_MAJOR_LAYOUT)

    def prepare_modulation(self, temb_steps: ttnn.Tensor) -> None:
        """Project every denoising step's temb before the denoise; a forward looks up its step's rows by
        `modulation_row_indices`.

        `temb_steps` is [1, 1, rows, time_embed_dim], the rows of all steps (and any padding). temb depends on the
        timesteps only, which the scheduler fixes before the first step, so the forwards project nothing.
        """
        self.release_modulation()
        # A tile row a call, as a forward and the resident-table write (`WRITE_SLOTS`) project theirs: the linear
        # picks its matmul op by the row count, and the two ops round a few cells one bf16 step apart, which a
        # few-step denoise grows into another clip. So a step's rows have the same bytes on every path.
        from .adaln_schedule_minimax_h3 import WRITE_SLOTS  # that module imports this one

        rows, width = temb_steps.shape[2], temb_steps.shape[3]
        parts = [
            self._compute_adaln_projection(
                ttnn.slice(temb_steps, [0, 0, r, 0], [1, 1, min(r + WRITE_SLOTS, rows), width])
            )
            for r in range(0, rows, WRITE_SLOTS)
        ]
        projected = ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]
        self._precomputed_adaln_projections = ttnn.reshape(projected, (projected.shape[2], projected.shape[3]))

    def release_modulation(self) -> None:
        if self._precomputed_adaln_projections is not None:
            ttnn.deallocate(self._precomputed_adaln_projections)
            self._precomputed_adaln_projections = None

    def _lookup_precomputed_adaln_projections(self, modulation_row_indices: ttnn.Tensor) -> ttnn.Tensor:
        """Rows `modulation_row_indices` ([1, num_slots] uint32) of `prepare_modulation`'s table: what
        `_compute_adaln_projection` returns for those steps' temb, by an embedding lookup (a copy, so bit-identical)."""
        if self._precomputed_adaln_projections is None:
            raise RuntimeError("modulation_row_indices needs prepare_modulation first")
        return ttnn.embedding(modulation_row_indices, self._precomputed_adaln_projections, layout=ttnn.ROW_MAJOR_LAYOUT)

    def _modulation_tables(self, projected: ttnn.Tensor) -> list[ttnn.Tensor]:
        """Split a projection (`_compute_adaln_projection` or `_lookup_precomputed_adaln_projections`) into the six
        per-(slot, modality) modulation tables.

        Returns six [num_slots * MODALITY_NUM, hidden_local] tables, row `slot * MODALITY_NUM + modality`,
        matching the row order that `adaln_indices` addresses.
        """
        num_slots = projected.shape[-2]

        # Fold the modality axis into rows: [num_slots, mod, param, h] -> [slot * mod, param * h].
        # Done in row-major because the row count changes and num_slots is tiny (a handful of
        # rows), so the layout round-trip is negligible.
        rows = num_slots * MODALITY_NUM
        projected = ttnn.reshape(projected, (1, 1, rows, NUM_MODULATION_PARAMS * self.hidden_local))
        projected = ttnn.to_layout(projected, ttnn.TILE_LAYOUT)

        tables = []
        for p in range(NUM_MODULATION_PARAMS):
            table = ttnn.slice(projected, [0, 0, 0, p * self.hidden_local], [1, 1, rows, (p + 1) * self.hidden_local])
            # AdaLN applies the scales as (1 + scale). Adding the 1 to the table costs one elementwise
            # op on `num_slots * MODALITY_NUM` rows -- six, typically -- where doing it after the
            # gather would cost one over the whole packed sequence, per scale, per block.
            if p in (_SCALE_MSA, _SCALE_MLP):
                table = ttnn.add(table, 1.0)
                if self._fold_norm_weight:
                    norm = self.norm1 if p == _SCALE_MSA else self.norm2
                    table = ttnn.multiply(table, norm.weight.data)
            # The gathers take the table as a 2D [rows, hidden_local] matmul operand (TILE).
            table = ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT)
            table = ttnn.reshape(table, (rows, self.hidden_local))
            tables.append(ttnn.to_layout(table, ttnn.TILE_LAYOUT))
        return tables

    def select_modulation_tables(self, selector: ttnn.Tensor, resident: list[ttnn.Tensor]) -> list[ttnn.Tensor]:
        """The six tables `_modulation_tables` returns, gathered from this block's resident schedule tables
        (`adaln_schedule_minimax_h3`) through a `[rows, capacity]` one-hot step selector."""
        return [self._gather_rows(table, selector) for table in resident]

    def _gather_rows(self, table: ttnn.Tensor, selector: ttnn.Tensor) -> ttnn.Tensor:
        """One table row per row of the bf16 one-hot selector (exact); the dynamic-length path runs it through
        minimal_matmul, whose program does not depend on the row count."""
        if self.dynamic_length:
            return ttnn.experimental.minimal_matmul(
                input_tensor=selector,
                weight_tensor=table,
                config=self._gather_config,
                compute_kernel_config=self.mm_compute_kernel_config,
            )
        return ttnn.matmul(selector, table, compute_kernel_config=self.mm_compute_kernel_config)

    def _onehot(self, adaln_indices: ttnn.Tensor, rows: int, eye: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """[1, 1, S_local, rows] bf16 one-hot of the table row per token; exact when multiplied into a bf16 table.

        `eye` is the [rows, rows] identity table; the transformer passes one it refreshes every forward. Without
        it (a block used on its own) the block keeps a lazily built copy.
        """
        if eye is None:
            if rows not in self._eye_tables:
                self._eye_tables[rows] = (
                    onehot_identity(rows, self.mesh_device)
                    if self.dynamic_length
                    else bf16_tensor(torch.eye(rows), device=self.mesh_device)
                )
            eye = self._eye_tables[rows]
        out = ttnn.unsqueeze(
            ttnn.embedding(adaln_indices, eye, layout=ttnn.TILE_LAYOUT, runtime_rows=self.dynamic_length), 0
        )
        if self.dynamic_length:
            # The tile-wide table gives a tile-wide one-hot; view it back to `rows` columns (no program) so the
            # gathers see the [rows, hidden] tables' K.
            n_local, width = out.shape[2], out.shape[3]
            out = ttnn.reshape(out, ttnn.Shape([1, 1, n_local, rows]), ttnn.Shape([1, 1, n_local, width]))
        return out

    @staticmethod
    def _gather_indices(adaln_indices: ttnn.Tensor) -> ttnn.Tensor:
        """The [batch, seq] uint32 form ttnn.embedding takes."""
        indices = ttnn.reshape(adaln_indices, (1, adaln_indices.shape[-1]))
        return indices if indices.dtype == ttnn.uint32 else ttnn.typecast(indices, ttnn.uint32)

    def onehot_table(self, adaln_indices: ttnn.Tensor, num_slots: int, eye: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """The per-token one-hot gather matrix shared by every block of a forward."""
        return self._onehot(self._gather_indices(adaln_indices), num_slots * MODALITY_NUM, eye)

    def tilerow_tables(
        self,
        tile_map: ttnn.Tensor | None,
        expanded_indices: ttnn.Tensor | None,
        num_slots: int,
        eye: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor] | None:
        """`(tile_map, selector)` shared by every block of a forward when the caller built a tile-row map, else None
        (the norms then take the per-token gather); gathering the table through `selector` gives the expanded
        table whose tile row `tile_map[r]` is tile row `r` of the gather."""
        if tile_map is None or expanded_indices is None:
            return None
        return tile_map, self._onehot(self._gather_indices(expanded_indices), num_slots * MODALITY_NUM, eye)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        spatial_1BND: ttnn.Tensor,
        logical_n: ttnn.Tensor,
        temb: ttnn.Tensor | None,
        adaln_indices: ttnn.Tensor,
        rope_cos: ttnn.Tensor,
        rope_sin: ttnn.Tensor,
        onehot: ttnn.Tensor | None = None,
        tilerow: tuple[ttnn.Tensor, ttnn.Tensor] | None = None,
        modulation_tables: list[ttnn.Tensor] | None = None,
        modulation_row_indices: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """
        spatial_1BND: fractured N on SP, fractured hidden_size on TP
        temb: [1, 1, num_slots, time_embed_dim], replicated, float32, projected into the adaLN tables.
            Pass exactly one of `temb` and `modulation_row_indices`.
        adaln_indices: [1, 1, 1, N_local] integer row indices, fractured N on SP
        rope_cos/rope_sin: [1, 1, N_local, rotary_dim], fractured N on SP, replicated on TP
        logical_n: logical (unfractured) packed length as a [1, 1, 1, 1] uint32 device tensor.

        onehot / tilerow: the shared one-hot gather matrix (built here when absent) and the `(tile_map, selector)`
            pair from `tilerow_tables`; without the pair the norms take the per-token gather.
        modulation_tables: this forward's six tables from `select_modulation_tables`; None projects `temb` here.

        modulation_row_indices: [1, num_slots] uint32, the rows of `prepare_modulation`'s projection to take the tables
            from in place of projecting a `temb`: the transformer's `modulation_row_indices`, flattened.

        Returns the block output, fractured N on SP and hidden_size on TP.
        """
        if modulation_tables is not None:
            # The traced path: this step's tables from the resident schedule tables (`select_modulation_tables`).
            tables = modulation_tables
            num_slots = temb.shape[2]
        else:
            if (temb is None) == (modulation_row_indices is None):
                raise ValueError("pass exactly one of temb and modulation_row_indices")
            if modulation_row_indices is None:
                projected = self._compute_adaln_projection(temb)
            else:
                projected = self._lookup_precomputed_adaln_projections(modulation_row_indices)
            tables = self._modulation_tables(projected)
            num_slots = projected.shape[-2]

        if onehot is None:
            onehot = self.onehot_table(adaln_indices, num_slots)

        def modulation(param: int) -> ttnn.Tensor:
            return self._gather_rows(tables[param], onehot)

        tile_map = tilerow[0] if tilerow is not None else None

        def norm_modulation(param: int) -> ttnn.Tensor:
            return modulation(param) if tilerow is None else self._gather_rows(tables[param], tilerow[1])

        # 1. Modulated self-attention. The (1 + scale) and shift are handed to the norm as a per-token
        # dynamic weight and bias, so the fused norm op applies the modulation itself rather than the
        # block following it with a separate multiply and add. The gated residual is one addcmul
        # (residual + gate * branch) rather than a multiply and an add.
        residual = spatial_1BND
        normed = self.norm1(
            spatial_1BND,
            dynamic_weight=norm_modulation(_SCALE_MSA),
            dynamic_bias=norm_modulation(_SHIFT_MSA),
            dynamic_weight_includes_static=self._fold_norm_weight,
            dynamic_tile_row_map=tile_map,
        )
        # The gated residual is fused into to_out's matmul epilogue, so `attn` returns
        # `residual + attn_out * gate` directly rather than the block adding it afterwards.
        spatial_1BND = self.attn(
            normed,
            logical_n=logical_n,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            addcmul_residual=residual,
            addcmul_gate=modulation(_GATE_MSA),
        )

        # 2. Modulated feed-forward.
        residual = spatial_1BND
        normed = self.norm2(
            spatial_1BND,
            dynamic_weight=norm_modulation(_SCALE_MLP),
            dynamic_bias=norm_modulation(_SHIFT_MLP),
            dynamic_weight_includes_static=self._fold_norm_weight,
            dynamic_tile_row_map=tile_map,
        )
        # ff1 gathers the TP-fractured input inside its matmul (all_gather_minimal_matmul_async) when
        # parallel_config is passed; ff2 is row-parallel and reduce-scatters back to TP-fractured.
        if not self.use_fused_agmm and self.tp_factor > 1:
            normed = self.ccl_manager.all_gather(
                normed,
                dim=3,
                mesh_axis=self.tp_mesh_axis,
                use_hyperparams=False,
            )
        # ff2's reduce-scatter and the gated residual after it fuse into a single
        # minimal_matmul_strided_reduce_scatter_async, computing residual + ff2(...) * gate in one op.
        #
        # Only take it for a shape with a swept blocking. The generic fallback config runs the matmul
        # on 56 of the device's 120 cores at subblock 1x1, making the fused op a measured 45%
        # regression on this stage (1.75 -> 2.55 ms) -- and silently, since an unknown shape does not
        # warn. See mmrs_config for the sweep and the grid/bandwidth tradeoff behind it.
        #
        # Ring only: the op asserts `attributes.topology == Ring` ("MinimalMatmulStridedReduceScatter
        # Async only supports Ring topology"), so a line-cabled mesh has to take the unfused path
        # below. Gated here rather than left to fail, because the assert fires on the first denoise
        # step of the first request -- long after warmup reports the model loaded.
        #
        # The dynamic-length path resolved its one blocking at construction and skips the M-keyed gate.
        fused = self._mmrs_pin is not None
        if not fused and self.tp_factor > 1 and self.ccl_manager.topology == ttnn.Topology.Ring:
            ff2_shape = (normed.shape[2], self.ffn_dim // self.tp_factor, self.hidden_size)
            # The grid is what decides whether a swept blocking or a rule pick can be resolved at all,
            # so it has to reach the gate: without it every tile-aligned M looked servable, and Wormhole
            # took the fused path 50x per denoise step straight onto the warned fallback config.
            core_grid = self.mesh_device.compute_with_storage_grid_size()
            fused = has_mmrs_config(*ff2_shape, core_grid)
            if fused:
                # M is only known here (it tracks the packed sequence length), so the blocking is
                # registered at the point of use rather than at construction. Idempotent and cheap.
                register_mmrs_config(*ff2_shape, core_grid)
        if fused:
            return self.ff.forward_fused_addcmul(
                normed,
                residual,
                modulation(_GATE_MLP),
                parallel_config=self.parallel_config if self.use_fused_agmm else None,
                force_transpose=False,
                use_persistent_buffer=self.use_persistent_ccl_buffers,
                persistent_buffer_rows=self.ag_row_capacity,
                mmrs_config=self._mmrs_pin,
                ff2_use_persistent_buffer=self.ff2_use_persistent_buffer,
                **self._ff1_kwargs(normed),
            )
        ff_out = self.ff(
            normed,
            parallel_config=self.parallel_config if self.use_fused_agmm else None,
            force_transpose=False,
            use_persistent_buffer=self.use_persistent_ccl_buffers,
            persistent_buffer_rows=self.ag_row_capacity,
            **self._ff1_kwargs(normed),
        )
        return ttnn.addcmul(residual, ff_out, modulation(_GATE_MLP))

    def set_ff_up_fidelity(self, fidelity: ttnn.MathFidelity | None) -> None:
        """Run the next forwards' FF up matmul at `fidelity`; None is the built value. The pins carry their compute
        config, so each fidelity has its own pins. Only the fused all-gather matmul takes it."""
        if fidelity not in self._ff1_variants:
            if not self.use_fused_agmm:
                raise ValueError("a per-forward FF up fidelity needs the fused all-gather matmul")
            config = ttnn.init_device_compute_kernel_config(
                self.mesh_device.arch(),
                math_fidelity=fidelity,
                math_approx_mode=True,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            pins = agmm_pins(*self._ff1_kn, compute_kernel_config=config, **self._ff1_pin_args)
            self._ff1_variants[fidelity] = (config, pins)
        self.ff1_compute_kernel_config, self._ff1_pins = self._ff1_variants[fidelity]

    def _ff1_kwargs(self, normed: ttnn.Tensor) -> dict:
        """ff1's blocking kwargs on the fused all-gather matmul (its pin, else the length-keyed swept table) with the
        compute config of that choice; none on the unfused path, whose matmul overruns L1 with the swept blockings at
        long sequence lengths."""
        if not self.use_fused_agmm:
            return {}
        kwargs = agmm_kwargs(
            self._ff1_pins,
            *self._ff1_kn,
            normed.padded_shape[-2],
            self.ff1_compute_kernel_config,
            self.agmm_table_floor_rows,
            self.balanced_rows_pins,
        )
        kwargs["ff1_compute_kernel_config"] = kwargs.pop("compute_kernel_config")
        return kwargs
