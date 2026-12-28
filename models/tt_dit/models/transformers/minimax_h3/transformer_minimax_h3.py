# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import NamedTuple

import torch
from loguru import logger

import ttnn

from ....layers.embeddings import Timesteps
from ....layers.linear import ColParallelLinear, Linear
from ....layers.module import Module, ModuleList
from ....layers.normalization import DistributedRMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils.matmul import get_matmul_config, get_matmul_core_grid
from ....utils.tensor import from_torch, pad_single
from ....utils.tracing import StateTensor, traced_function
from . import attention_minimax_h3
from .agmm_config import AgmmMode
from .sol_prepass import SolGeometry, SolRouteConstants
from .token_refiner_minimax_h3 import MiniMaxH3TokenRefiner
from .transformer_block_minimax_h3 import (
    MODALITY_NUM,
    NUM_MODULATION_PARAMS,
    MiniMaxH3TransformerBlock,
    onehot_identity,
)
from .vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass

# shift, scale -- the order `norm_out.linear` emits them in.
NUM_OUT_MODULATION_PARAMS = 2

# Any served per-device row count gives the output heads the same generic blocking (M_tiles >= 8).
_HEAD_CONFIG_ROWS = 4736

# all_gather_async workers per link on the dynamic-length path: the op's byte-based pick for every served
# length (the audio gather clears its 256 KB/link threshold by 1.2 %), pinned so the key cannot move.
_DYNAMIC_AG_WORKERS_PER_LINK = 4


# Pieces the token refiner's attention sees the prompt padding in, and the smallest prompt cap it is cut at:
# every task but ref2va has a smaller one and keeps the padding as one window.
PROMPT_PAD_WINDOWS = 64
PROMPT_PAD_CUT_MIN_CAP = 16384
# The refiner runs at the prompt rounded up to this many rows, not at the cap: ref2va's 61,440-row cap
# cost a ~5 GB transient (activations and all-gather buffers) for a ~17k-row prompt, which a fragmented
# heap on a fresh worker could not place. A handful of rungs keeps the program count small.
PROMPT_REFINE_RUNG = 8192


def prompt_refine_rows(prompt_rows: int, prompt_cap: int, traced: bool) -> int:
    """Rows the refiner runs at: the prompt rounded up to a `PROMPT_REFINE_RUNG`, at most the cap.

    A traced request keeps the cap, so its captured programs stay independent of prompt length.
    """
    if traced:
        return prompt_cap
    return min(prompt_cap, -(-max(prompt_rows, 1) // PROMPT_REFINE_RUNG) * PROMPT_REFINE_RUNG)


def prompt_window_bounds(prompt_len: int, prompt_cap: int) -> list[int]:
    """Window boundaries for the token refiner's attention: the prompt, then the padding in pieces.

    A window attends only within itself and no pad row is read after the refiner, so the padding need not
    attend across its whole length: as one window it costs (cap - len)^2 (ref2va's cap is 61,440 rows), in
    pieces a `PROMPT_PAD_WINDOWS`th of that. The cuts fall on tile rows; a short padding leaves some pieces
    empty, which the attention skips. The count is fixed for a cap, so every prompt length runs one program.
    A cap under `PROMPT_PAD_CUT_MIN_CAP` has too little padding to gain from the cut and keeps one pad window.
    """
    if prompt_cap < PROMPT_PAD_CUT_MIN_CAP:
        return [0, prompt_len, prompt_cap]
    tile, pad = ttnn.TILE_SIZE, prompt_cap - prompt_len
    cuts = (prompt_len + -(-i * pad // PROMPT_PAD_WINDOWS) for i in range(1, PROMPT_PAD_WINDOWS))
    return [0, prompt_len, *(-(-cut // tile) * tile for cut in cuts), prompt_cap]


class MiniMaxH3TimestepEmbedding(Module):
    """`linear_1 -> silu -> linear_2`, matching the checkpoint's `time_embedder` keys.

    Not `layers.embeddings.TimestepEmbedding`, whose `linear_2` is square; MiniMax-H3 narrows
    5376 -> 2688. Replicated (not TP-fractured) because `temb` is only a handful of rows and every
    AdaLN projection consumes it whole.

    Kept in float32, as the checkpoint declares (`_keep_in_fp32_modules`). The reference is explicit
    that this matters: all 50 blocks read this one `temb`, so rounding it early biases every block's
    modulation identically at every sampling step and accumulates over the denoising trajectory.
    """

    def __init__(self, *, in_channels: int, hidden_dim: int, out_dim: int, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.linear_1 = Linear(in_channels, hidden_dim, bias=True, mesh_device=mesh_device, dtype=ttnn.float32)
        self.linear_2 = Linear(hidden_dim, out_dim, bias=True, mesh_device=mesh_device, dtype=ttnn.float32)
        self.split_weights = os.environ.get("MINIMAX_H3_EXACT_TIME_EMBED", "0") == "1"

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self._linear(self.linear_2, ttnn.silu(self._linear(self.linear_1, x)))

    def _linear(self, layer: Linear, x: ttnn.Tensor) -> ttnn.Tensor:
        """`layer(x)`, or with `MINIMAX_H3_EXACT_TIME_EMBED=1` the same product with the weight in two parts.

        A float32 matmul reads about 11 significant bits of each operand, at any fidelity. `temb` at time 0 is a small
        rest of large terms, so the cut weights alone put it 7% off, the same way in every clip. The bfloat16 weight
        plus a second product with what it left out keeps the bits.
        """
        if not self.split_weights:
            return layer(x)
        weight = layer.weight.data
        high = ttnn.typecast(weight, ttnn.bfloat16)
        low = ttnn.subtract(weight, ttnn.typecast(high, ttnn.float32))
        parts = [
            ttnn.matmul(x, part, compute_kernel_config=layer.compute_config, dtype=ttnn.float32) for part in (high, low)
        ]
        return ttnn.add(ttnn.add(parts[0], parts[1]), layer.bias.data)


@dataclass
class MiniMaxH3TwoTime:
    """Interval `(t, r)` conditioning: `temb = emb_t + gate * (emb_r - emb_t)`.

    Not a child module on purpose: a registered child would join the cached weight set and invalidate
    every existing cache.
    """

    embedder: MiniMaxH3TimestepEmbedding
    gate: float


class MiniMaxH3AdaLayerNormOut(Module):
    """Final norm of the packed sequence, shift/scale modulated per row.

    Unlike the block's AdaLN, the table is indexed by `timestep_indices` alone -- one row per
    timestep, with no modality axis -- so no row folding is needed, only a per-parameter slice of the
    projection's output and a gather.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        time_embed_dim: int,
        eps: float,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        fsdp_mesh_axis: int | None = None,
        adaln_curve: bool = False,
        dynamic_length: bool = False,
        norm_row_capacity: int | None = None,
    ) -> None:
        super().__init__()

        self.tp_mesh_axis = parallel_config.tensor_parallel.mesh_axis
        self.tp_factor = parallel_config.tensor_parallel.factor
        self.hidden_local = hidden_size // self.tp_factor
        self.adaln_curve = adaln_curve
        # Dynamic-length path: ROW_MAJOR gather tables (no untilize per gather) and a capacity-sized norm.
        self.dynamic_length = dynamic_length

        self.norm = DistributedRMSNorm(
            embedding_dim=hidden_size,
            norm_eps=eps,
            norm_elementwise_affine=True,
            mesh_axis=self.tp_mesh_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            **({"row_capacity": norm_row_capacity} if dynamic_length else {}),
        )
        self.linear = ColParallelLinear(
            time_embed_dim,
            NUM_OUT_MODULATION_PARAMS * hidden_size,
            bias=True,
            dtype=ttnn.float32 if adaln_curve else ttnn.bfloat16,
            mesh_device=mesh_device,
            mesh_axis=self.tp_mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # Output dim is laid out [param][hidden]; reorder to [device][param][hidden_local] so the
        # column split gives each device both params restricted to its own hidden slice. Same trick as
        # the block's adaln_proj, minus the modality axis.
        def reorder(t: torch.Tensor) -> torch.Tensor:
            trailing = t.shape[1:]
            t = t.reshape(NUM_OUT_MODULATION_PARAMS, self.tp_factor, self.hidden_local, *trailing)
            t = t.permute(1, 0, 2, *range(3, t.ndim))
            return t.reshape(-1, *trailing)

        for key in ("weight", "bias"):
            value = state.get(f"linear.{key}")
            if value is None:
                continue
            if key == "bias":
                state[f"linear.{key}"] = reorder(value.unsqueeze(-1)).squeeze(-1)
            else:
                state[f"linear.{key}"] = reorder(value)

    def forward(
        self,
        hidden: ttnn.Tensor,
        temb: ttnn.Tensor,
        timestep_indices: ttnn.Tensor,
    ) -> ttnn.Tensor:
        if self.adaln_curve:
            projected = ttnn.typecast(self.linear(temb), ttnn.bfloat16)
        else:
            activated = ttnn.silu(temb)
            if activated.dtype != ttnn.bfloat16:
                activated = ttnn.typecast(activated, ttnn.bfloat16)
            projected = self.linear(activated)  # [1, 1, num_slots, 2 * hidden_local]

        rows = projected.shape[2]
        tables = []
        for p in range(NUM_OUT_MODULATION_PARAMS):
            table = ttnn.slice(projected, [0, 0, 0, p * self.hidden_local], [1, 1, rows, (p + 1) * self.hidden_local])
            table = ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT)
            table = ttnn.reshape(table, (rows, self.hidden_local))
            tables.append(table if self.dynamic_length else ttnn.to_layout(table, ttnn.TILE_LAYOUT))

        def gather(table: ttnn.Tensor) -> ttnn.Tensor:
            return ttnn.unsqueeze(
                ttnn.embedding(timestep_indices, table, layout=ttnn.TILE_LAYOUT, runtime_rows=self.dynamic_length),
                0,
            )

        shift, scale = gather(tables[0]), gather(tables[1])
        return ttnn.add(ttnn.mul(self.norm(hidden), ttnn.add(scale, 1.0)), shift)


class H3Carry(NamedTuple):
    """What `prologue` hands the later stages of a forward."""

    # `block_stack`'s arguments after `hidden`, as `forward` passes them.
    stack_args: tuple
    stack_kwargs: dict
    trace_key: tuple
    temb: ttnn.Tensor
    timestep_idx: ttnn.Tensor
    video_out_indices: ttnn.Tensor
    audio_out_indices: ttnn.Tensor


_as_indices = MiniMaxH3TransformerBlock._gather_indices


class MiniMaxH3Transformer3DModel(Module):
    """MiniMax-H3 joint video + audio denoising transformer.

    One stack of blocks over a single packed 1-D sequence holding the text condition, the audio rows
    and the video rows. Full self-attention, no cross-attention, no per-modality block weights;
    modality-specific behaviour comes only from the two input patch projections, the per-row AdaLN
    modality tag and the two output heads.

    Packed-sequence layout
    ----------------------
    The reference builds the packed sequence with `index_copy` at caller-supplied row indices. A
    general scatter across an already-fractured sequence-parallel tensor would need cross-device
    movement, so the assembly happens *before* fracturing instead, as a row gather over fixed-capacity
    streams so every program has a request-independent (traceable) shape: the projected streams form a
    source table `[text | condition video | condition audio | audio | video]`, `assembly_indices`
    gathers it into packed order, and `ttnn.mesh_partition` fractures it across SP (or, with indices
    already sharded on SP, each device gathers only its own rows and no partition is needed).

    Padding
    -------
    Pad rows stay outside `[0, logical_n)`, which ring attention masks internally; interior padding is
    not allowed.

    Precision
    ---------
    The checkpoint is mixed: `proj_in`, `audio_proj_in`, `time_embedder`, `proj_out` and
    `audio_proj_out` are float32, everything else bfloat16. `time_embedder` is kept float32 here for
    the reason in its docstring. The four patch projections run bfloat16 for bringup -- they sit at
    the very start and very end of the network rather than inside the 50-block trajectory, so the
    coherent-bias argument does not apply to them. Revisit if end-to-end quality needs it.
    """

    def __init__(
        self,
        *,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        temb_from_host: bool = False,
        # `rope_freq_dim` sets how many of each head's channels rotate: the reference builds cos/sin
        # of width 2 * 3 * rope_freq_dim and passes the rest of the head through. The tables
        # themselves are still the caller's job (see `prepare_rope_tables`), but attention needs the
        # width to relayout the Q/K rotary channels at weight-load time. `rope_theta` is absent
        # because only the caller's table construction uses it.
        rope_freq_dim: int = 16,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        adaln_curve: bool = False,
        kv_gather_capacity: int | None = None,
        use_persistent_ccl_buffers: bool = True,
        dynamic_length: bool = False,
        agmm_mode: AgmmMode | str | None = None,
        agmm_table_floor_rows: Collection[int] = (),
        agmm_balanced_rows: Collection[int] = (),
        pruned_speed_defaults: bool = True,
        ff1_output_dtype: ttnn.DataType | None = None,
        # VSA: when set, bind a geometry's pre-pass with `set_vsa_prepass` and feed the sequence in its tile order.
        vsa_config: MiniMaxH3VSAConfig | None = None,
    ) -> None:
        """`dynamic_length`: every length-keyed program choice is frozen at construction and the fused norms are sized
        for `kv_gather_capacity / sp` rows per device. Defaults to the legacy, length-keyed behaviour. `agmm_mode` picks
        the all-gather matmul pins (`resolve_agmm_mode`), read with the block table's floor at the per-device
        `agmm_table_floor_rows` and BALANCED's at the `agmm_balanced_rows`. `pruned_speed_defaults` False gives a pruned
        checkpoint's blocks the defaults of a full one. `ff1_output_dtype` is the blocks' feed-forward intermediate
        dtype (None: bfloat16)."""
        super().__init__()

        self.hidden_size = hidden_size
        self.freq_dim = freq_dim
        # Pruned ComfyUI checkpoints replace the time embedder with `adaln_t_table`; the caller then
        # passes the interpolated curve, zero-padded to `time_embed_dim`, as `timestep`.
        self.adaln_curve = adaln_curve
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.dynamic_length = dynamic_length
        # Per-device row capacity of the fused norms on the dynamic-length path (the K/V gather capacity / SP).
        norm_row_capacity = None
        if dynamic_length and kv_gather_capacity is not None:
            norm_row_capacity = kv_gather_capacity // parallel_config.sequence_parallel.factor
        self._temb_state = StateTensor()
        self._timestep_idx_state: dict[int, StateTensor] = {}  # traced path only, keyed by padded length
        self._eye_states: dict[int, StateTensor] = {}
        # Resident AdaLN schedule tables, [block][param] -> [capacity, hidden_local] (`adaln_schedule_minimax_h3`):
        # allocated once by `allocate_adaln_tables`, rewritten in place by `write_adaln_tables`.
        self._adaln_tables: list[list[ttnn.Tensor]] | None = None
        # The source table `forward` gathers rows from, `[text | cond video | cond audio | audio | video]`
        # at the arena caps, is one persistent ROW_MAJOR buffer written in place (`slice_write`), not rebuilt
        # by concat every step: a fragmented heap cannot supply a table-sized block each step. Allocated on
        # the first request, never freed (eviction skips non-weights). Static prefix written once per request.
        self._source_table: ttnn.Tensor | None = None
        self._static_prefix_rows = 0
        self._pending_prefix: list[tuple[ttnn.Tensor, int]] | None = None
        self._prompt_windows_state = StateTensor()
        self.parallel_config = parallel_config
        self.tp_mesh_axis = parallel_config.tensor_parallel.mesh_axis
        self.tp_factor = parallel_config.tensor_parallel.factor
        self.sp_mesh_axis = parallel_config.sequence_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.hidden_local = hidden_size // self.tp_factor

        video_patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]
        # 3 rotary axes (t, h, w), each contributing rope_freq_dim frequencies, doubled by the
        # rotate-half convention.
        rotary_dim = 2 * 3 * rope_freq_dim
        fsdp_mesh_axis = parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        col_kwargs = {
            "bias": True,
            "mesh_device": mesh_device,
            "mesh_axis": self.tp_mesh_axis,
            "fsdp_mesh_axis": fsdp_mesh_axis,
            "ccl_manager": ccl_manager,
        }

        # 1. Per-modality input projections. Inputs are replicated on TP, outputs TP-fractured.
        self.proj_in = ColParallelLinear(video_patch_dim, hidden_size, **col_kwargs)
        self.audio_proj_in = ColParallelLinear(audio_in_channels, hidden_size, **col_kwargs)
        self.context_embedder = ColParallelLinear(text_dim, hidden_size, **col_kwargs)

        # 2. Timestep embedding, shared by every AdaLN projection.
        self.time_proj = (
            None
            if adaln_curve or temb_from_host
            else Timesteps(
                num_channels=freq_dim,
                cos_first=True,  # == diffusers flip_sin_to_cos=True
                # The reference constructs `Timesteps` with diffusers' default max_period; this is
                # unrelated to rope_theta, which happens to have the same value.
                max_period=10000,
                downscale_freq_shift=0,
                scale=1,
                dtype=ttnn.float32,
                mesh_device=mesh_device,
            )
        )
        self.time_embedder = (
            None
            if adaln_curve or temb_from_host
            else MiniMaxH3TimestepEmbedding(
                in_channels=freq_dim,
                hidden_dim=time_embed_hidden_dim,
                out_dim=time_embed_dim,
                mesh_device=mesh_device,
            )
        )
        self.two_time: MiniMaxH3TwoTime | None = None
        self.temb_from_host = temb_from_host

        # 3. Text stream refiner. It runs before the packed sequence is fractured, so its text stream
        # is replicated on SP and attention is local.
        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            head_dim=attention_head_dim,
            ffn_dim=ffn_dim,
            num_layers=num_refiner_layers,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            use_persistent_ccl_buffers=use_persistent_ccl_buffers,
        )

        # 4. The block stack. `_sol_dense_step`: see `set_sol_dense_step`; `_balanced_rows_pins`: its setter too.
        self._sol_dense_step = False
        self._balanced_rows_pins = True
        floor = frozenset(agmm_table_floor_rows)
        self._floor_rows = {True: floor, False: floor & frozenset(agmm_balanced_rows)}
        self._sdpa_step_fidelity = None  # see `set_sdpa_matmul_fidelity`
        self._local_routing_key = None
        self._dispatch_by_key: dict = {}
        self._sol_constants: dict = {}  # rows per device -> SolRouteConstants, shared by the blocks
        self.transformer_blocks = ModuleList(
            [
                MiniMaxH3TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_attention_heads,
                    head_dim=attention_head_dim,
                    rotary_dim=rotary_dim,
                    ffn_dim=ffn_dim,
                    time_embed_dim=time_embed_dim,
                    adaln_curve=adaln_curve,
                    norm_eps=norm_eps,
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
                    pruned_speed_defaults=pruned_speed_defaults,
                    ff1_output_dtype=ff1_output_dtype,
                    vsa_config=vsa_config,
                )
                for _ in range(num_layers)
            ]
        )

        # 5. Shared output norm and the two per-modality heads. The heads are replicated: their output
        # widths (96 and 32) are too narrow to fracture across TP at tile granularity.
        self.norm_out = MiniMaxH3AdaLayerNormOut(
            hidden_size=hidden_size,
            time_embed_dim=time_embed_dim,
            adaln_curve=adaln_curve,
            eps=final_norm_eps,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            fsdp_mesh_axis=fsdp_mesh_axis,
            dynamic_length=dynamic_length,
            norm_row_capacity=norm_row_capacity,
        )
        self.proj_out = Linear(hidden_size, video_patch_dim, bias=True, mesh_device=mesh_device)
        self.audio_proj_out = Linear(hidden_size, audio_in_channels, bias=True, mesh_device=mesh_device)
        # The heads' generic blocking is the same for every served length; resolve it once so the
        # dynamic-length path neither scans the tables nor takes the small-M 1D branch per call.
        self._head_configs: dict[str, ttnn.MinimalMatmulConfig] = {}
        if dynamic_length:
            grid = get_matmul_core_grid(mesh_device)
            for name, width in (("video", video_patch_dim), ("audio", audio_in_channels)):
                self._head_configs[name] = get_matmul_config(_HEAD_CONFIG_ROWS, hidden_size, width, grid)
        # A plain tuple, not child modules, so the per-step heads stay out of the weight cache.
        self._output_projections: tuple[Linear, Linear] | None = None

    def set_output_projections(self, projections: tuple[Linear, Linear] | None) -> None:
        """Run the next forwards with these `(proj_out, audio_proj_out)`; None restores the loaded ones.

        Outside the traced `run_blocks`, so a swap between steps needs no recapture.
        """
        self._output_projections = projections

    def prepare_static_sources(
        self,
        *,
        prompt_1BLP: ttnn.Tensor,
        prompt_len: int,
        condition_video_1BKC: ttnn.Tensor | None = None,
        condition_audio_1BKC: ttnn.Tensor | None = None,
        prompt_cap: int,
        condition_video_cap: int | None = None,
        traced: bool = False,
    ) -> None:
        """Refine and project the step-invariant streams, once per request.

        Stores the `[text | condition video | condition audio]` source-table prefix that `forward` reads.
        `prompt_len` is the true prompt length; the rows past it are padding. `condition_video_cap` is the
        table rows of the condition-video block when the stream handed in is shorter than them.
        """
        tile = ttnn.TILE_SIZE
        streams = {
            "prompt_1BLP": prompt_1BLP,
            "condition_video_1BKC": condition_video_1BKC,
            "condition_audio_1BKC": condition_audio_1BKC,
        }
        for name, stream in streams.items():
            if stream is not None and stream.shape[2] % tile:
                raise ValueError(f"{name} capacity {stream.shape[2]} must be a multiple of TILE ({tile})")

        # Padding before the refiner, not after, keeps its programs independent of prompt length within a
        # rung. The rows from `refine_rows` to the cap are never read, so the table skips them.
        refine_rows = prompt_refine_rows(max(prompt_len, prompt_1BLP.shape[2]), prompt_cap, traced)
        if prompt_1BLP.shape[2] < refine_rows:
            prompt_1BLP = pad_single(prompt_1BLP, dim=2, back=refine_rows - prompt_1BLP.shape[2])
        prompt_windows = None
        if prompt_len < refine_rows:
            self._prompt_windows_state.update(
                from_torch(
                    torch.tensor(prompt_window_bounds(prompt_len, refine_rows), dtype=torch.int32),
                    device=self.mesh_device,
                    dtype=ttnn.uint32,
                    layout=ttnn.Layout.ROW_MAJOR,
                    mesh_axes=[None],
                ),
                traced=traced,
            )
            prompt_windows = self._prompt_windows_state.value
        refined = self.token_refiner(self.context_embedder(prompt_1BLP), cu_window_seqlens=prompt_windows)
        # (segment, first table row): the condition streams start at the cap whatever rows the refiner ran at.
        segments = [(refined, 0)]
        row = prompt_cap
        if condition_video_1BKC is not None:
            segments.append((self.proj_in(condition_video_1BKC), row))
            row += condition_video_cap or condition_video_1BKC.shape[2]  # a shorter stream keeps its cap's rows
        if condition_audio_1BKC is not None:
            segments.append((self.audio_proj_in(condition_audio_1BKC), row))
            row += condition_audio_1BKC.shape[2]
        # ROW_MAJOR is what `ttnn.embedding` reads (a TILE table would be untilized every step).
        # The segments are written into the persistent source table by the first `forward` of the
        # request, which is where the audio/video capacities -- and so the table size -- are known.
        if self._pending_prefix:
            for segment, _ in self._pending_prefix:
                ttnn.deallocate(segment)
        self._pending_prefix = [(ttnn.to_layout(segment, ttnn.ROW_MAJOR_LAYOUT), at) for segment, at in segments]
        self._static_prefix_rows = row

    def _write_source_rows(self, segment_1BRC: ttnn.Tensor, row: int) -> int:
        """Write a ``[1, 1, rows, C]`` ROW_MAJOR segment into the source table at ``row``; return the next row."""
        rows, width = segment_1BRC.shape[2], segment_1BRC.shape[3]
        ttnn.experimental.slice_write(
            segment_1BRC, self._source_table, [0, 0, row, 0], [1, 1, row + rows, width], [1, 1, 1, 1]
        )
        return row + rows

    def _ensure_source_table(self, total_rows: int, width: int, dtype: ttnn.DataType) -> None:
        table = self._source_table
        if table is not None and (table.shape[2] < total_rows or table.shape[3] != width or table.dtype != dtype):
            ttnn.deallocate(table)
            table = None
        if table is None:
            self._source_table = ttnn.zeros(
                (1, 1, total_rows, width), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh_device
            )

    def prologue(
        self,
        *,
        video_1BVC: ttnn.Tensor,
        audio_1BAC: ttnn.Tensor,
        assembly_indices: ttnn.Tensor,
        video_out_indices: ttnn.Tensor,
        audio_out_indices: ttnn.Tensor,
        timestep: ttnn.Tensor,
        adaln_indices: ttnn.Tensor,
        timestep_indices: ttnn.Tensor,
        rope_cos: ttnn.Tensor,
        rope_sin: ttnn.Tensor,
        logical_n: ttnn.Tensor,
        pad_to: int,
        endpoint_timestep: ttnn.Tensor | None = None,
        traced: bool = False,
        adaln_tile_map: ttnn.Tensor | None = None,
        adaln_expanded_indices: ttnn.Tensor | None = None,
        adaln_step_selector: ttnn.Tensor | None = None,
        modulation_row_indices: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor, H3Carry]:
        """
        `forward`'s inputs to the packed hidden state the blocks take and what the later stages need.

        Every stream is a fixed-capacity buffer, true rows leading; `prepare_static_sources` must run first.

        video_1BVC: [1, 1, V_cap, in_channels * prod(patch_size)], replicated on SP and TP. Target rows only.
        audio_1BAC: [1, 1, A_cap, audio_in_channels], replicated on SP and TP. Target rows only.
        assembly_indices: [1, 1, 1, pad_to] integers, the source-table row of each packed row.
        video_out_indices / audio_out_indices: [1, 1, 1, V_cap] / [1, 1, 1, A_cap] integers, the
            packed row of each target row.
        timestep: [1, 1, num_slots, 1] float32, replicated. Unscaled, in [0, 1].
            With `adaln_curve`, `timestep` is the curve embedding instead:
            [1, 1, num_slots, CURVE_PAD] float32, see `adaln_curve_embedding`.
            With `temb_from_host`, the [1, 1, num_slots, time_embed_dim] temb from host instead.
        endpoint_timestep: like `timestep`, each slot's step endpoint `r`. Required when `two_time` is set.
        adaln_indices: [1, 1, 1, S_padded_local] integers, `timestep_indices * 3 + token_tags`, built
            for the padded global sequence and sharded on SP
        timestep_indices: [1, 1, 1, S_padded_local] integers, same order
        rope_cos/rope_sin: [1, 1, S_padded_local, rotary_dim] float32, same order, replicated on TP
        logical_n: the true packed length `L + K + A + V` as a [1, 1, 1, 1] uint32 device tensor.
        pad_to: the padded packed length; keys the trace together with the presence of the tile-row map (one
            capture per `(pad_to, map present)`).
        adaln_tile_map / adaln_expanded_indices: `adaln_tilerow.tilerow_remap` tables, sharded on SP; the norms read
            their modulation through the tile-row map. `None` (no map for this request) means the per-token gather.
        adaln_step_selector: `[slots * 3, capacity]` bf16 one-hot (`AdalnRowPlan.selector`): the blocks take this
            step's modulation tables from the resident schedule tables instead of projecting `temb`. Keys the trace.
        modulation_row_indices: [1, 1, 1, num_slots] uint32, this step's rows of `prepare_modulation`'s projection, one
            per slot: the blocks take their adaLN tables from there instead of projecting `temb` (the untraced path).
        """
        tile = ttnn.TILE_SIZE
        alignment = self.sp_factor * tile
        if pad_to % alignment:
            raise ValueError(f"pad_to={pad_to} must be a multiple of sp_factor * TILE = {alignment}")
        if self.dynamic_length and (traced or ttnn.is_trace_capture_active(self.mesh_device)):
            raise RuntimeError(
                "dynamic_length is eager-only: the row count is a runtime argument, so a trace captured now would "
                "replay this length whatever the buffers hold; use the bucketed preset for a traced denoise"
            )
        # Indices already sharded on SP only need to gather the local rows, so the full-sequence
        # intermediate doesn't need to be materialised
        local_rows = pad_to // self.sp_factor
        indices_already_sharded = self.sp_factor > 1 and assembly_indices.shape[-1] == local_rows
        if assembly_indices.shape[-1] != pad_to and not indices_already_sharded:
            raise ValueError(
                f"assembly_indices has {assembly_indices.shape[-1]} rows; expected pad_to={pad_to} (replicated) "
                f"or pad_to / sp_factor = {local_rows} (sharded on SP)"
            )
        if video_out_indices.shape[-1] != video_1BVC.shape[2]:
            raise ValueError("video_out_indices must match the video stream's capacity")
        if audio_out_indices.shape[-1] != audio_1BAC.shape[2]:
            raise ValueError("audio_out_indices must match the audio stream's capacity")
        for name, stream in (("audio_1BAC", audio_1BAC), ("video_1BVC", video_1BVC)):
            if stream.shape[2] % tile:
                raise ValueError(f"{name} capacity {stream.shape[2]} must be a multiple of TILE ({tile})")
        if self._static_prefix_rows == 0:
            raise RuntimeError("prepare_static_sources must run before forward: the source-table prefix is unbound")
        if adaln_step_selector is not None and self._adaln_tables is None:
            raise RuntimeError("adaln_step_selector needs the resident AdaLN tables: allocate_adaln_tables first")

        audio_rows = ttnn.to_layout(self.audio_proj_in(audio_1BAC), ttnn.ROW_MAJOR_LAYOUT)
        video_rows = ttnn.to_layout(self.proj_in(video_1BVC), ttnn.ROW_MAJOR_LAYOUT)
        total_rows = self._static_prefix_rows + audio_rows.shape[2] + video_rows.shape[2]
        self._ensure_source_table(total_rows, audio_rows.shape[3], audio_rows.dtype)
        if self._pending_prefix is not None:
            for segment, at in self._pending_prefix:
                self._write_source_rows(segment, at)
                ttnn.deallocate(segment)
            self._pending_prefix = None
        row = self._write_source_rows(audio_rows, self._static_prefix_rows)
        self._write_source_rows(video_rows, row)
        ttnn.deallocate(audio_rows)
        ttnn.deallocate(video_rows)

        # `ttnn.embedding` takes the `[1, 1, rows, C]` table as is; indices never reach past
        # `total_rows`, so rows beyond it (a smaller table layout than an earlier request) are inert.
        hidden = ttnn.embedding(
            _as_indices(assembly_indices),
            self._source_table,
            layout=ttnn.TILE_LAYOUT,
            runtime_rows=self.dynamic_length,
        )
        hidden = ttnn.unsqueeze(hidden, 0)
        if not indices_already_sharded:
            hidden = ttnn.mesh_partition(hidden, 2, cluster_axis=self.sp_mesh_axis)

        temb = self.time_embedding(timestep, endpoint_timestep)
        self._temb_state.update(temb, traced=traced)
        temb = self._temb_state.value

        adaln_idx = _as_indices(adaln_indices)
        if traced:
            # `norm_out` reads it eagerly after the traced block loop, but a replay may overwrite any buffer
            # allocated after its capture, so the traced path keeps one persistent copy per length.
            ts_state = self._timestep_idx_state.setdefault(pad_to, StateTensor())
            ts_state.update(_as_indices(timestep_indices), traced=True)
            timestep_idx = ts_state.value
        else:
            # Eager (every dynamic-length forward): nothing replays, and a per-length copy would pin one
            # buffer per served length.
            timestep_idx = _as_indices(timestep_indices)

        # Identity table of the one-hot gathers, refreshed from the host every forward like the rest of the
        # per-forward state: a trace captured earlier may overwrite long-lived device buffers on replay.
        rows = temb.shape[2] * MODALITY_NUM
        eye_state = self._eye_states.setdefault(rows, StateTensor())
        if self.dynamic_length:
            eye_state.update(onehot_identity(rows, self.mesh_device), traced=traced)
        else:
            eye_state.update(torch.eye(rows), traced=traced, dtype=ttnn.bfloat16, device=self.mesh_device)
        eye = eye_state.value

        carry = H3Carry(
            stack_args=(logical_n, temb, adaln_idx, rope_cos, rope_sin),
            temb=temb,
            stack_kwargs={
                "eye": eye,
                "adaln_tile_map": adaln_tile_map,
                "adaln_expanded_indices": (
                    _as_indices(adaln_expanded_indices) if adaln_expanded_indices is not None else None
                ),
                "adaln_selector": adaln_step_selector,
                **(
                    {}
                    if modulation_row_indices is None
                    else {"modulation_row_indices": _as_indices(modulation_row_indices)}
                ),
            },
            trace_key=(
                pad_to,
                adaln_tile_map is not None,
                adaln_step_selector is not None,
                self._sol_dense_step,
                self._balanced_rows_pins,
                self._sdpa_step_fidelity,
                self._local_routing_key,
            ),
            timestep_idx=timestep_idx,
            video_out_indices=video_out_indices,
            audio_out_indices=audio_out_indices,
        )
        return hidden, carry

    def forward(self, *, traced: bool = False, **inputs) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`prologue`'s inputs to `(video_velocity, audio_velocity)` as [1, 1, V_cap, .] / [1, 1, A_cap, .], target
        rows only. With `traced` the block stack runs as one trace."""
        hidden, carry = self.prologue(traced=traced, **inputs)
        record = attention_minimax_h3.dispatch_record
        if record is not None:
            # The token refiner runs outside the trace and its calls would pass for the blocks' on a replay.
            record.clear()
        hidden = self.block_stack(
            hidden, *carry.stack_args, **carry.stack_kwargs, traced=traced, tracer_trace_key=carry.trace_key
        )
        if record is not None:
            self._report_dispatch(carry.trace_key, traced)
        return self.epilogue(hidden, carry)

    def epilogue(self, hidden: ttnn.Tensor, carry: H3Carry, /) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The blocks' output to `forward`'s result."""
        hidden = self.norm_out(hidden, carry.temb, carry.timestep_idx)
        ag_kwargs = {"num_workers_per_link": _DYNAMIC_AG_WORKERS_PER_LINK} if self.dynamic_length else {}
        if self.tp_factor > 1:
            hidden = self.ccl_manager.all_gather(
                hidden, dim=3, mesh_axis=self.tp_mesh_axis, use_hyperparams=False, **ag_kwargs
            )

        proj_out, audio_proj_out = self._output_projections or (self.proj_out, self.audio_proj_out)
        video_all = proj_out(hidden, matmul_config=self._head_configs.get("video"))
        audio_all = audio_proj_out(hidden, matmul_config=self._head_configs.get("audio"))
        if self.sp_factor > 1:
            video_all = self.ccl_manager.all_gather(
                video_all, dim=2, mesh_axis=self.sp_mesh_axis, use_hyperparams=False, **ag_kwargs
            )
            audio_all = self.ccl_manager.all_gather(
                audio_all, dim=2, mesh_axis=self.sp_mesh_axis, use_hyperparams=False, **ag_kwargs
            )

        def select(all_rows: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
            table = ttnn.reshape(all_rows, (all_rows.shape[2], all_rows.shape[3]))
            # runtime_rows keeps the gather's and the TILE table's untilize's programs free of the request's length.
            gathered = ttnn.embedding(
                _as_indices(indices), table, layout=ttnn.TILE_LAYOUT, runtime_rows=self.dynamic_length
            )
            return ttnn.unsqueeze(gathered, 0)

        return select(video_all, carry.video_out_indices), select(audio_all, carry.audio_out_indices)

    def _temb(self, timestep: ttnn.Tensor, endpoint_timestep: ttnn.Tensor | None) -> ttnn.Tensor:
        # One temb for main's callers and ours: `time_embedding` also takes the ComfyUI curve embedding.
        return self.time_embedding(timestep, endpoint_timestep)

    def prepare_modulation(self, timesteps: ttnn.Tensor, endpoint_timesteps: ttnn.Tensor | None = None) -> None:
        """Project every block's adaLN tables for a whole denoise at once (see the block's `prepare_modulation`).

        timesteps / endpoint_timesteps: [1, 1, rows, width] float32, replicated: the `timestep` (and
        `endpoint_timestep`) forward inputs of every step stacked, plus any padding rows. A forward then passes
        the row numbers of its step as `modulation_row_indices`. Release with `release_modulation`.
        """
        # temb a tile row at a time: the fp32 time-embedder linears are configured for a step's few rows (at 256 rows
        # their buffers overflow L1), and a step's own shape keeps each row's temb that of the step's forward.
        tile = ttnn.TILE_SIZE
        chunks = []
        for r in range(0, timesteps.shape[2], tile):
            end = min(r + tile, timesteps.shape[2])
            ts = ttnn.slice(timesteps, [0, 0, r, 0], [1, 1, end, timesteps.shape[3]])
            ep = (
                None
                if endpoint_timesteps is None
                else ttnn.slice(endpoint_timesteps, [0, 0, r, 0], [1, 1, end, endpoint_timesteps.shape[3]])
            )
            chunks.append(self._temb(ts, ep))
        temb = ttnn.concat(chunks, dim=2) if len(chunks) > 1 else chunks[0]
        try:
            for block in self.transformer_blocks:
                block.prepare_modulation(temb)
        except BaseException:
            self.release_modulation()
            raise
        finally:
            ttnn.deallocate(temb)

    def release_modulation(self) -> None:
        for block in self.transformer_blocks:
            block.release_modulation()

    @traced_function(device=lambda self: self.mesh_device, clone_prep_inputs=False, prep_run=False)
    def block_stack(
        self,
        hidden: ttnn.Tensor,
        logical_n: ttnn.Tensor,
        temb: ttnn.Tensor,
        adaln_indices: ttnn.Tensor,
        rope_cos: ttnn.Tensor,
        rope_sin: ttnn.Tensor,
        eye: ttnn.Tensor | None = None,
        adaln_tile_map: ttnn.Tensor | None = None,
        adaln_expanded_indices: ttnn.Tensor | None = None,
        adaln_selector: ttnn.Tensor | None = None,
        modulation_row_indices: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """Every block: what `forward` captures as one trace."""
        return self._block_range(
            0,
            self.num_blocks,
            hidden,
            logical_n,
            temb,
            adaln_indices,
            rope_cos,
            rope_sin,
            eye,
            adaln_tile_map,
            adaln_expanded_indices,
            adaln_selector,
            modulation_row_indices,
        )

    @property
    def num_blocks(self) -> int:
        return len(self.transformer_blocks)

    def run_blocks(
        self, hidden: ttnn.Tensor, carry: H3Carry, /, *, start: int, end: int
    ) -> tuple[ttnn.Tensor, H3Carry]:
        """Blocks `[start, end)`, untraced: with `prologue` and `epilogue`, `dbcache_runner.CachedTransformer`."""
        hidden = self._block_range(start, end, hidden, *carry.stack_args, **carry.stack_kwargs)
        if end < self.num_blocks:
            # A block's output may sit in a CCL ping-pong buffer that the later blocks write again.
            hidden = ttnn.clone(hidden)
        return hidden, carry

    def _block_range(
        self,
        start: int,
        end: int,
        hidden: ttnn.Tensor,
        logical_n: ttnn.Tensor,
        temb: ttnn.Tensor,
        adaln_indices: ttnn.Tensor,
        rope_cos: ttnn.Tensor,
        rope_sin: ttnn.Tensor,
        eye: ttnn.Tensor | None,
        adaln_tile_map: ttnn.Tensor | None,
        adaln_expanded_indices: ttnn.Tensor | None,
        adaln_selector: ttnn.Tensor | None,
        modulation_row_indices: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        onehot = self.transformer_blocks[0].onehot_table(adaln_indices, temb.shape[2], eye)
        tilerow = self.transformer_blocks[0].tilerow_tables(adaln_tile_map, adaln_expanded_indices, temb.shape[2], eye)
        for index in range(start, end):
            block = self.transformer_blocks[index]
            modulation_tables = (
                None
                if adaln_selector is None
                else block.select_modulation_tables(adaln_selector, self._adaln_tables[index])
            )
            hidden = block(
                hidden,
                logical_n,
                temb=temb if modulation_row_indices is None else None,
                adaln_indices=adaln_indices,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                onehot=onehot,
                tilerow=tilerow,
                modulation_tables=modulation_tables,
                modulation_row_indices=modulation_row_indices,
            )
        ttnn.deallocate(onehot)
        if tilerow is not None:
            ttnn.deallocate(tilerow[1])
        return hidden

    def time_embedding(self, timestep: ttnn.Tensor, endpoint_timestep: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """`temb` for `forward`'s `timestep` / `endpoint_timestep` inputs: `[1, 1, num_slots, time_embed_dim]`."""
        if self.temb_from_host:
            # HyperFlow Flash: the pipeline embeds both times on host, so `timestep` is the whole temb.
            return timestep
        if self.adaln_curve:
            # Pruned ComfyUI weights: `timestep` already carries the curve embedding.
            temb = timestep
        else:
            temb = self.time_embedder(self.time_proj(timestep))
        if self.two_time is not None:
            if endpoint_timestep is None:
                raise ValueError("two-time conditioning is set, so every forward needs endpoint_timestep")
            endpoint = self.two_time.embedder(self.time_proj(endpoint_timestep))
            temb = ttnn.add(temb, ttnn.multiply(ttnn.subtract(endpoint, temb), self.two_time.gate))
        return temb

    @property
    def adaln_tables_allocated(self) -> bool:
        return self._adaln_tables is not None

    def allocate_adaln_tables(self, capacity: int) -> None:
        """Allocate the resident AdaLN schedule tables, `[capacity, hidden_local]` per block and parameter.

        Call only while no trace is live on the device: a live trace's replay may overwrite buffers allocated
        after its capture (#59645). The tables are never reallocated; `write_adaln_tables` fills them in place.
        """
        if self._adaln_tables is not None:
            raise RuntimeError("the AdaLN tables are already allocated; rewrite them with write_adaln_tables")
        self._adaln_tables = [
            [
                ttnn.zeros(
                    (capacity, block.hidden_local),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                )
                for _ in range(NUM_MODULATION_PARAMS)
            ]
            for block in self.transformer_blocks
        ]

    def write_adaln_tables(
        self, writes: list[tuple[ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor, ttnn.Tensor]]
    ) -> None:
        """Write one schedule's rows into the resident tables in place; the rows `keep` names stay, the rest are zero.

        `writes` are `(timestep, endpoint_timestep, placement, keep)`, `AdalnRowPlan.write_inputs` on device:
        `forward`'s inputs for a tile row of slots, the one-hot that puts their table rows at their place, and the
        0/1 diagonal of the resident rows to keep. The rows are the block's own `_modulation_tables` of those
        slots' `temb`, so they match the on-device path. Runs eagerly, outside any trace; nothing it allocates
        outlives the call, and every op has the same shapes for any schedule (one-hot matmuls and adds of
        disjoint rows, both exact), so no new program is compiled while a trace may be live.
        """
        if self._adaln_tables is None:
            raise RuntimeError("allocate_adaln_tables must run before write_adaln_tables")
        if not writes:
            raise ValueError("write_adaln_tables needs at least one write")
        for timestep, endpoint, placement, keep in writes:
            temb = self.time_embedding(timestep, endpoint)
            for block, resident in zip(self.transformer_blocks, self._adaln_tables):
                for param, table in enumerate(block._modulation_tables(block._compute_adaln_projection(temb))):
                    placed = block._gather_rows(table, placement)
                    ttnn.deallocate(table)
                    kept = block._gather_rows(resident[param], keep)
                    total = ttnn.add(kept, placed)
                    ttnn.deallocate(kept)
                    ttnn.deallocate(placed)
                    ttnn.copy(total, resident[param])
                    ttnn.deallocate(total)
            ttnn.deallocate(temb)

    def set_sol_request(
        self,
        request: tuple[int, int, int] | None,
        *,
        tau: float = 1.0,
        dense_layers: int = 0,
        pooled: bool = True,
        dense_blocks: tuple[int, ...] = (),
    ) -> None:
        """Run the blocks' ring attention through Sol-Attn for this request shape, or (None) dense again.

        The first `dense_layers` blocks and the blocks `dense_blocks` indexes stay dense. See
        `MiniMaxH3Attention.set_sol_request`. A new packed length or sink moves the shared route constants in place,
        so captured `block_stack` traces stay valid; the caller releases them only when tau, `dense_layers`,
        `dense_blocks` or `pooled` changes.
        """
        if dense_blocks and max(dense_blocks) >= len(self.transformer_blocks):
            raise ValueError(f"dense blocks {dense_blocks}: this transformer runs {len(self.transformer_blocks)}")
        constants = None if request is None else self._sol_route_constants(request)
        for index, block in enumerate(self.transformer_blocks):
            dense = index < dense_layers or index in dense_blocks
            block.attn.set_sol_request(None if dense else request, tau=tau, constants=constants, pooled=pooled)

    def _sol_route_constants(self, request: tuple[int, int, int]) -> SolRouteConstants | None:
        """The route constants every block shares for this padded length, set to the request."""
        if not self.transformer_blocks[0].attn.use_ring or self.dynamic_length:
            return None
        rows, logical_n, sink_tokens = request
        sequence_parallel = self.parallel_config.sequence_parallel
        geo = SolGeometry(shards=sequence_parallel.factor, rows=rows, logical_n=logical_n)
        if rows not in self._sol_constants:
            self._sol_constants[rows] = SolRouteConstants(self.mesh_device, sequence_parallel.mesh_axis, geo)
        self._sol_constants[rows].set(geo, sink_tokens)
        return self._sol_constants[rows]

    def set_sol_dense_step(self, dense: bool) -> None:
        """Run the next forwards dense (True) or through the Sol-Attn request (False), leaving the request armed.

        The flag is part of `block_stack`'s trace key, so a bucket holds one dense trace and one Sol trace.
        """
        self._sol_dense_step = dense
        for block in self.transformer_blocks:
            block.attn._sol["dense_step"] = dense

    def set_sdpa_matmul_fidelity(self, fidelity: ttnn.MathFidelity | None) -> None:
        """Run the next forwards' ring joint SDPA multiplies at `fidelity`; None is each block's built value. It is
        part of `block_stack`'s trace key, as the dense flag is."""
        self._sdpa_step_fidelity = fidelity
        for block in self.transformer_blocks:
            block.attn.set_sdpa_matmul_fidelity(fidelity)

    def set_balanced_rows_pins(self, on: bool) -> None:
        """Run the next forwards with the pins of `agmm_balanced_rows` (True, as built) or, at those rows too, with the
        swept table (False), whose floor is then read at those rows alone: any other `agmm_table_floor_rows` row loses
        it. The flag is part of `block_stack`'s trace key: a bucket holds a trace of each."""
        self._balanced_rows_pins = on
        for block in self.transformer_blocks:
            block.balanced_rows_pins = block.attn.balanced_rows_pins = on
            block.agmm_table_floor_rows = block.attn.agmm_table_floor_rows = self._floor_rows[on]
            block.attn.fewest_rounds_chunks = False

    def set_sound_column_rows(self, rows: int) -> None:
        """Run the next forwards, until `set_balanced_rows_pins`, with block sizes for `rows` a device: the lengths of a
        clip whose sound has its own column are on no swept list, where the default sizes cost up to a fifth."""
        for block in self.transformer_blocks:
            block.agmm_table_floor_rows = block.attn.agmm_table_floor_rows = frozenset([rows])
            block.attn.fewest_rounds_chunks = True

    def release_traces(self) -> None:
        """Release every captured `block_stack` trace, across all `tracer_trace_key` buckets."""
        block_stack = type(self).block_stack
        tracers = [block_stack._tracers.get(self), *block_stack._tracers_keyed.get(self, {}).values()]
        for tracer in tracers:
            if tracer is not None:
                tracer.release_trace()

    def set_local_routing(self, routing: dict | None, key=None) -> None:
        """Bind C2S's late local attention to every block: `routing` holds the sparse op's block mask and block
        counts, `key` names their geometry for the trace key. None is dense."""
        for block in self.transformer_blocks:
            block.attn.local_routing = routing
        self._local_routing_key = key if routing is not None else None

    def _report_dispatch(self, trace_key, traced: bool) -> None:
        """One log line per forward: which spatial self-attention the blocks ran. A trace replay runs the ops its
        capture recorded, so it reports the record of the capture under the same trace key."""
        record = attention_minimax_h3.dispatch_record
        how = "trace replay"
        if record:
            self._dispatch_by_key[trace_key] = dict(Counter(record))
            record.clear()
            how = "trace capture" if traced else "untraced"
        ran = self._dispatch_by_key.get(trace_key, "not recorded (captured before the record was on)")
        logger.info(f"C2S dispatch ({how}, rung {trace_key[0]}): attention calls by op {ran}")

    def set_vsa_prepass(self, prepass: VSAPrepass | None) -> None:
        """Bind one geometry's VSA pre-pass to every block (its constants are shared across layers); None is dense."""
        for block in self.transformer_blocks:
            block.attn.set_vsa_prepass(prepass)
