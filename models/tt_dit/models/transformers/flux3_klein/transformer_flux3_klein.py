# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

import ttnn

from ....layers.embeddings import TimestepEmbedding, Timesteps
from ....layers.linear import ColParallelLinear, Linear, prepare_chunked_linear_output
from ....layers.module import Module, ModuleList
from ....layers.normalization import DistributedLayerNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor
from ....utils.matmul import (
    FusedMMRSConfig,
    _compute_heuristic_blocking,
    _same_m_per_core_match,
    grid_12_9_configs,
    register_fused_mmrs_configs,
    register_matmul_configs,
    register_shape_configs,
)
from ....utils.substate import rename_substate
from .transformer_block_flux3_klein import (
    HIDDEN,
    PAIR_PROJ_OUT_MMRS_CONFIGS,
    PRECISION_MODES,
    Flux3KleinTransformerBlock,
)

MODES = ("image", "image_cond", "text")
IN_CHANNELS = {"image": 128, "image_cond": 128, "text": 20480}
PAD_MODE_ID = 3
EARLY_DEPTH = 5
SINGLE_DEPTH = 28
TILE = 32
MAX_SAMPLES = 2
VARIABLE_MODES = ("image_cond", "text")
# Precision "reduced": (fraction of the denoise steps from which on, the blocks' reduced-precision slots). The early
# steps, which set the composition, keep the defaults: MLP-in at LoFi from the first step moves the 2048 image by
# ~10 dB, from a quarter of the steps by little.
REDUCED_PRECISION_SCHEDULE = (
    (0.25, frozenset({"mlp", "sdpa_inputs"})),
    (0.4375, frozenset({"mlp", "sdpa_inputs", "sdpa", "qkv", "out"})),
)

ROPE_THETA = 10000
ROPE_AXES_DIM = (32, 32, 32, 32)

TIME_CHANNELS = 256
MOD_SOURCES = (
    ("early_stream_modulations.image.lin", 3),
    ("early_stream_modulations.image_cond.lin", 3),
    ("early_stream_modulations.txt.lin", 3),
    ("single_stream_modulations.image.lin", 3),
    ("single_stream_modulations.image_cond.lin", 3),
    ("single_stream_modulations.txt.lin", 3),
    ("final_layer.image.adaLN_modulation.1", 2),
)
# Each source's chunks are (shift, scale) or (shift, scale, gate), concatenated in source order.
MOD_SOURCE_STARTS = tuple(itertools.accumulate((n for _, n in MOD_SOURCES), initial=0))[:-1]
MOD_CHUNKS = sum(n for _, n in MOD_SOURCES)
MOD_SCALE_CHUNKS = tuple(start + 1 for start in MOD_SOURCE_STARTS)
MOD_FINAL_SHIFT_CHUNK, MOD_FINAL_SCALE_CHUNK = MOD_SOURCE_STARTS[-1], MOD_SOURCE_STARTS[-1] + 1
MOD_VEC_ROWS = 3
VEC_ROW_OF_MODE_ID = (0, 1, 1, 2)

STATE_PREFIXES = (
    ("emb_in.image", "emb_in_image"),
    ("emb_in.image_cond", "emb_in_image_cond"),
    ("time_in", "modulation.time_in"),
    ("ref_time_in", "modulation.ref_time_in"),
    ("early_stream_modulations", "modulation.early_stream_modulations"),
    ("single_stream_modulations", "modulation.single_stream_modulations"),
    ("final_layer.image.adaLN_modulation", "modulation.final_layer.image.adaLN_modulation"),
    ("content_mode_blocks", "early.content_mode_blocks"),
    ("txt_mode_blocks", "early.txt_mode_blocks"),
    ("final_layer.image.linear", "proj_out"),
)


# proj_out at 4096x4096 (rows per device: no text / 1024 / 2048 text bucket): N block 8 = the core's whole 8 N tiles,
# a 1x4 subblock and a 3-block L1 window (the K order is unchanged: bit-identical to 2x2 with the default window)
PROJ_OUT_4096_CONFIG = FusedMMRSConfig(
    compute_with_storage_grid_size=ttnn.CoreCoord(12, 8),
    M_block_size=6,
    K_block_size=8,
    N_block_size=8,
    subblock_h=1,
    subblock_w=4,
    num_buffers_per_channel=None,
    chunk_width_in_mm_blocks=1,
    mm_window_blocks=3,
)
register_fused_mmrs_configs(
    {ttnn.CoreCoord(12, 10): {(m, 3072, 3072): PROJ_OUT_4096_CONFIG for m in (8192, 8320, 8960)}}
)


DP4_MLP_ROWS = (
    2048,
    2304,
    2560,
    3072,
    4096,
    4352,
    4608,
    5120,
    5376,
    5632,
    6144,
    8448,
    8704,
    9216,
    16384,
    16640,
    16896,
    17408,
    17920,
    18432,
    20736,
    20992,
    21504,
)
# SP8 x TP4 MLP shapes (M, 3072, N) whose heuristic blocking overflows L1 on the 12x9 worker grid of a Galaxy. M is the
# single stage's rows per device: (image + reference bucket + text bucket) / 8, e.g. 4608 = 2048 output + a 4 MP
# reference bucket + 4096 text rows, 10368 = 4096 output + a 4 MP reference bucket + 1024 text rows; the blockings
# follow the neighbouring shapes
SP8_MLP_BLOCKINGS = {
    (2560, 3072, 4608): (4, 8, 16, (1, 4)),
    (3072, 3072, 4608): (4, 8, 16, (1, 4)),
    (4224, 3072, 2304): (4, 8, 8, (1, 4)),
    (4224, 3072, 4608): (4, 8, 16, (1, 4)),
    (4352, 3072, 2304): (4, 8, 8, (1, 4)),
    (4352, 3072, 4608): (4, 8, 16, (1, 4)),
    (4608, 3072, 2304): (4, 8, 8, (1, 4)),
    (4608, 3072, 4608): (4, 8, 16, (1, 4)),
    (8192, 3072, 2304): (11, 8, 8, (1, 4)),
    (8192, 3072, 4608): (6, 8, 16, (1, 4)),
    (8448, 3072, 2304): (8, 8, 8, (1, 4)),
    (8448, 3072, 4608): (6, 8, 16, (1, 4)),
    (8704, 3072, 2304): (8, 8, 8, (1, 4)),
    (8704, 3072, 4608): (6, 8, 16, (1, 4)),
    (9216, 3072, 2304): (8, 8, 8, (1, 4)),
    (9216, 3072, 4608): (6, 8, 16, (1, 4)),
    (10368, 3072, 2304): (8, 8, 8, (1, 4)),
    (10368, 3072, 4608): (6, 8, 16, (1, 4)),
    (10496, 3072, 2304): (8, 8, 8, (1, 4)),
    (10496, 3072, 4608): (6, 8, 16, (1, 4)),
    (10752, 3072, 2304): (8, 8, 8, (1, 4)),
    (10752, 3072, 4608): (6, 8, 16, (1, 4)),
}
register_matmul_configs({"12x9": SP8_MLP_BLOCKINGS})
# SP4 x TP2 (DP4 groups, (4, 2) submeshes): M_block 6 at the single-stage row counts of the served sizes, reference and
# text buckets, and at the 4096 / 16384 image rows, where SP8 x TP4 has no entry of the same shape; N 4608 leaves the
# rows 2048 / 2304 on the heuristic. Registered for SP4 x TP2 only (register_layout_shape_configs): DP4's QKV shares
# N 4608 with SP8 x TP4's MLP-in.
DP4_MLP_BLOCKINGS = {
    (m, 3072, n): (6, 8, 16, (1, 4))
    for m in DP4_MLP_ROWS
    for n in (4608, 9216)
    if (n == 9216 or m not in (2048, 2304)) and (m, 3072, n) not in SP8_MLP_BLOCKINGS
}


# Untabled (M, 3072, N) shapes whose heuristic blocking overflows L1 on the 12x9 grid: the 10-reference early stage
# (image_cond alone, 40960 / 8 = 5120 rows at every output size) got 14x8x8, 2048 / 4096 + 2 references 9x8x16 /
# 16x8x16. Block tiles M*K + K*N + M*N: 6x8x16 (272) runs, 14x8x8 (288) clashes. Past 272 the heuristic's
# M_block is cut to the table's 240 (11x8x8, 4x8x16); every shape with an entry or within 272 keeps its blocking.
L1_FIT_BLOCK_TILES = 272
L1_CUT_BLOCK_TILES = 240


def fitting_blocking(m: int, k: int, n: int) -> tuple | None:
    mb, kb, nb, (_, sub_w) = _compute_heuristic_blocking(m, k, n, 12, 9)
    if mb * kb + kb * nb + mb * nb <= L1_FIT_BLOCK_TILES:
        return None
    return (L1_CUT_BLOCK_TILES - kb * nb) // (kb + nb), kb, nb, (1, sub_w)


register_matmul_configs(
    {
        "12x9": {
            (m, 3072, n): blocking
            for m in range(128, 32768 + 1, 128)
            for n in (2304, 4608, 9216)
            if (m, 3072, n) not in grid_12_9_configs
            and _same_m_per_core_match(grid_12_9_configs, m, 3072, n, 12) is None
            and (blocking := fitting_blocking(m, 3072, n)) is not None
        }
    }
)
# SP8 x TP4 only (keyed by TP, so the transformer registers them for that layout): all-gather matmul configs for the
# exact per-device shape, same output as today's config (same K block). QKV (N 2304) and MLP-in (N 4608) at the
# text, reference and image rows of 1024 / 2048 / 4096, mostly 10 of the 12 M cores with N block 8 on QKV, and linear1
# (N 6912) at 13440 rows.
SP8_AGMM_SHAPE_CONFIGS = {
    (128, 3072, 2304, 4): ((12, 9), (1, 8, 8, (1, 2)), 16),
    (512, 3072, 2304, 4): ((10, 9), (2, 8, 8, (2, 1)), 24),
    (640, 3072, 2304, 4): ((12, 8), (2, 8, 9, (2, 1)), 8),
    (2048, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 2)), 24),
    (2176, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 4)), 8),
    (2688, 3072, 2304, 4): ((10, 9), (6, 8, 8, (1, 4)), 8),
    (2688, 3072, 4608, 4): ((12, 9), (7, 8, 16, (1, 4)), 16),
    (3200, 3072, 2304, 4): ((10, 9), (5, 8, 8, (1, 2)), 16),
    (3200, 3072, 4608, 4): ((10, 9), (5, 8, 16, (1, 4)), 24),
    (4224, 3072, 2304, 4): ((10, 9), (7, 8, 8, (1, 4)), 16),
    (4224, 3072, 4608, 4): ((12, 9), (6, 8, 16, (1, 4)), 16),
    (5120, 3072, 2304, 4): ((10, 9), (6, 8, 8, (2, 1)), 16),
    (5760, 3072, 2304, 4): ((10, 9), (6, 8, 8, (1, 4)), 24),
    (5760, 3072, 4608, 4): ((12, 9), (5, 8, 16, (1, 4)), 24),
    (13440, 3072, 6912, 4): ((12, 9), (6, 8, 8, (1, 4)), 24),
}


# SP4 x TP2 only (the keys hold the TP size or the grid, not the layout, so the transformer registers them for DP4
# groups): configs for the exact shape, same output as today's config (same K block). QKV (N 4608) and MLP-in
# (N 9216) at the text, reference and single-stage rows of 1024 / 2048 with 0-10 references and 4096 with 1-4, and
# proj_out's matmul (K 6144).
DP4_AGMM_SHAPE_CONFIGS = {
    (256, 3072, 4608, 2): ((10, 9), (1, 8, 8, (1, 4)), 24),
    (256, 3072, 9216, 2): ((10, 9), (1, 8, 8, (1, 4)), 8),
    (512, 3072, 4608, 2): ((10, 9), (2, 8, 8, (1, 4)), 24),
    (512, 3072, 9216, 2): ((10, 9), (2, 8, 8, (1, 4)), 24),
    (1024, 3072, 4608, 2): ((12, 9), (3, 8, 8, (1, 4)), 24),
    (1024, 3072, 9216, 2): ((11, 9), (3, 8, 8, (1, 2)), 16),
    (1280, 3072, 4608, 2): ((10, 9), (4, 8, 8, (1, 2)), 8),
    (1280, 3072, 9216, 2): ((10, 9), (4, 8, 8, (4, 1)), 24),
    (2048, 3072, 9216, 2): ((11, 9), (6, 8, 16, (1, 4)), 24),
    (3328, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 2)), 24),
    (3328, 3072, 9216, 2): ((11, 9), (5, 8, 16, (1, 4)), 24),
    (4352, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
    (5376, 3072, 9216, 2): ((12, 9), (7, 8, 16, (1, 4)), 8),
    (6400, 3072, 4608, 2): ((10, 9), (5, 8, 16, (1, 4)), 16),
    (6400, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 2)), 8),
    (10240, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 16),
    (11520, 3072, 4608, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
    (11520, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 8),
    (14592, 3072, 4608, 2): ((11, 9), (6, 8, 16, (2, 2)), 24),
    (14592, 3072, 9216, 2): ((12, 9), (6, 8, 16, (1, 4)), 24),
}
DP4_MATMUL_SHAPE_CONFIGS = {
    (2048, 6144, 3072, 12, 10): (4, 8, 8, (4, 1)),
    (3328, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (4096, 6144, 3072, 12, 10): (6, 8, 8, (1, 4)),
    (4352, 6144, 3072, 12, 10): (6, 8, 8, (2, 2)),
    (6400, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (10240, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
    (18688, 6144, 3072, 12, 10): (10, 8, 8, (1, 4)),
}


def register_layout_shape_configs(sp_factor: int, tp_factor: int) -> None:
    if (sp_factor, tp_factor) == (8, 4):
        register_shape_configs(agmm=SP8_AGMM_SHAPE_CONFIGS)
    elif (sp_factor, tp_factor) == (4, 2):
        register_matmul_configs({"12x9": DP4_MLP_BLOCKINGS})
        register_shape_configs(agmm=DP4_AGMM_SHAPE_CONFIGS, matmul=DP4_MATMUL_SHAPE_CONFIGS)


@dataclass(frozen=True)
class Flux3KleinSequenceLayout:
    """Row layout of one sample on the SP axis.

    Each mode is a separate SP-sharded tensor of L_m rows rounded up to sp_factor * TILE. The single stage is
    [image | image_cond valid | text | image_cond pad | pad] with all alignment rows at the end, reached with one
    all-gather of the per-device concat [img_d | cond_d | txt_d] and a row gather. Text rows past text_valid and
    reference rows past cond_valid (a reference bucket's padding) are masked as attention keys: every masked row sits
    after every attended one.
    """

    sp_factor: int
    lengths: dict[str, int]
    text_valid: int
    cond_valid: int | None = None
    padded: dict[str, int] = field(init=False)
    rows: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        if self.cond_valid is None:
            object.__setattr__(self, "cond_valid", self.lengths["image_cond"])
        assert 0 <= self.cond_valid <= self.lengths["image_cond"]
        padded = {m: ttnn.core.roundup(self.lengths[m], self.sp_factor * TILE) for m in MODES}
        object.__setattr__(self, "padded", padded)
        object.__setattr__(self, "rows", {m: padded[m] // self.sp_factor for m in MODES})

    @property
    def modes(self) -> tuple[str, ...]:
        return tuple(m for m in MODES if self.lengths[m] > 0)

    @property
    def total(self) -> int:
        return sum(self.lengths.values())

    @property
    def total_padded(self) -> int:
        return sum(self.rows.values()) * self.sp_factor

    def attended(self, mode: str | None = None) -> int:
        masked = {
            "text": self.lengths["text"] - self.text_valid,
            "image_cond": self.lengths["image_cond"] - self.cond_valid,
        }
        if mode is None:
            return self.total - sum(masked.values())
        return self.lengths[mode] - masked.get(mode, 0)

    def single_rows(self) -> list[tuple[str, int]]:
        """(mode, row) of each real single-stage row in order: the attended rows first, then the masked ones."""
        rows = [(m, i) for m in self.modes for i in range(self.cond_valid if m == "image_cond" else self.lengths[m])]
        return rows + [("image_cond", i) for i in range(self.cond_valid, self.lengths["image_cond"])]

    def _source_row(self, mode: str, i: int) -> int:
        device, local = divmod(i, self.rows[mode])
        offset = sum(self.rows[m] for m in MODES[: MODES.index(mode)])
        return device * sum(self.rows.values()) + offset + local

    def assembly_indices(self) -> torch.Tensor:
        indices = [self._source_row(m, i) for m, i in self.single_rows()]
        if self.total_padded > self.total:
            m = next(m for m in self.modes if self.padded[m] > self.lengths[m])
            indices += [self._source_row(m, self.lengths[m])] * (self.total_padded - self.total)
        return torch.tensor(indices, dtype=torch.int64)

    def image_out_indices(self) -> torch.Tensor:
        length = self.lengths["image"]
        return torch.tensor(list(range(length)) + [0] * (self.padded["image"] - length), dtype=torch.int64)

    def mode_ids(self, mode: str | None = None) -> torch.Tensor:
        if mode is None:
            ids = [MODES.index(m) for m, _ in self.single_rows()]
            return torch.tensor(ids + [PAD_MODE_ID] * (self.total_padded - self.total), dtype=torch.int64)
        pad = self.padded[mode] - self.lengths[mode]
        return torch.tensor([MODES.index(mode)] * self.lengths[mode] + [PAD_MODE_ID] * pad, dtype=torch.int64)


def rope_cos_sin(ids: torch.Tensor, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference rope_embed (float64 angles, fp32 entries) as interleaved cos / sin [1, 1, padded, 128];
    pad rows get the identity rotation."""
    pos = ids.to(torch.float64)
    cos_parts, sin_parts = [], []
    for axis, dim in enumerate(ROPE_AXES_DIM):
        scale = torch.arange(0, dim, 2, dtype=torch.float64) / dim
        angle = torch.einsum("...n,d->...nd", pos[:, axis], 1.0 / (ROPE_THETA**scale))
        cos_parts.append(torch.cos(angle))
        sin_parts.append(torch.sin(angle))
    cos = torch.cat(cos_parts, dim=-1).float().repeat_interleave(2, dim=-1)
    sin = torch.cat(sin_parts, dim=-1).float().repeat_interleave(2, dim=-1)
    pad = padded - ids.shape[0]
    cos = torch.nn.functional.pad(cos, (0, 0, 0, pad), value=1.0)
    sin = torch.nn.functional.pad(sin, (0, 0, 0, pad), value=0.0)
    return cos.reshape(1, 1, padded, -1), sin.reshape(1, 1, padded, -1)


def modulation_indices(mode_ids: torch.Tensor, stage: str) -> tuple[torch.Tensor, ...]:
    """Rows of the [MOD_CHUNKS * MOD_VEC_ROWS, hidden] modulation table holding each row's (shift, scale, gate)."""
    stage_offset = {"early": 0, "single": 9}[stage]
    vec_row = torch.tensor(VEC_ROW_OF_MODE_ID)[mode_ids]
    out = []
    for param in range(3):
        chunk_of_mode = torch.tensor([stage_offset + 3 * m + param for m in (0, 1, 2, 0)])
        out.append(MOD_VEC_ROWS * chunk_of_mode[mode_ids] + vec_row)
    return tuple(out)


def timestep_inputs(t_embed: float, t_ref_embed: float | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    t = torch.tensor([[t_embed], [0.0], [0.0]], dtype=torch.float32)
    t_ref = torch.tensor([[t_ref_embed]], dtype=torch.float32) if t_ref_embed is not None else None
    return t, t_ref


def gather_rows(table: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
    out = ttnn.embedding(indices, table, layout=ttnn.TILE_LAYOUT)
    return ttnn.reshape(out, (1, out.shape[-2], out.shape[-1]))


def gather_rows_over_sp(x: ttnn.Tensor, indices: ttnn.Tensor, *, ccl_manager: CCLManager, sp_axis: int) -> ttnn.Tensor:
    gathered = ccl_manager.all_gather(x, dim=1, mesh_axis=sp_axis, use_hyperparams=False, use_persistent_buffer=True)
    return gather_rows(ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT), indices)


class Flux3KleinModulation(Module):
    def __init__(
        self, *, flow_map: bool, device: ttnn.MeshDevice, ccl_manager: CCLManager, parallel_config: DiTParallelConfig
    ) -> None:
        super().__init__()
        self.device = device
        self.parallel_config = parallel_config
        self.tp_factor = parallel_config.tensor_parallel.factor

        self.time_proj = Timesteps(
            num_channels=TIME_CHANNELS, cos_first=True, max_period=10000, dtype=ttnn.float32, mesh_device=device
        )

        def embedding() -> TimestepEmbedding:
            return TimestepEmbedding(
                TIME_CHANNELS, HIDDEN, act_fn="silu", dtype=ttnn.float32, bias=False, mesh_device=device
            )

        self.time_in = embedding()
        self.ref_time_in = embedding() if flow_map else None
        self.lin = ColParallelLinear(
            HIDDEN,
            MOD_CHUNKS * HIDDEN,
            bias=True,
            mesh_device=device,
            mesh_axis=parallel_config.tensor_parallel.mesh_axis,
            ccl_manager=ccl_manager,
            chunks=MOD_CHUNKS,
        )
        self._row_mask = None
        self.register_eviction_hook(self._release_row_mask)

    def _release_row_mask(self) -> None:
        if self._row_mask is not None:
            ttnn.deallocate(self._row_mask)
            self._row_mask = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for embedder in ("time_in", "ref_time_in") if self.ref_time_in is not None else ("time_in",):
            for src, dst in (("in_layer", "linear_1"), ("out_layer", "linear_2")):
                state[f"{embedder}.{dst}.weight"] = state.pop(f"{embedder}.{src}.weight")
        state["lin.weight"] = torch.cat([state.pop(f"{prefix}.weight") for prefix, _ in MOD_SOURCES], dim=0)
        state["lin.bias"] = torch.cat(
            [torch.full([HIDDEN], 1.0 if i in MOD_SCALE_CHUNKS else 0.0) for i in range(MOD_CHUNKS)]
        )
        prepare_chunked_linear_output(state, prefix="lin", device_count=self.tp_factor, chunks=MOD_CHUNKS)

    def _sinusoid(self, t: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.typecast(ttnn.typecast(self.time_proj(t), ttnn.bfloat16), ttnn.float32)

    def forward(
        self, t_embed: ttnn.Tensor, t_ref_embed: ttnn.Tensor | None
    ) -> tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor]]:
        if self._row_mask is None:
            mask = torch.tensor([[1.0], [1.0], [0.0]]).expand(MOD_VEC_ROWS, HIDDEN).contiguous()
            self._row_mask = tensor.from_torch(
                mask[None], device=self.device, dtype=ttnn.float32, mesh_axes=[None, None, None]
            )
        vec = self.time_in(self._sinusoid(t_embed))
        if self.ref_time_in is not None:
            vec = ttnn.add(vec, self.ref_time_in(self._sinusoid(t_ref_embed)))
        vec = ttnn.reshape(vec, (1, vec.shape[-2], HIDDEN))
        act = ttnn.typecast(ttnn.multiply(ttnn.silu(vec), self._row_mask), ttnn.bfloat16)
        chunks = self.lin(act, parallel_config=self.parallel_config, dtype=ttnn.bfloat16)

        table = ttnn.concat([ttnn.to_layout(c, ttnn.ROW_MAJOR_LAYOUT) for c in chunks], dim=1)
        table = ttnn.reshape(table, (MOD_CHUNKS * MOD_VEC_ROWS, table.shape[-1]))

        def row0(chunk: ttnn.Tensor) -> ttnn.Tensor:
            c4 = ttnn.unsqueeze_to_4D(chunk)
            return ttnn.reshape(ttnn.slice(c4, [0, 0, 0, 0], [1, 1, 1, c4.shape[-1]]), (1, 1, c4.shape[-1]))

        return table, (row0(chunks[MOD_FINAL_SHIFT_CHUNK]), row0(chunks[MOD_FINAL_SCALE_CHUNK]))


class Flux3KleinEarlyStacks(Module):
    """The per-mode blocks that run before the modes are joined."""

    def __init__(
        self,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool,
        linear1: bool,
        precision: str = "exact",
    ) -> None:
        super().__init__()
        # the fused proj_out (TP ring, or a TP pair's fused path) returns its persistent reduce-scatter buffer: the
        # stacks' outputs are deallocated after the join, so they hand back a copy; an unfused proj_out's output is
        # returned as is
        tp = parallel_config.tensor_parallel
        split = (parallel_config.sequence_parallel.factor, tp.factor)
        self._fused_proj_out = (
            ccl_manager.axis_topology(tp.mesh_axis) == ttnn.Topology.Ring or split in PAIR_PROJ_OUT_MMRS_CONFIGS
        )
        for mode in MODES:
            setattr(
                self,
                mode,
                ModuleList(
                    Flux3KleinTransformerBlock(
                        device=device,
                        ccl_manager=ccl_manager,
                        parallel_config=parallel_config,
                        is_fsdp=is_fsdp,
                        linear1=linear1,
                        precision=precision,
                    )
                    for _ in range(EARLY_DEPTH)
                ),
            )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for src, dst in (
            ("content_mode_blocks.image", "image"),
            ("content_mode_blocks.image_cond", "image_cond"),
            ("txt_mode_blocks", "text"),
        ):
            rename_substate(state, src, dst)

    def forward(self, mode: str, x: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        for block in getattr(self, mode):
            x = block(x, **kwargs)
        if self._fused_proj_out:
            x = ttnn.clone(x)
        return x


@dataclass
class Flux3KleinPlan:
    """Device-side per-request constants: RoPE tables, modulation row indices and row gathers."""

    layout: Flux3KleinSequenceLayout
    early_rope: dict[str, tuple[ttnn.Tensor, ttnn.Tensor]]
    early_mod: dict[str, tuple[ttnn.Tensor, ...]]
    single_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    single_mod: tuple[ttnn.Tensor, ...]
    assembly: ttnn.Tensor
    image_out: ttnn.Tensor
    early_logical_n: dict[str, int | ttnn.Tensor]
    single_logical_n: int | ttnn.Tensor
    # Per schedule (a key such as the step count): each step's modulation rows, computed once (Flux3KleinTransformer.
    # modulation_rows) by a caller whose timestep inputs stay the same tensors for the plan's lifetime
    step_modulation: dict[object, list[Flux3KleinModulationRows]] = field(default_factory=dict)

    def deallocate(self) -> None:
        for t in (
            *(t for pair in self.early_rope.values() for t in pair),
            *(t for idx in self.early_mod.values() for t in idx),
            *self.single_rope,
            *self.single_mod,
            self.assembly,
            self.image_out,
        ):
            ttnn.deallocate(t)
        self.deallocate_step_modulation()

    def deallocate_step_modulation(self) -> None:
        for rows in (rows for steps in self.step_modulation.values() for rows in steps):
            rows.deallocate()
        self.step_modulation.clear()


class Flux3KleinModulationRows(NamedTuple):
    """One step's modulation for a plan: each early mode's and the single stage's per-row (shift, scale + 1, gate),
    and the output layer's shift and scale + 1. Depends only on the step's timestep inputs and the plan."""

    early: dict[str, tuple[ttnn.Tensor, ...]]
    single: tuple[ttnn.Tensor, ...]
    final_shift: ttnn.Tensor
    final_scale_plus_one: ttnn.Tensor

    def deallocate(self) -> None:
        early = (t for mod in self.early.values() for t in mod)
        for t in (*early, *self.single, self.final_shift, self.final_scale_plus_one):
            ttnn.deallocate(t)


class Flux3KleinCarry(NamedTuple):
    """What the single blocks and the output layer need besides the hidden state."""

    rope: tuple[ttnn.Tensor, ttnn.Tensor]
    mod: tuple[ttnn.Tensor, ...]
    logical_n: int | ttnn.Tensor
    final_shift: ttnn.Tensor
    final_scale_plus_one: ttnn.Tensor
    image_out: ttnn.Tensor


class Flux3KleinTransformer(Module):
    def __init__(
        self,
        *,
        flow_map: bool,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        linear1: bool = False,
        precision: str = "exact",
    ) -> None:
        """``precision`` is one of PRECISION_MODES (default "exact")."""
        super().__init__()
        if precision not in PRECISION_MODES:
            raise ValueError(f"precision {precision!r} is not one of {PRECISION_MODES}")
        tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.flow_map = flow_map
        self.precision = precision
        self.sp_factor = parallel_config.sequence_parallel.factor
        register_layout_shape_configs(self.sp_factor, parallel_config.tensor_parallel.factor)
        self._device = device
        self._ccl_manager = ccl_manager
        self._parallel_config = parallel_config
        self._tp_axis = tp_axis
        self._sp_axis = parallel_config.sequence_parallel.mesh_axis

        def embedding(mode: str) -> ColParallelLinear:
            return ColParallelLinear(
                IN_CHANNELS[mode], HIDDEN, bias=False, mesh_device=device, mesh_axis=tp_axis, ccl_manager=ccl_manager
            )

        self.txt_in = embedding("text")
        self.emb_in_image = embedding("image")
        self.emb_in_image_cond = embedding("image_cond")
        self.modulation = Flux3KleinModulation(
            flow_map=flow_map, device=device, ccl_manager=ccl_manager, parallel_config=parallel_config
        )
        self.early = Flux3KleinEarlyStacks(
            device=device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=is_fsdp,
            linear1=linear1,
            precision=precision,
        )
        self.single_blocks = ModuleList(
            Flux3KleinTransformerBlock(
                device=device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                is_fsdp=is_fsdp,
                linear1=linear1,
                precision=precision,
            )
            for _ in range(SINGLE_DEPTH)
        )
        self.norm_out = DistributedLayerNorm(
            HIDDEN,
            norm_eps=1e-6,
            norm_elementwise_affine=False,
            bias=False,
            mesh_axis=tp_axis,
            mesh_device=device,
            ccl_manager=ccl_manager,
        )
        self.proj_out = Linear(HIDDEN, IN_CHANNELS["image"], bias=False, mesh_device=device)

        self._logical_n = None
        if self.sp_factor > 1:
            self._logical_n = [
                {stage: self._logical_n_tensor(0, on_host=False) for stage in (*VARIABLE_MODES, "single")}
                for _ in range(MAX_SAMPLES)
            ]

    def set_denoise_step(self, index: int, steps: int) -> None:
        """With precision "reduced", switch every block to REDUCED_PRECISION_SCHEDULE's slots for denoise step `index`
        of `steps`; otherwise nothing changes."""
        if self.precision != "reduced":
            return
        slots = frozenset().union(
            *(stage for fraction, stage in REDUCED_PRECISION_SCHEDULE if index >= math.ceil(fraction * steps))
        )
        for block in itertools.chain(*(getattr(self.early, mode) for mode in MODES), self.single_blocks):
            block.set_reduced_precision(slots)

    def _logical_n_tensor(self, n: int, *, on_host: bool) -> ttnn.Tensor:
        """Ring-SDPA ``logical_n`` as a [1,1,1,1] uint32 ROW_MAJOR replicated tensor."""
        return tensor.from_torch(
            torch.tensor([n], dtype=torch.int64).reshape(1, 1, 1, 1),
            device=self._device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[None, None, None, None],
            on_host=on_host,
        )

    def _write_logical_n(self, sample: int, stage: str, n: int) -> ttnn.Tensor | int:
        if self._logical_n is None:
            return n
        buffer = self._logical_n[sample][stage]
        ttnn.copy_host_to_device_tensor(self._logical_n_tensor(n, on_host=True), buffer)
        return buffer

    def write_logical_n(self, plan: Flux3KleinPlan, *, sample: int) -> None:
        """Write ``plan``'s attended lengths into the logical_n buffers it refers to. A plan reused across requests
        keeps the buffers, not their values: another request with other lengths may have written them since."""
        layout = plan.layout
        for mode in plan.early_logical_n:
            self._write_logical_n(sample, mode, layout.attended(mode))
        self._write_logical_n(sample, "single", layout.attended())

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for src, dst in STATE_PREFIXES:
            rename_substate(state, src, dst)

    def prepare_plan(
        self, layout: Flux3KleinSequenceLayout, ids: dict[str, torch.Tensor], *, sample: int = 0
    ) -> Flux3KleinPlan:
        """``sample`` picks the logical_n buffers: samples of one request that run interleaved need different ones."""

        def rope(mode_ids: torch.Tensor, padded: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
            return tuple(
                tensor.from_torch(
                    t, device=self._device, dtype=ttnn.float32, mesh_axes=[None, None, self._sp_axis, None]
                )
                for t in rope_cos_sin(mode_ids, padded)
            )

        def indices(idx: torch.Tensor) -> ttnn.Tensor:
            return tensor.from_torch(
                idx.to(torch.int32)[None],
                device=self._device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.uint32,
                mesh_axes=[None, self._sp_axis],
            )

        modes = layout.modes
        ids = {m: ids[m][: layout.lengths[m]].float() for m in modes}
        ids = {m: torch.nn.functional.pad(t, (0, 0, 0, layout.lengths[m] - t.shape[0])) for m, t in ids.items()}
        single_ids = torch.stack([ids[m][i] for m, i in layout.single_rows()])
        return Flux3KleinPlan(
            layout=layout,
            early_rope={m: rope(ids[m], layout.padded[m]) for m in modes},
            early_mod={m: tuple(indices(i) for i in modulation_indices(layout.mode_ids(m), "early")) for m in modes},
            single_rope=rope(single_ids, layout.total_padded),
            single_mod=tuple(indices(i) for i in modulation_indices(layout.mode_ids(), "single")),
            assembly=indices(layout.assembly_indices()),
            image_out=indices(layout.image_out_indices()),
            early_logical_n={
                m: self._write_logical_n(sample, m, layout.attended(m)) for m in modes if m in VARIABLE_MODES
            },
            single_logical_n=self._write_logical_n(sample, "single", layout.attended()),
        )

    def embed_text(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        return self.txt_in(tokens, parallel_config=self._parallel_config)

    def embed_image_cond(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        return self.emb_in_image_cond(tokens, parallel_config=self._parallel_config)

    @property
    def num_blocks(self) -> int:
        return len(self.single_blocks)

    def forward(self, **inputs) -> ttnn.Tensor:
        h, carry = self.prologue(**inputs)
        h, _ = self.run_blocks(h, carry, start=0, end=self.num_blocks)
        return self.epilogue(h, carry)

    def prologue(
        self,
        *,
        image_tokens: ttnn.Tensor,
        text_embedded: ttnn.Tensor,
        image_cond_embedded: ttnn.Tensor | None,
        t_embed: ttnn.Tensor,
        t_ref_embed: ttnn.Tensor | None,
        plan: Flux3KleinPlan,
        modulation: Flux3KleinModulationRows | None = None,
    ) -> tuple[ttnn.Tensor, Flux3KleinCarry]:
        """``modulation``: this step's rows from `modulation_rows` (t_embed / t_ref_embed then go unused); None
        computes them here."""
        layout = plan.layout
        if modulation is None:
            modulation = self.modulation_rows(t_embed, t_ref_embed, plan)

        x = {"image": self.emb_in_image(image_tokens, parallel_config=self._parallel_config), "text": text_embedded}
        if image_cond_embedded is not None:
            x["image_cond"] = image_cond_embedded
        for mode in layout.modes:
            mod = modulation.early[mode]
            logical_length = plan.early_logical_n.get(mode, layout.attended(mode))
            x[mode] = self.early(mode, x[mode], rope=plan.early_rope[mode], mod=mod, logical_length=logical_length)

        parts = [x[m] for m in layout.modes]
        local = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=1)
        h = gather_rows_over_sp(local, plan.assembly, ccl_manager=self._ccl_manager, sp_axis=self._sp_axis)
        for part in parts:
            ttnn.deallocate(part)

        return h, Flux3KleinCarry(
            plan.single_rope,
            modulation.single,
            plan.single_logical_n,
            modulation.final_shift,
            modulation.final_scale_plus_one,
            plan.image_out,
        )

    def modulation_rows(
        self, t_embed: ttnn.Tensor, t_ref_embed: ttnn.Tensor | None, plan: Flux3KleinPlan
    ) -> Flux3KleinModulationRows:
        """A step's modulation table gathered into the plan's per-row (shift, scale + 1, gate) for every stage."""
        table, (final_shift, final_scale_plus_one) = self.modulation(t_embed, t_ref_embed)
        return Flux3KleinModulationRows(
            early={mode: tuple(gather_rows(table, idx) for idx in plan.early_mod[mode]) for mode in plan.layout.modes},
            single=tuple(gather_rows(table, idx) for idx in plan.single_mod),
            final_shift=final_shift,
            final_scale_plus_one=final_scale_plus_one,
        )

    def run_blocks(
        self, h: ttnn.Tensor, carry: Flux3KleinCarry, /, *, start: int, end: int
    ) -> tuple[ttnn.Tensor, Flux3KleinCarry]:
        for block in self.single_blocks[start:end]:
            h = block(h, rope=carry.rope, mod=carry.mod, logical_length=carry.logical_n)
        # a block's output is a ping-pong reduce-scatter buffer that later blocks overwrite
        return (h if end == self.num_blocks else ttnn.clone(h)), carry

    def epilogue(self, h: ttnn.Tensor, carry: Flux3KleinCarry, /) -> ttnn.Tensor:
        y = ttnn.squeeze(
            self.norm_out(
                ttnn.unsqueeze(h, 0), dynamic_weight=carry.final_scale_plus_one, dynamic_bias=carry.final_shift
            ),
            0,
        )
        y = self._ccl_manager.all_gather(y, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=False)
        y = self.proj_out(y)
        return gather_rows_over_sp(y, carry.image_out, ccl_manager=self._ccl_manager, sp_axis=self._sp_axis)
