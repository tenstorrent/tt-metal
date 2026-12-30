# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import load_file

import ttnn

from ....layers.embeddings import TimestepEmbedding, Timesteps
from ....layers.linear import ColParallelLinear, Linear, prepare_chunked_linear_output
from ....layers.module import Module, ModuleList
from ....layers.normalization import DistributedLayerNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils import cache, tensor
from ....utils.substate import rename_substate
from .matmul_configs_flux3_klein import register_split_matmul_configs
from .transformer_block_flux3_klein import HIDDEN, Flux3KleinTransformerBlock

TOKEN_MODES = ("image", "image_cond", "text")
IN_CHANNELS = {"image": 128, "image_cond": 128, "text": 20480}
PAD_MODE_ID = 3
EARLY_DEPTH = 5
SINGLE_DEPTH = 28
TILE = 32
MAX_SAMPLES = 2
BUCKETED_MODES = ("image_cond", "text")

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
MOD_TIMESTEP_ROWS = 3
TIMESTEP_ROW_BY_MODE_ID = (0, 1, 1, 2)

STATE_PREFIXES = (
    ("emb_in.image", "emb_in_image"),
    ("emb_in.image_cond", "emb_in_image_cond"),
    ("time_in", "modulation.time_in"),
    ("ref_time_in", "modulation.ref_time_in"),
    ("early_stream_modulations", "modulation.early_stream_modulations"),
    ("single_stream_modulations", "modulation.single_stream_modulations"),
    ("final_layer.image.adaLN_modulation", "modulation.final_layer.image.adaLN_modulation"),
    ("content_mode_blocks.image_cond", "early.image_cond"),
    ("content_mode_blocks.image", "early.image"),
    ("txt_mode_blocks", "early.text"),
    ("final_layer.image.linear", "proj_out"),
)


class Flux3KleinTransformer(Module):
    """forward runs three pieces, which DBCache calls separately.

    prologue embeds the inputs, makes the timestep modulation, runs the per-mode blocks and joins the modes. run_blocks
    runs the single blocks. epilogue applies the output norm and projection.
    """

    def __init__(
        self,
        *,
        embeds_next_timestep: bool,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        fuse_qkv_mlp_in: bool = False,
    ) -> None:
        super().__init__()
        tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.embeds_next_timestep = embeds_next_timestep
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.num_blocks = SINGLE_DEPTH
        # this layout's rows in utils/matmul's process-wide tables; registering the same rows again changes nothing
        register_split_matmul_configs(self.sp_factor, parallel_config.tensor_parallel.factor)
        self._device = device
        self._ccl_manager = ccl_manager
        self._parallel_config = parallel_config
        self._tp_axis = tp_axis
        self._sp_axis = parallel_config.sequence_parallel.mesh_axis

        for name, mode in (("txt_in", "text"), ("emb_in_image", "image"), ("emb_in_image_cond", "image_cond")):
            linear = ColParallelLinear(
                IN_CHANNELS[mode], HIDDEN, bias=False, mesh_device=device, mesh_axis=tp_axis, ccl_manager=ccl_manager
            )
            setattr(self, name, linear)

        # The timestep modulation: one ColParallelLinear makes every stage's (shift, scale, gate) chunks at once.
        # `modulation` and `early` only group submodules, so their weights load as modulation.* and early.<mode>.*.
        self.time_proj = Timesteps(
            num_channels=TIME_CHANNELS, cos_first=True, max_period=10000, dtype=ttnn.float32, mesh_device=device
        )
        self.modulation = ModuleList()
        for name in ("time_in", "ref_time_in") if embeds_next_timestep else ("time_in",):
            embedding = TimestepEmbedding(
                TIME_CHANNELS, HIDDEN, act_fn="silu", dtype=ttnn.float32, bias=False, mesh_device=device
            )
            setattr(self.modulation, name, embedding)
        self.modulation.lin = ColParallelLinear(
            HIDDEN,
            MOD_CHUNKS * HIDDEN,
            bias=True,
            mesh_device=device,
            mesh_axis=tp_axis,
            ccl_manager=ccl_manager,
            chunks=MOD_CHUNKS,
        )
        self._row_mask = None
        self.register_eviction_hook(self._release_row_mask)

        def blocks(depth: int) -> ModuleList:
            return ModuleList(
                Flux3KleinTransformerBlock(
                    device=device,
                    ccl_manager=ccl_manager,
                    parallel_config=parallel_config,
                    is_fsdp=is_fsdp,
                    fuse_qkv_mlp_in=fuse_qkv_mlp_in,
                )
                for _ in range(depth)
            )

        # The per-mode blocks that run before the modes are joined, then the single blocks over all rows.
        self.early = ModuleList()
        for mode in TOKEN_MODES:
            setattr(self.early, mode, blocks(EARLY_DEPTH))
        self.single_blocks = blocks(SINGLE_DEPTH)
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
                {stage: self._logical_n_tensor(0, on_host=False) for stage in (*BUCKETED_MODES, "single")}
                for _ in range(MAX_SAMPLES)
            ]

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
        t_next_embed: ttnn.Tensor | None,
        state: Flux3KleinTransformerState,
    ) -> tuple[ttnn.Tensor, Flux3KleinCarry]:
        layout = state.layout
        # the step's per-row (shift, scale + 1, gate) for each mode's blocks and the single blocks
        table, final_shift, final_scale_plus_one = self._modulation_table(t_embed, t_next_embed)
        early_mod = {
            m: tuple(gather_rows(table, idx) for idx in state.mode_modulation_indices[m]) for m in layout.modes
        }
        single_mod = tuple(gather_rows(table, idx) for idx in state.single_modulation_indices)

        x = {"image": self.emb_in_image(image_tokens, parallel_config=self._parallel_config), "text": text_embedded}
        if image_cond_embedded is not None:
            x["image_cond"] = image_cond_embedded
        for mode in layout.modes:
            logical_length = state.mode_logical_n.get(mode, layout.attended(mode))
            x[mode] = self._run_early(
                mode, x[mode], rope=state.mode_rope[mode], mod=early_mod[mode], logical_length=logical_length
            )

        parts = [x[m] for m in layout.modes]
        local = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=1)
        h = gather_rows_over_sp(local, state.assembly, ccl_manager=self._ccl_manager, sp_axis=self._sp_axis)
        for part in parts:
            ttnn.deallocate(part)

        carry = Flux3KleinCarry(
            state.single_rope, single_mod, state.single_logical_n, final_shift, final_scale_plus_one, state.image_out
        )
        return h, carry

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

    def _modulation_table(
        self, t_embed: ttnn.Tensor, t_next_embed: ttnn.Tensor | None
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """The step's [MOD_CHUNKS * MOD_TIMESTEP_ROWS, hidden] modulation table, its rows the step's timestep (image
        rows), timestep 0 (reference and text rows) and a zero row (padding), and the output layer's shift and
        scale + 1."""
        if self._row_mask is None:
            mask = torch.tensor([[1.0], [1.0], [0.0]]).expand(MOD_TIMESTEP_ROWS, HIDDEN).contiguous()
            self._row_mask = tensor.from_torch(
                mask[None], device=self._device, dtype=ttnn.float32, mesh_axes=[None, None, None]
            )
        vec = None
        for name, t in (("time_in", t_embed), ("ref_time_in", t_next_embed))[: 1 + self.embeds_next_timestep]:
            # the sinusoid is rounded to bf16, as the reference's
            sinusoid = ttnn.typecast(ttnn.typecast(self.time_proj(t), ttnn.bfloat16), ttnn.float32)
            embedded = getattr(self.modulation, name)(sinusoid)
            vec = embedded if vec is None else ttnn.add(vec, embedded)
        vec = ttnn.reshape(vec, (1, vec.shape[-2], HIDDEN))
        act = ttnn.typecast(ttnn.multiply(ttnn.silu(vec), self._row_mask), ttnn.bfloat16)
        chunks = self.modulation.lin(act, parallel_config=self._parallel_config, dtype=ttnn.bfloat16)

        table = ttnn.concat([ttnn.to_layout(c, ttnn.ROW_MAJOR_LAYOUT) for c in chunks], dim=1)
        table = ttnn.reshape(table, (MOD_CHUNKS * MOD_TIMESTEP_ROWS, table.shape[-1]))
        final = []
        for chunk in (chunks[MOD_FINAL_SHIFT_CHUNK], chunks[MOD_FINAL_SCALE_CHUNK]):
            c4 = ttnn.unsqueeze_to_4D(chunk)
            final.append(ttnn.reshape(ttnn.slice(c4, [0, 0, 0, 0], [1, 1, 1, c4.shape[-1]]), (1, 1, c4.shape[-1])))
        return table, *final

    def _run_early(self, mode: str, x: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        blocks = getattr(self.early, mode)
        for block in blocks:
            x = block(x, **kwargs)
        # the fused proj_out returns its persistent reduce-scatter buffer: the modes' outputs are deallocated after the
        # join, so they hand back a copy; an unfused proj_out's output is returned as is
        return ttnn.clone(x) if blocks[-1].fuses_proj_out else x

    def _release_row_mask(self) -> None:
        if self._row_mask is not None:
            ttnn.deallocate(self._row_mask)
            self._row_mask = None

    def embed_text(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        return self.txt_in(tokens, parallel_config=self._parallel_config)

    def embed_image_cond(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        return self.emb_in_image_cond(tokens, parallel_config=self._parallel_config)

    def prepare_state(
        self, layout: Flux3KleinSequenceLayout, ids: dict[str, torch.Tensor], *, sample: int = 0
    ) -> Flux3KleinTransformerState:
        """``sample`` picks the logical_n buffers. Samples of one request that run interleaved need different ones."""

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
        image_length = layout.lengths["image"]
        image_out = torch.tensor(
            list(range(image_length)) + [0] * (layout.padded["image"] - image_length), dtype=torch.int64
        )
        return Flux3KleinTransformerState(
            layout=layout,
            mode_rope={m: rope(ids[m], layout.padded[m]) for m in modes},
            mode_modulation_indices={
                m: tuple(indices(i) for i in modulation_indices(layout.mode_ids(m), "early")) for m in modes
            },
            single_rope=rope(single_ids, layout.total_padded),
            single_modulation_indices=tuple(indices(i) for i in modulation_indices(layout.mode_ids(), "single")),
            assembly=indices(layout.single_stage_gather_indices()),
            image_out=indices(image_out),
            mode_logical_n={
                m: self._write_logical_n(sample, m, layout.attended(m)) for m in modes if m in BUCKETED_MODES
            },
            single_logical_n=self._write_logical_n(sample, "single", layout.attended()),
        )

    def write_logical_n(self, state: Flux3KleinTransformerState, *, sample: int) -> None:
        """Write ``state``'s attended lengths into the logical_n buffers it refers to. A transformer state reused across
        requests keeps the buffers, not their values: another request with other lengths may have written them since."""
        layout = state.layout
        for mode in state.mode_logical_n:
            self._write_logical_n(sample, mode, layout.attended(mode))
        self._write_logical_n(sample, "single", layout.attended())

    def _write_logical_n(self, sample: int, stage: str, n: int) -> ttnn.Tensor | int:
        if self._logical_n is None:
            return n
        buffer = self._logical_n[sample][stage]
        ttnn.copy_host_to_device_tensor(self._logical_n_tensor(n, on_host=True), buffer)
        return buffer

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

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for src, dst in STATE_PREFIXES:
            rename_substate(state, src, dst)
        for embedder in ("time_in", "ref_time_in") if self.embeds_next_timestep else ("time_in",):
            for src, dst in (("in_layer", "linear_1"), ("out_layer", "linear_2")):
                state[f"modulation.{embedder}.{dst}.weight"] = state.pop(f"modulation.{embedder}.{src}.weight")
        state["modulation.lin.weight"] = torch.cat(
            [state.pop(f"modulation.{prefix}.weight") for prefix, _ in MOD_SOURCES], dim=0
        )
        state["modulation.lin.bias"] = torch.cat(
            [torch.full([HIDDEN], 1.0 if i in MOD_SCALE_CHUNKS else 0.0) for i in range(MOD_CHUNKS)]
        )
        prepare_chunked_linear_output(
            state, prefix="modulation.lin", device_count=self._parallel_config.tensor_parallel.factor, chunks=MOD_CHUNKS
        )


class Flux3KleinCheckpoint:
    def __init__(self, model: str, snapshot: Path) -> None:
        self._model = model
        self._weights = Path(snapshot) / "model.safetensors"

    def build(self, *, ccl_manager: CCLManager, parallel_config: DiTParallelConfig) -> Flux3KleinTransformer:
        device = ccl_manager.mesh_device
        tp_axis = parallel_config.tensor_parallel.mesh_axis
        transformer = Flux3KleinTransformer(
            embeds_next_timestep=self._model == "distilled",
            device=device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            fuse_qkv_mlp_in=ccl_manager.get_topology(tp_axis) == ttnn.Topology.Ring,
        )
        cache.load_model(
            transformer,
            model_name=f"flux3_klein_{self._model}_{cache.checkpoint_id(self._weights)}",
            subfolder=f"transformer_D{EARLY_DEPTH}_S{SINGLE_DEPTH}"
            + ("_flowmap" if transformer.embeds_next_timestep else ""),
            parallel_config=parallel_config,
            mesh_shape=tuple(device.shape),
            mesh_device=device,
            get_torch_state_dict=self._load_state_dict,
        )
        return transformer

    def _load_state_dict(self) -> dict[str, torch.Tensor]:
        state = load_file(str(self._weights))
        return {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}


@dataclass
class Flux3KleinTransformerState:
    """Device-side per-request constants: RoPE tables, modulation row indices and row gathers."""

    layout: Flux3KleinSequenceLayout
    mode_rope: dict[str, tuple[ttnn.Tensor, ttnn.Tensor]]
    mode_modulation_indices: dict[str, tuple[ttnn.Tensor, ...]]
    single_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    single_modulation_indices: tuple[ttnn.Tensor, ...]
    assembly: ttnn.Tensor
    image_out: ttnn.Tensor
    mode_logical_n: dict[str, int | ttnn.Tensor]
    single_logical_n: int | ttnn.Tensor

    def deallocate(self) -> None:
        for t in (
            *(t for pair in self.mode_rope.values() for t in pair),
            *(t for idx in self.mode_modulation_indices.values() for t in idx),
            *self.single_rope,
            *self.single_modulation_indices,
            self.assembly,
            self.image_out,
        ):
            ttnn.deallocate(t)


class Flux3KleinCarry(NamedTuple):
    """What the single blocks and the output layer need besides the hidden state."""

    rope: tuple[ttnn.Tensor, ttnn.Tensor]
    mod: tuple[ttnn.Tensor, ...]
    logical_n: int | ttnn.Tensor
    final_shift: ttnn.Tensor
    final_scale_plus_one: ttnn.Tensor
    image_out: ttnn.Tensor


@dataclass(frozen=True)
class Flux3KleinSequenceLayout:
    """Row layout of one sample on the SP axis.

    Each mode is a separate SP-sharded tensor of L_m rows rounded up to sp_factor * TILE. The single stage is
    [image | image_cond valid | text | image_cond pad | pad] with all alignment rows at the end, reached with one
    all-gather of the per-device concat [img_d | cond_d | txt_d] and a row gather. Text rows past
    attended_text_length and reference rows past attended_reference_length (a reference bucket's padding) are masked as
    attention keys: every masked row sits after every attended one.
    """

    sp_factor: int
    lengths: dict[str, int]
    attended_text_length: int
    attended_reference_length: int | None = None
    padded: dict[str, int] = field(init=False)
    local_rows: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        if self.attended_reference_length is None:
            object.__setattr__(self, "attended_reference_length", self.lengths["image_cond"])
        assert 0 <= self.attended_reference_length <= self.lengths["image_cond"]
        padded = {m: ttnn.core.roundup(self.lengths[m], self.sp_factor * TILE) for m in TOKEN_MODES}
        object.__setattr__(self, "padded", padded)
        object.__setattr__(self, "local_rows", {m: padded[m] // self.sp_factor for m in TOKEN_MODES})

    @property
    def modes(self) -> tuple[str, ...]:
        return tuple(m for m in TOKEN_MODES if self.lengths[m] > 0)

    @property
    def total(self) -> int:
        return sum(self.lengths.values())

    @property
    def total_padded(self) -> int:
        return sum(self.local_rows.values()) * self.sp_factor

    def attended(self, mode: str | None = None) -> int:
        masked = {
            "text": self.lengths["text"] - self.attended_text_length,
            "image_cond": self.lengths["image_cond"] - self.attended_reference_length,
        }
        if mode is None:
            return self.total - sum(masked.values())
        return self.lengths[mode] - masked.get(mode, 0)

    def single_rows(self) -> list[tuple[str, int]]:
        """(mode, row) of each real single-stage row in order: the attended rows first, then the masked ones."""
        rows = [
            (m, i)
            for m in self.modes
            for i in range(self.attended_reference_length if m == "image_cond" else self.lengths[m])
        ]
        return rows + [("image_cond", i) for i in range(self.attended_reference_length, self.lengths["image_cond"])]

    def _source_row(self, mode: str, i: int) -> int:
        device, local = divmod(i, self.local_rows[mode])
        offset = sum(self.local_rows[m] for m in TOKEN_MODES[: TOKEN_MODES.index(mode)])
        return device * sum(self.local_rows.values()) + offset + local

    def single_stage_gather_indices(self) -> torch.Tensor:
        indices = [self._source_row(m, i) for m, i in self.single_rows()]
        if self.total_padded > self.total:
            m = next(m for m in self.modes if self.padded[m] > self.lengths[m])
            indices += [self._source_row(m, self.lengths[m])] * (self.total_padded - self.total)
        return torch.tensor(indices, dtype=torch.int64)

    def mode_ids(self, mode: str | None = None) -> torch.Tensor:
        if mode is None:
            ids = [TOKEN_MODES.index(m) for m, _ in self.single_rows()]
            return torch.tensor(ids + [PAD_MODE_ID] * (self.total_padded - self.total), dtype=torch.int64)
        pad = self.padded[mode] - self.lengths[mode]
        return torch.tensor([TOKEN_MODES.index(mode)] * self.lengths[mode] + [PAD_MODE_ID] * pad, dtype=torch.int64)


def rope_cos_sin(ids: torch.Tensor, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference rope_embed as interleaved cos and sin tables of shape [1, 1, padded, 128].

    Angles are computed in float64 and stored in fp32. Pad rows get the identity rotation.
    """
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
    """Rows of the [MOD_CHUNKS * MOD_TIMESTEP_ROWS, hidden] modulation table holding each row's (shift, scale, gate)."""
    stage_offset = {"early": 0, "single": 9}[stage]
    vec_row = torch.tensor(TIMESTEP_ROW_BY_MODE_ID)[mode_ids]
    out = []
    for param in range(3):
        chunk_of_mode = torch.tensor([stage_offset + 3 * m + param for m in (0, 1, 2, 0)])
        out.append(MOD_TIMESTEP_ROWS * chunk_of_mode[mode_ids] + vec_row)
    return tuple(out)


def timestep_inputs(t_embed: float, t_next_embed: float | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    t = torch.tensor([[t_embed], [0.0], [0.0]], dtype=torch.float32)
    t_ref = torch.tensor([[t_next_embed]], dtype=torch.float32) if t_next_embed is not None else None
    return t, t_ref


def gather_rows(table: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
    out = ttnn.embedding(indices, table, layout=ttnn.TILE_LAYOUT)
    return ttnn.reshape(out, (1, out.shape[-2], out.shape[-1]))


def gather_rows_over_sp(x: ttnn.Tensor, indices: ttnn.Tensor, *, ccl_manager: CCLManager, sp_axis: int) -> ttnn.Tensor:
    gathered = ccl_manager.all_gather(x, dim=1, mesh_axis=sp_axis, use_hyperparams=False, use_persistent_buffer=True)
    return gather_rows(ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT), indices)
