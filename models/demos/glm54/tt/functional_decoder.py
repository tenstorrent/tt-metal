# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 decoder layer and the damp gate on one chip or a mesh: prefill of one user, decode of ``users`` together.

Up to ``index_topk`` (2048) tokens a token attends every token before it. Above that, ``FunctionalIndexer`` selects the best
ones in the layers that have an indexer, and the layers behind them reuse its selection. Decode attends the whole cache with
an additive mask; prefill reads only the selected tokens.

Both passes of a loop layer use one ``FunctionalLayer``. Cycle 1 attends the keys ``[cycle-0 cache | cycle-1 cache]`` in one
softmax: the top-k that cycle 0 used in the first, the last ``loop_swa_window`` positions of the second.

    q      [1, 64, S, 576]   absorbed query (512) | rotated query (64)
    cache  [1, 1, max_seq, 576]   normed latent (512) | rotated key (64), one row per token

On a mesh of D chips the hidden states are the same on every chip, and everything large exists once:

    down projections (q_a, kv_a)   1/D of the output columns per chip, then a gather
    q_b, w_uk, w_uv, o             64/D heads per chip; the outputs of o are partial sums
    MLP and shared expert          1/D of the intermediate width per chip; partial sums
    routed experts                 256/D experts per chip; partial sums
    caches                         1/D of the tokens per chip (``CacheLayout``)

A chip computes the queries of its own heads for all tokens of the step. Then:

    decode    all chips get the queries of all heads and attend their own part of the cache; one sum joins the softmax
    prefill   each chip gets the queries of all heads for 1/D of the chunk and the cache of all chips, and attends the
              picked tokens with ``ttnn.transformer.sparse_sdpa``; a gather brings each head's rows back to its chip
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config
from models.demos.glm53_flash.tt.matmul_configs import decode_linear_config
from models.demos.glm53_flash.tt.mesh import GLMMesh
from models.demos.glm53_flash.tt.moe import TtRouter
from models.demos.glm54.tt.cache_layout import TILE, CacheLayout, prefill_picks
from models.demos.glm54.tt.config import GLM54Config

MASKED = -1e9  # finite, so that a chip without any allowed token still has a best score
LATENT_NORM_EPS = 1e-6  # the epsilon of the norms inside the attention; the layer norms use cfg.rms_norm_eps


def rotary_table(cfg: GLM54Config, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of text positions, each [1, 1, S, qk_rope_head_dim]. Each frequency fills two neighbour columns."""
    dim = cfg.qk_rope_head_dim
    freqs = 1.0 / cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    angles = (positions.double()[:, None] * freqs).repeat_interleave(2, dim=-1)[None, None]
    return angles.cos().float(), angles.sin().float()


def copied(t: torch.Tensor, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, on_device=True) -> ttnn.Tensor:
    """The same tensor for every chip"""
    mapper = ttnn.ReplicateTensorToMesh(device)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device if on_device else None, mesh_mapper=mapper)


def split(
    t: torch.Tensor, device, dim: int, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, on_device=True
) -> ttnn.Tensor:
    """1/D of ``dim`` for each chip, row by row"""
    mapper = ttnn.ShardTensorToMesh(device, dim=dim)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device if on_device else None, mesh_mapper=mapper)


@dataclass
class DecodeInputs:
    """Device inputs that depend only on the positions of the users' decode tokens. All layers share them. A user without a
    token has the position -1: its row of the results has no meaning, and its caches do not change."""

    layout: CacheLayout
    window_size: int
    tokens: ttnn.Tensor  # the token of each row of the chip's cache, [1, 1, 1, rows]
    ring_tokens: ttnn.Tensor  # the same for the ring of cycle 1, modulo its length
    # for the positions, ``move`` writes them
    cos: ttnn.Tensor  # [1, 1, users, qk_rope_head_dim]
    sin: ttnn.Tensor
    at: ttnn.Tensor  # the positions, [users, 1, 1, 1]
    ring_at: ttnn.Tensor  # the positions modulo the length of the ring
    active: ttnn.Tensor  # [1, 1, 1, TILE]: 1 for a user with a token
    row: ttnn.Tensor  # [users] int32: the cache row of the token on the chip that holds it, -1 (no write) on the others
    ring_row: ttnn.Tensor  # the same for the ring
    # additive masks, ``set_masks`` makes them
    mask: ttnn.Tensor | None = None  # every causal token, [users, 1, 1, rows of the chip]
    window: ttnn.Tensor | None = None  # the causal window of cycle 1, [users, 1, 1, rows of the ring]

    @staticmethod
    def _moving(device, cfg: GLM54Config, positions: Sequence[int], layout: CacheLayout, on_device: bool) -> tuple:
        if max(positions) >= layout.max_seq or len(positions) > TILE:
            raise ValueError(f"positions {positions} do not fit {TILE} users with a cache of {layout.max_seq}")
        at, ring = torch.tensor(positions), layout.ring()

        def rows(where: CacheLayout) -> ttnn.Tensor:
            rows = torch.full((layout.chips, len(positions)), -1, dtype=torch.int32)
            for user, position in enumerate(positions):
                if position >= 0:
                    chip, own_row = where.place(position % where.max_seq)
                    rows[chip, user] = own_row
            return split(rows.reshape(-1), device, 0, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, on_device)

        up = lambda t, dtype=ttnn.float32: copied(t.float(), device, dtype, on_device=on_device)
        each = lambda t: up(t.reshape(-1, 1, 1, 1))
        active = torch.nn.functional.pad(at >= 0, (0, TILE - len(positions)))[None, None, None]
        rotary = (up(t, ttnn.bfloat16) for t in rotary_table(cfg, at.clamp(min=0)))
        return *rotary, each(at), each(at % ring.max_seq), up(active, ttnn.bfloat16), rows(layout), rows(ring)

    @classmethod
    def build(cls, device, cfg: GLM54Config, positions: Sequence[int], layout: CacheLayout) -> "DecodeInputs":
        tokens = lambda where: split(where.order().float()[None, None, None], device, 3, ttnn.float32)
        moving = cls._moving(device, cfg, positions, layout, on_device=True)
        step = cls(layout, cfg.loop_swa_window, tokens(layout), tokens(layout.ring()), *moving)
        step.set_masks()
        return step

    def move(self, device, cfg: GLM54Config, positions: Sequence[int]) -> None:
        """Other positions in the same buffers, for the next replay of a trace that contains ``set_masks``"""
        buffers = (self.cos, self.sin, self.at, self.ring_at, self.active, self.row, self.ring_row)
        for t, buffer in zip(self._moving(device, cfg, positions, self.layout, False), buffers, strict=True):
            ttnn.copy_host_to_device_tensor(t, buffer)

    def set_masks(self) -> None:
        masked = lambda hide: ttnn.typecast(ttnn.multiply(hide, MASKED), ttnn.bfloat16)
        self.mask = masked(ttnn.gt(self.tokens, self.at))
        age = ttnn.subtract(self.ring_at, self.ring_tokens)  # of the last token that had this row
        age = ttnn.where(ttnn.lt(age, 0.0), ttnn.add(age, float(self.layout.ring().max_seq)), age)
        before_start = ttnn.gt(age, self.at)
        self.window = masked(ttnn.logical_or(ttnn.ge(age, float(self.window_size)), before_start))


@dataclass
class PrefillInputs:
    """Device inputs that depend only on the place of a prefill chunk, which always has ``layout.chunk`` tokens: a shorter prompt
    is filled up, and nothing attends to the fill, because it is later than every token of the prompt."""

    start: int
    user: int
    cos: ttnn.Tensor
    sin: ttnn.Tensor
    window: ttnn.Tensor  # ``prefill_picks`` for the chip's own tokens, [1, 1, chunk / D, ..]
    early: tuple[ttnn.Tensor, ...] | None
    is_early: ttnn.Tensor | None  # [1, 1, chunk / D, 1], if only a part of the chunk is below ``index_topk``

    @classmethod
    def build(cls, device, cfg: GLM54Config, start: int, layout: CacheLayout, user: int = 0) -> "PrefillInputs":
        if start % layout.chunk or start + layout.chunk > layout.max_seq:
            raise ValueError(f"no chunk of {layout.chunk} tokens at {start} in a cache of {layout.max_seq}")
        rotary = (copied(t, device) for t in rotary_table(cfg, torch.arange(start, start + layout.chunk)))
        window, early = prefill_picks(layout, start, cfg.loop_swa_window, cfg.index_topk)

        def own(t: torch.Tensor, **kwargs) -> ttnn.Tensor:
            bits = torch.where(t > 2**31 - 1, t - 2**32, t).to(torch.int32)  # the bits of an unsigned number
            return split(bits[None, None], device, 2, ttnn.uint32, **kwargs)

        listed = lambda picks: own(picks, layout=ttnn.ROW_MAJOR_LAYOUT)
        part = early is not None and start + layout.chunk > cfg.index_topk
        return cls(
            start,
            user,
            *rotary,
            window=listed(window),
            early=None if early is None else tuple(listed(picks) for picks in early),
            is_early=own((torch.arange(start, start + layout.chunk) < cfg.index_topk).long()[:, None])
            if part
            else None,
        )

    @property
    def selects(self) -> bool:
        """Whether a token of the chunk has more than ``index_topk`` tokens before it"""
        return self.early is None or self.is_early is not None


StepInputs = DecodeInputs | PrefillInputs


class Ops(LightweightModule):
    """What the layer and the indexer share: uploads, collectives, fp32 matmuls and norms, the rotation, the cache write."""

    def __init__(self, device, cfg: GLM54Config, dense_dtype, cache: Path | None):
        """``cache``: a folder for the converted weights. A file that exists there is used and its source is not read."""
        self.device, self.cfg, self.dense_dtype, self.weight_cache = device, cfg, dense_dtype, cache
        self.shape = tuple(device.shape)
        self.constants = {}
        self.chips = self.shape[0] * self.shape[1]
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # interleaved rotation: (a, b) -> (-b, a) on each pair of columns
        swap, even = torch.zeros(TILE, TILE), torch.arange(0, TILE, 2)
        swap[even + 1, even], swap[even, even + 1] = -1.0, 1.0
        self.swap = self.up(swap, ttnn.bfloat16)

    def up(self, t: torch.Tensor, dtype=None, shard: int | None = None, device=True) -> ttnn.Tensor:
        """``shard``: the dimension (of 4) that is split over the chips, row by row. None: a copy on every chip."""
        mesh = self.device
        return ttnn.from_torch(
            t.float().reshape((1,) * (4 - t.dim()) + tuple(t.shape)).contiguous(),
            dtype=dtype or self.dense_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh if device else None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device else None,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh) if shard is None else ttnn.ShardTensorToMesh(mesh, dim=shard),
        )

    def weight(self, name: str, make: Callable[[], torch.Tensor], dtype=None, shard: int | None = None) -> ttnn.Tensor:
        """``up(make())``, through the weight cache."""
        if self.weight_cache is None:
            return self.up(make(), dtype, shard)
        kind = str(dtype or self.dense_dtype).split(".")[-1].lower()
        place = "copy" if shard is None else f"split{shard}"
        file = self.weight_cache / f"{name}.{kind}.{self.shape[0]}x{self.shape[1]}.{place}.tensorbin"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            part = file.with_name(f"part{os.getpid()}.{file.name}")
            ttnn.dump_tensor(str(part), self.up(make(), dtype, shard, device=False))
            part.rename(file)  # a stopped run leaves no file that looks complete
        return ttnn.to_device(ttnn.load_tensor(str(file)), self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def constant(self, name, make: Callable[[], torch.Tensor], dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """A row-major tensor on every chip, made once, because a trace must not create it"""
        if name not in self.constants:
            self.constants[name] = copied(make(), self.device, dtype, ttnn.ROW_MAJOR_LAYOUT)
        return self.constants[name]

    def filled(self, shape, value: float) -> ttnn.Tensor:
        return self.constant((tuple(shape), value), lambda: torch.full(tuple(shape), value))

    def gather(self, x: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """The inverse of ``shard=dim``: columns first, because the shards go over the chips row by row."""
        for axis in (1, 0):
            if self.shape[axis] > 1:
                x = ttnn.all_gather(x, dim=dim, cluster_axis=axis)
        return x

    def local(self, x: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """Each chip's own part of a copied tensor, as ``shard=dim`` places it."""
        for axis in (0, 1):
            if self.shape[axis] > 1:
                x = ttnn.mesh_partition(x, dim=dim, cluster_axis=axis)
        return x

    def sum(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The fp32 partial sums of all chips -> bf16. Each chip adds its part of the columns, and a gather joins the parts."""
        for axis in (0, 1):
            if self.shape[axis] > 1:
                # the default op for tensors up to 512 KB (reduce_scatter_minimal_direct) has a kernel that does not compile
                # above 320 KB; this argument selects the other op
                other = 320 * 1024 < x.volume() * x.element_size() <= 512 * 1024
                x = ttnn.reduce_scatter(x, dim=3, cluster_axis=axis, use_l1_small_for_semaphores=other)
        return self.gather(ttnn.typecast(x, ttnn.bfloat16), dim=3)

    def linear(self, x: ttnn.Tensor, w: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        one_row = (
            x.shape[2] <= TILE and x.shape[0] * x.shape[1] * w.shape[0] * w.shape[1] == 1 and w.shape[2] % TILE == 0
        )
        if one_row and not kwargs.get("transpose_b"):  # the default would use few cores for one row of tiles
            kwargs["program_config"] = decode_linear_config(
                w.shape[2], w.shape[3], self.device.compute_with_storage_grid_size()
            )
        return ttnn.linear(x, w, compute_kernel_config=self.fp32, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)

    def norm(self, x: ttnn.Tensor, weight: ttnn.Tensor, eps: float) -> ttnn.Tensor:
        """RMSNorm. One row of tiles is split over the cores by its columns; the default would use one core."""
        width = x.shape[3] // TILE
        if x.shape[2] > TILE:
            return ttnn.rms_norm(x, weight=weight, epsilon=eps, compute_kernel_config=self.fp32)
        grid = ttnn.CoreGrid(x=8, y=min(4, width // 16))
        tiles = width // grid.num_cores
        shards = ttnn.create_sharded_memory_config(
            (TILE, tiles * TILE), grid, ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
        )
        config = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            subblock_w=min(2, tiles),
            block_h=1,
            block_w=tiles,
            inplace=False,
        )
        name = ("norm weight", weight.buffer_address())
        if name not in self.constants:
            rows = ttnn.to_layout(weight, ttnn.ROW_MAJOR_LAYOUT)
            self.constants[name] = ttnn.reshape(rows, (1, 1, width, TILE))  # as the sharded norm reads it
        out = ttnn.rms_norm(
            ttnn.to_memory_config(x, shards),
            weight=self.constants[name],
            epsilon=eps,
            compute_kernel_config=self.fp32,
            program_config=config,
            memory_config=shards,
        )
        return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)

    def rotate(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        return ttnn.experimental.rotary_embedding_llama(
            x, step.cos, step.sin, self.swap, is_decode_mode=False, compute_kernel_config=self.fp32
        )

    def split_heads(self, x: ttnn.Tensor, heads: int) -> ttnn.Tensor:
        """[1, 1, S, heads * d] -> [1, heads, S, d]"""
        return ttnn.permute(ttnn.reshape(x, (1, x.shape[2], heads, x.shape[3] // heads)), (0, 2, 1, 3))

    def matmul(self, a: ttnn.Tensor, b: ttnn.Tensor, **kwargs) -> ttnn.Tensor:
        """``b`` can have a matrix for each user"""
        if b.shape[0] == 1:
            return self.linear(a, b, **kwargs)
        return ttnn.matmul(a, b, compute_kernel_config=self.fp32, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)

    def turn(self, x: ttnn.Tensor, order: tuple[int, ...]) -> ttnn.Tensor:
        """A permutation of dimensions, of which only the last two can be larger than 1. Free for one user."""
        return x if all(x.shape[a] == x.shape[b] for a, b in enumerate(order)) else ttnn.permute(x, order)

    def by_user(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """[1, heads, users, d] -> [users, 1, heads, d]"""
        return ttnn.permute(x, (0, 2, 1, 3) if x.shape[2] == 1 else (2, 0, 1, 3))  # for one user the first is faster

    def empty_cache(self, width: int, layout: CacheLayout, users: int) -> ttnn.Tensor:
        return ttnn.zeros(
            (users, 1, layout.rows, width), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device
        )

    def write(self, cache: ttnn.Tensor, rows: ttnn.Tensor, step: StepInputs, layout: CacheLayout, ring=False) -> None:
        """rows [1, 1, S, width] of all tokens of the step: each chip keeps its own. In decode, S is the number of users."""
        if isinstance(step, PrefillInputs):
            start = step.start % layout.ring().max_seq if ring else step.start
            ttnn.fill_cache(cache, self.local(rows, dim=2), step.user, update_idx=layout.place(start)[1])
            return
        users, places = rows.shape[2], step.ring_row if ring else step.row
        rows = self.turn(rows, (0, 2, 1, 3))  # one core for each user
        group = 16  # the op has an L1 buffer for the rows of all its users: 32 do not fit
        for first in range(0, users, group):
            count, which = min(group, users - first), {}
            if users > group:  # a page table with one page for each user selects the group
                pages = lambda: torch.arange(first, first + count, dtype=torch.int32)[:, None]
                which["page_table"] = self.constant(("cache pages", first, count), pages, ttnn.int32)
            cores = ttnn.num_cores_to_corerangeset(count, self.device.compute_with_storage_grid_size(), True)
            shards = ttnn.create_sharded_memory_config(
                (TILE, rows.shape[3]), cores, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
            )
            part = rows if count == users else rows[:, first : first + count, :, :]
            at = places if count == users else places[first : first + count]
            ttnn.experimental.paged_update_cache(
                cache, ttnn.to_memory_config(part, shards), update_idxs_tensor=at, **which
            )

    def striped(self, layout: CacheLayout) -> dict:
        """How the sparse ops find a token in the rows of a split cache, gathered from all chips"""
        if self.chips == 1:
            return {}
        chunk = layout.block * self.shape[1]
        return dict(block_cyclic_sp_axis=0, block_cyclic_chunk_local=chunk, block_cyclic_cache_tp_sharded=True)

    def own_rows(self, cache: ttnn.Tensor, tokens: int, user: int) -> ttnn.Tensor:
        """The chip's rows of the first ``tokens`` tokens of a user's split cache"""
        users, _, rows, width = cache.shape
        if users == 1 and rows * self.chips == tokens:
            return cache
        return ttnn.slice(cache, (user, 0, 0, 0), (user + 1, 1, tokens // self.chips, width))

    def exchange(self, x: ttnn.Tensor, have: int, want: int, axes: tuple[int, int]) -> ttnn.Tensor:
        """From a part of dimension ``want`` and all of ``have`` on each chip to all of ``want`` and a part of ``have``"""
        for axis in axes:
            if self.shape[axis] > 1:
                x = ttnn.experimental.all_to_all_async_generic(x, in_dim=want, out_dim=have, cluster_axis=axis)
        return x

    def to_tokens(self, heads: ttnn.Tensor) -> ttnn.Tensor:
        """[1, own heads, all tokens, d] -> [1, all heads, own tokens, d], with the heads in the order ``exchanged_heads``"""
        return self.exchange(heads, have=2, want=1, axes=(0, 1))

    def to_heads(self, tokens: ttnn.Tensor) -> ttnn.Tensor:
        """The inverse of ``to_tokens``"""
        return self.exchange(tokens, have=1, want=2, axes=(1, 0))

    def exchanged_heads(self, heads: int) -> torch.Tensor:
        """The exchange over the rows comes first, so the heads of a column of the mesh are neighbours"""
        return torch.arange(heads).reshape(*self.shape, -1).transpose(0, 1).reshape(-1)


class FunctionalIndexer(Ops):
    """Scores every cached token for each query row and keeps the best ``index_topk``: ``sum_h w_h * relu(q_h . k)``."""

    def __init__(
        self,
        device,
        cfg: GLM54Config,
        weights: Mapping[str, torch.Tensor],
        layout: CacheLayout,
        users: int,
        dense_dtype,
        cache,
    ):
        super().__init__(device, cfg, dense_dtype, cache)
        at = "self_attn.indexer."
        self.layout, self.heads = layout, cfg.index_n_heads // self.chips  # heads per chip
        self.w_q = self.weight("indexer.q", lambda: weights[at + "wq_b.weight"].t(), shard=3)
        self.w_k = self.weight("indexer.k", lambda: weights[at + "wk.weight"].t())
        self.w_head = self.weight("indexer.head", lambda: weights[at + "weights_proj.weight"].t(), ttnn.float32)
        self.k_norm = [
            self.weight(f"indexer.k_norm_{part}", lambda: weights[f"{at}k_norm.{part}"], ttnn.bfloat16)
            for part in ("weight", "bias")
        ]
        order = torch.eye(cfg.index_n_heads)[:, self.exchanged_heads(cfg.index_n_heads)]
        self.w_head_exchanged = self.linear(self.w_head, self.up(order, ttnn.float32), dtype=ttnn.float32)
        self.keys = self.empty_cache(cfg.index_head_dim, layout, users)
        self.scale = (cfg.index_n_heads * cfg.index_head_dim) ** -0.5

    def _rotate_front(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        """The first ``qk_rope_head_dim`` columns are rotated, the others stay."""
        n = self.cfg.qk_rope_head_dim
        return ttnn.concat([self.rotate(x[:, :, :, :n], step), x[:, :, :, n:]], dim=-1)

    def forward(self, x: ttnn.Tensor, q_latent: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        """x [1, 1, S, hidden] (normed), q_latent [1, 1, S, q_lora_rank] -> the best tokens for each row, as ``_select`` of the
        layer returns them"""
        cfg, layout = self.cfg, self.layout
        weight, bias = self.k_norm
        k = ttnn.layer_norm(
            self.linear(x, self.w_k), weight=weight, bias=bias, epsilon=LATENT_NORM_EPS, compute_kernel_config=self.fp32
        )
        self.write(self.keys, self._rotate_front(k, step), step, layout)
        prefill = isinstance(step, PrefillInputs)
        if prefill and not step.selects:
            return step.early[0]
        q = self._rotate_front(self.split_heads(self.linear(q_latent, self.w_q), self.heads), step)
        if prefill:
            head = ttnn.multiply(
                self.linear(self.local(x, dim=2), self.w_head_exchanged, dtype=ttnn.float32), self.scale
            )
            end = step.start + layout.chunk
            scores = ttnn.experimental.indexer_score_dsa(
                self.to_tokens(q),
                self.gather(self.own_rows(self.keys, layout.used(step.start), step.user), dim=2),
                ttnn.typecast(head, ttnn.bfloat16),
                chunk_start_idx=step.start,
                kv_len=end,
                seq_shard_axes=[],
                **self.striped(layout),
            )
            return ttnn.experimental.topk_large_indices(scores, k=cfg.index_topk, valid_length=end)
        # each user: the 32 heads fill one tile row
        head = self.turn(ttnn.multiply(self.linear(x, self.w_head, dtype=ttnn.float32), self.scale), (2, 0, 1, 3))
        q = self.by_user(self.gather(q, dim=1))
        dots = ttnn.relu(self.matmul(q, self.keys, transpose_b=True, dtype=ttnn.float32))  # [users, 1, 32, rows]
        scores = ttnn.add(self.matmul(head, dots, dtype=ttnn.float32), step.mask)
        scores = self.turn(ttnn.typecast(scores, ttnn.bfloat16), (1, 2, 0, 3))  # [1, 1, users, rows]
        keep = ttnn.to_layout(self._keep_best(ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)), ttnn.TILE_LAYOUT)
        # a row with fewer causal tokens than index_topk also picks later ones
        return ttnn.add(self.turn(keep, (2, 0, 1, 3)), step.mask)

    def _keep_best(self, scores: ttnn.Tensor) -> ttnn.Tensor:
        """scores [1, 1, S, rows of the chip] -> 0 for the best ``index_topk`` of all chips, ``MASKED`` for the others"""
        k, rows = self.cfg.index_topk, scores.shape[3]
        many = rows > k
        if many:  # a chip sends only its own best k: none of its others can be among the best k of all chips
            own = ttnn.experimental.topk_large_indices(scores, k=k)
            candidates = ttnn.gather(scores, -1, index=own)
        else:
            candidates = scores
        every = self.gather(candidates, dim=3)
        best = ttnn.experimental.topk_large_indices(every, k=k)
        keep = ttnn.scatter(self.filled(every.shape, MASKED), -1, best, self.filled(best.shape, 0.0))
        keep = self.local(keep, dim=3)
        return ttnn.scatter(self.filled(scores.shape, MASKED), -1, own, keep) if many else keep


class FunctionalLayer(Ops):
    """``weights``: the layer's checkpoint tensors without the ``model.language_model.layers.N.`` prefix, read on demand."""

    def __init__(
        self,
        device,
        cfg: GLM54Config,
        layer: int,
        weights: Mapping[str, torch.Tensor],
        *,
        layout: CacheLayout,
        users: int = 1,
        dense_dtype=ttnn.bfloat16,
        expert_dtype=ttnn.bfloat8_b,
        cache: Path | None = None,
    ):
        super().__init__(device, cfg, dense_dtype, cache)
        if layout.chips != self.chips:
            raise ValueError(f"a cache layout of {layout.chips} chips on {self.chips} chips")
        self.layer, self.layout = layer, layout
        self.sparse = cfg.is_sparse(layer)
        self.in_loop = layer in cfg.loop_range
        self.needs_topk = layout.max_seq > cfg.index_topk
        self.indexer = None
        if self.needs_topk and cfg.has_indexer(layer):
            self.indexer = FunctionalIndexer(device, cfg, weights, layout, users, dense_dtype, cache)
        self.keep_attention, self.after_attention = False, None  # for tests: the state between attention and experts
        self.selection = None  # of the last cycle 0: the layers that share this top-k read it
        load = self.weight

        norm = lambda name, source: load(name, lambda: weights[source], ttnn.bfloat16)
        # gate and up: 1/D of the intermediate width per chip; down takes the same part as its input
        mlp = lambda at: tuple(
            load(f"mlp.{part}", lambda: weights[f"{at}{part}_proj.weight"].t(), shard=dim)
            for part, dim in (("gate", 3), ("up", 3), ("down", 2))
        )
        self.attn_norm = norm("attn_norm", "input_layernorm.weight")
        self.ffn_norm = norm("ffn_norm", "post_attention_layernorm.weight")
        self.q_a_norm = norm("q_a_norm", "self_attn.q_a_layernorm.weight")
        self.kv_a_norm = norm("kv_a_norm", "self_attn.kv_a_layernorm.weight")

        def down() -> torch.Tensor:
            """[q_a | kv_a] as one weight, so one gather brings both; zero columns fill it up to whole tiles per chip"""
            both = [weights["self_attn.q_a_proj.weight"], weights["self_attn.kv_a_proj_with_mqa.weight"]]
            both = torch.cat(both).t()
            return torch.nn.functional.pad(both, (0, -both.shape[1] % (TILE * self.chips)))

        # [64, 192 + 256, 512]: the first rows absorb the query into the latent space, the others read the value out of it
        kv_b = lambda: weights["self_attn.kv_b_proj.weight"].reshape(cfg.num_attention_heads, -1, cfg.kv_lora_rank)
        nope = cfg.qk_nope_head_dim
        self.heads = cfg.num_attention_heads // self.chips  # per chip
        self.down = load("down", down, shard=3)
        self.q_b = load("q_b", lambda: weights["self_attn.q_b_proj.weight"].t(), shard=3)
        self.o = load("o", lambda: weights["self_attn.o_proj.weight"].t(), shard=2)
        self.w_uk = load("w_uk", lambda: kv_b()[:, :nope], shard=1)
        self.w_uv = load("w_uv", lambda: kv_b()[:, nope:].transpose(1, 2), shard=1)
        if self.sparse:
            self.router = TtRouter(
                device,
                cfg,
                weights["mlp.gate.weight"],
                weights["mlp.gate.e_score_correction_bias"],
                mesh=GLMMesh(device, *self.shape),
            )
            stacked = lambda part: torch.stack(
                [weights[f"mlp.experts.{e}.{part}_proj.weight"].t() for e in range(cfg.n_routed_experts)]
            )
            # one tensor per expert and projection, as the expert op reads them
            self.experts = []
            for part in ("gate", "up", "down"):
                every = load(f"experts.{part}", lambda: stacked(part), expert_dtype, shard=1)
                _, count, rows, columns = every.shape
                place = routed_expert_weight_memory_config(
                    device, columns, True
                )  # 13 % faster to read than interleaved
                one = lambda e: ttnn.reshape(
                    ttnn.slice(every, (0, e, 0, 0), (1, e + 1, rows, columns)), (rows, columns)
                )
                self.experts.append([ttnn.to_memory_config(one(e), place) for e in range(count)])
                ttnn.deallocate(every)
            self.mlp = mlp("mlp.shared_experts.")
        else:
            self.router = None
            self.mlp = mlp("mlp.")

        # cycle 1 reads only its last tokens, so its cache is a ring
        layouts = [layout] + [layout.ring()] * (cfg.loop_cycles - 1 if self.in_loop else 0)
        self.cache = [self.empty_cache(cfg.kvpe_dim, where, users) for where in layouts]

    def read_caches(self, tokens: int) -> None:
        """Reads the first ``tokens`` tokens of each user's caches, as a prefill does"""
        caches = self.cache[:1] + ([self.indexer.keys] if self.indexer else [])
        for user in range(self.cache[0].shape[0]):
            for cache in caches:
                self.own_rows(cache, tokens, user)
            for ring in self.cache[1:]:
                self.own_rows(ring, self.layout.ring().max_seq, user)

    def _select(self, x: ttnn.Tensor, q_latent: ttnn.Tensor, step: StepInputs, shared) -> ttnn.Tensor:
        """The tokens of the cache that cycle 0 attends. Decode: an additive mask [users, 1, 1, rows of the chip]. Prefill: a list
        for each of the chip's tokens, [1, 1, chunk / D, index_topk]."""
        if self.indexer is not None:
            return self.indexer.forward(x, q_latent, step)
        prefill = isinstance(step, PrefillInputs)
        if not self.needs_topk or (prefill and not step.selects):
            return step.early[0] if prefill else step.mask
        if shared is None:
            raise ValueError(
                f"layer {self.layer} shares a top-k: pass the selection of layer {self.cfg.topk_layer(self.layer)}"
            )
        return shared

    def _attention(self, x: ttnn.Tensor, step: StepInputs, cycle: int, shared) -> ttnn.Tensor:
        cfg, latent, nope = self.cfg, self.cfg.kv_lora_rank, self.cfg.qk_nope_head_dim
        both = self.gather(self.linear(x, self.down), dim=3)
        q_latent = self.norm(both[:, :, :, : cfg.q_lora_rank], self.q_a_norm, LATENT_NORM_EPS)
        kv = both[:, :, :, cfg.q_lora_rank : cfg.q_lora_rank + cfg.kvpe_dim]
        value = self.norm(kv[:, :, :, :latent], self.kv_a_norm, LATENT_NORM_EPS)
        rows = ttnn.concat([value, self.rotate(kv[:, :, :, latent:], step)], dim=-1)
        self.write(self.cache[cycle], rows, step, self.layout, ring=cycle > 0)

        if cycle == 0:
            self.selection = self._select(x, q_latent, step, shared)
        q = self.split_heads(self.linear(q_latent, self.q_b), self.heads)
        absorbed = self.linear(q[:, :, :, :nope], self.w_uk)
        q = ttnn.concat([absorbed, self.rotate(q[:, :, :, nope:], step)], dim=-1)

        if isinstance(step, PrefillInputs):
            out = self._attend_prefill(q, step, cycle)
        else:
            banks = [(self.cache[0], self.selection)] + ([(self.cache[1], step.window)] if cycle else [])
            out = self._attend_decode(self.gather(q, dim=1), banks)
        out = ttnn.permute(self.linear(out, self.w_uv), (0, 2, 1, 3))
        out = ttnn.reshape(out, (1, 1, x.shape[2], self.heads * cfg.v_head_dim))
        return self.sum(self.linear(out, self.o, dtype=ttnn.float32))

    def _attend_prefill(self, q: ttnn.Tensor, step: PrefillInputs, cycle: int) -> ttnn.Tensor:
        """q [1, own heads, chunk, 576] -> latents [1, own heads, chunk, 512]"""
        cfg, layout = self.cfg, self.layout
        keys, picks = self.own_rows(self.cache[0], layout.used(step.start), step.user), self.selection
        if cycle:
            keys = ttnn.concat([keys, self.own_rows(self.cache[1], layout.ring().max_seq, step.user)], dim=2)
            if step.selects:
                picks = ttnn.concat([step.window, picks], dim=3)  # a full window before a list that can have an end
            if step.early is not None:
                picks = self._where(step.is_early, step.early[1], picks) if step.selects else step.early[1]
        out = ttnn.transformer.sparse_sdpa(
            ttnn.to_layout(self.to_tokens(q), ttnn.ROW_MAJOR_LAYOUT),
            ttnn.to_layout(self.gather(keys, dim=2), ttnn.ROW_MAJOR_LAYOUT),
            picks,
            v_dim=cfg.kv_lora_rank,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5,
            compute_kernel_config=self.fp32,
            **self.striped(layout),
        )
        return self.to_heads(ttnn.to_layout(out, ttnn.TILE_LAYOUT))

    def _where(self, condition: ttnn.Tensor, lists: ttnn.Tensor, others: ttnn.Tensor) -> ttnn.Tensor:
        """Rows of ``lists`` or of ``others``, uint32 in row-major layout"""
        tiled = (ttnn.to_layout(t, ttnn.TILE_LAYOUT) for t in (lists, others))
        return ttnn.to_layout(ttnn.where(condition, *tiled), ttnn.ROW_MAJOR_LAYOUT)

    def _attend_decode(self, q: ttnn.Tensor, banks: list[tuple[ttnn.Tensor, ttnn.Tensor]]) -> ttnn.Tensor:
        """q [1, 64, users, 576], the chip's (keys [users, 1, rows, 576], mask) -> latents [1, own heads, users, 512]: for each
        user one softmax over the keys of all banks and all chips.

        Each bank of each chip: its best score, and its weights relative to that. The best scores and the sums of the weights
        of all of them, [2, banks * D, 64, users], give each its share of the softmax."""
        cfg = self.cfg
        heads, width = cfg.num_attention_heads, cfg.kv_lora_rank
        scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5
        q = ttnn.multiply(self.by_user(q), scale)  # the heads as the rows: 64 rows in 2 tiles
        users = q.shape[0]
        relative = lambda x, top: ttnn.subtract(x, top, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 0.0)])
        join = lambda parts, dim: parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=dim)
        bests, sums, latents = [], [], []
        for keys, mask in banks:
            scores = ttnn.add(self.matmul(q, keys, transpose_b=True, dtype=ttnn.float32), mask)
            best = ttnn.max(scores, dim=-1, keepdim=True)
            weights = relative(scores, best)
            latents.append(self.matmul(weights, keys, dtype=ttnn.float32)[:, :, :, :width])
            # the users as the columns: one tile for 32 of them
            bests.append(self.turn(best, (1, 3, 2, 0)))
            sums.append(self.turn(ttnn.sum(weights, dim=-1, keepdim=True), (1, 3, 2, 0)))
        every = self.gather(ttnn.concat([join(bests, 1), join(sums, 1)], dim=0), dim=1)
        every_best, every_sum = every[:1], every[1:]
        top = ttnn.max(every_best, dim=1, keepdim=True)
        total = ttnn.sum(ttnn.multiply(relative(every_best, top), every_sum), dim=1, keepdim=True)
        out = None
        for best, part in zip(bests, latents, strict=True):
            share = self.turn(ttnn.divide(relative(best, top), total), (3, 0, 2, 1))  # [users, 1, 64, 1]
            part = ttnn.multiply(part, share)
            out = part if out is None else ttnn.add(out, part)
        if users >= 16:  # a tile row has many users: the chips scatter the heads, and each adds only its own
            out = ttnn.permute(out, (1, 2, 0, 3))
            for axis in (0, 1):
                if self.shape[axis] > 1:
                    out = ttnn.reduce_scatter(out, dim=1, cluster_axis=axis, use_l1_small_for_semaphores=True)
            return ttnn.typecast(out, ttnn.bfloat16)
        # the two tile rows of a user as one row of 32 tiles, one for each chip
        out = ttnn.experimental.view(out, (users, 1, TILE, heads // TILE * width))
        out = ttnn.experimental.view(self.sum(out), (users, 1, heads, width))
        return self.local(ttnn.permute(out, (0, 2, 1, 3) if users == 1 else (1, 2, 0, 3)), dim=1)

    def _swiglu(self, x: ttnn.Tensor, weights: tuple[ttnn.Tensor, ...]) -> ttnn.Tensor:
        gate, up, down = weights
        h = ttnn.multiply(self.linear(x, gate), self.linear(x, up), input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        return self.linear(h, down, dtype=ttnn.float32)

    def _experts(self, x: ttnn.Tensor, step: StepInputs) -> ttnn.Tensor:
        """The chip's experts, each on the tokens that chose it, weighted by the routing: partial sums [1, 1, S, hidden].

        ``unified_routed_expert_moe`` computes all experts in one op. Expert ``e`` has the rows ``e * size ...`` of its output,
        one for each of its tokens, in token order. The row ``nowhere`` holds zeros, for the pairs without a choice.
        ``post_combine_reduce`` adds the rows of each token and does not read that row."""
        tokens = x.shape[2]
        if 1 < tokens < TILE:  # the ops need whole tiles
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, TILE - tokens), (0, 0)], 0.0)
        rows, hidden, n = x.shape[2], x.shape[3], len(self.experts[0])
        _, _, routing = self.router.forward(x, dense_only=True, prefill=rows > TILE)  # [1, 1, S, E]
        routing = self.local(ttnn.permute(routing, (0, 3, 1, 2)), dim=1)  # [1, n, 1, S]
        if rows > 1 and isinstance(step, DecodeInputs):  # the fill and the users without a token need no expert
            routing = ttnn.multiply(routing, step.active)
        size = ttnn.core.roundup(rows, TILE)
        number = lambda t: ttnn.to_layout(ttnn.typecast(t, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        nowhere = n * size
        table = lambda name, make: self.constant((name, n, size), make, ttnn.uint32)
        by_token = lambda t: ttnn.permute(t, (0, 2, 3, 1))  # -> [1, 1, S, n]

        chosen = ttnn.typecast(ttnn.ne(routing, 0.0), ttnn.float32)
        if rows == 1:  # an expert has this token as its first row, or nothing
            place, counts = self._first_rows(n, size), chosen
        else:
            place = ttnn.add(ttnn.subtract(ttnn.cumsum(chosen, dim=3), 1.0), self._first_rows(n, size))
            counts = ttnn.sum(chosen, dim=3, keepdim=True)
        # the output row of each pair of token and expert, and the input row of each output row
        place = number(by_token(ttnn.where(chosen, place, float(nowhere))))
        if rows == 1:
            source = table("first token", lambda: torch.zeros(1, nowhere + TILE).int())
        else:
            token = table("token", lambda: torch.arange(rows).repeat_interleave(n)[None].int())
            source = table("no token", lambda: torch.full((1, nowhere + TILE), rows).int())
            source = ttnn.scatter(source, -1, ttnn.reshape(place, (1, rows * n)), token)
        out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            ttnn.reshape(ttnn.untilize_with_unpadding(x, (0, 0, size - 1, hidden - 1)), (size, hidden)),
            table("first", lambda: (torch.arange(n) * size)[None].int()),
            ttnn.reshape(number(counts), (1, n)),
            table("expert", lambda: torch.arange(n)[None].int()),
            *self.experts,
            size,
            x_row_index=source,
            output_row_major=True,
            zero_output_row=nowhere,
        )
        weights = by_token(routing)
        if rows == 1:
            out = ttnn.embedding(ttnn.reshape(place, (1, n)), out, layout=ttnn.TILE_LAYOUT)
            return self.linear(weights, ttnn.reshape(out, (1, 1, n, hidden)), dtype=ttnn.float32)
        out = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            out,
            ttnn.to_layout(ttnn.typecast(weights, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT),
            combine_row_index=place,
            skip_row=nowhere,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return out if tokens == rows else out[:, :, :tokens, :]

    def _first_rows(self, n: int, size: int) -> ttnn.Tensor:
        """[1, n, 1, 1] fp32: the first output row of each expert"""
        name = ("first rows", n, size)
        if name not in self.constants:
            rows = (torch.arange(n) * size).float().reshape(1, n, 1, 1)
            self.constants[name] = copied(rows, self.device, ttnn.float32)
        return self.constants[name]

    def forward(
        self, x: ttnn.Tensor, step: StepInputs, cycle: int = 0, shared: ttnn.Tensor | None = None
    ) -> ttnn.Tensor:
        """x [1, 1, S, hidden] -> [1, 1, S, hidden]. ``cycle`` 1 is the second pass of a loop layer, after cycle 0 of the same
        step. ``shared``: the ``selection`` of the layer whose top-k this one shares (above ``index_topk`` tokens).
        """
        if cycle and not self.in_loop:
            raise ValueError(f"layer {self.layer} is not in the loop")
        x = ttnn.add(x, self._attention(self.norm(x, self.attn_norm, self.cfg.rms_norm_eps), step, cycle, shared))
        if self.keep_attention:
            self.after_attention = x
        h = self.norm(x, self.ffn_norm, self.cfg.rms_norm_eps)
        y = self._swiglu(h, self.mlp)
        return ttnn.add(x, self.sum(ttnn.add(y, self._experts(h, step), dtype=ttnn.float32) if self.sparse else y))


class DampGate(LightweightModule):
    """Closes a loop cycle: ``x = x_in + beta * (x_out - x_in)``, ``beta = sigmoid(w . rms_norm(x_in) + b)`` per token."""

    def __init__(self, device, weight: torch.Tensor, bias: torch.Tensor):
        up = lambda t: ttnn.from_torch(
            t.float().reshape(1, 1, -1, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
        )
        self.weight, self.bias = up(weight), up(bias)
        self.eps = torch.finfo(torch.float32).eps
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def beta(self, x_in: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, S, 1] fp32"""
        normed = ttnn.rms_norm(ttnn.typecast(x_in, ttnn.float32), epsilon=self.eps, compute_kernel_config=self.fp32)
        logit = ttnn.linear(normed, self.weight, dtype=ttnn.float32, compute_kernel_config=self.fp32)
        return ttnn.sigmoid(ttnn.add(logit, self.bias))

    def forward(self, x_in: ttnn.Tensor, x_out: ttnn.Tensor) -> ttnn.Tensor:
        delta = ttnn.subtract(x_out, x_in, dtype=ttnn.float32)
        return ttnn.typecast(ttnn.add(x_in, ttnn.multiply(delta, self.beta(x_in)), dtype=ttnn.float32), x_out.dtype)
