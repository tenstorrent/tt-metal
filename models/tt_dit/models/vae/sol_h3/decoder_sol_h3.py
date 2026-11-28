# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sol-H3-VAE's decoder on a 2D mesh: whole clips, no tiles.

Every chip holds one box of the clip (mesh rows split height, mesh columns split time) as 16x16x5 windows of
1280 tokens plus a 32-slot suffix for the globals of the one or two 5-latent blocks the window touches
(``layout_sol_h3`` has the tables). A layer attends inside each window. Odd layers work on the grid shifted by
half a window, so between layers each chip takes the rows it lacks from its time and height neighbours and
regroups. A block's globals read all of the block's tokens: each window attends for them with its own softmax,
and the windows' results are joined across the mesh weighted by their softmax sums, which equals one softmax
over the block.
"""

from __future__ import annotations

import math
import time

import torch
from loguru import logger

import ttnn

from ....layers.linear import Linear
from ....layers.module import Module, ModuleList, Parameter
from ....layers.normalization import LayerNorm
from ....utils.tensor import bf16_tensor, float_to_uint8
from ..minimax_h3.decoder_minimax_h3 import MiniMaxH3TransformerBlock, _proj_add_residual, unpatchify
from ..minimax_h3.rope_minimax_h3 import rope_tables
from ..minimax_h3.vae_minimax_h3 import _fold_pixel_denorm
from .layout_sol_h3 import (
    BLOCK,
    SEQ,
    SPACE_SHIFT,
    SUFFIX,
    TIME_SHIFT,
    WINDOW,
    WINDOW_TOKENS,
    SolLayout,
    frame_keep,
    gather_tokens,
    scatter_tokens,
    sol_device_state,
)

PATCH, PATCH_T, OUT_CHANNELS = 16, 4, 3


def _on_mesh(tensor: torch.Tensor, mesh_device, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, shard=False):
    """Upload ``tensor``: one copy per chip, or dim 0 split over the chips in row-major mesh order."""
    mapper = ttnn.ShardTensorToMesh(mesh_device, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh_device)
    return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=mesh_device, mesh_mapper=mapper)


class SolH3Decoder(Module):
    def __init__(
        self,
        *,
        in_channels: int = 24,
        num_layers: int = 24,
        num_heads: int = 32,
        head_dim: int = 64,
        eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = dim = num_heads * head_dim
        self.num_heads, self.head_dim = num_heads, head_dim
        self.mesh_device, self.ccl_manager = mesh_device, ccl_manager

        self.proj_in = Linear(in_channels, dim, bias=True, mesh_device=mesh_device, dtype=dtype)
        self.transformer_blocks = ModuleList(
            MiniMaxH3TransformerBlock(
                dim, num_heads=num_heads, head_dim=head_dim, eps=eps, mesh_device=mesh_device, dtype=dtype
            )
            for _ in range(num_layers)
        )
        self.norm_out = LayerNorm(dim, norm_eps=eps, bias=True, mesh_device=mesh_device)
        self.proj_out = Linear(
            dim, OUT_CHANNELS * PATCH_T * PATCH * PATCH, bias=True, mesh_device=mesh_device, dtype=dtype
        )
        self.register_tokens = Parameter(
            total_shape=[1, 1, SUFFIX, dim], device=mesh_device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.rope_cos = Parameter(total_shape=[1, 1, SEQ, head_dim], device=mesh_device, dtype=dtype)
        self.rope_sin = Parameter(total_shape=[1, 1, SEQ, head_dim], device=mesh_device, dtype=dtype)

        # [heads] -> [dim]: every head's softmax sum repeated over the head's lanes.
        expand = torch.eye(num_heads).repeat_interleave(head_dim, dim=1)
        self._head_expand = bf16_tensor(expand.reshape(1, 1, num_heads, dim), device=mesh_device)
        self._tables: dict[tuple[int, int, int], dict] = {}

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        cos, sin = rope_tables(BLOCK, WINDOW, WINDOW, num_suffix_tokens=SUFFIX, attention_head_dim=self.head_dim)
        state["rope_cos"] = cos.reshape(1, 1, SEQ, self.head_dim)
        state["rope_sin"] = sin.reshape(1, 1, SEQ, self.head_dim)

    def device_tables(self, layout: SolLayout) -> dict:
        """The layout's masks and index tables on the mesh, per grid parity; built once per clip shape."""
        if layout.shape not in self._tables:
            index = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            tables = {"globals": _on_mesh(layout.globals_index().int().unsqueeze(0), self.mesh_device, **index)}
            for parity in (0, 1):
                grid = layout.tables(parity)
                attend = torch.where(grid.attend.flatten(0, 1).unsqueeze(1), 0.0, -(2.0**127))
                tables[parity] = {
                    "attend": _on_mesh(attend, self.mesh_device, shard=True),
                    "global_keys": _on_mesh(
                        grid.global_keys.transpose(-1, -2).float().flatten(0, 1).unsqueeze(1),
                        self.mesh_device,
                        shard=True,
                    ),
                    "suffix": _on_mesh(grid.suffix_index.flatten(1).int(), self.mesh_device, shard=True, **index),
                    "fold": _on_mesh(grid.fold.unsqueeze(1), self.mesh_device, shard=True),
                    "exchange": _on_mesh(layout.exchange_index(parity).int().unsqueeze(0), self.mesh_device, **index),
                }
            self._tables[layout.shape] = tables
        return self._tables[layout.shape]

    def exchange(self, x: ttnn.Tensor, layout: SolLayout, index: ttnn.Tensor, to_parity: int) -> ttnn.Tensor:
        """Regroup every chip's tokens for the other grid, with the rows of its time and height neighbours."""
        length = layout.time_windows * BLOCK
        box = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        box = ttnn.reshape(box, (layout.width_windows, length, WINDOW, WINDOW, self.dim))
        # Time first, then height on the time-padded box: the corner rows come from the diagonal neighbour.
        for dim, pad, axis in ((1, TIME_SHIFT, 1), (2, SPACE_SHIFT, 0)):
            box = self.ccl_manager.neighbor_pad(
                box,
                dims=[dim],
                pad_left=[pad * to_parity],
                pad_right=[pad * (1 - to_parity)],
                padding_mode="replicate",
                axes=[axis],
                neighbor_sems=[self.ccl_manager.get_np_ping_pong_semaphore(axis)],
                num_links=[max(1, min(math.prod(list(box.shape)[:dim]), self.ccl_manager.num_links))],
            )
        rows = ttnn.reshape(box, (1, 1, math.prod(list(box.shape)[:4]), self.dim))
        rows = ttnn.embedding(index, rows, layout=ttnn.TILE_LAYOUT)
        return ttnn.reshape(rows, (layout.num_windows, WINDOW_TOKENS, self.dim))

    def layer(self, block: MiniMaxH3TransformerBlock, x: ttnn.Tensor, g: ttnn.Tensor, grid: dict):
        """One layer on a chip's windows ``x [windows, 1280, dim]`` and the clip's globals ``g [1, 1, G, dim]``."""
        attn, dim, heads = block.attn, self.dim, self.num_heads
        windows, slots = x.shape[0], x.shape[0] * SUFFIX
        suffix = ttnn.embedding(grid["suffix"], ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT), layout=ttnn.TILE_LAYOUT)
        hidden = ttnn.concat([x, ttnn.reshape(suffix, (windows, SUFFIX, dim))], dim=1)

        qkv = attn.to_qkv(block.norm1(hidden))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            ttnn.reshape(qkv, (windows, 1, SEQ, qkv.shape[-1])),
            num_heads=heads,
            num_kv_heads=heads,
            transpose_k_heads=False,
        )
        q = attn._norm_rope(q, self.rope_cos.data, self.rope_sin.data)
        k = attn._norm_rope(k, self.rope_cos.data, self.rope_sin.data)
        attended = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=grid["attend"],
            is_causal=False,
            program_config=attn.sdpa_program_config,
            compute_kernel_config=attn.sdpa_compute_kernel_config,
            output_concat_heads=True,
        )
        attended = ttnn.reshape(attended, (windows, SEQ, dim))

        # The globals' softmax sums over this window's keys, per head: what weighs the window in the join.
        scores = ttnn.matmul(k, ttnn.transpose(q[:, :, WINDOW_TOKENS:, :], -2, -1))
        weight = ttnn.multiply(ttnn.exp(ttnn.multiply(scores, self.head_dim**-0.5)), grid["global_keys"])
        weight = ttnn.reshape(ttnn.permute(ttnn.sum(weight, dim=2), (0, 2, 1)), (1, 1, slots, heads))
        own = ttnn.reshape(attended[:, WINDOW_TOKENS:, :], (1, 1, slots, dim))
        own = ttnn.multiply(own, ttnn.matmul(weight, self._head_expand))
        joined = ttnn.matmul(grid["fold"], ttnn.concat([own, weight], dim=-1))
        for axis in (1, 0):
            joined = self.ccl_manager.all_gather(joined, dim=1, mesh_axis=axis, use_hyperparams=False)
            joined = ttnn.sum(joined, dim=1, keepdim=True)
        total = ttnn.matmul(joined[:, :, :, dim:], self._head_expand)
        # 1e-20: slots past the clip's last block have no keys, and stay zero.
        global_attended = ttnn.multiply(joined[:, :, :, :dim], ttnn.reciprocal(ttnn.add(total, 1e-20)))

        x = _proj_add_residual(attn.to_out, attended[:, :WINDOW_TOKENS, :], x, attn._ones_gate, self.mesh_device)
        x = _proj_add_residual(block.ff2, block.ff1(block.norm2(x)), x, block._ones_gate, self.mesh_device)
        g = ttnn.add(g, attn.to_out(global_attended))
        g = ttnn.add(g, block.ff2(block.ff1(block.norm2(g))))
        return x, g

    def forward(self, tokens: ttnn.Tensor, layout: SolLayout) -> ttnn.Tensor:
        """``tokens [windows, 1280, 24]`` per chip on the unshifted grid -> ``[windows, 1280, 3072]`` on the
        last layer's grid."""
        tables = self.device_tables(layout)
        x = self.proj_in(tokens)
        g = ttnn.embedding(tables["globals"], self.register_tokens.data, layout=ttnn.TILE_LAYOUT)
        g = ttnn.reshape(g, (1, 1, layout.num_globals, self.dim))
        for number, block in enumerate(self.transformer_blocks):
            grid = tables[number % 2]
            if number:
                x = self.exchange(x, layout, grid["exchange"], number % 2)
            x, g = self.layer(block, x, g, grid)
        return self.proj_out(self.norm_out(x))


class SolH3Vae:
    """Sol-H3-VAE's decoder behind ``MiniMaxH3Vae.decode``'s float contract: the de-normalized latent
    ``(1, 24, T, H, W)`` in, the clip ``(1, 3, frames, H * 16, W * 16)`` out."""

    def __init__(self, *, mesh_device, ccl_manager, pixel_denorm=None, readback_uint8: bool = False) -> None:
        if readback_uint8 and pixel_denorm is None:
            raise ValueError("readback_uint8 needs pixel_denorm; the uint8 cast maps [-1, 1]")
        self.mesh_device = mesh_device
        self.pixel_denorm = pixel_denorm
        self.readback_uint8 = readback_uint8
        self.log_profile = True
        self.last_decode_profile: dict[str, float] = {}
        self.decoder = SolH3Decoder(mesh_device=mesh_device, ccl_manager=ccl_manager)

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        """Load the checkpoint as published (``sol_h3_vae.safetensors``)."""
        mapped = sol_device_state(state, num_heads=self.decoder.num_heads, head_dim=self.decoder.head_dim)
        if self.pixel_denorm is not None:
            _fold_pixel_denorm(mapped, self.pixel_denorm, OUT_CHANNELS)
        self.decoder.load_torch_state_dict(mapped)

    def decode(self, z_BCTHW: torch.Tensor, *, output_type: str = "float", on_frames=None) -> torch.Tensor:
        if output_type != "float" or on_frames is not None:
            raise NotImplementedError("the Sol-H3-VAE decoder returns whole clips as output_type='float' only")
        channels, frames, height, width = z_BCTHW.shape[1:]
        rows, cols = tuple(self.mesh_device.shape)
        layout = SolLayout(frames, height, width, mesh_rows=rows, mesh_cols=cols)
        self.decoder.device_tables(layout)

        marks = [time.perf_counter()]
        tokens = z_BCTHW[0].permute(1, 2, 3, 0).reshape(-1, channels).float()
        tokens = gather_tokens(tokens, layout.token_index(0)).flatten(0, 1)
        tokens = _on_mesh(tokens, self.mesh_device, shard=True)
        marks.append(time.perf_counter())
        out = self.decoder(tokens, layout)
        if self.readback_uint8:
            out = float_to_uint8(out)
        ttnn.synchronize_device(self.mesh_device)
        marks.append(time.perf_counter())
        out = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=0))
        marks.append(time.perf_counter())
        last_grid = (len(self.decoder.transformer_blocks) - 1) % 2
        out = out.view(layout.chips, layout.num_windows, WINDOW_TOKENS, -1)
        out = scatter_tokens(out, layout.token_index(last_grid), frames * height * width)
        video = unpatchify(out[None], num_frames=frames, height=height, width=width)[:, :, frame_keep(frames)]
        marks.append(time.perf_counter())

        upload, device, readback, assembly = (after - before for before, after in zip(marks, marks[1:]))
        self.last_decode_profile = {"upload": upload, "device": device, "readback": readback, "assembly": assembly}
        if self.log_profile:
            logger.info(
                f"Sol-H3-VAE decode of {frames} latents {height}x{width}: {upload:.3f} s upload, {device:.3f} s on "
                f"the mesh, {readback:.3f} s read-back, {assembly:.3f} s host assembly"
            )
        return video
