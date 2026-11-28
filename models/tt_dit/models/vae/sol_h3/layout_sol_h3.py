# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-H3-VAE on a mesh, in pure torch: which token sits where, and the tables the device decoder gathers by.

Sol-H3-VAE (https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) decodes a whole clip with window
attention: windows of 5 latents x 16 x 16 tokens, shifted by (2, 8, 8) on odd layers, plus 5 global tokens
per 5-latent block that every window of the block reads and that read every token of the block.

The mesh splits time over its columns and height over its rows; each chip holds every width window. A chip
then holds the same number of windows in both grids, and a shift moves a token at most one chip left or up.
Window ``n = width_window * time_windows + time_window``; a window's tokens are ordered ``(t, h, w)``, so a
chip's ``[windows, 1280, C]`` is also the box ``[width_windows, time_windows * 5, 16, 16, C]``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from ..minimax_h3.rope_minimax_h3 import head_lane_permutation

WINDOW = 16
BLOCK = 5
SPACE_SHIFT = 8
TIME_SHIFT = 2
WINDOW_TOKENS = BLOCK * WINDOW * WINDOW
GLOBALS = 5  # 4 register tokens and the class token, per 5-latent block
SUFFIX = 32  # global rows appended to a window: one tile, two blocks of GLOBALS used
SEQ = WINDOW_TOKENS + SUFFIX
FRAMES_TO_TRIM = 3


class GridTables(NamedTuple):
    attend: torch.Tensor  # bool [chips, windows, SEQ, SEQ]: keys each row may read
    global_keys: torch.Tensor  # bool [chips, windows, SUFFIX, SEQ]: keys that count for a global row
    suffix_index: torch.Tensor  # long [chips, windows, SUFFIX]: row of the globals behind each suffix slot
    fold: torch.Tensor  # float [chips, globals, windows * SUFFIX]: sums suffix slots into their global row


class SolLayout:
    def __init__(self, num_frames: int, height: int, width: int, *, mesh_rows: int, mesh_cols: int) -> None:
        if math.ceil((height + SPACE_SHIFT) / WINDOW) > mesh_rows:
            raise ValueError(f"{height} token rows need more than {mesh_rows} mesh rows of {WINDOW}")
        self.shape = (num_frames, height, width)
        self.rows, self.cols = mesh_rows, mesh_cols
        self.chips = mesh_rows * mesh_cols
        self.num_blocks = math.ceil(num_frames / BLOCK)
        self.time_windows = math.ceil(math.ceil((num_frames + TIME_SHIFT) / BLOCK) / mesh_cols)
        self.width_windows = math.ceil((width + SPACE_SHIFT) / WINDOW)
        self.num_windows = self.width_windows * self.time_windows
        self.num_globals = math.ceil(self.num_blocks * GLOBALS / 32) * 32

    def token_index(self, parity: int) -> torch.Tensor:
        """long [chips, windows, 1280]: flat ``(t, h, w)`` index of the token in each slot, -1 for padding."""
        frames, height, width = self.shape
        axis = lambda n, dim: torch.arange(n).view([-1 if d == dim else 1 for d in range(7)])
        row, col = axis(self.rows, 0), axis(self.cols, 1)
        width_window, time_window = axis(self.width_windows, 2), axis(self.time_windows, 3)
        t = (col * self.time_windows + time_window) * BLOCK + axis(BLOCK, 4) - TIME_SHIFT * parity
        h = row * WINDOW + axis(WINDOW, 5) - SPACE_SHIFT * parity
        w = width_window * WINDOW + axis(WINDOW, 6) - SPACE_SHIFT * parity
        valid = (t >= 0) & (t < frames) & (h >= 0) & (h < height) & (w >= 0) & (w < width)
        index = ((t * height + h) * width + w).masked_fill(~valid, -1)
        return index.reshape(self.chips, self.num_windows, WINDOW_TOKENS)

    def window_blocks(self, parity: int) -> torch.Tensor:
        """long [chips, windows, 2]: the one or two 5-latent blocks a window's frames belong to, -1 for none."""
        frames = self.shape[0]
        slot = torch.arange(self.cols).view(-1, 1) * self.time_windows + torch.arange(self.time_windows)
        first = (slot * BLOCK - TIME_SHIFT * parity).clamp(min=0)
        last = ((slot + 1) * BLOCK - TIME_SHIFT * parity - 1).clamp(max=frames - 1)
        live = first <= last
        block0, block1 = first // BLOCK, last // BLOCK
        blocks = torch.stack([block0.masked_fill(~live, -1), block1.masked_fill(~live | (block1 == block0), -1)], -1)
        blocks = blocks.view(1, self.cols, 1, self.time_windows, 2)
        return blocks.expand(self.rows, -1, self.width_windows, -1, -1).reshape(self.chips, self.num_windows, 2)

    def tables(self, parity: int) -> GridTables:
        frames, height, width = self.shape
        index = self.token_index(parity)
        token_block = torch.div(index, BLOCK * height * width, rounding_mode="floor")
        slot_block = torch.full((self.chips, self.num_windows, SUFFIX), -1)
        slot_block[..., : 2 * GLOBALS] = self.window_blocks(parity).repeat_interleave(GLOBALS, dim=-1)
        used = slot_block >= 0
        suffix_index = (slot_block * GLOBALS + torch.arange(SUFFIX) % GLOBALS).masked_fill(~used, 0)

        # A block's globals read each other once: in the first window that carries them.
        flat = slot_block.reshape(-1)
        home = torch.zeros_like(flat, dtype=torch.bool)
        for block in range(self.num_blocks):
            start = int((flat == block).nonzero()[0])
            home[start : start + GLOBALS] = True
        home = home.view_as(slot_block)

        own_tokens = used.unsqueeze(-1) & (slot_block.unsqueeze(-1) == token_block.unsqueeze(-2))
        own_globals = home.unsqueeze(-1) & (slot_block.unsqueeze(-1) == slot_block.unsqueeze(-2))
        global_keys = torch.cat([own_tokens, own_globals], dim=-1)

        token_keys = torch.cat([index >= 0, used], dim=-1).unsqueeze(-2)
        attend = torch.cat([token_keys.expand(-1, -1, WINDOW_TOKENS, -1), global_keys], dim=-2)
        # A row with no key (padding windows, unused suffix slots) reads the suffix, so its softmax stays finite.
        attend[..., WINDOW_TOKENS:] |= ~attend.any(-1, keepdim=True)

        fold = torch.zeros(self.chips, self.num_globals, self.num_windows * SUFFIX)
        chip, window, slot = global_keys.any(-1).nonzero(as_tuple=True)
        fold[chip, suffix_index[chip, window, slot], window * SUFFIX + slot] = 1.0
        return GridTables(attend, global_keys, suffix_index, fold)

    def exchange_index(self, to_parity: int) -> torch.Tensor:
        """long [windows * 1280]: for each slot of grid ``to_parity``, its row in the other grid's padded box.

        The padded box is ``[width_windows, time_windows * 5 + 2, 16 + 8, 16, C]`` flattened to rows: the chip's
        own box with 2 time rows and 8 height rows of its neighbours, on the left going to the shifted grid
        and on the right coming back. The same on every chip.
        """
        axis = lambda n, dim: torch.arange(n).view([-1 if d == dim else 1 for d in range(5)])
        t = axis(self.time_windows, 1) * BLOCK + axis(BLOCK, 2) + (0 if to_parity else TIME_SHIFT)
        h = axis(WINDOW, 3) + (0 if to_parity else SPACE_SHIFT)
        w = axis(self.width_windows, 0) * WINDOW + axis(WINDOW, 4) + (-SPACE_SHIFT if to_parity else SPACE_SHIFT)
        inside = (w >= 0) & (w < self.width_windows * WINDOW)
        padded_t, padded_h = self.time_windows * BLOCK + TIME_SHIFT, WINDOW + SPACE_SHIFT
        row = ((torch.div(w, WINDOW, rounding_mode="floor") * padded_t + t) * padded_h + h) * WINDOW + w % WINDOW
        return (row * inside).reshape(-1)

    def globals_index(self) -> torch.Tensor:
        """long [globals]: row of the register table (4 register tokens, then zeros) behind each global."""
        slot = torch.arange(self.num_globals)
        return torch.where(slot < self.num_blocks * GLOBALS, slot % GLOBALS, GLOBALS - 1)


def gather_tokens(tokens: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``[N, C]`` -> ``[*index.shape, C]``; padding slots are zero."""
    return tokens[index.clamp(min=0)] * (index >= 0).unsqueeze(-1)


def scatter_tokens(slots: torch.Tensor, index: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """``[*index.shape, C]`` -> ``[N, C]``, the inverse of :func:`gather_tokens`."""
    out = slots.new_zeros(num_tokens, slots.shape[-1])
    out[index[index >= 0]] = slots[index >= 0]
    return out


def frame_keep(num_latent_frames: int) -> torch.Tensor:
    """bool [T * 4]: the reference drops the first 3 frames of every 5-latent block."""
    keep = torch.ones(num_latent_frames * 4, dtype=torch.bool)
    for start in range(0, num_latent_frames, BLOCK):
        keep[start * 4 : start * 4 + FRAMES_TO_TRIM] = False
    return keep


def sol_device_state(state: dict[str, torch.Tensor], *, num_heads: int, head_dim: int) -> dict[str, torch.Tensor]:
    """The Sol-H3-VAE checkpoint in the names and row orders the tt_dit layers load.

    ``to_qkv`` goes from per-head ``[q, k, v]`` rows to ``[Q, K, V]`` with q/k lanes in the fused RoPE op's
    order; SwiGLU's ``[gate | up]`` becomes tt_dit's ``[up | gate]``; ``scale1``/``scale2`` fold into the
    projections before them; ``post_quant_conv`` folds into ``x_embedder``.
    """
    lanes = head_lane_permutation(head_dim)
    post_weight = state["post_quant_conv.weight"].flatten(1)
    embed_weight = state["x_embedder.weight"]
    registers = state["register_tokens"][0]
    table = registers.new_zeros(1, 1, SUFFIX, registers.shape[-1])
    table[0, 0, : registers.shape[0]] = registers
    out = {
        "proj_in.weight": embed_weight @ post_weight,
        "proj_in.bias": embed_weight @ state["post_quant_conv.bias"] + state["x_embedder.bias"],
        "register_tokens": table,
        **{key: state[key] for key in ("norm_out.weight", "norm_out.bias", "proj_out.weight", "proj_out.bias")},
    }
    layer = 0
    while f"blocks.{layer}.scale1" in state:
        src, dst = f"blocks.{layer}.", f"transformer_blocks.{layer}."
        dim = state[src + "attn.to_qkv.weight"].shape[1]
        qkv_weight = state[src + "attn.to_qkv.weight"].view(num_heads, 3, head_dim, dim).transpose(0, 1).clone()
        qkv_bias = state[src + "attn.to_qkv.bias"].view(num_heads, 3, head_dim).transpose(0, 1).clone()
        qkv_weight[:2] = qkv_weight[:2].index_select(2, lanes)
        qkv_bias[:2] = qkv_bias[:2].index_select(2, lanes)
        out[dst + "attn.to_qkv.weight"] = qkv_weight.reshape(-1, dim)
        out[dst + "attn.to_qkv.bias"] = qkv_bias.reshape(-1)
        up_weight, up_bias = state[src + "ff.w1.weight"], state[src + "ff.w1.bias"]
        half = up_weight.shape[0] // 2
        out[dst + "ff1.weight"] = torch.cat([up_weight[half:], up_weight[:half]])
        out[dst + "ff1.bias"] = torch.cat([up_bias[half:], up_bias[:half]])
        for scale, name, source in (("scale1", "attn.to_out", "attn.to_out"), ("scale2", "ff2", "ff.w2")):
            gain = state[src + scale].reshape(-1)
            out[dst + name + ".weight"] = state[src + source + ".weight"] * gain.unsqueeze(-1)
            out[dst + name + ".bias"] = state[src + source + ".bias"] * gain
        out[dst + "norm1.weight"] = state[src + "norm1.weight"]
        out[dst + "norm2.weight"] = state[src + "norm2.weight"]
        layer += 1
    return out
