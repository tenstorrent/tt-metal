# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-H3-VAE's mesh layout on CPU: the mesh algorithm in torch against the decoder's definition.

``dense_reference`` is Sol-H3-VAE as its model code defines it, every token against every token with no
windows laid out. ``mesh_decode`` is what the device decoder runs, op for op, from the same tables and the
same remapped weights: per-chip windows, the shift as a neighbour pad plus a row gather, the globals merged
over the mesh.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from ....models.vae.minimax_h3.rope_minimax_h3 import permuted_rotate, reference_rotate, rope_tables
from ....models.vae.sol_h3.layout_sol_h3 import (
    BLOCK,
    GLOBALS,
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

EPS = 1e-5
HEADS, HEAD_DIM, CHANNELS, LAYERS = 2, 16, 4, 3
DIM = HEADS * HEAD_DIM
# (latent frames, token rows, token columns), (mesh rows, mesh columns)
SMALL = [((7, 10, 18), (2, 2)), ((12, 10, 8), (2, 1)), ((11, 24, 10), (3, 3))]
FULL = ((72, 48, 84), (4, 8))


def _rms(x, weight=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return y if weight is None else y * weight


def _checkpoint(seed=0):
    """Random weights under the Sol-H3-VAE checkpoint's key names."""
    generator = torch.Generator().manual_seed(seed)
    rand = lambda *shape, scale=1.0: torch.randn(*shape, generator=generator, dtype=torch.float64) * scale
    state = {
        "post_quant_conv.weight": rand(CHANNELS, CHANNELS, 1, 1, 1, scale=0.5),
        "post_quant_conv.bias": rand(CHANNELS, scale=0.1),
        "x_embedder.weight": rand(DIM, CHANNELS, scale=0.5),
        "x_embedder.bias": rand(DIM, scale=0.1),
        "register_tokens": rand(1, GLOBALS - 1, DIM),
        "norm_out.weight": 1 + rand(DIM, scale=0.1),
        "norm_out.bias": rand(DIM, scale=0.1),
        "proj_out.weight": rand(48, DIM, scale=0.2),
        "proj_out.bias": rand(48, scale=0.1),
    }
    for layer in range(LAYERS):
        prefix = f"blocks.{layer}."
        state |= {
            prefix + "norm1.weight": 1 + rand(DIM, scale=0.1),
            prefix + "norm2.weight": 1 + rand(DIM, scale=0.1),
            prefix + "scale1": rand(DIM, scale=0.5),
            prefix + "scale2": rand(DIM, scale=0.5),
            prefix + "attn.to_qkv.weight": rand(3 * DIM, DIM, scale=0.4),
            prefix + "attn.to_qkv.bias": rand(3 * DIM, scale=0.1),
            prefix + "attn.to_out.weight": rand(DIM, DIM, scale=0.2),
            prefix + "attn.to_out.bias": rand(DIM, scale=0.1),
            prefix + "ff.w1.weight": rand(8 * DIM, DIM, scale=0.2),
            prefix + "ff.w1.bias": rand(8 * DIM, scale=0.1),
            prefix + "ff.w2.weight": rand(DIM, 4 * DIM, scale=0.1),
            prefix + "ff.w2.bias": rand(DIM, scale=0.1),
        }
    return state


def dense_reference(state, latents):
    channels, frames, height, width = latents.shape
    x = latents.permute(1, 2, 3, 0).reshape(-1, channels)
    x = x @ state["post_quant_conv.weight"].flatten(1).T + state["post_quant_conv.bias"]
    x = x @ state["x_embedder.weight"].T + state["x_embedder.bias"]
    blocks = math.ceil(frames / BLOCK)
    g = torch.cat([state["register_tokens"][0], x.new_zeros(1, DIM)]).repeat(blocks, 1)
    global_block = torch.arange(blocks).repeat_interleave(GLOBALS)
    t, h, w = (
        axis.reshape(-1)
        for axis in torch.meshgrid(torch.arange(frames), torch.arange(height), torch.arange(width), indexing="ij")
    )
    cos, sin = (
        table.double()
        for table in rope_tables(
            BLOCK, WINDOW, WINDOW, num_suffix_tokens=0, attention_head_dim=HEAD_DIM, permuted=False
        )
    )
    for layer in range(LAYERS):
        weights = {key.split(".", 2)[2]: value for key, value in state.items() if key.startswith(f"blocks.{layer}.")}
        time_shift, space_shift = (TIME_SHIFT, SPACE_SHIFT) if layer % 2 else (0, 0)
        shifted_t, shifted_h, shifted_w = t + time_shift, h + space_shift, w + space_shift
        time_window = shifted_t // BLOCK
        window = (time_window * 1000 + shifted_h // WINDOW) * 1000 + shifted_w // WINDOW
        local = (shifted_t % BLOCK * WINDOW + shifted_h % WINDOW) * WINDOW + shifted_w % WINDOW
        first_block = (time_window * BLOCK - time_shift).clamp(min=0) // BLOCK
        last_block = ((time_window + 1) * BLOCK - time_shift - 1).clamp(max=frames - 1) // BLOCK

        def heads_of(rows):
            qkv = _rms(rows, weights["norm1.weight"]) @ weights["attn.to_qkv.weight"].T + weights["attn.to_qkv.bias"]
            q, k, v = qkv.view(-1, HEADS, 3, HEAD_DIM).permute(2, 1, 0, 3)
            return _rms(q), _rms(k), v

        (q, k, v), (global_q, global_k, global_v) = heads_of(x), heads_of(g)
        q, k = reference_rotate(q, cos[local], sin[local]), reference_rotate(k, cos[local], sin[local])
        keys, values = torch.cat([k, global_k], dim=1), torch.cat([v, global_v], dim=1)
        token_mask = torch.cat(
            [
                window[:, None] == window[None, :],
                (first_block[:, None] == global_block) | (last_block[:, None] == global_block),
            ],
            dim=1,
        )
        global_mask = torch.cat([global_block[:, None] == t // BLOCK, global_block[:, None] == global_block], dim=1)

        def attend(query, mask):
            scores = (query @ keys.transpose(-1, -2) / HEAD_DIM**0.5).masked_fill(~mask, -math.inf)
            return (torch.softmax(scores, dim=-1) @ values).transpose(0, 1).reshape(-1, DIM)

        def project(rows):
            return (rows @ weights["attn.to_out.weight"].T + weights["attn.to_out.bias"]) * weights["scale1"]

        def feed_forward(rows):
            hidden = _rms(rows, weights["norm2.weight"]) @ weights["ff.w1.weight"].T + weights["ff.w1.bias"]
            gate, up = hidden.chunk(2, dim=-1)
            return ((F.silu(gate) * up) @ weights["ff.w2.weight"].T + weights["ff.w2.bias"]) * weights["scale2"]

        x, g = x + project(attend(q, token_mask)), g + project(attend(global_q, global_mask))
        x, g = x + feed_forward(x), g + feed_forward(g)
    x = F.layer_norm(x, (DIM,), state["norm_out.weight"], state["norm_out.bias"], EPS)
    return x @ state["proj_out.weight"].T + state["proj_out.bias"]


def _exchange(x, layout, to_parity):
    """The device's shift: replicate-padded neighbour rows in time and height, then the row gather."""
    length, channels = layout.time_windows * BLOCK, x.shape[-1]
    box = x.view(layout.rows, layout.cols, layout.width_windows, length, WINDOW, WINDOW, channels)
    canvas = box.permute(2, 1, 3, 0, 4, 5, 6).reshape(
        layout.width_windows, layout.cols * length, layout.rows * WINDOW, WINDOW, channels
    )
    time_rows = (torch.arange(layout.cols * length + TIME_SHIFT) - TIME_SHIFT * to_parity).clamp(
        0, layout.cols * length - 1
    )
    height_rows = (torch.arange(layout.rows * WINDOW + SPACE_SHIFT) - SPACE_SHIFT * to_parity).clamp(
        0, layout.rows * WINDOW - 1
    )
    canvas = canvas[:, time_rows][:, :, height_rows]
    index = layout.exchange_index(to_parity)
    chips = [
        canvas[
            :, col * length : (col + 1) * length + TIME_SHIFT, row * WINDOW : (row + 1) * WINDOW + SPACE_SHIFT
        ].reshape(-1, channels)[index]
        for row in range(layout.rows)
        for col in range(layout.cols)
    ]
    return torch.stack(chips).view(layout.chips, layout.num_windows, WINDOW_TOKENS, channels)


def mesh_decode(state, latents, layout):
    dev = sol_device_state(state, num_heads=HEADS, head_dim=HEAD_DIM)
    channels = latents.shape[0]
    x = gather_tokens(latents.permute(1, 2, 3, 0).reshape(-1, channels), layout.token_index(0))
    x = x @ dev["proj_in.weight"].T + dev["proj_in.bias"]
    g = dev["register_tokens"][0, 0][layout.globals_index()]
    cos, sin = (
        table.double()
        for table in rope_tables(BLOCK, WINDOW, WINDOW, num_suffix_tokens=SUFFIX, attention_head_dim=HEAD_DIM)
    )
    expand = torch.eye(HEADS, dtype=torch.float64).repeat_interleave(HEAD_DIM, dim=1)
    for layer in range(LAYERS):
        weights = {
            key.split(".", 2)[2]: value for key, value in dev.items() if key.startswith(f"transformer_blocks.{layer}.")
        }
        if layer:
            x = _exchange(x, layout, layer % 2)
        tables = layout.tables(layer % 2)
        rows = torch.cat([x, g[tables.suffix_index]], dim=2)
        qkv = _rms(rows, weights["norm1.weight"]) @ weights["attn.to_qkv.weight"].T + weights["attn.to_qkv.bias"]
        q, k, v = qkv.view(*rows.shape[:3], 3, HEADS, HEAD_DIM).permute(3, 0, 1, 4, 2, 5)
        q, k = permuted_rotate(_rms(q), cos, sin), permuted_rotate(_rms(k), cos, sin)
        scores = q @ k.transpose(-1, -2) / HEAD_DIM**0.5
        attended = torch.softmax(scores.masked_fill(~tables.attend.unsqueeze(2), -math.inf), dim=-1) @ v
        attended = attended.transpose(2, 3).flatten(-2)

        # A block's globals read all its tokens: each window's result weighted by its softmax sum, added up.
        weight = (scores[..., WINDOW_TOKENS:, :].exp() * tables.global_keys.unsqueeze(2)).sum(-1).transpose(2, 3)
        parts = torch.cat([attended[:, :, WINDOW_TOKENS:] * (weight @ expand), weight], dim=-1).flatten(1, 2)
        total = (tables.fold.double() @ parts).sum(0)
        global_attended = total[:, :DIM] / (total[:, DIM:] @ expand + 1e-20)

        def project(rows):
            return rows @ weights["attn.to_out.weight"].T + weights["attn.to_out.bias"]

        def feed_forward(rows):
            hidden = _rms(rows, weights["norm2.weight"]) @ weights["ff1.weight"].T + weights["ff1.bias"]
            up, gate = hidden.chunk(2, dim=-1)
            return (up * F.silu(gate)) @ weights["ff2.weight"].T + weights["ff2.bias"]

        x, g = x + project(attended[:, :, :WINDOW_TOKENS]), g + project(global_attended)
        x, g = x + feed_forward(x), g + feed_forward(g)
    x = F.layer_norm(x, (DIM,), dev["norm_out.weight"], dev["norm_out.bias"], EPS)
    out = x @ dev["proj_out.weight"].T + dev["proj_out.bias"]
    return scatter_tokens(out, layout.token_index((LAYERS - 1) % 2), math.prod(layout.shape))


def _layout(shape, mesh):
    return SolLayout(*shape, mesh_rows=mesh[0], mesh_cols=mesh[1])


@pytest.mark.parametrize("shape, mesh", [*SMALL, FULL])
def test_layout_places_every_token_once(shape, mesh):
    layout = _layout(shape, mesh)
    for parity in (0, 1):
        index = layout.token_index(parity)
        assert sorted(index[index >= 0].tolist()) == list(range(math.prod(shape)))


@pytest.mark.parametrize("shape, mesh", [*SMALL, FULL])
def test_exchange_moves_tokens_to_the_other_grid(shape, mesh):
    layout = _layout(shape, mesh)
    ids = torch.arange(1, math.prod(shape) + 1).view(-1, 1)
    for to_parity in (1, 0):
        moved = _exchange(gather_tokens(ids, layout.token_index(1 - to_parity)), layout, to_parity)
        target = layout.token_index(to_parity)
        assert torch.equal(moved[target >= 0], gather_tokens(ids, target)[target >= 0])


def test_full_clip_layout_on_the_4x8_mesh(expect_error):
    layout = _layout(*FULL)
    assert (layout.time_windows, layout.width_windows, layout.num_windows) == (2, 6, 12)
    assert (layout.num_blocks, layout.num_globals) == (15, 96)
    assert layout.exchange_index(1).shape == (12 * WINDOW_TOKENS,)
    assert int(frame_keep(72).sum()) == 243
    with expect_error(ValueError, "mesh rows"):
        SolLayout(72, 64, 84, mesh_rows=4, mesh_cols=8)


@pytest.mark.parametrize("shape, mesh", SMALL)
def test_tables_keep_every_softmax_finite_and_fold_each_global_slot_once(shape, mesh):
    layout = _layout(shape, mesh)
    for parity in (0, 1):
        tables = layout.tables(parity)
        assert tables.attend.shape[-2:] == (SEQ, SEQ) and tables.attend.any(-1).all()
        used = layout.num_blocks * GLOBALS
        assert (tables.fold.sum(1) <= 1).all() and (tables.fold[:, :used].sum((0, 2)) >= 1).all()
        assert not tables.fold[:, used:].any()


@pytest.mark.parametrize("shape, mesh", SMALL)
def test_mesh_algorithm_matches_dense_reference(shape, mesh):
    state = _checkpoint()
    latents = torch.randn(CHANNELS, *shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    expected = dense_reference(state, latents)
    actual = mesh_decode(state, latents, _layout(shape, mesh))
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-7)
