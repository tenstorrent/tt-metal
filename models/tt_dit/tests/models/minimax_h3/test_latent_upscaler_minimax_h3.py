# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The learned latent upscaler's folded weights and resize matrices against the net as its file lays it out."""

import pytest
import torch
import torch.nn.functional as F

from ....models.vae.minimax_h3.latent_upscaler_minimax_h3 import (
    BLOCKS,
    bilinear,
    chip_shapes,
    fold_state,
    pad_frames,
    scale_norms,
    share_rows,
)

C = 64


def _file_state() -> dict[str, torch.Tensor]:
    """Random weights under the file's names and shapes, at 64 channels."""
    shapes = {"resizer.conv_in": (C, 24, 3, 3), "resizer.conv_out": (24, C, 3, 3), "resizer.norm_out": (C,)}
    shapes |= {"resizer.embed.linear.0": (C, 96), "resizer.embed.linear.2": (C, C)}
    for p in (f"resizer.{stage}_blocks.{i}." for stage in ("in", "out") for i in range(BLOCKS)):
        shapes |= {p + "in_layers.0": (C,), p + "in_layers.2": (C, C, 3, 3), p + "emb_layers.1": (2 * C, C)}
        shapes |= {p + "out_norm": (C,), p + "out_layers.2": (C, C, 3, 3)}
    for p in ("temporal_blocks.0.", "temporal_blocks.1."):
        shapes |= {p + "norm": (C,), p + "dwconv": (C, 1, 5, 1, 1), p + "pwconv": (C, C, 1, 1, 1)}
    gen, state = torch.Generator().manual_seed(0), {}
    for name, shape in shapes.items():
        state[f"upscaler.{name}.weight"] = torch.randn(shape, generator=gen) * (0.05 if len(shape) > 1 else 1.0)
        state[f"upscaler.{name}.bias"] = torch.randn(shape[0], generator=gen) * 0.1
    return state


def _reference(state, x, size):
    """The net as the file lays it out: blocks that take the scale embedding, a depthwise then a 1x1x1 conv."""
    sd = {k.removeprefix("upscaler."): v for k, v in state.items()}
    gn = lambda v, p: F.silu(F.group_norm(v, 32, sd[p + ".weight"], sd[p + ".bias"], eps=1e-5))  # noqa: E731
    conv = lambda v, p: F.conv2d(v, sd[p + ".weight"], sd[p + ".bias"], padding=1)  # noqa: E731
    lin = lambda v, p: F.linear(v, sd[p + ".weight"], sd[p + ".bias"])  # noqa: E731
    octaves = 2.0 ** torch.arange(16)[None]
    scales = (size[0] / x.shape[3], size[1] / x.shape[4], 0.0)
    emb = torch.cat([fn(s * octaves) for s in scales for fn in (torch.sin, torch.cos)], dim=1)
    emb = F.silu(lin(F.silu(lin(emb, "resizer.embed.linear.0")), "resizer.embed.linear.2"))
    h = conv(x[0].transpose(0, 1), "resizer.conv_in")
    for k, stage in enumerate(("in", "out")):
        for i in range(BLOCKS):
            p = f"resizer.{stage}_blocks.{i}."
            scale, shift = lin(emb, p + "emb_layers.1")[..., None, None].chunk(2, dim=1)
            y = conv(gn(h, p + "in_layers.0"), p + "in_layers.2")
            y = F.group_norm(y, 32, sd[p + "out_norm.weight"], sd[p + "out_norm.bias"], eps=1e-5)
            h = h + conv(F.silu(y * (1 + scale) + shift), p + "out_layers.2")
            if i % 2 == 0:
                p = f"temporal_blocks.{k}."
                y = gn(h, p + "norm").transpose(0, 1)[None]
                y = F.conv3d(y, sd[p + "dwconv.weight"], sd[p + "dwconv.bias"], padding=(2, 0, 0), groups=C)
                h = h + F.conv3d(y, sd[p + "pwconv.weight"], sd[p + "pwconv.bias"])[0].transpose(0, 1)
        if stage == "in":
            h = F.interpolate(h, size=size, mode="bilinear")
    return conv(gn(h, "resizer.norm_out"), "resizer.conv_out").transpose(0, 1)[None]


def _folded(state, x, size, chips=4, cols=1):
    """The mesh module's steps in torch: the folded state, the resize as each of `chips` rows of chips does it, and the
    frames padded to fill `cols` columns of chips, with the pad's features zeroed before each conv over frames. Target
    rows that do not fill the chips end in zero rows, which the norms neither count nor fill."""
    frames = x.shape[2]
    x, keep = pad_frames(x, cols)
    keep = 1.0 if keep is None else keep.float()[:, None, None, None]
    sd = fold_state(state) | scale_norms(state, size[0] / x.shape[3], size[1] / x.shape[4])

    def gn(v, p):
        own = size[0] if v.shape[2] > size[0] else v.shape[2]
        out = F.silu(F.group_norm(v[:, :, :own], 32, sd[p + ".weight"], sd[p + ".bias"], eps=1e-5))
        return F.pad(out, (0, 0, 0, v.shape[2] - own))

    def conv(v, p):
        weight = sd[p + ".weight"]
        pad = [k // 2 for k in weight.shape[2:]]
        return F.conv3d(v.transpose(0, 1)[None], weight, sd[p + ".bias"], padding=pad)[0].transpose(0, 1)

    h = conv(F.pad(x[0].transpose(0, 1), (0, 0, 0, 0, 0, 8)), "conv_in")
    for stage in ("in", "out"):
        for i in range(BLOCKS):
            p = f"{stage}_blocks.{i}."
            h = h + conv(gn(conv(gn(h, p + "norm1"), p + "conv1"), p + "norm2"), p + "conv2")
            h = h + conv(gn(h, f"{stage}_temporal.norm") * keep, f"{stage}_temporal.conv") if i % 2 == 0 else h
        if stage == "in" and (
            h.shape[2] % chips or size[0] % chips
        ):  # the rows whole on every chip: each takes its share of the target's
            to_rows = share_rows(bilinear(size[0], h.shape[2]), chips)
            h = torch.cat([matrix @ h for matrix in to_rows], dim=2) @ bilinear(size[1], h.shape[3]).T
        elif stage == "in":
            rows, haloed = h.shape[2] // chips, F.pad(h, (0, 0, 1, 1), mode="replicate")
            to_rows = bilinear(size[0] // chips, rows, halo=1)
            h = torch.cat([to_rows @ haloed[:, :, i * rows : (i + 1) * rows + 2] for i in range(chips)], dim=2)
            h = h @ bilinear(size[1], h.shape[3]).T
    return conv(gn(h, "norm_out"), "conv_out")[:frames, :24, : size[0]].transpose(0, 1)[None]


# (8, ...): a height that splits over the four chips; 30 and 26: one that does not, the rows whole on every chip;
# (.., (42, ..)): a target that does not
@pytest.mark.parametrize(
    "rows, size",
    [(8, (12, 18)), (8, (16, 20)), (8, (8, 12)), (30, (48, 16)), (26, (48, 22)), (28, (42, 18)), (8, (13, 18))],
)
def test_the_folded_weights_and_the_resize_matrices_give_the_files_net(rows, size):
    state, x = _file_state(), torch.randn(1, 24, 8, rows, 12, generator=torch.Generator().manual_seed(1))
    reference, folded = _reference(state, x, size), _folded(state, x, size)
    assert folded.shape == (1, 24, 8, *size)
    assert (folded - reference).abs().max() < 1e-4 * reference.abs().max()


@pytest.mark.parametrize("frames", [37, 47, 57])  # 5 s, 6 s and 8 s: 3, 1 and 7 frames of padding on 8 columns
def test_frames_that_do_not_fill_the_mesh_columns_come_out_as_the_files_net_gives_them(frames):
    state, x = _file_state(), torch.randn(1, 24, frames, 8, 12, generator=torch.Generator().manual_seed(1))
    reference, folded = _reference(state, x, (12, 18)), _folded(state, x, (12, 18), cols=8)
    assert folded.shape == reference.shape == (1, 24, frames, 12, 18)
    assert (folded - reference).abs().max() < 1e-4 * reference.abs().max()


def test_a_height_that_does_not_split_stays_whole_on_every_chip():
    """640x480 before 1024x768, 736x416 before 1344x768 and 1024x448 before 1536x672; a height that splits is
    shared out as before."""
    assert chip_shapes(72, 30, 40, (48, 64), (4, 8)) == ((9, 30, 40), (9, 12, 64), True)
    assert chip_shapes(72, 26, 46, (48, 84), (4, 8)) == ((9, 26, 46), (9, 12, 84), True)
    assert chip_shapes(72, 32, 56, (48, 84), (4, 8)) == ((9, 8, 56), (9, 12, 84), False)
    assert chip_shapes(72, 28, 64, (42, 96), (4, 8)) == ((9, 28, 64), (9, 11, 96), True)
