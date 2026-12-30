# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""2D RoPE tables on device: `Rope2DPosEmbRepeated` + `apply_rope` in the reference.

The reference rotates adjacent (x0, x1) pairs by a complex multiply in fp32. That equals
`x * cos + (x @ trans_mat) * sin` with cos/sin repeated per pair and `trans_mat` mapping
(x0, x1) -> (-x1, x0), which is what `ttnn.experimental.rotary_embedding_llama` computes
(`tests.host_prep.rope_cos_sin` / `rotate_pairs`). The tables are shared by every layer
and head, so they are built once per image. Their rows are in window order, like the activations
(`tests.host_prep.to_window_order`).

The tables are `DeviceInput`s: written in place for each image, so a trace can replay them.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

import ttnn

from .bucket_config import TILE_SIZE
from .device_input import DeviceInput
from .model_config import MoonViTConfig, VisionParallel


def rot_transformation_mat() -> torch.Tensor:
    """[1, 1, 32, 32] tile with `x @ m == tests.host_prep.rotate_pairs(x)` per 32 lanes, the `trans_mat` of
    `rotary_embedding_llama`."""
    m = torch.zeros(1, 1, TILE_SIZE, TILE_SIZE)
    even, odd = torch.arange(0, TILE_SIZE, 2), torch.arange(1, TILE_SIZE, 2)
    m[..., even, odd] = 1
    m[..., odd, even] = -1
    return m


class RopeTensors(NamedTuple):
    cos: ttnn.Tensor  # [1, 1, S/sp, head_dim], split along the sequence like the activations
    sin: ttnn.Tensor
    trans_mat: ttnn.Tensor  # [1, 1, 32, 32], replicated


class TT_Rope:
    """The tables of one bucket, `padded_length` rows long."""

    def __init__(
        self, config: MoonViTConfig, *, padded_length: int, mesh_device: ttnn.MeshDevice, parallel: VisionParallel
    ) -> None:
        table_shape = (1, 1, padded_length, config.head_dim)
        self.cos = DeviceInput(table_shape, mesh_device=mesh_device, sp_axis=parallel.sp_axis)
        self.sin = DeviceInput(table_shape, mesh_device=mesh_device, sp_axis=parallel.sp_axis)
        self.trans_mat = DeviceInput((1, 1, TILE_SIZE, TILE_SIZE), mesh_device=mesh_device, sp_axis=None)

    def write(self, cos: torch.Tensor, sin: torch.Tensor) -> RopeTensors:
        """Fill the first rows of the tables from cos/sin [n, head_dim], n up to the table length: whole tables from
        `tests.host_prep.rope_tables`, or the image's rows from `host_fill.rope_window_rows`. The rest are zero."""
        if self.trans_mat.tensor is None:
            self.trans_mat.write(rot_transformation_mat())
        self.cos.write_rows(cos)
        self.sin.write_rows(sin)
        return self.tensors()

    def tensors(self) -> RopeTensors:
        """The tables as the last write left them."""
        return RopeTensors(self.cos.tensor, self.sin.tensor, self.trans_mat.tensor)
