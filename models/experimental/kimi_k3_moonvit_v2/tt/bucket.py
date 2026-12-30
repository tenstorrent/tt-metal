# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""One bucket of the vision model on device: a padded length with everything that depends on it.

`TT_MoonViT_Vision_Model` builds a `Bucket` for each of `config.buckets` (`bucket_config.BucketConfig`). A bucket owns
its device inputs, its op configs and, once `trace.ModelTraces` has captured them, its traces. The modules, and so the
weights, are shared by every bucket. Ring attention's K/V gather buffers are per bucket too: `TT_CCL` keys them by
shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import ttnn

from . import host_fill
from .bucket_config import BucketConfig, OpConfigs
from .device_input import DeviceInput
from .model_config import MoonViTConfig, VisionParallel
from .rope import TT_Rope

if TYPE_CHECKING:
    from .trace import BucketTraces


class Bucket:
    """The device side of one `BucketConfig`. Each input is allocated on its first write and written in place after
    that (`DeviceInput`), so the bucket's traces can replay them."""

    def __init__(
        self,
        bucket_config: BucketConfig,
        config: MoonViTConfig,
        *,
        mesh_device: ttnn.MeshDevice,
        parallel: VisionParallel,
    ) -> None:
        self.bucket_config = bucket_config
        self.config = config
        # Row major: the patch embed tiles it on device (patch_embed.py).
        self.patches = DeviceInput(
            (1, 1, bucket_config.padded_length, config.padded_patch_dim),
            mesh_device=mesh_device,
            sp_axis=parallel.sp_axis,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        # fp32: added into the fp32 residual stream (patch_embed.py).
        self.pos_emb = DeviceInput(
            (1, 1, bucket_config.padded_length, config.hidden_size),
            mesh_device=mesh_device,
            sp_axis=parallel.sp_axis,
            dtype=ttnn.float32,
        )
        self.rope = TT_Rope(
            config, padded_length=bucket_config.padded_length, mesh_device=mesh_device, parallel=parallel
        )
        self.logical_n = DeviceInput(
            (1, 1, 1, 1), mesh_device=mesh_device, sp_axis=None, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        # The grid (t, h, w) whose position embeddings, RoPE tables and logical_n the chips hold, and the weight they
        # came from: an image or chunk of the same grid writes only its patches.
        self._grid: tuple[int, int, int] | None = None
        self._grid_weight: torch.Tensor | None = None
        # Set and released by `trace.ModelTraces`.
        self.traces: BucketTraces | None = None

    @property
    def padded_length(self) -> int:
        return self.bucket_config.padded_length

    @property
    def frame_counts(self) -> tuple[int, ...]:
        return self.bucket_config.frame_counts

    @property
    def op_configs(self) -> OpConfigs:
        return self.bucket_config.op_configs

    @property
    def allocated(self) -> bool:
        """Whether every input is on the chips. `write_grid` completes last."""
        return self._grid is not None

    def write_grid(self, t: int, h: int, w: int, weight: torch.Tensor) -> None:
        """Write the inputs that depend only on the grid, from the position table `weight`, unless the chips hold this
        grid's already, from this weight. `TT_MoonViT_Vision_Model.prepare_inputs` writes the patches before it."""
        if self._grid == (t, h, w) and self._grid_weight is weight:
            return
        self._grid = None  # until every write below has completed
        self.pos_emb.write_rows(host_fill.pos_embed_window_rows(self.config, weight, t, h, w))
        self.rope.write(*host_fill.rope_window_rows(self.config, t, h, w))
        self.logical_n.write(torch.tensor(t * h * w, dtype=torch.int64))
        self._grid, self._grid_weight = (t, h, w), weight

    def encoder_inputs(self) -> dict:
        """The arguments of `TT_MoonViT_Vision_Tower.encode`: `patches` [1, 1, S/sp, padded_patch_dim], `pos_emb`
        [1, 1, S/sp, hidden], `rope` and `logical_n` (the unpadded length t*h*w, [1, 1, 1, 1] uint32), S =
        `padded_length`, in window order, and the bucket's `op_configs`."""
        return {
            "patches": self.patches.tensor,
            "pos_emb": self.pos_emb.tensor,
            "rope": self.rope.tensors(),
            "logical_n": self.logical_n.tensor,
            "op_configs": self.op_configs,
        }
