# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The vision model: `KimiK3VisionModel` in the reference.

`TT_MoonViT_Vision_Tower` holds `MoonViT3dPretrainedModel`'s modules (patch embed, 27 blocks, final norm, patch
merger) and runs the first three (`encode`). `TT_MoonViT_Vision_Model` adds the projector (`mm_projector`) and runs
the merger and the projector after it (`merge_and_project`), so it maps image patches to language-model embeddings.

One still image or one video chunk (up to `pos_emb_time` frames of one size) per call. Its patches are put in
window order and padded to `config.max_patches` rows on the host (`host_prep.prepare_host_inputs`, built fast by
`host_fill`), written split along `sp_axis` into device inputs allocated once (`DeviceInput`, so a trace can replay
them), run through the tower, merger and projector, and gathered back with the padding dropped. The merged tokens
come out in the reference's order. Weights are replicated and activations are DRAM interleaved.

Child names match the reference, so `load_torch_state_dict(reference.state_dict())` loads it, and
`module.load_cached` caches it.
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn

from .ccl import ParallelFactor, TT_CCL, ccl_slot_for_layer
from . import host_fill, host_prep
from .device_input import DeviceInput
from .image_prep import check_pixels
from .model_config import MoonViTConfig, VisionParallel, compute_kernel_config, resolve_parallel
from .module import Module, ModuleList
from .patch_embed import TT_Patch_Embed
from .patch_merger import TT_Patch_Merger
from .projector import TT_Projector
from .rms_norm import RMSNorm
from .rope import RopeTensors, TT_Rope
from .vision_block import TT_Vision_Block

# The numpy dtypes that hold bf16 values bit for bit: their raw 16 bits, or ml_dtypes' bfloat16.
BF16_HOLDERS = ("uint16", "int16", "bfloat16")


def check_output_rows(rows: np.ndarray) -> None:
    """Raise unless `rows` can take `read_output`'s copy: a writable, C-contiguous, non-empty 2D numpy array of one of
    `BF16_HOLDERS`. TypeError for another type or dtype, ValueError for the rest."""
    if not isinstance(rows, np.ndarray) or rows.dtype.name not in BF16_HOLDERS:
        raise TypeError(
            f"rows must be a numpy array of {', '.join(BF16_HOLDERS)} that holds bf16 values,"
            f" got {getattr(rows, 'dtype', type(rows).__name__)}"
        )
    if rows.ndim != 2 or rows.shape[0] == 0 or not (rows.flags.c_contiguous and rows.flags.writeable):
        raise ValueError(
            f"rows must be a writable, C-contiguous [logical_n, C] array with logical_n > 0, got shape {rows.shape},"
            f" C-contiguous {rows.flags.c_contiguous}, writable {rows.flags.writeable}"
        )


class TT_MoonViT_Encoder(Module):
    def __init__(
        self, config: MoonViTConfig, *, mesh_device: ttnn.MeshDevice, parallel: VisionParallel, compute_kernel_config
    ) -> None:
        super().__init__()
        n = config.num_hidden_layers
        self.blocks = ModuleList(
            TT_Vision_Block(
                config,
                mesh_device=mesh_device,
                parallel=parallel,
                compute_kernel_config=compute_kernel_config,
                ccl_slot=ccl_slot_for_layer(layer, n),
            )
            for layer in range(n)
        )
        # Reads the fp32 residual stream, hands bf16 to the merger.
        self.final_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.norm_eps,
            mesh_device=mesh_device,
            compute_kernel_config=compute_kernel_config,
            output_dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(self, x: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor) -> ttnn.Tensor:
        """`MoonViT3dEncoder.forward`: every block, then the final norm. [1, 1, rows, hidden_size] ->
        the same shape. Each block's output is freed once the next has read it; `x` is left
        allocated: the caller owns it."""
        h = x
        for block in self.blocks:
            out = block(h, rope, logical_n)
            if h is not x:
                ttnn.deallocate(h)
            h = out
        out = self.final_layernorm(h)
        if h is not x:
            ttnn.deallocate(h)
        return out


class TT_MoonViT_Vision_Tower(Module):
    def __init__(
        self, config: MoonViTConfig, *, mesh_device: ttnn.MeshDevice, parallel: VisionParallel, compute_kernel_config
    ) -> None:
        super().__init__()
        self.patch_embed = TT_Patch_Embed(config, mesh_device=mesh_device, compute_kernel_config=compute_kernel_config)
        self.encoder = TT_MoonViT_Encoder(
            config, mesh_device=mesh_device, parallel=parallel, compute_kernel_config=compute_kernel_config
        )
        self.merger = TT_Patch_Merger(config)

    def encode(
        self, patches: ttnn.Tensor, pos_emb: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor
    ) -> ttnn.Tensor:
        """Patch embed, every block and the final norm -> bf16 [1, 1, S/sp, hidden], rows in window order. The same ops
        for a still image and for a video chunk of any t: the rows of every frame are attended to together."""
        embedded = self.patch_embed(patches, pos_emb)
        encoded = self.encoder(embedded, rope, logical_n)
        ttnn.deallocate(embedded)
        return encoded


class TT_MoonViT_Vision_Model(Module):
    def __init__(
        self,
        config: MoonViTConfig,
        *,
        mesh_device: ttnn.MeshDevice,
        sequence_parallel: ParallelFactor | None = None,
        ccl: TT_CCL | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mesh_device = mesh_device
        self.parallel = resolve_parallel(mesh_device, sequence_parallel, ccl, config)
        ckc = compute_kernel_config(mesh_device)
        self.rope = TT_Rope(config, mesh_device=mesh_device, parallel=self.parallel)
        self.vision_tower = TT_MoonViT_Vision_Tower(
            config, mesh_device=mesh_device, parallel=self.parallel, compute_kernel_config=ckc
        )
        self.mm_projector = TT_Projector(config, mesh_device=mesh_device, compute_kernel_config=ckc)
        sp_axis = self.parallel.sp_axis
        rows = config.max_patches
        # Row major: the patch embed tiles it on device (patch_embed.py).
        self.patches = DeviceInput(
            (1, 1, rows, config.padded_patch_dim),
            mesh_device=mesh_device,
            sp_axis=sp_axis,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        # fp32: added into the fp32 residual stream (patch_embed.py).
        self.pos_emb = DeviceInput(
            (1, 1, rows, config.hidden_size), mesh_device=mesh_device, sp_axis=sp_axis, dtype=ttnn.float32
        )
        self.logical_n = DeviceInput(
            (1, 1, 1, 1), mesh_device=mesh_device, sp_axis=None, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        # The grid (t, h, w) whose position embeddings, RoPE tables and logical_n the chips hold, and the weight they
        # came from: an image or chunk of the same grid writes only its patches.
        self._grid: tuple[int, int, int] | None = None
        self._grid_weight: torch.Tensor | None = None
        # read_output's host buffer for one chip's shard: (output shape, uint16 rows, host tensor that borrows them).
        # About 60 MB, held from the first one-chip read for the model's life.
        self._readback: tuple | None = None

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> dict:
        """Write the inputs of one image or one video chunk of t frames, split along `sp_axis`, into the same device
        tensors on every call: the values of `host_prep.prepare_host_inputs`, built only for the grid's rows
        (`host_fill`) and written into the staging buffers of the `DeviceInput`s, whose padding rows stay zero.

        Returns the arguments of `forward`: `patches` [1, 1, S/sp, padded_patch_dim], `pos_emb` [1, 1, S/sp, hidden],
        `rope`, `logical_n` (the unpadded length t*h*w, [1, 1, 1, 1] uint32), rows in window order, and `frames` = t.
        """
        weight = self._pos_emb_weight()
        t, h, w = host_prep.check_pixel_values(pixel_values, grid_thws, self.config)
        self.patches.fill_rows(
            t * h * w, lambda rows: host_fill.patch_values_into(rows, pixel_values, h, w, self.config, t)
        )
        return self._write_grid(t, h, w, weight)

    def prepare_image(self, pixels: np.ndarray) -> dict:
        """`prepare_inputs(*image_prep.pixels_to_patches(pixels, config))` from `image_prep.resize_image`'s uint8
        [H, W, 3] pixels, or a video chunk of t such frames [t, H, W, 3], with the same device inputs, bit for bit: the
        patches are normalized straight into their bf16 rows, with no float32 `pixel_values`."""
        weight = self._pos_emb_weight()
        t, h, w = check_pixels(pixels, self.config)
        self.patches.fill_rows(t * h * w, lambda rows: host_fill.normalized_patches_into(rows, pixels, self.config))
        return self._write_grid(t, h, w, weight)

    def _pos_emb_weight(self) -> torch.Tensor:
        weight = self.vision_tower.patch_embed.pos_emb_weight
        if weight is None:
            raise RuntimeError("weights not loaded; call load_torch_state_dict or load_cached first")
        return weight

    def _write_grid(self, t: int, h: int, w: int, weight: torch.Tensor) -> dict:
        """Write the inputs that depend only on the grid, unless the chips hold this grid's already, from these
        weights."""
        if self._grid != (t, h, w) or self._grid_weight is not weight:
            self._grid = None  # until every write below has completed
            self.pos_emb.write_rows(host_fill.PosEmbedTable(weight, self.config).window_rows(h, w, t))
            self.rope.write(*host_fill.rope_window_rows(self.config, h, w, t))
            self.logical_n.write(torch.tensor(t * h * w, dtype=torch.int64))
            self._grid, self._grid_weight = (t, h, w), weight
        return {
            "patches": self.patches.tensor,
            "pos_emb": self.pos_emb.tensor,
            "rope": self.rope.tensors(),
            "logical_n": self.logical_n.tensor,
            "frames": t,
        }

    def _data_coords(self, rows_per_chip: int, logical_n: int) -> list:
        """The mesh coordinates of the chips that hold rows 0..logical_n-1, in order: the first line of chips along
        `sp_axis`, cut at the last chip with real rows; any other lines hold replicas. Without sequence parallelism,
        the first replica."""
        sp_axis = self.parallel.sp_axis
        if sp_axis is None:
            return [ttnn.MeshCoordinate(0, 0)]
        chips = -(-logical_n // rows_per_chip)
        return [ttnn.MeshCoordinate(*((0, k) if sp_axis == 1 else (k, 0))) for k in range(chips)]

    def gather_output(self, out: ttnn.Tensor, *, logical_n: int) -> torch.Tensor:
        """Concatenate the shards along `sp_axis` and drop the padding -> (logical_n, C). The merger
        keeps the reference's token order, so no reordering is needed. Without sequence parallelism the
        first replica is kept.

        Only the chips with real rows are read, in one batch (`Tensor.cpu_shards`); each shard is converted on its
        own and joined with `torch.cat`, which is faster than `ttnn.to_torch` with a mesh composer."""
        shards = out.cpu_shards(self._data_coords(out.shape[2], logical_n))
        return torch.cat([ttnn.to_torch(shard)[0, 0] for shard in shards])[:logical_n]

    def read_output(self, out: ttnn.Tensor, rows: np.ndarray) -> None:
        """Copy the first `len(rows)` rows of `forward`'s output into `rows`, chip by chip.

        rows: writable, C-contiguous [logical_n, C] array that holds bf16 bits (uint16, int16 or ml_dtypes' bfloat16),
        for example the rows of a stored value in shared memory. Each chip's real rows are copied straight to their
        place, with no tensor of the whole output and no host untilize. Only the chips that hold real rows are read:
        when that is the first chip alone, into a host buffer kept across calls (`_read_first_chip`); otherwise in one
        batch (`Tensor.cpu_shards`). Chips that hold only padding are never read. The reads release the GIL.

        Raises TypeError or ValueError (`check_output_rows`) for a bad `rows`, and ValueError for an `out` that is not
        forward's output or holds fewer than `logical_n` rows of width C, all before reading the chips.
        """
        check_output_rows(rows)
        if out.layout != ttnn.ROW_MAJOR_LAYOUT or out.dtype != ttnn.bfloat16:
            raise ValueError(f"expected forward's bf16 row-major output, got {out.dtype} {out.layout}")
        logical_n, width = rows.shape
        rows_per_chip = out.shape[2]
        if width != out.shape[3]:
            raise ValueError(f"rows of width {width} for an output of width {out.shape[3]}")
        capacity = rows_per_chip * self.parallel.sp_factor
        if logical_n > capacity:
            raise ValueError(f"{logical_n} rows for an output of {capacity}")
        rows = rows.view(np.uint16)  # the same bits, whichever of BF16_HOLDERS rows is
        coords = self._data_coords(rows_per_chip, logical_n)
        if len(coords) == 1:
            # The first chip holds every real row: read it into `_readback`, reused instead of allocated per read.
            shards = [self._read_first_chip(out)]
        else:
            # Row major with no tile padding, so the padded shape is the logical one; unlike `to_torch`, it hands back
            # the host buffer without a copy.
            shards = [s.to_torch_with_padded_shape()[0, 0].view(torch.uint16).numpy() for s in out.cpu_shards(coords)]
        # TODO: read straight into `rows` (copy_device_to_host_tensor into a host tensor that borrows its memory) to
        # skip this copy, but the watcher's NOC check aborts that read.
        for i, shard in enumerate(shards):
            start = i * rows_per_chip
            n = min(rows_per_chip, logical_n - start)
            np.copyto(rows[start : start + n], shard[:n])

    def _read_first_chip(self, out: ttnn.Tensor) -> np.ndarray:
        """Read the shard of `out` on the first chip, mesh coordinate (0, 0), into `_readback` -> uint16
        [rows per chip, C], overwritten by the next call. Saves allocating, zeroing and freeing a buffer of the whole
        shard on every read, as `cpu_shards` does.

        `from_local_host_shards` takes a host shard for every chip of `out`'s mesh, so all of them wrap this one buffer;
        only chip (0, 0) is read, so only its shard is written. The caller's `rows` are never wrapped."""
        shape = tuple(out.shape)
        if self._readback is None or self._readback[0] != shape:
            self._readback = None  # drop the old buffer first
            rows_per_chip, width = shape[2], shape[3]
            buffer = np.empty(rows_per_chip * width, np.uint16)
            # Packed rows, matching `out`, which `forward` leaves in DRAM interleaved.
            spec = ttnn.TensorSpec(
                ttnn.Shape([1, 1, rows_per_chip, width]), out.dtype, out.layout, ttnn.DRAM_MEMORY_CONFIG
            )
            shard = ttnn.host_tensor_from_bytes(buffer.view(np.uint8), spec)
            host = ttnn.from_local_host_shards(
                {coord: shard for coord in out.device_coords()}, self.mesh_device, out.tensor_topology()
            )
            self._readback = (shape, buffer.reshape(rows_per_chip, width), host)
        _, buffer, host = self._readback
        # copy_device_to_host_tensor holds the GIL; enqueue it nonblocking and wait in synchronize_device, which
        # releases it.
        ttnn.copy_device_to_host_tensor(ttnn.get_device_tensors(out)[0], host, blocking=False)
        ttnn.synchronize_device(self.mesh_device)
        return buffer

    def encode(
        self, patches: ttnn.Tensor, pos_emb: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor
    ) -> ttnn.Tensor:
        """The first part of `forward`, the same for every t: patch embed, every block and the final norm -> bf16
        [1, 1, S/sp, hidden], rows in window order. With `merge_and_project`, it lets the encoder run as one trace for
        every grid, and only the merger and projector as one trace per t (`trace.py:ModelTraces`)."""
        return self.vision_tower.encode(patches, pos_emb, rope, logical_n)

    def merge_and_project(self, encoded: ttnn.Tensor, frames: int = 1) -> ttnn.Tensor:
        """The rest of `forward`, for a grid of `frames` frames: merger, projector and the untilize -> bf16
        [1, 1, S/(4*frames*sp), C], row major. Reads `encoded` (`encode`'s output) and leaves it allocated: the caller
        owns it. `frames` is part of the op sequence: a trace serves one value of it."""
        x = self.vision_tower.merger(encoded, frames)
        out = self.mm_projector(x)
        ttnn.deallocate(x)
        rows = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        return rows

    def forward(
        self, patches: ttnn.Tensor, pos_emb: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor, frames: int = 1
    ) -> ttnn.Tensor:
        """`encode` then `merge_and_project` -> bf16 [1, 1, S/(4*frames*sp), C], row major: one token per 2x2 window,
        averaged over the `frames` frames. Untilized on the chips, since the output always goes to the host: inside a
        trace, so `read_output` copies plain rows with no host untilize."""
        encoded = self.encode(patches, pos_emb, rope, logical_n)
        rows = self.merge_and_project(encoded, frames)
        ttnn.deallocate(encoded)
        return rows

    def run(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """Host in, host out: (t*h*w, 3, 14, 14), [[t, h, w]] -> (h*w/4, text_hidden_size): one token per window, the
        t frames averaged."""
        inputs = self.prepare_inputs(pixel_values, grid_thws)
        merged_n = pixel_values.shape[0] // (inputs["frames"] * self.config.merge_area)
        return self.gather_output(self.forward(**inputs), logical_n=merged_n)
