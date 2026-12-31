# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The vision model: `KimiK3VisionModel` in the reference.

`TT_MoonViT_Vision_Tower` holds `MoonViT3dPretrainedModel`'s modules (patch embed, 27 blocks, final norm, patch
merger) and runs the first three (`encode`). `TT_MoonViT_Vision_Model` adds the projector (`mm_projector`) and runs
the merger and the projector after it (`merge_and_project`), so it maps image patches to language-model embeddings.

One still image or one video chunk (up to `pos_emb_time` frames of one size) per call. Its patches are put in
window order and padded on the host to the rows of the shortest bucket that holds it (`config.buckets`,
`bucket.Bucket`; the values are `tests.host_prep.prepare_host_inputs`', built fast by `host_fill`), written split along
`sp_axis` into the bucket's device inputs, allocated once (`DeviceInput`, so a trace can replay them), run through
the tower, merger and projector, and gathered back with the padding dropped. The merged tokens come out in the
reference's order. Weights are replicated, in DRAM; activations are in DRAM or L1
(`bucket_config.MemoryConfigs`, `patch_merger.py`).

Child names match the reference, so `load_torch_state_dict(reference.state_dict())` loads it, and
`module.load_cached` caches it.
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn

from . import host_fill
from .bucket import Bucket
from .bucket_config import OpConfigs, check_buckets, select_bucket
from .ccl import ParallelFactor, TT_CCL, ccl_slot_for_layer
from .image_prep import check_pixel_values, check_pixels
from .model_config import MoonViTConfig, VisionParallel, compute_kernel_config, resolve_parallel
from .module import Module, ModuleList
from .patch_embed import TT_Patch_Embed
from .patch_merger import TT_Patch_Merger
from .projector import TT_Projector
from .rms_norm import RMSNorm
from .rope import RopeTensors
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

    def forward(self, x: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor, op_configs: OpConfigs) -> ttnn.Tensor:
        """`MoonViT3dEncoder.forward`: every block, then the final norm. [1, 1, rows, hidden_size] ->
        the same shape. Each block's output is freed once the next has read it; `x` is left
        allocated: the caller owns it."""
        h = x
        for block in self.blocks:
            out = block(h, rope, logical_n, op_configs)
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
        self,
        patches: ttnn.Tensor,
        pos_emb: ttnn.Tensor,
        rope: RopeTensors,
        logical_n: ttnn.Tensor,
        op_configs: OpConfigs,
    ) -> ttnn.Tensor:
        """Patch embed, every block and the final norm -> bf16 [1, 1, S/sp, hidden], rows in window order. The same ops
        for a still image and for a video chunk of any t: the rows of every frame are attended to together."""
        embedded = self.patch_embed(patches, pos_emb, op_configs)
        encoded = self.encoder(embedded, rope, logical_n, op_configs)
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
        check_buckets(config)
        self.config = config
        self.mesh_device = mesh_device
        self.parallel = resolve_parallel(mesh_device, sequence_parallel, ccl, config)
        kernel_config = compute_kernel_config(mesh_device)
        self.vision_tower = TT_MoonViT_Vision_Tower(
            config, mesh_device=mesh_device, parallel=self.parallel, compute_kernel_config=kernel_config
        )
        self.mm_projector = TT_Projector(config, mesh_device=mesh_device, compute_kernel_config=kernel_config)
        # Shortest first. Each has its own inputs, op configs and traces; the weights above are shared.
        self.buckets = tuple(
            Bucket(bucket_config, config, mesh_device=mesh_device, parallel=self.parallel)
            for bucket_config in sorted(config.buckets, key=lambda bucket_config: bucket_config.padded_length)
        )
        self._bucket_of_config = {bucket.bucket_config: bucket for bucket in self.buckets}
        # read_output's host buffer for one chip's shard: (output shape, uint16 rows, host tensor that borrows them).
        # Kept until a one-chip read of another output shape (another bucket or frame count) replaces it.
        self._readback: tuple | None = None

    def _bucket_for(self, t: int, h: int, w: int, bucket: Bucket | None) -> Bucket:
        """`bucket` if it holds the grid, else ValueError; without one, the shortest that does (`select_bucket`)."""
        if bucket is None:
            return self._bucket_of_config[select_bucket(self.config, t, h, w)]
        if not bucket.bucket_config.holds(t, h, w):
            raise ValueError(
                f"grid {t}x{h}x{w} does not fit the bucket of {bucket.padded_length} rows for "
                f"{bucket.frame_counts} frames"
            )
        return bucket

    def prepare_inputs(
        self, pixel_values: torch.Tensor, grid_thws: torch.Tensor, bucket: Bucket | None = None
    ) -> tuple[Bucket, int]:
        """Write the inputs of one image or one video chunk of t frames into the shortest bucket that holds it, or into
        `bucket`, split along `sp_axis`, into the same device tensors of that bucket on every call: the values of
        `tests.host_prep.prepare_host_inputs`, built only for the grid's rows (`host_fill`) and written into the staging
        buffers of the `DeviceInput`s, whose padding rows stay zero.

        Returns the arguments of `forward`: the bucket, which now holds the inputs (`Bucket.encoder_inputs`), and t."""
        weight = self._pos_emb_weight()
        t, h, w = check_pixel_values(pixel_values, grid_thws, self.config)
        bucket = self._bucket_for(t, h, w, bucket)
        bucket.patches.fill_rows(
            t * h * w, lambda rows: host_fill.patch_values_into(rows, pixel_values, t, h, w, self.config)
        )
        bucket.write_grid(t, h, w, weight)
        return bucket, t

    def prepare_image(self, pixels: np.ndarray, bucket: Bucket | None = None) -> tuple[Bucket, int]:
        """`prepare_inputs(*image_prep.pixels_to_patches(pixels, config), bucket)` from `image_prep.resize_image`'s
        uint8 [H, W, 3] pixels, or a video chunk of t such frames [t, H, W, 3], with the same device inputs, bit for
        bit: the patches are normalized straight into their bf16 rows, with no float32 `pixel_values`."""
        weight = self._pos_emb_weight()
        t, h, w = check_pixels(pixels, self.config)
        bucket = self._bucket_for(t, h, w, bucket)
        bucket.patches.fill_rows(t * h * w, lambda rows: host_fill.normalized_patches_into(rows, pixels, self.config))
        bucket.write_grid(t, h, w, weight)
        return bucket, t

    def allocate_inputs(self) -> None:
        """Allocate the inputs of every bucket that has none yet, by writing a black image or chunk of one merge
        window. Each bucket is named: without that, a grid this small always goes to the shortest."""
        height, width = (k * self.config.patch_size for k in self.config.merge_kernel_size)
        for bucket in self.buckets:
            if not bucket.allocated:
                self.prepare_image(np.zeros((min(bucket.frame_counts), height, width, 3), np.uint8), bucket)

    def _pos_emb_weight(self) -> torch.Tensor:
        weight = self.vision_tower.patch_embed.pos_emb_weight
        if weight is None:
            raise RuntimeError("weights not loaded; call load_torch_state_dict or load_cached first")
        return weight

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

    def encode(self, bucket: Bucket) -> ttnn.Tensor:
        """The first part of `forward` on the inputs `bucket` holds, the same for every t: patch embed, every block and
        the final norm -> bf16 [1, 1, S/sp, hidden], S the bucket's rows, in window order. With `merge_and_project`, it
        lets the encoder run as one trace for every grid of the bucket, and only the merger and projector as one trace
        per t (`trace.py:ModelTraces`)."""
        return self.vision_tower.encode(**bucket.encoder_inputs())

    def merge_and_project(self, encoded: ttnn.Tensor, bucket: Bucket, frames: int) -> ttnn.Tensor:
        """The rest of `forward`, for a grid of `frames` frames: merger, projector and the untilize -> bf16
        [1, 1, S/(4*frames*sp), C], row major. Reads `encoded` (`encode`'s output for `bucket`) and leaves it
        allocated: the caller owns it. `frames` is part of the op sequence: a trace serves one value of it."""
        x = self.vision_tower.merger(encoded, frames)
        out = self.mm_projector(x, bucket.op_configs)
        ttnn.deallocate(x)
        rows = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        return rows

    def forward(self, bucket: Bucket, frames: int) -> ttnn.Tensor:
        """`encode` then `merge_and_project` on the inputs `bucket` holds, a grid of `frames` frames -> bf16
        [1, 1, S/(4*frames*sp), C], row major: one token per 2x2 window, averaged over the `frames` frames. Untilized
        on the chips, since the output always goes to the host: inside a trace, so `read_output` copies plain rows with
        no host untilize."""
        encoded = self.encode(bucket)
        rows = self.merge_and_project(encoded, bucket, frames)
        ttnn.deallocate(encoded)
        return rows

    def run(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor, bucket: Bucket | None = None) -> torch.Tensor:
        """Host in, host out: (t*h*w, 3, 14, 14), [[t, h, w]] -> (h*w/4, text_hidden_size): one token per window, the
        t frames averaged. In the shortest bucket that holds the grid, or in `bucket`."""
        bucket, frames = self.prepare_inputs(pixel_values, grid_thws, bucket)
        merged_n = pixel_values.shape[0] // (frames * self.config.merge_area)
        return self.gather_output(self.forward(bucket, frames), logical_n=merged_n)
