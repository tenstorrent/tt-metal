# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN window softmax on device: exact softmax in which (video, video) pairs see only the query frame's window
(plus the anchor frames), and every pair involving a global (text/audio/reference) row stays dense.

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `window_softmax_reference` in `src/models/softmax_attention/window.py`.

The block's rows come in the frame-aligned order (`aligned_geometry`): the head globals padded to a multiple of 64
rows, each frame in its own multiple-of-64 slot, pad rows up to a multiple of 64 * SP. Every 64-row block then holds
rows of one segment, real rows first, so the window becomes a static block mask for `sparse_ring_sdpa` and
`block_counts` keeps the pad rows out of every softmax.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import torch

import ttnn

from ....utils import tensor
from . import kernels_openvdn as kernels
from . import linear_ops_openvdn as ops

Range = tuple[int, int]


def window_bounds(num_frames: int, radius: int, chunk: int = 0) -> list[Range]:
    """Inclusive `(first, last)` frame of each query frame's window; with `chunk`, windows are whole chunks."""
    if chunk <= 0:
        return [(t - radius, t + radius) for t in range(num_frames)]
    return [(((t // chunk) - radius) * chunk, ((t // chunk) + radius + 1) * chunk - 1) for t in range(num_frames)]


@dataclasses.dataclass(frozen=True)
class WindowLayout:
    """Global rows outside `[video_start, video_end)`, video rows frame-major."""

    total: int
    video_start: int
    num_frames: int
    tokens_per_frame: int

    @property
    def video_end(self) -> int:
        return self.video_start + self.num_frames * self.tokens_per_frame


def window_groups(layout: WindowLayout, bounds: Sequence[Range]) -> list[tuple[Range, list[Range]]]:
    """`(query rows, key row ranges)` per group; the query ranges partition the sequence. The anchor frames (first
    and last) are dense both ways: their rows see every key, and every frame sees them. Key order follows the
    reference: globals, the window's frames, then anchor columns outside the window."""
    vs, ve, f_count, s = layout.video_start, layout.video_end, layout.num_frames, layout.tokens_per_frame
    full = [(0, layout.total)]
    global_keys = [r for r in ((0, vs), (ve, layout.total)) if r[1] > r[0]]

    def frame_rows(f0: int, f1: int) -> Range:
        return (vs + f0 * s, vs + (f1 + 1) * s)

    def keys_for(frame: int) -> list[Range]:
        lo, hi = max(bounds[frame][0], 0), min(bounds[frame][1], f_count - 1)
        if frame in (0, f_count - 1):
            return full
        extra = [a for a in (0, f_count - 1) if not lo <= a <= hi]
        return global_keys + [frame_rows(lo, hi)] + [frame_rows(a, a) for a in extra]

    groups = [((r0, r1), full) for r0, r1 in global_keys]
    start = 0
    for frame in range(1, f_count + 1):
        if frame == f_count or keys_for(frame) != keys_for(start):
            groups.append((frame_rows(start, frame - 1), keys_for(start)))
            start = frame
    return groups


def _ceil(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


class AlignedGeometry:
    """The packed sequence with every segment padded to `block` rows: head globals `[0, vs)` -> `[0, head)`, frame f
    -> `[head + f * slot, head + f * slot + S)`, tail globals after the frames, then zero rows up to a multiple of
    `block * sp_factor`. `valid` marks the real rows; logical row i sits at aligned row `nonzero(valid)[i]`."""

    def __init__(self, layout: WindowLayout, sp_factor: int, block: int = 64) -> None:
        self.layout = layout
        self.key = (*dataclasses.astuple(layout), block, sp_factor)
        vs, ve, s, f = layout.video_start, layout.video_end, layout.tokens_per_frame, layout.num_frames
        self.head, self.slot = _ceil(vs, block), _ceil(s, block)
        self.tail_start = self.head + f * self.slot
        self.tail_len = layout.total - ve
        self.total = _ceil(self.tail_start + _ceil(self.tail_len, block), block * sp_factor)
        valid = torch.zeros(self.total, dtype=torch.bool)
        valid[:vs] = True
        for i in range(f):
            valid[self.head + i * self.slot : self.head + i * self.slot + s] = True
        valid[self.tail_start : self.tail_start + self.tail_len] = True
        self.valid = valid

    def map(self, r0: int, r1: int) -> Range:
        """A logical group range (globals, whole frames, or everything) -> its aligned range."""
        lay = self.layout
        vs, ve, s = lay.video_start, lay.video_end, lay.tokens_per_frame
        if (r0, r1) == (0, lay.total):
            return 0, self.total
        if r1 <= vs:
            assert (r0, r1) == (0, vs)
            return 0, self.head
        if r0 >= ve:
            assert (r0, r1) == (ve, lay.total)
            return self.tail_start, self.total
        assert (r0 - vs) % s == 0 and (r1 - vs) % s == 0 and vs <= r0 < r1 <= ve, (r0, r1)
        return self.head + (r0 - vs) // s * self.slot, self.head + (r1 - vs) // s * self.slot


def _sparse_block_mask(
    device: ttnn.MeshDevice,
    layout: WindowLayout,
    geo: AlignedGeometry,
    bounds: Sequence[Range],
    *,
    sp_axis: int,
    sp_factor: int,
    num_heads: int,
    block: int,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """`sparse_ring_sdpa`'s `(block_mask, block_counts)` for the video query rows' window groups on `geo`: a query
    block keeps the key blocks of its group's key ranges, the pad rows are left out by the counts (real rows first
    in every block). The global query rows keep nothing (the op returns zeros there)."""
    num_blocks = geo.total // block
    per_shard = num_blocks // sp_factor
    pad = per_shard + (-per_shard % 32)

    valid = geo.valid.reshape(num_blocks, block)
    counts = valid.sum(dim=1)
    assert bool((valid == (torch.arange(block)[None, :] < counts[:, None])).all()), "real rows first in every block"

    def blocks(r0: int, r1: int) -> slice:
        a0, a1 = geo.map(r0, r1)
        return slice(a0 // block, -(-a1 // block))

    vs, ve = layout.video_start, layout.video_end
    keep = torch.zeros(num_blocks, num_blocks, dtype=torch.int32)
    for (q0, q1), key_ranges in window_groups(layout, bounds):
        if q1 <= vs or q0 >= ve:
            continue
        for r0, r1 in key_ranges:
            keep[blocks(q0, q1), blocks(r0, r1)] = 1

    def shard_cols(t: torch.Tensor) -> torch.Tensor:  # [..., num_blocks] -> [..., sp * pad], each shard padded
        t = t.reshape(*t.shape[:-1], sp_factor, per_shard)
        t = torch.nn.functional.pad(t, (0, pad - per_shard))
        return t.reshape(*t.shape[:-2], sp_factor * pad)

    mask = shard_cols(keep).reshape(sp_factor, per_shard, sp_factor * pad)
    mask = torch.nn.functional.pad(mask, (0, 0, 0, pad - per_shard)).reshape(1, 1, sp_factor * pad, -1)
    block_mask = tensor.from_torch(
        mask.expand(1, num_heads, -1, -1).contiguous(),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_axes=[None, None, sp_axis, None],
    )
    block_counts = tensor.from_torch(
        shard_cols(counts.to(torch.int32)).reshape(1, 1, 1, -1),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    return block_mask, block_counts


class WindowSoftmax:
    """The window softmax on the frame-aligned layout: q, k, v come in as each device's own rows `[1, H, N / SP, d]`
    and the video query rows go straight into the block-sparse ring attention, which gathers K/V around the ring
    itself. The output is this device's rows.

    The global query rows (all in the head segment, on the first SP device) need a softmax over every key with fp32
    accumulation, which `sparse_ring_sdpa` does not do: they run as a dense SDPA at `compute_config`, split over the
    SP devices. Each device takes 1/SP of them against the whole K/V (the ring's gather buffers, which hold every
    shard but the device's own, with its own shard written into its slot), and one gather brings them back to the
    first device."""

    BLOCK = 64
    #: The dense global rows' SDPA chunks (q 32 / k 512: 2.2 ms faster per traced block than 32 / 32).
    GLOBAL_Q_CHUNK = 32
    GLOBAL_K_CHUNK = 512

    def __init__(
        self,
        device: ttnn.MeshDevice,
        layout: WindowLayout,
        bounds: Sequence[Range],
        *,
        sp_axis: int,
        sp_factor: int,
        ring_sdpa: Callable[..., tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]],
        gather: Callable[[ttnn.Tensor], ttnn.Tensor],
        num_heads: int,
        scale: float,
        compute_config: ttnn.DeviceComputeKernelConfig,
    ) -> None:
        """`ring_sdpa(q, k, v, block_mask, block_counts)` returns `(out, gathered_k, gathered_v)`, the last two the
        op's persistent K/V gather buffers. `gather`: an all-gather on dim 2 over `sp_axis`."""
        self.device = device
        self.ring_sdpa = ring_sdpa
        self.scale = scale
        self.sp_axis, self.sp_factor, self.gather = sp_axis, sp_factor, gather
        self.geo = geo = AlignedGeometry(layout, sp_factor, self.BLOCK)
        self.shard = geo.total // sp_factor
        self.block_mask, self.block_counts = _sparse_block_mask(
            device,
            layout,
            geo,
            bounds,
            sp_axis=sp_axis,
            sp_factor=sp_factor,
            num_heads=num_heads,
            block=self.BLOCK,
        )
        self.global_rows = geo.head if layout.video_start else 0
        if not self.global_rows:
            return
        assert geo.tail_len == 0, "only head globals are supported on the aligned layout"
        assert geo.head <= self.shard, "the head globals must sit on the first SP device"
        self.split_rows = _ceil(geo.head, ttnn.TILE_SIZE * sp_factor)
        mask = torch.zeros(1, 1, self.split_rows // sp_factor, geo.total)
        mask[..., ~geo.valid] = float("-inf")
        self.global_mask = tensor.from_torch(mask, device=device, dtype=ttnn.bfloat16)
        # Each device's own shard goes into its slot of the gather buffer, at a tile offset read on device (word 0 of
        # one 32-byte uint32 page, `copy_rows`' offset operand). This relies on `sparse_ring_sdpa`'s returned K/V
        # gather buffers keeping device d's shard at rows [d * shard, (d + 1) * shard), an internal layout of that
        # op; the mesh tests check the result against the reference.
        slot = torch.zeros(sp_factor, 1, 1, 8, dtype=torch.int32)
        slot[:, 0, 0, 0] = torch.arange(sp_factor) * (self.shard // ttnn.TILE_SIZE)
        self.slot_tiles = tensor.from_torch(
            slot, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=[sp_axis, None, None, None]
        )
        # 1 on the head rows of the first SP device, 0 elsewhere (a per-row factor broadcasts fast).
        first = torch.zeros(sp_factor, 1, geo.head, 1)
        first[0] = 1.0
        self.first_device = tensor.from_torch(
            first, device=device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None]
        )
        self.dense_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            q_chunk_size=self.GLOBAL_Q_CHUNK,
            k_chunk_size=self.GLOBAL_K_CHUNK,
            exp_approx_mode=False,
        )
        self.dense_compute = compute_config

    def __call__(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, q_global: ttnn.Tensor | None) -> ttnn.Tensor:
        """`q_global`: q's first `global_rows` rows `[1, H, g, d]` on the first SP device, None without global rows
        (a slice of q in the head layout is slow, so the caller makes them from its row-major projection)."""
        out, k_all, v_all = self.ring_sdpa(q, k, v, self.block_mask, self.block_counts)
        if not self.global_rows:
            return out
        _, heads, rows, dim = q.shape
        total, g = self.geo.total, self.global_rows
        qg = ttnn.slice(self.gather(q_global), [0, 0, 0, 0], [1, heads, g, dim])
        if self.split_rows > g:
            qg = ttnn.pad(qg, [(0, 0), (0, 0), (0, self.split_rows - g), (0, 0)], 0.0)
        qg = ttnn.mesh_partition(qg, dim=2, cluster_axis=self.sp_axis)
        keys, values = (
            kernels.copy_rows(local, gathered, row_tiles=self.slot_tiles)
            for local, gathered in ((k, k_all), (v, v_all))
        )
        if keys.shape[2] != total:  # a capacity-sized gather pair
            keys, values = (ttnn.slice(t, [0, 0, 0, 0], [1, heads, total, dim]) for t in (keys, values))
        dense = ttnn.transformer.scaled_dot_product_attention(
            qg,
            keys,
            values,
            attn_mask=self.global_mask,
            is_causal=False,
            scale=self.scale,
            program_config=self.dense_config,
            compute_kernel_config=self.dense_compute,
        )
        dense = self.gather(dense)
        if self.split_rows > g:
            dense = ttnn.slice(dense, [0, 0, 0, 0], [1, heads, g, dim])
        dense = ttnn.multiply(dense, self.first_device)
        zeros = ops.zeros(self.device, [1, heads, rows - g, dim], dense.dtype)
        return ttnn.add(out, ttnn.concat([dense, zeros], dim=2))
