# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device side of the C2S window attention: a host block mask as a device tensor, a cache of uploaded masks, and
:func:`bind_window`, the call the C2S pipeline makes before a forward.

The mask is made on the host by ``c2s_mask.build_window_block_mask`` and read by
``ttnn.transformer.sparse_ring_sdpa`` through ``MiniMaxH3Attention.set_static_block_routing``. One mask serves
every block and every forward that uses the same window on the same layout, so masks are uploaded once per
``(layout, window)`` and kept on the device.

Per chip the mask is ``[1, heads, nqb_pad / F, sp * nb_pad / F]`` uint32, row-major, in DRAM (``F = block_size /
64``): the same rows for every local head (the op has no shared-head form), the chip's own Q blocks along the SP
axis, the same tensor on every TP rank. 29.4 MB per chip at 14 heads, block 64 and ``nb_pad`` 256.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import torch
from loguru import logger

import ttnn

from ...utils.tensor import from_torch
from .c2s_mask import (
    COMPUTE_BLOCK_ROWS,
    TILE_ROWS,
    Grid,
    Window,
    build_window_block_mask,
    nb_pad_for_rows,
    normalise_window,
)

_CACHE_ATTRIBUTE = "_c2s_window_mask_cache"


@dataclass(frozen=True)
class C2SSparseLayout:
    """What a window mask depends on besides the window: the packed layout of one ``_denoise`` call and the shape
    of the mask. Hashable: it is the layout half of the cache key."""

    n_prefix_rows: int  # rows in front of the target video rows: text, keyframe anchor rows (fl2va), audio
    frames: int  # token grid of the video rows
    h_tok: int
    w_tok: int
    padded_rows: int  # padded packed length of the forward (sp_factor x rows per chip)
    sp_factor: int
    nb_pad: int  # padded 64-row blocks per shard of the mask: the capacity's on the dynamic-length path
    heads: int  # local heads per chip
    block_size: int = COMPUTE_BLOCK_ROWS
    force_block_per_shard: bool = True

    @classmethod
    def for_request(
        cls,
        *,
        n_prefix_rows: int,
        grid: Sequence[int],
        padded_rows: int,
        sp_factor: int,
        max_sequence_length: int,
        heads: int,
        block_size: int = COMPUTE_BLOCK_ROWS,
        force_block_per_shard: bool = True,
    ) -> "C2SSparseLayout":
        """The layout of a forward on the dynamic-length path: ``nb_pad`` comes from ``max_sequence_length``, the
        capacity the K/V gather buffers are sized at, so every request length shares one mask shape and one
        program."""
        frames, h_tok, w_tok = (int(v) for v in grid)
        step = TILE_ROWS * (block_size // COMPUTE_BLOCK_ROWS)
        nb_pad = -(-nb_pad_for_rows(max_sequence_length // sp_factor) // step) * step
        return cls(
            n_prefix_rows=int(n_prefix_rows),
            frames=frames,
            h_tok=h_tok,
            w_tok=w_tok,
            padded_rows=int(padded_rows),
            sp_factor=int(sp_factor),
            nb_pad=nb_pad,
            heads=int(heads),
            block_size=int(block_size),
            force_block_per_shard=bool(force_block_per_shard),
        )

    @classmethod
    def for_packed_sequence(cls, packed, *, grid: Sequence[int], **kwargs) -> "C2SSparseLayout":
        """The same from the pipeline's packed layout (``MiniMaxH3PackedSequence``) and the token grid of its
        target video rows. T2VA and FL2VA: the keyframe anchor blocks sit with the text ahead of the audio rows
        (``build_packed_sequence``), so they are prefix rows of the mask, dense both ways, as the model attends
        them. Ref2VA layouts (condition audio rows, or condition video rows that are not one block ahead of the
        target rows) are refused: the window rule knows one prefix and one video grid."""
        if packed.num_condition_audio_rows:
            raise ValueError("a C2S window mask serves T2VA and FL2VA layouts only (no condition audio rows)")
        frames, h_tok, w_tok = (int(v) for v in grid)
        video = frames * h_tok * w_tok
        n_prefix_rows = int(packed.sequence_length) - video
        if n_prefix_rows < 0:
            raise ValueError(f"grid {tuple(grid)} holds more rows than the packed sequence ({packed.sequence_length})")
        num_cond = int(packed.num_condition_video_rows)
        if num_cond:
            # The target rows must be the tail of the sequence, the anchor rows ahead of them inside the prefix.
            indices = packed.video_indices
            if int(indices.numel()) != num_cond + video or int(indices[num_cond]) != n_prefix_rows:
                raise ValueError(
                    "a C2S window mask needs the keyframe anchor rows ahead of the target video rows "
                    f"({num_cond} condition rows, target start {int(indices[num_cond])}, prefix {n_prefix_rows})"
                )
        return cls.for_request(n_prefix_rows=n_prefix_rows, grid=grid, **kwargs)

    @property
    def grid(self) -> Grid:
        return (self.frames, self.h_tok, self.w_tok)

    @property
    def logical_rows(self) -> int:
        return self.n_prefix_rows + self.frames * self.h_tok * self.w_tok

    @property
    def rows_per_chip(self) -> int:
        return self.padded_rows // self.sp_factor

    @property
    def mask_shape(self) -> Tuple[int, int, int, int]:
        """Shape of the mask on one chip."""
        factor = self.block_size // COMPUTE_BLOCK_ROWS
        return (1, self.heads, self.nb_pad // factor, self.sp_factor * self.nb_pad // factor)

    @property
    def mask_bytes_per_chip(self) -> int:
        _, heads, rows, cols = self.mask_shape
        return heads * rows * cols * 4

    def build(self, window: Optional[Sequence[int]]):
        """``(mask, stats)`` of ``window`` on this layout: ``c2s_mask.build_window_block_mask``."""
        return build_window_block_mask(
            self.n_prefix_rows,
            self.frames,
            self.h_tok,
            self.w_tok,
            self.padded_rows,
            window,
            sp_factor=self.sp_factor,
            nb_pad=self.nb_pad,
            block_size=self.block_size,
            force_block_per_shard=self.force_block_per_shard,
        )


def expand_block_mask(mask, heads: int) -> torch.Tensor:
    """Host mask ``[sp, q rows, columns]`` (bool, numpy or torch) as the int32 tensor that is uploaded:
    ``[sp, heads, q rows, columns]``, the same rows for every head."""
    host = torch.as_tensor(mask)
    if host.dim() != 3:
        raise ValueError(f"a host block mask is [sp, q rows, columns], got {tuple(host.shape)}")
    return host.to(torch.int32)[:, None].expand(-1, int(heads), -1, -1).contiguous()


def upload_block_mask(
    mask, *, mesh_device: ttnn.MeshDevice, sp_axis: int, heads: int, synchronize: bool = False
) -> ttnn.Tensor:
    """A host block mask as the device tensor ``sparse_ring_sdpa`` reads: uint32, row-major, in DRAM, dim 0 over
    the chips of the SP axis and the same tensor on every TP rank (the pattern of
    ``layers/block_topk_routing.py``'s ``upload``)."""
    host = expand_block_mask(mask, heads)
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    if host.shape[0] != sp_factor:
        raise ValueError(f"the mask has {host.shape[0]} shards, the mesh has {sp_factor} chips on its SP axis")
    tensor = from_torch(
        host,
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_axes=[sp_axis, None, None, None],
    )
    if synchronize:
        ttnn.synchronize_device(mesh_device)
    return tensor


class C2SWindowMaskCache:
    """Uploaded window masks by ``(layout, window)``. It owns the device tensors: an entry stays allocated until
    :meth:`release` or until ``max_entries`` pushes it out (least recently used first)."""

    def __init__(
        self,
        mesh_device,
        sp_axis: int,
        *,
        max_entries: Optional[int] = None,
        upload: Callable = upload_block_mask,
        free: Callable = ttnn.deallocate,
    ) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.max_entries = max_entries
        self._upload = upload
        self._free = free
        self._entries: "OrderedDict[tuple, dict]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.upload_retries = 0  # uploads that failed for lack of room and went through after an older mask was freed
        self.build_s = 0.0
        self.upload_s = 0.0
        self.last_hit: Optional[bool] = None  # whether the last `routing` call found its mask on the device
        self._kept: dict = {}  # (layout, window) -> kept fraction, for windows asked about with `kept_fraction`
        self._built: Optional[tuple] = None  # (key, mask, stats, seconds) of the last host mask built for that

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key) -> bool:
        layout, window = key
        normal = normalise_window(window, layout.grid)
        return (layout, layout.grid if normal is None else normal) in self._entries

    def kept_fraction(self, layout: C2SSparseLayout, window: Sequence[int]) -> float:
        """Kept fraction of ``window`` on ``layout`` (1.0 for a window that covers the grid) without an upload:
        from the cached mask's counts, else from a host mask built now. The last such host mask is kept, so a
        ``routing`` call for the same window right after does not build it again."""
        normal = normalise_window(window, layout.grid)
        if normal is None:
            return 1.0
        key = (layout, normal)
        if key in self._entries:
            return self._entries[key]["stats"].kept_fraction
        if key not in self._kept:
            t0 = time.perf_counter()
            mask, stats = layout.build(normal)
            self._built = (key, mask, stats, time.perf_counter() - t0)
            self._kept[key] = stats.kept_fraction
        return self._kept[key]

    def routing(self, layout: C2SSparseLayout, window: Sequence[int], *, allow_whole_grid: bool = False) -> dict:
        """The routing of ``window`` on ``layout``, built and uploaded on first use. The attention reads
        ``block_mask``, ``block_counts`` (None: packed order has no padding inside the sequence) and
        ``block_size``; the other keys are for the caller's records.

        A window that covers the whole grid is dense attention and is refused, unless ``allow_whole_grid``: then
        its mask keeps every pair of blocks with a real row and the sparse op computes what the dense op
        computes (a numerics and timing reference, never faster)."""
        window = normalise_window(window, layout.grid)
        if window is None:
            if not allow_whole_grid:
                raise ValueError("a window that covers the whole grid is dense attention: bind None instead")
            window = layout.grid
        key = (layout, window)
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            self.last_hit = True
            return entry
        self.misses += 1
        self.last_hit = False
        t0 = time.perf_counter()
        if self._built is not None and self._built[0] == key:
            _, mask, stats, seconds = self._built  # built by `kept_fraction` a moment ago
            t0 -= seconds
        else:
            mask, stats = layout.build(window)
        self._built = None
        t1 = time.perf_counter()
        while True:
            try:
                tensor = self._upload(
                    mask, mesh_device=self.mesh_device, sp_axis=self.sp_axis, heads=layout.heads, synchronize=True
                )
                break
            except RuntimeError as error:
                # No room on the device for one more mask (the allocator's "Out of Memory"): free the least recently
                # used one and try again. Any other error, or nothing left to free, is the caller's.
                if "Out of Memory" not in str(error) or not self._entries:
                    raise
                _, old = self._entries.popitem(last=False)
                self._free(old["block_mask"])
                self.evictions += 1
                self.upload_retries += 1
        t2 = time.perf_counter()
        entry = {
            "block_mask": tensor,
            "block_counts": None,
            "block_size": layout.block_size,
            "window": window,
            "layout": layout,
            "stats": stats,
            "build_s": t1 - t0,
            "upload_s": t2 - t1,
            "bytes_per_chip": layout.mask_bytes_per_chip,
        }
        self.build_s += entry["build_s"]
        self.upload_s += entry["upload_s"]
        self._entries[key] = entry
        while self.max_entries is not None and len(self._entries) > self.max_entries:
            _, old = self._entries.popitem(last=False)
            self._free(old["block_mask"])
            self.evictions += 1
        return entry

    def release(self, layout: Optional[C2SSparseLayout] = None) -> int:
        """Free the masks of ``layout`` (all masks when None). Unbind them from the model first. Returns how many
        were freed."""
        keys = [key for key in self._entries if layout is None or key[0] == layout]
        for key in keys:
            self._free(self._entries.pop(key)["block_mask"])
        return len(keys)

    def size(self) -> dict:
        """How much the cache holds, and what it cost so far."""
        per_chip = sum(entry["bytes_per_chip"] for entry in self._entries.values())
        return {
            "entries": len(self._entries),
            "bytes_per_chip": per_chip,
            "mb_per_chip": round(per_chip / 1e6, 1),
            "windows": [list(entry["window"]) for entry in self._entries.values()],
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "upload_retries": self.upload_retries,
            "build_s": round(self.build_s, 4),
            "upload_s": round(self.upload_s, 4),
        }


def window_mask_cache(transformer, *, max_entries: Optional[int] = None) -> C2SWindowMaskCache:
    """The mask cache kept on ``transformer`` (made on first use, on the transformer's mesh and SP axis).
    ``max_entries`` is applied when the cache is made; a later call with another value raises."""
    cache = getattr(transformer, _CACHE_ATTRIBUTE, None)
    if cache is None:
        cache = C2SWindowMaskCache(transformer.mesh_device, transformer.sp_mesh_axis, max_entries=max_entries)
        setattr(transformer, _CACHE_ATTRIBUTE, cache)
    elif max_entries is not None and cache.max_entries != max_entries:
        raise ValueError(
            f"the transformer's mask cache was made with max_entries={cache.max_entries}, not {max_entries}"
        )
    return cache


def bind_window(
    transformer,
    layout: C2SSparseLayout,
    window: Optional[Sequence[int]],
    *,
    cache: Optional[C2SWindowMaskCache] = None,
    force_sparse: bool = False,
) -> Optional[dict]:
    """Make the next forwards of ``transformer`` attend through ``window`` (``(wt, wh, ww)`` in tokens), or
    densely when it is None or covers the whole grid. Call it from the pipeline's ``_before_step``.

    ``force_sparse`` sends a window that covers the whole grid through the sparse op too (everything kept); a
    None window stays dense.

    Returns the bound routing (``window``, ``stats``, ``build_s``, ``upload_s`` for the caller's records), or None
    for dense. The mask is built and uploaded on the first use of a ``(layout, window)`` and reused after that;
    ``cache.last_hit`` says which of the two this call was.
    """
    whole_grid = normalise_window(window, layout.grid) is None
    if window is None or (whole_grid and not force_sparse):
        transformer.set_static_block_routing(None)
        return None
    cache = window_mask_cache(transformer) if cache is None else cache
    routing = cache.routing(layout, window, allow_whole_grid=force_sparse)
    transformer.set_static_block_routing(routing)
    return routing


_DRAM_SUMMARY_WARNED = False


def dram_summary(mesh_device) -> Optional[dict]:
    """The allocator's view of the DRAM of device 0, in MB, for a request's records: how much room the resident
    masks leave. A host-side query; None when it cannot be read (it must never fail a request; the first failure
    is logged)."""
    global _DRAM_SUMMARY_WARNED
    try:
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        banks = int(view.num_banks)
        return {
            "banks": banks,
            "total_mb": round(view.total_bytes_per_bank * banks / 1e6, 1),
            "allocated_mb": round(view.total_bytes_allocated_per_bank * banks / 1e6, 1),
            "free_mb": round(view.total_bytes_free_per_bank * banks / 1e6, 1),
        }
    except (AttributeError, RuntimeError) as error:
        if not _DRAM_SUMMARY_WARNED:
            _DRAM_SUMMARY_WARNED = True
            logger.warning(f"C2S: the DRAM summary cannot be read ({type(error).__name__}: {error}); records get None")
        return None


def routing_record(routing: Optional[dict]) -> dict:
    """What a result row should keep of one forward's attention: the window and the mask's counts."""
    if routing is None:
        return {"window": None, "kept_fraction": 1.0}
    stats = routing["stats"]
    return {
        "window": list(routing["window"]),
        "kept_fraction": round(stats.kept_fraction, 6),
        "forced_fraction": round(stats.forced_fraction, 6),
        "blocks_per_query_mean": round(stats.blocks_per_query_mean, 2),
        "blocks_per_query_max": stats.blocks_per_query_max,
        "block_size": routing["block_size"],
    }


__all__ = [
    "C2SSparseLayout",
    "C2SWindowMaskCache",
    "Window",
    "bind_window",
    "dram_summary",
    "expand_block_mask",
    "routing_record",
    "upload_block_mask",
    "window_mask_cache",
]
