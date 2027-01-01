# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Image tokens in a prefill chunk. Every position of an image's span holds the same placeholder id, and DeepSeek-V4.1
treats those positions differently in three places:
- the embedding is the image's stored row (ImageSplice: the vision encoder's value, read from the media store);
- the router adds gate.bias_vl where a text token gets gate.bias (ImageMask, tt/moe_block_v2_adapter.py);
- they have no engram row, and the n-gram look-back stops at them (reference/ngram.py, from the ids alone).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk

from .common import DRAM, SP_AXIS, TP_AXIS


def image_rows(key: bytes, buf, hidden: int) -> np.ndarray | ValueError:
    """A stored value -> its bf16 rows [n, hidden] (a copy: the reader may reuse the buffer), or why it has none."""
    from models.demos.deepseek_v41_flash.multimodal.format import embeddings

    try:
        return np.copy(embeddings(buf, hidden))
    except ValueError as e:
        return ValueError(f"media key {key.hex()}: {e}")


def clip_spans(refs, start: int, end: int) -> list[tuple[int, int]]:
    """The refs' positions inside [start, end)."""
    spans = [(max(int(r.start_pos), start), min(int(r.end_pos), end)) for r in refs]
    return [(a, b) for a, b in spans if a < b]


class ImageSplice:
    """Writes the images' rows over a chunk's token embeddings, in the model's natural row order."""

    def __init__(self, mesh, hidden: int, chunk: int):
        self.sp, self.chunk = int(mesh.shape[SP_AXIS]), int(chunk)
        self.buffers = MediaSpliceBuffers(
            mesh,
            sp=self.sp,
            hidden=int(hidden),
            s_total=self.chunk,
            mesh_shape=tuple(mesh.shape),
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            by_position=True,
            fixed_height=True,
        )

    def stage(self, refs, rows_of, start: int, end: int) -> None:
        # (planned as a chunk at 0: chip r then holds rows [r W, (r + 1) W), the natural order)
        shifted = [MediaRef(0, r.start_pos - start, r.end_pos - start, r.media_key) for r in refs]
        keyed = {(s.start_pos, s.end_pos): r for s, r in zip(shifted, refs)}
        plan = plan_media_splice(
            shifted,
            [PrefillChunk(0, 0, end - start)],
            lambda s: rows_of(keyed[s.start_pos, s.end_pos]),
            self.sp,
            self.chunk // self.sp,
            by_position=True,
        )
        self.buffers.refill(plan)

    def apply(self, emb: ttnn.Tensor) -> ttnn.Tensor:
        return splice_media(emb, self.buffers)


def owned_mask(spans, start: int, chunk: int, chips: int) -> torch.Tensor:
    """[chips * row tiles, 1, 1, 32] 1 at the image positions of the chips' own rows, chip-linear."""
    flat = torch.zeros(chunk, dtype=torch.float32)
    for a, b in spans:
        flat[max(a - start, 0) : max(b - start, 0)] = 1
    assert chunk % (chips * 32) == 0, (chunk, chips)
    return flat.reshape(-1, 1, 1, 32)


class ImageMask:
    """Which of each chip's own rows are image tokens: a persistent device tensor [row tiles, 1, 1, 32]."""

    def __init__(self, mesh, chunk: int):
        self.mesh, self.chunk = mesh, int(chunk)
        self.chips = int(mesh.shape[SP_AXIS]) * int(mesh.shape[TP_AXIS])
        self.tensor = ttnn.to_device(self._host([], 0), mesh, memory_config=DRAM)

    def _host(self, spans, start: int):
        return ttnn.from_torch(
            owned_mask(spans, start, self.chunk, self.chips),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def write(self, spans, start: int) -> ttnn.Tensor:
        ttnn.copy_host_to_device_tensor(self._host(spans, start), self.tensor)
        return self.tensor


class ChunkImages:
    """One chunk's images: fetched and checked on the host before any device work."""

    def __init__(self, refs, rows_of, failed=None, failures: Counter | None = None):
        self.refs, self.rows_of = list(refs), rows_of
        self.failed, self.failures = failed or {}, failures

    @classmethod
    def fetch(cls, reader, hidden: int, refs, sink, failures: Counter) -> "ChunkImages":
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import fetch_media

        return cls(*fetch_media(reader, hidden, refs, sink, failures, decode=image_rows), failures)

    @classmethod
    def zeros(cls, refs, hidden: int) -> "ChunkImages":
        """Zero rows, for the warm-up: the store need not be reachable."""
        return cls(refs, lambda r: np.zeros((r.num_tokens, hidden), dtype=np.uint16))
