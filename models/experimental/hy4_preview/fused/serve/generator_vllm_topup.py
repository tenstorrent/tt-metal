# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``generator_vllm_engine.HYV4EngineForCausalLM`` with the 4,096 grid of our own store put back under vLLM's
prefix cache. Select it with ``HY4_VLLM_CLASS=models.experimental.hy4_preview.fused.serve.generator_vllm_topup:HYV4EngineTopUp``.

vLLM's hit is whole KV blocks = whole pool frames: a prompt that continues a stored conversation of L tokens starts
its prefill at 8,192 * (L // 8,192), where our own store restarts at 4,096 * (L // 4,096). When L lies in the
upper half of its last frame, the stack pass over that frame's LOWER half computes rows the pool already holds: the
previous request wrote them into its own last frame, which vLLM freed (a partial block is never hashed) but nobody
has written since. This class keeps its own record of such halves:

    digest of the first 8,192 j + 4,096 tokens  ->  (pool frame, the version of its lower half)

written whenever a pass of the stack fills the lower half of a frame, and, when vLLM asks for the pass
[8,192 j, 8,192 j + 4,096) of a prompt whose digest is on record with the half unchanged, it copies that frame
inside the pool (``copy_pool``, about 1 ms) instead of running the pass (about 1 s). The rows of positions below
8,192 j + 4,096 depend on the tokens below it only, so the copy is what the pass would write. A frame's lower
half is written by a pass that starts at the frame's first position, by a decode pass that appends below its
middle, by such a copy, or by an external KV connector load: each bumps the half's version, and a record is used
only at the version it was made at. Nothing changes for vLLM: the chunk is done.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict

import numpy as np

from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import FRAME, HYV4EngineForCausalLM

HALF = FRAME // 2
RECORDS = 8192  # halves on record (the oldest forgotten first)


class HYV4EngineTopUp(HYV4EngineForCausalLM):
    model_capabilities = dict(HYV4EngineForCausalLM.model_capabilities)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.grid == HALF and self.chunk == HALF, (self.grid, self.chunk)
        self._low = [0] * self.pool_frames  # per pool frame: bumped by every write below its middle
        self._halves = OrderedDict()  # digest -> (pool frame, its _low at the time)
        self.count["topups"] = 0
        self.count["halves_recorded"] = 0

    @staticmethod
    def _digest(ids, upto: int) -> bytes:
        return hashlib.blake2b(np.asarray(ids[:upto], dtype=np.int32).tobytes(), digest_size=16).digest()

    def _record(self, digest: bytes, frame: int) -> None:
        self._halves[digest] = (frame, self._low[frame])
        self._halves.move_to_end(digest)
        self.count["halves_recorded"] += 1
        while len(self._halves) > RECORDS:
            self._halves.popitem(last=False)

    def _prefill_pass(self, frames, ids, start: int, end: int) -> None:
        j, lower = start // FRAME, start % FRAME == 0
        whole_half = lower and end - start == HALF
        digest = self._digest(ids, end) if whole_half else None
        if whole_half:
            source = self._halves.get(digest)
            if source is not None and self._low[source[0]] == source[1]:
                self.count["topups"] += 1
                if source[0] == frames[j]:  # (vLLM handed the same frame out again: the half is in place)
                    return
                t0 = time.perf_counter()
                self.model.copy_pool([(source[0], frames[j])])
                self.busy_s["copy"] += time.perf_counter() - t0
                self.count["frames_copied"] += 1
                self._version[frames[j]] += 1  # (the workbench does not hold this frame: the next pass copies it in)
                self._low[frames[j]] += 1
                self._record(digest, frames[j])
                return
        if lower:
            self._low[frames[j]] += 1
        super()._prefill_pass(frames, ids, start, end)
        if whole_half:
            self._record(digest, frames[j])

    def _appended(self, frames, first: int, last: int) -> None:
        """Positions [first, last] of the conversation on ``frames`` were written by a decode pass."""
        for position in range(first, last + 1):
            if position % FRAME < HALF and position // FRAME < len(frames):
                self._low[frames[position // FRAME]] += 1

    def _passes(self, steps: dict, want_logits: bool):
        for frames, _, position in steps.values():
            self._appended(frames, position, position)
        return super()._passes(steps, want_logits)

    def _block_pass(self, steps: dict, drafts: dict, left: dict = None):
        for row, (frames, _, position) in steps.items():  # (the verify's rows and the drafter's behind them)
            self._appended(frames, position, position + 2 * self.max_block)
        return super()._block_pass(steps, drafts, left)

    def note_kv_blocks_loaded(self, block_ids) -> None:
        """Invalidate both the workbench (base class) and recorded lower halves after an external KV connector load."""
        super().note_kv_blocks_loaded(block_ids)
        if block_ids is None:
            self._halves.clear()
            return
        for block in block_ids:
            frame = int(block)
            if 0 < frame < self.pool_frames:
                self._low[frame] += 1

    def stats(self) -> dict:
        return dict(super().stats(), halves_on_record=len(self._halves))
