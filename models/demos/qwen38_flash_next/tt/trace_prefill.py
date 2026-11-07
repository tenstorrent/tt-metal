# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent inputs for traced sparse MoE chunked prefill ().

The input buffers remain at stable device addresses across trace replays.
Trace capture is deliberately not enabled until the QSA cache/indexer
position and PLE state updates are made replay-safe.
"""

from dataclasses import dataclass

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.prefill_runtime import (
    PrefillPositionTracker,
    PrefillRuntimePosition,
    PrefillTraceCapabilities,
    plan_prefill_execution,
)


@dataclass
class PrefillChunkMetadata:
    start: int
    valid_len: int
    chunk_size: int

    def __post_init__(self):
        if self.start < 0:
            raise ValueError("chunk start must be nonnegative")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 < self.valid_len <= self.chunk_size:
            raise ValueError("invalid valid_len")


class SparsePrefillInputs:
    """Own persistent token IDs and metadata for one fixed-size chunk."""

    def __init__(self, model, chunk_size=2048):
        self.model = model
        self.chunk_size = chunk_size
        self.token_ids = None
        self.metadata = None
        self.runtime_kv_positions = None
        self.runtime_indexer_key_positions = None
        self.runtime_indexer_block_positions = None

    def prepare_chunk(self, tokens, start, valid_len=None):
        """Return a fixed-size, right-padded chunk.

        tokens: [rows, N], where 0 < N <= chunk_size.
        The original valid length is preserved separately.
        """
        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if tokens.ndim != 2 or tokens.shape[0] != self.model.rows:
            raise ValueError(f"expected token rows {self.model.rows}, " f"got {tuple(tokens.shape)}")

        n = tokens.shape[1]
        if not 0 < n <= self.chunk_size:
            raise ValueError(f"chunk length must be 1..{self.chunk_size}, got {n}")

        length = n if valid_len is None else int(valid_len)
        if not 0 < length <= n:
            raise ValueError("invalid valid_len")

        if n == self.chunk_size:
            return tokens, length

        padded = torch.zeros(
            (self.model.rows, self.chunk_size),
            dtype=tokens.dtype,
            device=tokens.device,
        )
        padded[:, :n] = tokens
        return padded, length

    def allocate(self):
        if self.token_ids is not None:
            return

        zeros = torch.zeros(
            self.model.rows,
            self.chunk_size,
            dtype=torch.int32,
        )
        self.token_ids = self.model._token_ids(zeros)

    def update(self, tokens, start, valid_len=None):
        tokens, length = self.prepare_chunk(tokens, start, valid_len)

        self.model._check_tokens(tokens, "traced prefill")
        self.metadata = PrefillChunkMetadata(
            start=int(start),
            valid_len=length,
            chunk_size=self.chunk_size,
        )

        self.allocate()

        # Keep the destination tensor and its device address unchanged.
        uploaded = self.model._token_ids(tokens)
        try:
            ttnn.copy(uploaded, self.token_ids)
        finally:
            ttnn.deallocate(uploaded)

    def _indexer_compress_ratio(self):
        for layer in self.model.layers:
            attention = getattr(layer, "attention", None)
            indexer = getattr(attention, "indexer", None)
            if indexer is not None:
                return indexer.cfg.compress_ratio
        return None

    def _position_tensor(self, value):
        return ttnn.from_torch(
            torch.tensor([[[[value]]]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.model.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.model.mesh),
        )

    def update_runtime_kv_positions(self, start):
        """Update the persistent attention KV write offset."""
        start = int(start)
        if start < 0:
            raise ValueError("KV position must be non-negative")

        if getattr(self, "runtime_kv_positions", None) is None:
            self.runtime_kv_positions = self._position_tensor(start)
            return

        uploaded = self._position_tensor(start)
        try:
            ttnn.copy(uploaded, self.runtime_kv_positions)
        finally:
            ttnn.deallocate(uploaded)

    def update_runtime_indexer_positions(self, start):
        ratio = self._indexer_compress_ratio()
        if ratio is None:
            return

        for layer in self.model.layers:
            attention = getattr(layer, "attention", None)
            indexer = getattr(attention, "indexer", None)
            if indexer is not None:
                indexer.prepare_runtime_cache_writes()

        start = int(start)
        if start < 0 or start % ratio:
            raise ValueError("invalid runtime indexer position")

        if self.runtime_indexer_key_positions is None:
            self.runtime_indexer_key_positions = self._position_tensor(start)

        if self.runtime_indexer_block_positions is None:
            self.runtime_indexer_block_positions = self._position_tensor(start // ratio)

        for target, value in (
            (self.runtime_indexer_key_positions, start),
            (self.runtime_indexer_block_positions, start // ratio),
        ):
            uploaded = self._position_tensor(value)
            try:
                ttnn.copy(uploaded, target)
            finally:
                ttnn.deallocate(uploaded)

    def free(self):
        for name in (
            "runtime_kv_positions",
            "runtime_indexer_key_positions",
            "runtime_indexer_block_positions",
        ):
            tensor = getattr(self, name, None)
            if tensor is not None:
                ttnn.deallocate(tensor)
                setattr(self, name, None)
        if self.token_ids is not None:
            ttnn.deallocate(self.token_ids)
            self.token_ids = None
        self.metadata = None


class SparsePrefillTraceController:
    """prefill orchestration with conservative trace eligibility.

    Multi-position trace replay is not supported until QSA, PLE,
    and GDN runtime-state dependencies have been validated.
    """

    def __init__(self, model, chunk_size=2048):
        if chunk_size <= 0 or chunk_size % 128:
            raise ValueError("chunk_size must be a positive multiple of 128")

        self.model = model
        self.chunk_size = chunk_size
        self.capture = None
        self.capture_start = None
        self.capture_valid_len = None
        self.replay_enabled = False
        self.capabilities = PrefillTraceCapabilities()
        self.chunks_executed = 0
        self.position_tracker = PrefillPositionTracker()

    def plan_chunks(self, total_tokens, valid_tokens=None):
        """Plan fixed-size chunks, including the final padded chunk."""
        if total_tokens <= 0:
            raise ValueError("total_tokens must be positive")

        if total_tokens % 128:
            raise ValueError("total_tokens must be padded to 128")

        if valid_tokens is None:
            valid_tokens = total_tokens

        if not 0 < valid_tokens <= total_tokens:
            raise ValueError("invalid valid_tokens")

        if total_tokens - valid_tokens >= 128:
            raise ValueError("padding must be smaller than 128 tokens")

        chunks = []
        for start in range(0, total_tokens, self.chunk_size):
            physical_len = min(self.chunk_size, total_tokens - start)
            remaining = valid_tokens - start

            if remaining <= 0:
                raise ValueError("chunk contains no valid tokens")

            valid_len = min(physical_len, remaining)

            chunks.append(
                PrefillChunkMetadata(
                    start=start,
                    valid_len=valid_len,
                    chunk_size=physical_len,
                )
            )

        return chunks

    def execution_plan(self, total_tokens, cache_capacity, valid_tokens=None):
        """Plan chunks without expanding the final cache write."""
        chunks = self.plan_chunks(total_tokens, valid_tokens)
        return plan_prefill_execution(
            chunks,
            trace_chunk_size=self.chunk_size,
            cache_capacity=cache_capacity,
        )

    def can_replay(self, start, valid_len=None):
        """Trace eligibility requires explicit device validation.

        Disabled by default, even for matching positions.
        """
        return (
            self.replay_enabled
            and self.capabilities.supports_multichunk_replay
            and self.capture is not None
            and start == self.capture_start
            and valid_len == self.capture_valid_len
        )

    def run_chunk(self, tokens, start, inputs, valid_len=None):
        """Execute one full-size chunk using persistent inputs.

        Trace replay remains disabled until device-runtime dependencies
        have been validated.
        """
        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if inputs.model is not self.model:
            raise ValueError("persistent inputs belong to another model")
        if inputs.chunk_size != self.chunk_size:
            raise ValueError("persistent input chunk size does not match controller")
        if tuple(tokens.shape) != (self.model.rows, self.chunk_size):
            raise ValueError(
                f"expected full chunk [{self.model.rows}, {self.chunk_size}], " f"got {tuple(tokens.shape)}"
            )

        position = PrefillRuntimePosition(
            start=int(start),
            chunk_size=self.chunk_size,
            valid_len=self.chunk_size if valid_len is None else int(valid_len),
        )
        self.position_tracker.validate(position)

        if self.can_replay(start, valid_len):
            inputs.update(tokens, start, valid_len)
            result = self.capture.replay(blocking=True)
        else:
            result = self.model.prefill_chunk_persistent(tokens, start, inputs, valid_len=valid_len)

        # Advance only after successful execution.
        self.position_tracker.advance(position)
        self.chunks_executed += 1
        return result

    def run_short_chunk(self, tokens, start, valid_len=None):
        """Execute a short final chunk without expanding cache writes."""
        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if tokens.ndim != 2 or tokens.shape[0] != self.model.rows:
            raise ValueError("invalid token rows")

        physical_len = tokens.shape[1]
        if not 0 < physical_len < self.chunk_size:
            raise ValueError("expected a short final chunk")
        if physical_len % 128:
            raise ValueError("short chunk length must be a multiple of 128")

        position = PrefillRuntimePosition(
            start=int(start),
            chunk_size=physical_len,
            valid_len=physical_len if valid_len is None else int(valid_len),
        )
        self.position_tracker.validate(position)

        result = self.model._prefill_chunk(
            tokens,
            start,
            valid_len=valid_len,
        )

        self.position_tracker.advance(position)
        self.chunks_executed += 1
        return result

    def run_planned_chunk(self, tokens, plan, inputs=None):
        """Dispatch a capacity-checked execution-plan entry."""
        if plan.trace_chunk_size != self.chunk_size:
            raise ValueError("execution plan uses a different trace chunk size")

        if plan.start != self.position_tracker.position:
            raise ValueError("execution plan does not continue current position")

        tokens = torch.as_tensor(tokens, dtype=torch.long)
        expected = (self.model.rows, plan.physical_len)

        if tuple(tokens.shape) != expected:
            raise ValueError(f"expected planned tokens {expected}, got {tuple(tokens.shape)}")

        if plan.physical_end > plan.cache_capacity:
            raise ValueError("planned chunk exceeds cache capacity")

        if plan.use_fixed_trace_shape:
            if inputs is None:
                raise ValueError("full-size chunk requires persistent inputs")
            return self.run_chunk(
                tokens,
                plan.start,
                inputs,
                valid_len=plan.valid_len,
            )

        return self.run_short_chunk(
            tokens,
            plan.start,
            valid_len=plan.valid_len,
        )

    def run_sequence(
        self,
        tokens,
        inputs,
        cache_capacity,
        valid_tokens=None,
    ):
        """Execute a complete padded sequence using planned chunks.

        Full chunks use persistent inputs; short final chunks use
        the original eager path.

        The model must have been reset before this method is called.
        This method does not enable trace capture or replay.
        """
        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if tokens.ndim != 2 or tokens.shape[0] != self.model.rows:
            raise ValueError("invalid sequence token shape")

        total_tokens = tokens.shape[1]

        if self.position_tracker.position != 0:
            raise RuntimeError("controller must be reset before a new sequence")

        plan = self.execution_plan(
            total_tokens=total_tokens,
            cache_capacity=cache_capacity,
            valid_tokens=valid_tokens,
        )

        results = []

        for chunk in plan:
            chunk_tokens = tokens[
                :,
                chunk.start : chunk.physical_end,
            ]

            result = self.run_planned_chunk(
                chunk_tokens,
                chunk,
                inputs=inputs if chunk.use_fixed_trace_shape else None,
            )

            results.append(result)

        return results

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.capture_start = None
        self.capture_valid_len = None
        self.replay_enabled = False
        self.chunks_executed = 0
        self.position_tracker.reset()
