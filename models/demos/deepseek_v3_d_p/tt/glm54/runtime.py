# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill runtime for GLM-5.4: ``TtPrefillRuntime`` driving ``TtGlm54Transformer``, plus the loop handoff.

A pipeline stage holds whole loop passes (``loop_passes``). The stage ending on a loop pass before the last (G1)
sends the next pass's stage (G2) pass 1's KVPE rows and top-k sets after the activation (``tt/loop_handoff.py``);
G2 writes the rows into its copy of pass 1's cache (bank A) before its forward and receives the sets straight into
its model's (``TtGlm54Transformer.loop_index_sets``). Traced, both sides use persistent buffers: G1's sender, which
its captured forward fills, and G2's inbound buffers, which the D2D drain fills (``claim_persistent_extras``). Eager,
G1 returns fresh handoff buffers per chunk and G2 takes the received segments as ``prefill_chunk(loop_handoff=...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, validate_chunks
from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer
from models.demos.deepseek_v3_d_p.tt.loop_handoff import LoopHandoff, LoopHandoffSender, write_kvpe_copy
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig


@dataclass
class TtGlm54RuntimeConfig(TtPrefillRuntimeConfig):
    # Stage placement: the loop passes this rank runs its loop layers in (None: every pass it holds).
    loop_passes: Optional[tuple] = None
    # The damp gates' host weights, one dict per loop pass (reference.glm_5_4.synthetic_gates form).
    loop_gates: Optional[list] = None

    @classmethod
    def extend(cls, base: TtPrefillRuntimeConfig, **loop_fields) -> "TtGlm54RuntimeConfig":
        """``base``'s fields plus the loop fields."""
        return cls(**{f.name: getattr(base, f.name) for f in fields(base)}, **loop_fields)


class TtGlm54Runtime(TtPrefillRuntime):
    MODEL_CLS = TtGlm54Transformer

    def __init__(self, mesh_device, hf_config, state_dict: dict, config: TtGlm54RuntimeConfig):
        # The loop handoff, built at compile(): the stage's handoff shape and cache layers, the sending stage's
        # persistent buffers (traced), the receiving stage's persistent inbound buffers.
        self._loop_handoff = None
        self._loop_kv_layers = None
        self._loop_sender = None
        self._loop_handoff_in = None
        super().__init__(mesh_device, hf_config, state_dict, config)

    def _new_model(self, **kwargs):
        # The gates are host bf16 weights, never in the TTNN cache; they join the (cache-only) state dict here, after
        # the cache check, so they cannot pass for the weights an incomplete cache would be rebuilt from.
        kwargs["state_dict"] = {**kwargs["state_dict"], "loop_gates": self.config.loop_gates}
        return super()._new_model(loop_passes=self.config.loop_passes, **kwargs)

    def warmup_ack_count(self) -> int:
        """As the shared runtime's, per layer PASS: a looped rank acks once per block run (106 for the whole model)."""
        if not self.config.use_trace or self._trace_d2h_service is None:
            return 0
        return self.config.forward_chunks * self.layer_ack_layers(0, self.model.num_layer_passes)[1]

    @property
    def receives_loop_handoff(self) -> bool:
        """Loop pass >= 2 stage (G2): pass 1's KVPE rows and top-k sets arrive after the activation."""
        return self.model.receives_loop_handoff

    @property
    def sends_loop_handoff(self) -> bool:
        """Stage ending on a loop pass before the last (G1): it sends the loop handoff downstream."""
        return self.model.sends_loop_handoff

    def loop_handoff_segments(self) -> list:
        """``(global spec, mapper config)`` of the loop handoff's D2D segments, in wire order (KVPE rows, then the
        top-k sets): the boundary tail this stage sends or receives. Available after compile()."""
        assert self._loop_handoff is not None, "loop_handoff_segments(): no loop handoff on this stage, or not compiled"
        return self._loop_handoff.segments()

    def _build_loop_handoff(self, kv_caches: MlaKvCaches) -> None:
        """Shape the G1 -> G2 handoff from this stage's cache and model, and allocate its persistent buffers."""
        if not (self.sends_loop_handoff or self.receives_loop_handoff) or self._loop_handoff is not None:
            return
        hf = self.hf_config
        storage = kv_caches.kvpe.storage
        self._loop_handoff = LoopHandoff(
            mesh_shape=tuple(self.config.mesh_shape),
            chunk_size_global=self.config.chunk_size,
            kv_layers=hf.loop_last_layer - hf.loop_first_layer + 1,
            kv_width=int(storage.shape[-1]),
            kv_dtype=storage.dtype,
            index_shape=tuple(self.model.indexer_indices_shape()),
            num_index_sets=len(self.model.loop_index_sets),
            forward_chunks=self.config.forward_chunks,
        )
        # The loop layers' slots in this stage's cache: the stage starts at or before the loop (G1, G2: slot 0).
        self._loop_kv_layers = {
            "first_kv_layer": hf.loop_first_layer - self.config.first_layer_idx,
            "num_kv_layers": self.model.num_kvpe_cache_layers,
        }
        # The top-k sets are the model's: G1 sends what its pass 1 filled, G2 receives straight into what its pass 2
        # reads.
        if self.sends_loop_handoff:
            self._loop_sender = self._new_loop_sender(self.model.loop_index_sets)
        if self.receives_loop_handoff:
            # Initialize the persistent KV buffers and all top-k sets before warm-up.
            self._loop_handoff_in = self._new_loop_sender(self.model.loop_index_sets).segments()
            for t in self._loop_handoff_in:
                zeros = ttnn.zeros_like(t)
                ttnn.copy(zeros, t)
                ttnn.deallocate(zeros)

    def _new_loop_sender(self, index_sets: list) -> LoopHandoffSender:
        return LoopHandoffSender(self.mesh_device, self._loop_handoff, index_sets=index_sets, **self._loop_kv_layers)

    def _loop_metadata_dev(self, slot_id: int, actual_start: int, actual_end: int) -> tuple:
        """Eager loop handoff: the chunk's (slot, start, end) as the device scalars collect / write_kvpe_copy read."""
        return tuple(self._meta1_dev(v) for v in (slot_id, actual_start, actual_end))

    def _write_loop_kvpe(self, kv_caches: MlaKvCaches, kvpe_rows: ttnn.Tensor, metadata) -> None:
        """G2: write pass 1's KVPE rows of this chunk into the stage's copy (bank A), before pass 2 reads it."""
        write_kvpe_copy(kv_caches.kvpe.storage, kvpe_rows, metadata, self._loop_handoff, **self._loop_kv_layers)

    def compile(self, kv_caches: MlaKvCaches) -> None:
        self._build_loop_handoff(kv_caches)
        super().compile(kv_caches)

    def _warm_chunk_kwargs(self) -> dict:
        """The eager warm-up chunk of a receiving stage takes a zero loop handoff."""
        if not self._loop_handoff_in:
            return {}
        return {"loop_handoff": [ttnn.zeros_like(t) for t in self._loop_handoff_in]}

    def _persistent_extras(self) -> list:
        """The inbound D2D extras, in segment order: the loop handoff is the tail."""
        return super()._persistent_extras() + (list(self._loop_handoff_in) if self.receives_loop_handoff else [])

    def _forward_traced_packed(self, kv_caches: MlaKvCaches, active_chunks: int | None = None):
        # A partial trace never reads or updates the unused position's KV. Keep the
        # wire shape fixed so the same sockets and persistent tensors can be reused.
        records = self._packed_metadata[:active_chunks]
        if self.receives_loop_handoff:
            for i, record in enumerate(records):
                self._write_loop_kvpe(kv_caches, self._loop_handoff_in[i], record)
        out = super()._forward_traced_packed(kv_caches, active_chunks)
        if self._loop_sender is not None:
            for i, record in enumerate(records):
                self._loop_sender.collect(kv_caches.kvpe.storage, record, i)
        return out

    def _forward_traced(self, kv_caches: MlaKvCaches):
        if self.config.forward_chunks > 1:
            return super()._forward_traced(kv_caches)
        if self.receives_loop_handoff:
            # Bank A at the received record's (slot, start, end): _trace_metadata is filled from the D2D record.
            # Top-k segments already landed in the persistent model.loop_index_sets.
            self._write_loop_kvpe(kv_caches, self._loop_handoff_in[0], self._trace_metadata)
        out = super()._forward_traced(kv_caches)
        if self._loop_sender is not None:
            self._loop_sender.collect(kv_caches.kvpe.storage, self._trace_metadata)
        return out

    @property
    def trace_send_segments(self) -> Optional[list]:
        """The shared runtime's segments, then the loop handoff on a sending stage."""
        segments = super().trace_send_segments
        if segments is None or self._loop_sender is None:
            return segments
        return segments + self._loop_sender.segments()

    def send_warmup_inputs(self, words: tuple) -> Optional[tuple]:
        """The shared runtime's warm-up operands, then zero loop handoff segments on a sending stage."""
        warm = super().send_warmup_inputs(words)
        if warm is None or self._loop_sender is None:
            return warm
        segments, md = warm
        segments = segments if isinstance(segments, list) else [segments]
        return [*segments, *(ttnn.zeros_like(b) for b in self._loop_sender.segments())], md

    def prefill_chunk(
        self, input_tensor, kv_caches, slot_id, actual_start, actual_end, *args, loop_handoff=None, **kwargs
    ):
        """Run one chunk with the same ownership rules as a packed handoff."""

        def run():
            return super(TtGlm54Runtime, self).prefill_chunk(
                input_tensor, kv_caches, slot_id, actual_start, actual_end, *args, **kwargs
            )

        return self._with_handoff(kv_caches, [PrefillChunk(slot_id, actual_start, actual_end)], loop_handoff, run)

    def prefill_forward(self, input_tensor, kv_caches, chunks, *args, loop_handoff=None, **kwargs):
        """Wire order after activation and MTP IDs is KV per position, then top-k per group."""
        if self.receives_loop_handoff and not self.config.use_trace:
            # The handoff writes cache rows before the shared runtime validates the forward.
            cfg = self.config
            validate_chunks(
                chunks,
                chunk_size=cfg.chunk_size,
                forward_chunks=cfg.forward_chunks,
                num_users=cfg.num_users,
                max_seq_len=cfg.max_seq_len,
            )

        def run():
            return super(TtGlm54Runtime, self).prefill_forward(input_tensor, kv_caches, chunks, *args, **kwargs)

        return self._with_handoff(kv_caches, chunks, loop_handoff, run)

    def _with_handoff(self, kv_caches, chunks, loop_handoff, run):
        """Traces own persistent segments. Eager calls consume inbound segments and return fresh ones."""
        if (loop_handoff is not None) != self.receives_loop_handoff:
            raise ValueError("loop_handoff is required exactly on the stage receiving pass 1")
        if loop_handoff is not None and len(loop_handoff) != len(self._loop_handoff_in):
            raise ValueError("loop handoff segments missing")
        if self.config.use_trace:
            if loop_handoff is not None:
                for src, dst in zip(loop_handoff, self._loop_handoff_in, strict=True):
                    if self._extras_are_caller_filled:
                        assert src is dst, "claimed loop handoff must use the persistent buffers"
                    else:
                        ttnn.copy(src, dst)
                        ttnn.deallocate(src)
            out = run()
            return self.trace_send_segments if out is not None and self._loop_sender is not None else out

        send = self.sends_loop_handoff and not self.config.is_last_rank
        if loop_handoff is None and not send:
            return run()
        records = [self._loop_metadata_dev(c.slot_id, c.actual_start, c.actual_end) for c in chunks if not c.is_empty]
        try:
            if loop_handoff is not None:
                for i, record in enumerate(records):
                    self._write_loop_kvpe(kv_caches, loop_handoff[i], record)
                for src, dst in zip(loop_handoff[len(chunks) :], self.model.loop_index_sets, strict=True):
                    ttnn.copy(src, dst)
            out = run()
            if not send or out is None:
                return out
            sender = self._new_loop_sender([ttnn.clone(t) for t in self.model.loop_index_sets])
            for i, record in enumerate(records):
                sender.collect(kv_caches.kvpe.storage, record, i)
            for unused in sender.kvpe_packed[len(records) :]:
                zeros = ttnn.zeros_like(unused)
                ttnn.copy(zeros, unused)
                ttnn.deallocate(zeros)
            return [*(out if isinstance(out, list) else [out]), *sender.segments()]
        finally:
            for t in loop_handoff or ():
                ttnn.deallocate(t)
            for record in records:
                for t in record:
                    ttnn.deallocate(t)
