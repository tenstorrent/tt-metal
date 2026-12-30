# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill runtime for GLM-5.4: ``TtPrefillRuntime`` driving ``TtGlm54Transformer``, plus the loop handoff.

A pipeline stage holds whole loop passes (``loop_passes``). The stage ending on a loop pass before the last (G1)
sends the next pass's stage (G2) pass 1's KVPE rows and top-k sets after the activation (``tt/loop_handoff.py``);
G2 writes the rows into its copy of pass 1's cache (bank A) before its forward and receives the sets straight into
its model's (``TtGlm54Transformer.loop_index_sets``). Traced, both sides use persistent buffers: G1's sender, which
its captured forward fills, and G2's inbound buffers, which the D2D drain fills (``claim_persistent_extras``). Eager,
G1 returns fresh handoff buffers per chunk and G2 takes the received segments as ``prefill_chunk(loop_handoff=...)``.

Media: the first rank takes the chunk's ``media_refs`` and its model splices their image rows, read from
``media_embedding_reader`` (which ``release_trace`` closes), over the token embeddings. Traced, ``compile`` allocates
the splice's buffers before the capture and ``prefill_chunk`` stages each chunk's rows before its replay.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

from loguru import logger

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN, MediaRef, PrefillChunk
from models.demos.common.prefill.runners.visit_plan import VisitPlan
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import ChunkRotaryTables, MediaGrid, MediaPositions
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
    visit_plan: Optional[VisitPlan] = None

    @classmethod
    def extend(cls, base: TtPrefillRuntimeConfig, **loop_fields) -> "TtGlm54RuntimeConfig":
        """``base``'s fields plus the loop fields."""
        return cls(**{f.name: getattr(base, f.name) for f in fields(base)}, **loop_fields)


class TtGlm54Runtime(TtPrefillRuntime):
    MODEL_CLS = TtGlm54Transformer

    def __init__(
        self, mesh_device, hf_config, state_dict: dict, config: TtGlm54RuntimeConfig, media_embedding_reader=None
    ):
        """media_embedding_reader: the first rank's EmbeddingReader, or None when this run splices no images."""
        self._media_tables = None
        # The last chunk's image grids, (start, rows, columns) each, which the runner forwards to later ranks.
        self.media_grids = ()
        # The loop handoff, built at compile(): the stage's handoff shape and cache layers, the sending stage's
        # persistent buffers (traced), the receiving stage's persistent inbound buffers.
        self._loop_handoff = None
        self._loop_kv_layers = None
        self._loop_sender = None
        self._loop_handoff_in = None
        self._visits = {}
        super().__init__(mesh_device, hf_config, state_dict, config)
        self.media_embedding_reader = self.model.media_embedding_reader = media_embedding_reader

    def _mtp_config_and_cache(self, k: int):
        if getattr(self.hf_config, "model_type", None) != "glm_loop_text":
            return super()._mtp_config_and_cache(k)

        from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig

        return MTPConfig.from_hf_config(self.hf_config, num_levels=k), Path(self.config.weight_cache_path) / "mtp"

    def _new_model(self, **kwargs):
        # The gates are host bf16 weights, never in the TTNN cache; they join the (cache-only) state dict here, after
        # the cache check, so they cannot pass for the weights an incomplete cache would be rebuilt from.
        kwargs["state_dict"] = {**kwargs["state_dict"], "loop_gates": self.config.loop_gates}
        return super()._new_model(
            loop_passes=self.config.loop_passes, split_loop=self.config.visit_plan is not None, **kwargs
        )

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
            # The traced forward's inbound buffers, which the D2D drain fills. Zeroed once (allocation does not clear),
            # so nothing reads uninitialized memory before the first drain. [1:] are the model's own sets, so this
            # zeroes those too.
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
        if self.config.visit_plan is not None:
            self._compile_visits(kv_caches, self.config.visit_plan)
            self.compiled = True
            return
        self._build_loop_handoff(kv_caches)
        cfg = self.config
        if self.media_embedding_reader is not None and cfg.is_first_rank and cfg.use_trace:
            self.model.enable_traced_media(cfg.chunk_size)
        super().compile(kv_caches)
        self._warm_media()

    def _warm_media(self) -> None:
        """Compile the splice for one chunk, on zero rows (its shapes are fixed by the chunk, not by the refs): serving
        then compiles nothing for media, and the store need not be reachable yet. Traced, compile()'s warm passes
        compile it."""
        cfg = self.config
        if self.media_embedding_reader is None or not cfg.is_first_rank or cfg.use_trace:
            return
        n = cfg.chunk_size // cfg.sp_factor
        self.model.warm_media([MediaRef(0, 0, n, stub_media_key(n, 0))], cfg.chunk_size)

    def _check_media_refs(self) -> None:
        """Refuse media refs this runtime cannot splice, before any device work."""
        cfg = self.config
        if not cfg.is_first_rank:
            raise ValueError("media is spliced on the first rank only; a non-first rank must not be given media refs")
        if self.media_embedding_reader is None:
            raise ValueError("media refs need a media_embedding_reader")

    def set_layer_completion_sink(self, sink) -> None:
        for view in self._visits.values():
            view.set_layer_completion_sink(sink)
        if not self._visits:
            super().set_layer_completion_sink(sink)
        self.model.chunk_failure_sink = sink

    def set_chunk_failure_sink(self, sink) -> None:
        """Where chunk_failed goes when layer acks travel as D2H records rather than through a sink."""
        self.model.chunk_failure_sink = sink

    def release_trace(self) -> None:
        """The runner's pre-close hook: the shared release, then the splice's buffers and the media embedding reader.
        Idempotent. A failed close is logged, not raised, so it cannot abort device teardown."""
        try:
            if self._visits:
                self.release_captures()
                for view in self._visits.values():
                    view.release_trace()
            super().release_trace()
        finally:
            try:
                model = getattr(self, "model", None)
                if model is not None:
                    model.release_media()
            finally:
                reader, self.media_embedding_reader = self.media_embedding_reader, None
                if model is not None:
                    model.media_embedding_reader = None
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        logger.exception("[glm54] closing the media embedding reader")

    def _compile_visits(self, caches: MlaKvCaches, plan: VisitPlan) -> None:
        """Bind one execution context per visit before capture. Blocks, weights, history and KV stay on the owner."""
        cfg = self.config
        if cfg.forward_chunks != 1 or cfg.dflash_enabled or self.media_embedding_reader or self.compiled:
            raise ValueError("visits require a fresh, single-chunk GLM runtime without media")
        stage = next(s for s in range(plan.num_stages) if plan.rank_slice(s).first_layer == cfg.first_layer_idx)
        if cfg.loop_passes:
            self.model.visit_gate = self.make_placeholder_activation()
        self._retained = {}  # What each visit of a revisited stage leaves for, or takes from, its lane.
        revisited = len(plan.local(stage)) == 2
        kept = [*self.model.loop_index_sets, *([self.model.visit_gate] if self.model.loop_gates else [])]
        self._saved = [[ttnn.zeros_like(t) for t in kept if revisited] for _ in range(plan.depth)]
        self._live = [None] * plan.depth

        for i, visit in enumerate(plan.visits):
            if visit.stage != stage:
                continue
            # Fork before compile creates any controller, persistent input, metadata or output.
            # The underlying layer objects are shared, so re-bind their controller before capture.
            view = copy(self)
            view._visits = {}
            view.config = replace(cfg, visit_plan=None, is_first_rank=i == 0, is_last_rank=i + 1 == len(plan.visits))
            model = view.model = copy(self.model)
            model.is_first_rank = view.config.is_first_rank
            model.is_last_rank = view.config.is_last_rank
            if not model.is_last_rank:
                model.mtp_predictor = view.mtp_predictor = None
            model.visit = visit
            if revisited:
                if model.loop_gates and self._visits:
                    # The next chunk of the first visit may wait in that visit's gate input while this one runs.
                    model.visit_gate = self.make_placeholder_activation()
                self._retained[i] = [*model.loop_index_sets, *([model.visit_gate] if model.loop_gates else [])]
            model.successor = None if model.is_last_rank else plan.visits[i + 1]
            calls = plan.schedule.passes[visit.start : visit.stop]
            model.steps = [
                step
                for step in model.steps
                if (step.layer if step.kind == "layer" else self.hf_config.loop_last_layer, step.loop_pass) in calls
            ]
            if tuple((s.layer, s.loop_pass) for s in model.steps if s.kind == "layer") != calls:
                raise ValueError(f"model steps disagree with {visit}")
            self._visits[i] = view
            view.compile(caches)

    def _dispatching_full_layers(self):
        # Pass 2 never takes the full indexer's long-context path, so a visit skips the layers it runs only then.
        indexed = {s.layer for s in self.model.steps if s.loop_pass != 2}
        layers = enumerate(self.model.layers, self.config.first_layer_idx)
        skipped = {id(block.mla) for i, block in layers if i not in indexed} if self.model.visit is not None else ()
        yield from (mla for mla in super()._dispatching_full_layers() if id(mla) not in skipped)

    def capture_trace(self, kv_caches: MlaKvCaches) -> None:
        if not self._visits:
            return super().capture_trace(kv_caches)
        try:
            for view in self._visits.values():
                view.model.set_trace_controller(view._controller)
                view.capture_trace(kv_caches)
                view._extras_are_caller_filled = not view.config.is_first_rank
                view.claim_persistent_overhang()
                view.claim_persistent_input()
        except BaseException:
            self.release_captures()
            raise

    def release_captures(self) -> None:
        for view in self._visits.values():
            view.release_captures()
        super().release_captures()

    def visit_inputs(self, index: int) -> list:
        """The fixed buffers a traced visit reads, in wire order. A chunk may wait in them for its turn. They exist
        from compile() on, so no trace uses them as scratch."""
        view = self._visits[index]
        extras = [view._trace_mtp_tokens] if view.config.is_first_rank else view._persistent_extras()
        gate = [view.model.visit_gate] if view.model.visit.gate_input else []
        return [t for t in (view._trace_input, *extras, *gate) if t is not None]

    def run_visit(
        self,
        index: int,
        lane: int,
        inputs: list,
        caches: MlaKvCaches,
        slot: int,
        start: int,
        end: int,
        *,
        provided_levels: int = 0,
    ) -> list:
        """Run one visit. Inputs stay the caller's. Outputs are borrowed until the next operation on this rank.

        Wire order is activation, optional MTP ids, inherited indices, then gate input. MTP ids stay
        with the chunk up to the terminal visit. Lane selects a saved copy outside the captured body.
        """
        view = self._visits[index]
        model = view.model
        visit = model.visit
        key = (slot, start, end)
        retained = self._retained.get(index, [])
        returning = bool(retained) and model.steps[0].loop_pass == 2
        if self._live[lane] != (key if returning else None):
            raise ValueError(f"visit {index} chunk {key} conflicts with lane {lane} holding {self._live[lane]}")
        ids = int(bool(view.config.mtp_levels)) * (1 if model.is_first_rank else 2)
        if len(inputs) != 1 + ids + visit.num_extras:
            raise ValueError(f"unexpected {len(inputs)} inputs for {visit}")
        if returning:
            for src, dst in zip(self._saved[lane], retained):
                ttnn.copy(src, dst)
        record = key + ((provided_levels,) if ids == 2 else ())
        metadata = view._meta_words_dev(record) if view.config.use_trace else None
        if view.config.use_trace:
            buffers = self.visit_inputs(index)
            for src, dst in zip(inputs, buffers, strict=True):
                if src is not dst:
                    ttnn.copy(src, dst)
            inputs = buffers
        else:
            if visit.gate_input:
                ttnn.copy(inputs[-1], model.visit_gate)
            inputs = [ttnn.clone(t) for t in inputs]
        out = view.prefill_chunk(
            inputs[0],
            caches,
            *key,
            metadata_msg=metadata,
            provided_levels=provided_levels,
            mtp_tokens=inputs[1] if ids == 1 else None,
            mtp_id_segments=tuple(inputs[1:3]) if ids == 2 else (),
            indexer_indices=inputs[1 + ids] if visit.seed is not None else None,
        )
        if returning:
            self._live[lane] = None
        elif retained:
            for src, dst in zip(retained, self._saved[lane]):
                ttnn.copy(src, dst)
            self._live[lane] = key
        return self._visit_segments(view, out)

    @staticmethod
    def _visit_segments(view, out) -> list:
        """A visit's outputs in wire order."""
        if out is None:
            return []
        segments = list(out) if isinstance(out, list) else [out]
        if view.forwards_indexer_indices:
            segments.append(view.outbound_indexer_indices)
        if view.model.successor.gate_input:
            segments.append(view.model.visit_gate)
        return segments

    def visit_outputs(self, index: int) -> list:
        """The fixed buffers a traced visit leaves its outputs in, as run_visit returns them."""
        view = self._visits[index]
        return self._visit_segments(view, view.trace_send_segments)

    def _warm_chunk_kwargs(self) -> dict:
        """The eager warm-up chunk of a receiving stage takes a zero loop handoff."""
        if not self._loop_handoff_in:
            return {}
        return {"loop_handoff": [ttnn.zeros_like(t) for t in self._loop_handoff_in]}

    def _persistent_extras(self) -> list:
        """The inbound D2D extras, in segment order: the loop handoff is the tail."""
        return super()._persistent_extras() + (list(self._loop_handoff_in) if self.receives_loop_handoff else [])

    def _forward_traced(self, kv_caches: MlaKvCaches):
        if self.receives_loop_handoff:
            # Bank A at the received record's (slot, start, end): _trace_metadata is filled from the D2D record.
            # The sets arrived in the model's own (_loop_handoff_in[1:] are model.loop_index_sets).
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

    def _stage_media_positions(self, slot_id, actual_start, actual_end, positions: MediaPositions) -> None:
        """Reject invalid media metadata before changing any rotary row, then write the chunk's rotations."""
        if None in (slot_id, actual_start, actual_end):
            raise ValueError("Media positions require host slot and chunk bounds")
        self._check_chunk_bounds(slot_id, actual_start, actual_end)
        if actual_start < 0 or actual_start % CHUNK_START_ALIGN:
            raise ValueError(f"Media chunk start {actual_start} must be a nonnegative multiple of {CHUNK_START_ALIGN}")
        positions.validate(actual_start, actual_end)
        if self._media_tables is None:
            self._media_tables = ChunkRotaryTables(
                self.model.rope_setup, self.config.chunk_size, self.model.indexed_rope
            )
        self._media_tables.stage(actual_start, positions)

    def prefill_chunk(
        self,
        input_tensor,
        kv_caches,
        slot_id,
        actual_start,
        actual_end,
        *args,
        loop_handoff=None,
        media_refs=(),
        media_positions: MediaPositions | None = None,
        rope_offset: int | None = None,
        media_grids=None,
        **kwargs,
    ):
        """``TtPrefillRuntime.prefill_chunk``, plus the loop handoff.

        media_positions: signed offset from completed media and full merged grids intersecting
            real rows. Supply the same host (slot, start, end) used to build the trace metadata.
            KV addresses stay physical. Omit this for unshifted text, including device-only replay.

        loop_handoff: exactly when receives_loop_handoff (G2): the received loop handoff segments, ``[KVPE rows, top-k
            set 0, ...]`` (loop_handoff_segments order). The rows are written into this stage's copy of pass 1's KVPE
            at the chunk's (slot, start, end) before the forward reads it. Deallocated here unless they are the
            claimed persistent buffers.

        media_refs: the chunk's MediaRefs (first rank), spliced over its token embeddings (TtGlm54Transformer.forward).
            They need the chunk's host slot and bounds; traced, they are staged before the replay.

        rope_offset: the engine's offset of the media before the chunk; the chunk's media_positions are built from it
            and the grids of the images overlapping the chunk: on the first rank its refs' (fetch_images), on a later
            rank ``media_grids``, the first rank's ``self.media_grids``.

        Returns the shared runtime's result; a stage sending the loop handoff (G1) appends its segments.
        """
        assert (loop_handoff is not None) == self.receives_loop_handoff, (
            f"loop_handoff must be passed exactly when this stage runs the loop only in passes >= 2 "
            f"(receives_loop_handoff={self.receives_loop_handoff})"
        )
        rows_of, self.media_grids = None, ()
        if media_refs:
            self._check_media_refs()
            if None in (slot_id, actual_start, actual_end):
                raise ValueError("media refs need the chunk's host slot and bounds (slot_id, actual_start, actual_end)")
            chunk = PrefillChunk(slot_id, actual_start, actual_end)
            media_refs, rows_of, media_grids = self.model.fetch_images([chunk], media_refs)
        if rope_offset is not None:
            if media_positions is not None:
                raise ValueError("pass rope_offset or media_positions, not both")
            self.media_grids = tuple(media_grids or ())
            if rope_offset or self.media_grids:
                media_positions = MediaPositions(rope_offset, tuple(MediaGrid(*g) for g in self.media_grids))
        if media_positions is not None:
            self._stage_media_positions(slot_id, actual_start, actual_end, media_positions)
        elif self._media_tables is not None:
            self._media_tables.restore(actual_start)
        if self.config.use_trace:
            if self.model.traces_media:
                self.model.stage_media([PrefillChunk(slot_id, actual_start, actual_end)], media_refs, rows_of)
            if loop_handoff is not None:
                if self._extras_are_caller_filled:
                    assert all(
                        s is b for s, b in zip(loop_handoff, self._loop_handoff_in)
                    ), "claimed loop handoff segments must be the persistent buffers the drain writes"
                else:
                    for src, dst in zip(loop_handoff, self._loop_handoff_in):
                        ttnn.copy(src, dst)
                        ttnn.deallocate(src)
            out = super().prefill_chunk(input_tensor, kv_caches, slot_id, actual_start, actual_end, *args, **kwargs)
            if out is None or self._loop_sender is None:
                return out
            # A sending stage forwards every persistent segment (the shared runtime returns them under MTP only).
            return self.trace_send_segments

        loop_md = None
        # Eager G1 builds a fresh handoff per chunk for its caller to send; a last rank has no downstream, so it builds
        # none (the traced path still collects into its persistent sender: production cost).
        eager_sends = self.sends_loop_handoff and not self.config.is_last_rank
        if loop_handoff is not None or eager_sends:
            loop_md = self._loop_metadata_dev(slot_id, actual_start, actual_end)
        if loop_handoff is not None:
            assert len(loop_handoff) == len(self._loop_handoff.segments()), "loop handoff segments missing"
            self._write_loop_kvpe(kv_caches, loop_handoff[0], loop_md)
            for src, dst in zip(loop_handoff[1:], self.model.loop_index_sets):
                ttnn.copy(src, dst)

        self.model.media_refs_hook = (tuple(media_refs), rows_of) if media_refs else None
        try:
            out = super().prefill_chunk(input_tensor, kv_caches, slot_id, actual_start, actual_end, *args, **kwargs)
        finally:
            self.model.media_refs_hook = None  # the forward takes it; this covers a failure before it does

        loop_sender = None
        if eager_sends:
            # Fresh buffers per eager chunk (copies of the model's sets): the caller owns (and frees) what this call
            # returns.
            loop_sender = self._new_loop_sender([ttnn.clone(t) for t in self.model.loop_index_sets])
            loop_sender.collect(kv_caches.kvpe.storage, loop_md)
        if loop_handoff is not None:
            for t in loop_handoff:
                ttnn.deallocate(t)
        if loop_md is not None:
            for t in loop_md:
                ttnn.deallocate(t)
        if out is None or loop_sender is None:
            return out
        return [*(out if isinstance(out, list) else [out]), *loop_sender.segments()]
