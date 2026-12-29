# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill transformer: GLM-5.3's stack with layers loop_first_layer..loop_last_layer run loop_count times.

``TtGlm54Transformer`` is the ``MODEL_CLS`` of ``TtGlm54Runtime``. What it adds to ``TtPrefillTransformer``:

* the block order (``_build_schedule``): prelude, then per loop pass the loop's blocks (the same blocks every pass,
  shared weights) and that pass's damp gate, then coda, restricted to the stage's layers and loop passes;
* loop pass 2 reuses the pass-1 blocks with two-bank attention. Each layer keeps its own history
  and shares one workspace for attention. Completion IDs follow pass order.
* stage placement (``loop_passes``): a stage running only passes >= 2 (G2) builds its loop layers as shared layers
  and receives the loop handoff (pass 1's KVPE rows and top-k sets); a stage ending on an earlier pass (G1) sends it;
* media (first rank): image rows read from the media embedding store replace the token embeddings at the chunk's media
  refs before the first layer, with the 1D (``by_position``) splice of ``common/prefill/media``, since it embeds with
  DeepSeek's ``TtParallelEmbedding``. Traced, the runtime stages the rows before each replay (``stage_media``). The rows
  are GLM-5.4's vision tower's (``glm53_flash/multimodal/media.py``).
"""

from __future__ import annotations

import functools
from collections import Counter
from typing import Optional

import numpy as np
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.demos.common.prefill.media.fetch import fetch_media, image_rows, report_failed
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import (
    LoopStep,
    loop_count,
    loop_schedule,
    pass_schedule,
    runs_later_loop_pass,
    runs_only_later_loop_passes,
    stage_config,
)
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.glm54.mla import BankA, Pass2Attention, TtGlm54LoopMLA, handoff_split
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import loop_pass2_layers, pass1_index_set
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SAME_CHUNK_NEXT_LAYER
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.glm53_flash.multimodal import format as media_format


def stage_pass2_layers(config, first_layer_idx: int, num_layers: int, loop_passes: Optional[tuple]) -> list:
    """The GLM-5.4 loop layers this stage (layers [first_layer_idx, first_layer_idx + num_layers), ``loop_passes``)
    runs in loop pass 2 (two-bank attention, A2-A6): all of its loop layers when it runs pass 2 (every pass, or G2),
    else none."""
    if not runs_later_loop_pass(loop_passes):
        return []
    return [i for i in loop_pass2_layers(config) if first_layer_idx <= i < first_layer_idx + num_layers]


class TtGlm54Transformer(TtPrefillTransformer):
    """``TtPrefillTransformer``'s arguments, plus ``loop_passes``: the loop passes this instance runs its loop layers
    in (None: every pass of the loop it holds), and ``state_dict["loop_gates"]``: the damp gates' host weights, one
    dict per loop pass (``reference.glm_5_4.synthetic_gates`` form)."""

    # A visit plan runs part of the loop per visit. It binds each visit's own copy to that visit and the next.
    _split_loop = False
    visit = successor = None

    def __init__(
        self,
        *,
        config,
        state_dict: dict,
        num_layers: int,
        seq_len: int,
        max_seq_len: Optional[int] = None,
        is_chunked: bool = False,
        first_layer_idx: int = 0,
        loop_passes: Optional[tuple] = None,
        split_loop: bool = False,
        **kwargs,
    ):
        # A stage running only passes >= 2 (G2) builds its loop layers as 'shared' layers: it runs no indexer and takes
        # pass 1's top-k sets instead (A5), so its blocks see the stage's full/shared map. Pass 1's top-k sets are
        # numbered by the model's own map (pass1_index_set), so keep it too.
        self._loop_passes = None if loop_passes is None else tuple(loop_passes)
        self._split_loop = split_loop
        self.visit_gate = None
        self.sliding_window_cache: SlidingWindowCache | None = None
        self._model_config = config
        config = stage_config(config, self._loop_passes)
        # A stage running pass 2 uses the same physical stride for all layers.
        self._pass2_layers = stage_pass2_layers(config, first_layer_idx, num_layers, self._loop_passes)
        assert not self._pass2_layers or is_chunked, "loop pass 2 runs chunked over a max_seq_len cache"
        super().__init__(
            config=config,
            state_dict=state_dict,
            num_layers=num_layers,
            seq_len=seq_len,
            max_seq_len=max_seq_len,
            is_chunked=is_chunked,
            first_layer_idx=first_layer_idx,
            **kwargs,
        )

        # The order the blocks run in, and one damp gate per loop pass (see _build_schedule).
        self.steps, self.loop_gates = self._build_schedule(
            config, state_dict, self.num_links, self.tp_topology, self.tp_axis
        )
        schedule = (
            pass_schedule(config).passes
            if loop_count(config)
            else tuple((i, 0) for i in range(config.num_hidden_layers))
        )
        self._ack_positions = {step: pos for pos, step in enumerate(schedule)}
        self._loop_count = loop_count(config)
        # Only a pipeline boundary needs persistent copies of raw top-k. On one mesh
        # the pass-1 plans already hold the compact indices needed by pass 2.
        self.loop_index_sets = []
        self._first_set = 0
        if self.sends_loop_handoff or self.receives_loop_handoff or (split_loop and self._pass2_layers):
            first = max(config.loop_first_layer, first_layer_idx)
            last = min(config.loop_last_layer, first_layer_idx + self.num_layers - 1)
            mla = self.layers[first - first_layer_idx].mla
            self._first_set = pass1_index_set(self._model_config, first)
            num_sets = pass1_index_set(self._model_config, last) - self._first_set + 1
            spec = ttnn.TensorSpec(
                shape=ttnn.Shape(list(mla.indexer_indices_shape())),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                buffer_type=ttnn.BufferType.DRAM,
            )
            self.loop_index_sets = [ttnn.allocate_tensor_on_device(spec, self.mesh_device) for _ in range(num_sets)]

        # Media (first rank): the runtime arms media_refs_hook, (refs, rows_of) from fetch_images, for one forward; a
        # chunk whose rows cannot be served is reported to chunk_failure_sink (None raises).
        self.media_embedding_reader = None
        self.media_refs_hook = None
        self.chunk_failure_sink = None
        self.media_failures = Counter()
        self._media_buffers: Optional[MediaSpliceBuffers] = None
        self._media_rows = 0  # rows per chip of the forward the splice plans for
        # Traced (enable_traced_media): every traced forward splices what stage_media last wrote.
        self.traces_media = False

    def _mtp_ack_base(self) -> int:
        # MTP follows all logical passes even though its local cache follows the physical layers.
        return len(self._ack_positions)

    def _get_sliding_window_cache(self, mla: TtGlm54LoopMLA) -> SlidingWindowCache:
        """Use the first loop MLA's resolved geometry. History belongs to this transformer alone."""
        if self.sliding_window_cache is None:
            self.sliding_window_cache = SlidingWindowCache(mla)
        return self.sliding_window_cache

    def _layer_mla_cls(self, layer_idx: int):
        cls = super()._layer_mla_cls(layer_idx)
        if layer_idx in self._pass2_layers:
            cls = functools.partial(TtGlm54LoopMLA, get_sliding_window_cache=self._get_sliding_window_cache)
        if (
            self._split_loop
            and layer_idx + 1 == self.first_layer_idx + self.num_layers
            and super().forwards_indexer_indices
        ):
            cls = functools.partial(cls, remote_shared_successor=True)
        return cls

    def _build_schedule(self, config, state_dict: dict, num_links: int, tp_topology, tp_axis: int):
        """(steps, gates): the blocks' execution order as ``LoopStep``s and the damp gates, ``{loop pass: gate}``.

        Without loop fields in ``config`` every block runs once, in order. With them (GLM-5.4: layers
        loop_first_layer..loop_last_layer run loop_count times with shared weights), the order is the reference
        ``loop_schedule`` restricted to this instance's layers and loop passes: prelude, then per loop pass the
        loop's blocks (the same TtPrefillBlock objects every pass) and that pass's gate, then coda. Gate k reads the
        pass input x_{k-1} and the pass output h_k (A1c); its weights are ``state_dict["loop_gates"][k - 1]``
        (``synthetic_gates`` form), always host tensors.

        Unless a visit plan partitions the loop, an instance runs a contiguous run of whole passes (``loop_passes``):
        a pipeline stage holds whole loop passes (GLM-5.4: G1 pass 1, G2 pass 2). Prelude layers need pass 1 to
        follow on the same instance, coda layers the last pass to precede them.
        """
        first, end = self.first_layer_idx, self.first_layer_idx + self.num_layers
        plain = [LoopStep("layer", 0, i) for i in range(first, end)]
        count = loop_count(config)
        holds_loop = count > 0 and not (config.loop_last_layer < first or config.loop_first_layer >= end)
        if not holds_loop:
            if self._loop_passes:
                raise ValueError(f"layers {first}..{end - 1} hold no loop layer to run passes {self._loop_passes} of")
            return plain, {}
        loop_first, loop_last = config.loop_first_layer, config.loop_last_layer
        if not self._split_loop and not (first <= loop_first and loop_last < end):
            raise NotImplementedError(
                f"layers {first}..{end - 1} hold part of the loop {loop_first}..{loop_last}; an instance runs the "
                "whole loop or none of it"
            )
        passes = tuple(range(1, count + 1)) if self._loop_passes is None else self._loop_passes
        if not passes or list(passes) != list(range(passes[0], passes[0] + len(passes))) or passes[-1] > count:
            raise ValueError(f"loop passes {passes} are not a contiguous run of 1..{count}")
        if first < loop_first and passes[0] != 1:
            raise ValueError(f"prelude layers {first}..{loop_first - 1} must precede loop pass 1, not {passes}")
        if end - 1 > loop_last and passes[-1] != count:
            raise ValueError(f"coda layers {loop_last + 1}..{end - 1} must follow loop pass {count}, not {passes}")
        if self.kv_only_last_layer and loop_last == end - 1:
            raise ValueError("a kv-only last layer cannot be a loop layer: its pass-1 output feeds pass 2")
        gate_weights = state_dict.get("loop_gates")
        owns_gates = first <= loop_last < end
        if owns_gates and (gate_weights is None or len(gate_weights) != count):
            raise ValueError(
                f"the loop runs {count} passes, so state_dict['loop_gates'] needs {count} gate weight "
                f"dicts, got {None if gate_weights is None else len(gate_weights)}"
            )
        steps = [
            s
            for s in loop_schedule(config.num_hidden_layers, loop_first, loop_last, count)
            if (not s.loop_pass or s.loop_pass in passes)
            and (owns_gates if s.kind == "gate" else first <= s.layer < end)
        ]
        gates = {
            k: TtDampGate(
                self.mesh_device,
                gate_weights[k - 1],
                eps=getattr(config, "loop_gate_eps", config.rms_norm_eps),
                tp_axis=tp_axis,
                num_links=num_links,
                topology=tp_topology,
            )
            for k in passes
            if owns_gates
        }
        logger.info(f"GLM-5.4 loop: layers {loop_first}..{loop_last} x{count}, this instance runs passes {passes}")
        return steps, gates

    @property
    def num_layer_passes(self) -> int:
        """Block runs per forward, one layer ack each: num_layers, plus a loop's later passes."""
        return sum(1 for s in self.steps if s.kind == "layer")

    @property
    def receives_loop_handoff(self) -> bool:
        """A stage running the loop only in passes >= 2 (GLM-5.4 G2): its loop layers read pass 1's KV (a copy in
        this stage's cache) at pass 1's top-k, both sent by the previous pass's stage (tt/loop_handoff.py)."""
        return bool(self.loop_gates) and runs_only_later_loop_passes(self._loop_passes)

    @property
    def sends_loop_handoff(self) -> bool:
        """A stage whose last loop pass is not the loop's last (GLM-5.4 G1): the next pass runs downstream."""
        return bool(self.loop_gates) and max(self.loop_gates) < self._loop_count

    @property
    def receives_indexer_indices(self) -> bool:
        if self.visit is not None:
            return self.visit.seed is not None
        # A loop pass-2 stage receives its top-k in the loop handoff, not as one inherited set.
        return super().receives_indexer_indices and not self.receives_loop_handoff

    @property
    def forwards_indexer_indices(self) -> bool:
        if self.visit is not None:
            return self.successor is not None and self.successor.seed is not None
        # A stage sending the loop handoff sends its top-k sets there.
        return super().forwards_indexer_indices and not self.sends_loop_handoff

    def _consecutive_pass2(self, k: int) -> bool:
        """One stage forward supplies one slot and chunk to every block."""
        if not 0 <= k < len(self.steps) - 1:
            return False
        step, nxt = self.steps[k : k + 2]
        return step.kind == nxt.kind == "layer" and step.loop_pass == nxt.loop_pass == 2 and nxt.layer == step.layer + 1

    def _bank_a(self, layer, plans):
        """One forward's physical routes and the target layer's own cache slot."""
        config = self._model_config
        group = pass1_index_set(config, layer)
        slot = layer - self.first_layer_idx
        if group not in plans:
            # G2 receives indices, not the sending mesh's routes. Plan locally before the
            # first send of each group. All pass-1 rows are ready, so no prefix split.
            assert self.receives_loop_handoff or self.visit is not None
            mla = self.layers[slot].mla
            # G2 needs only the current group and its successor. Their sends can overlap
            # attention, so alternate two routing slots and release older plan tensors.
            plans.clear()
            plans[group] = mla._dispatch.build(
                ("glm54_g2", group % 2),
                self.loop_index_sets[group - self._first_set],
                mla._dispatch_stripe_chunk,
                mla.max_seq_len,
            )
        # Seed into pass 2's private buffer. The dense buffer may still be in use by pass 1.
        parity = 0 if (layer - config.loop_first_layer) % 2 == 0 else None
        return BankA(plans[group], slot, parity)

    def _run_layers(self, h, rope_tensors, kvpe_cache, *, seed_indexer_indices, intermediates, read_profiler, **kw):
        """The blocks in schedule order (``self.steps``): each loop pass's blocks then its gate, which reads the pass
        input x_{k-1} and the pass output. Pass 2 reuses the pass-1 blocks and plans, or plans the
        received top-k locally on G2. Each layer acks under its own pass's id."""
        reuse = self.indexer_types is not None
        if reuse:
            assert (
                self.steps[0].loop_pass == 2
                or self.indexer_types[self.first_layer_idx] == "full"
                or seed_indexer_indices is not None
                or self.receives_loop_handoff  # its loop layers take the received sets (self.loop_index_sets)
            ), (
                f"first layer {self.first_layer_idx} is '{self.indexer_types[self.first_layer_idx]}': "
                "a stack starting on a shared layer needs seed_indexer_indices from the upstream rank"
            )
        indexer_indices = seed_indexer_indices if reuse else None
        # The input of the loop pass in flight (x_{k-1}), held for that pass's gate.
        pass_input = self.visit_gate
        if self.visit is not None and self.steps[0].loop_pass and seed_indexer_indices is not None:
            # This stage starts mid-group. The upstream full layer will not run again on pass 2.
            ttnn.copy(seed_indexer_indices, self.loop_index_sets[0])
        # Local to this forward (and thus to one trace body). Never keep a
        # prepared bit on the model across chunks, slots, or aborted calls.
        plans = {}
        incoming = None
        prepared = False
        for k, step in enumerate(self.steps):
            if step.kind == "gate":
                if step.loop_pass == 2:
                    plans.clear()
                name = f"gate{step.loop_pass}"
                signpost(f"forward_{name}_start")
                h = self.loop_gates[step.loop_pass](pass_input, h)
                if step.loop_pass == 1 and self.visit is not None:
                    # Only the gate owner needs x1 on its return visit.
                    ttnn.copy(h, self.visit_gate)
                pass_input = None
                signpost(f"forward_{name}_end")
                if intermediates is not None:
                    ttnn.synchronize_device(self.mesh_device)
                    intermediates[name] = self._to_host(h)
                continue
            i = step.layer - self.first_layer_idx
            layer = self.layers[i]
            if self.visit is not None and step.loop_pass == 1 and step.layer == self._model_config.loop_first_layer:
                ttnn.copy(h, self.visit_gate)
            if step.loop_pass and pass_input is None:  # first block of a loop pass
                pass_input = h
            # A later loop pass reruns the pass-1 block (shared weights) and names its output by pass.
            name = f"layer_{i}" if step.loop_pass <= 1 else f"layer_{i}.pass{step.loop_pass}"
            signpost(f"forward_{name}_start")
            if step.loop_pass >= 2:
                # Loop pass 2 (A2-A6): two-bank attention at the pass-1 group's top-k; no indexer, no pass-1 writes.
                bank_a = incoming or self._bank_a(step.layer, plans)
                prepare_next = self._consecutive_pass2(k)
                incoming = self._bank_a(step.layer + 1, plans) if prepare_next else None
                h, _ = layer(
                    h,
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    indexer_indices=bank_a.plan.compact_indices,
                    attention=Pass2Attention(
                        layer.mla,
                        index_set=bank_a.plan.generation,
                        bank_a=bank_a,
                        window_prepared=prepared,
                        visit_start=k == 0,
                        visit_end=self.visit is not None
                        and k + 1 == len(self.steps)
                        and step.layer < self._model_config.loop_last_layer,
                        prepare_next=prepare_next,
                    ),
                    ack_layer_idx=self._ack_positions[step.layer, step.loop_pass],
                    next_step=incoming,
                    **{key: value for key, value in kw.items() if key != "index_kv_cache"},
                )
                prepared = prepare_next
            else:
                mode = self.indexer_types[step.layer] if reuse else "full"
                next_step = SAME_CHUNK_NEXT_LAYER
                if step.loop_pass == 1 and step.layer == self._model_config.loop_last_layer:
                    if plans:
                        incoming = self._bank_a(self._model_config.loop_first_layer, plans)
                        next_step = incoming.presend(layer.mla, kvpe_cache, kw["cache_user_id"], kw["metadata"])
                    elif (
                        self.sends_loop_handoff or self.visit is not None
                    ) and step.layer != self._model_config.loop_first_layer:
                        # Pass 2 starts on another mesh, or on this one after other visits.
                        next_step = handoff_split
                elif self.visit is not None and k + 1 == len(self.steps):
                    next_step = None
                ret = layer(
                    h,
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    ack_layer_idx=self._ack_positions[step.layer, step.loop_pass],
                    indexer_indices=indexer_indices if (reuse and mode == "shared") else None,
                    return_indexer_indices=reuse,
                    next_step=next_step,
                    **kw,
                )
                if reuse:
                    h, _, new_idx = ret
                    if mode == "full" and step.loop_pass == 1:
                        group = pass1_index_set(self._model_config, step.layer)
                        if self._pass2_layers and self.visit is None:
                            # Hit the pass-1 plan before the next indexer invalidates the address cache.
                            plans[group] = layer.mla._sparse_dispatch_plan(new_idx, kw["actual_start"], kw["metadata"])
                        if self.loop_index_sets:
                            ttnn.copy(new_idx, self.loop_index_sets[group - self._first_set])
                    if mode == "full":
                        # As TtPrefillTransformer._run_layers: keep the full layer's indices alive through every shared
                        # consumer, never deallocated here (they can alias persistent scratch).
                        indexer_indices = new_idx
                else:
                    h, _ = ret
            signpost(f"forward_{name}_end")
            if self.kv_only_last_layer and step.loop_pass == 0 and i == len(self.layers) - 1:
                # Last layer was kv-only (never a loop layer, _build_schedule): the populated cache is the output.
                return None, None
            if intermediates is not None:
                ttnn.synchronize_device(self.mesh_device)
                intermediates[name] = self._to_host(h)
            if read_profiler:
                ttnn.ReadDeviceProfiler(self.mesh_device)
        return h, indexer_indices

    def forward(self, token_ids, *args, **kwargs):
        """``TtPrefillTransformer.forward``. With ``media_refs_hook`` armed (first rank, eager), the chunk's token
        embeddings at the refs' positions are replaced with their fetched rows, then the layers run on that embedding.
        Traced (``traces_media``), it splices the rows ``stage_media`` wrote. With ``input_is_embedded`` (MTP's union
        trunk) it splices that embedding, which the splice never writes."""
        media_refs, rows_of = self.media_refs_hook or ((), None)
        self.media_refs_hook = None
        if media_refs:
            self._check_media()
            chunk = PrefillChunk(kwargs.get("cache_user_id", 0), kwargs["actual_start"], kwargs["actual_end"])
        if media_refs or self.traces_media:
            if not kwargs.get("input_is_embedded"):
                token_ids = ttnn.unsqueeze_to_4D(self.embed(token_ids))
            if self.traces_media:
                token_ids = splice_media(token_ids, self._media_buffers)
            else:
                token_ids = self._splice_media(token_ids, [chunk], media_refs, rows_of)
            kwargs["input_is_embedded"] = True
        return super().forward(token_ids, *args, **kwargs)

    def _check_media(self) -> None:
        if not self.is_first_rank:
            raise ValueError("media is spliced on the first rank only")
        if self.is_balanced:
            # plan_media_splice places rows by the block-cyclic chunk layout; a balanced layout reorders positions.
            raise ValueError("a media splice needs the block-cyclic layout; is_balanced=True does not take media")

    def _splice_media(self, hidden, chunks, media_refs, rows_of):
        """``hidden`` (the embedding, ``[1, 1, rows, emb/tp]``) with the image rows of ``media_refs`` at their
        positions (``stage_media``)."""
        rows = hidden.shape[2]
        if self._media_buffers is not None and rows != self._media_rows:
            raise ValueError(f"the media splice buffers were built for {self._media_rows} rows per chip, not {rows}")
        self._media_rows = rows
        if self.stage_media(chunks, media_refs, rows_of):
            hidden = splice_media(hidden, self._media_buffers)
        return hidden

    def enable_traced_media(self, s_total: int) -> None:
        """Allocate the splice's buffers for a traced forward of ``s_total`` positions, before the runtime's warm passes
        and capture: those compile and record the splice against these buffers."""
        self._check_media()
        self._media_buffers = self._new_media_buffers(s_total)
        self._media_rows = s_total // tuple(self.mesh_device.shape)[self.sp_axis]
        self.traces_media = True

    def _new_media_buffers(self, s_total: int) -> MediaSpliceBuffers:
        shape = tuple(self.mesh_device.shape)
        return MediaSpliceBuffers(
            self.mesh_device,
            sp=shape[self.sp_axis],
            hidden=self.embed.emb_dim,
            s_total=s_total,
            mesh_shape=shape,
            sp_axis=self.sp_axis,
            tp_axis=self.tp_axis,
            by_position=True,
        )

    def fetch_images(self, chunks, media_refs) -> tuple:
        """The refs whose rows can be served, ``rows_of`` for stage_media, and each such ref's (start, rows, columns)
        from its stored value's header, read from ``media_embedding_reader``. A chunk whose rows cannot be served, or
        with a value without a matching grid, keeps its token embeddings and fails alone (fetch_media,
        report_failed)."""
        self._check_media()
        if self.media_embedding_reader is None:
            raise ValueError("media refs need a media_embedding_reader")
        grids, rows = {}, image_rows(media_format, self.embed.emb_dim)

        def decode(key, buf):
            got = rows(key, buf)
            grid = grids[key] = media_format.Header.read(buf).grid
            if grid is None:
                raise ValueError(f"media key {key.hex()} has no token grid")
            if grid[0] * grid[1] != len(got):
                raise ValueError(f"grid {grid[0]}x{grid[1]} does not hold the stored value's {len(got)} tokens")
            return got

        refs, rows_of, failed = fetch_media(
            self.media_embedding_reader, media_refs, decode, self.chunk_failure_sink, self.media_failures
        )
        report_failed(chunks, failed, self.chunk_failure_sink, self.media_failures)
        return refs, rows_of, tuple((r.start_pos, *grids[r.media_key]) for r in refs)

    def stage_media(self, chunks, media_refs, rows_of) -> bool:
        """Write the image rows of ``media_refs``, ``rows_of(ref)`` each (fetch_images), into the splice's buffers, or
        clear them when there are no refs; returns whether there are."""
        if media_refs:
            sp = tuple(self.mesh_device.shape)[self.sp_axis]
            rows = self._media_rows // len(chunks)
            plan = plan_media_splice(list(media_refs), list(chunks), rows_of, sp, rows, by_position=True)
            if self._media_buffers is None:
                self._media_buffers = self._new_media_buffers(plan.is_img.numel())
            self._media_buffers.refill(plan)
        elif self._media_buffers is not None:
            self._media_buffers.clear()
        return bool(media_refs)

    def warm_media(self, refs, chunk_size: int) -> None:
        """Compile the splice for one chunk (its shapes are fixed by the chunk, not by ``refs``): embed zeros, splice
        zero rows, free the result. Reads no store and runs no layer. The splice's buffers stay allocated."""
        shape = tuple(self.mesh_device.shape)
        sp = shape[self.sp_axis]
        ids = ttnn.from_torch(
            torch.zeros(sp, 1, chunk_size // sp, dtype=torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=shape, dims=mesh_shard_dims(0, self.sp_axis)
            ),
        )
        zeros = np.zeros((max((ref.num_tokens for ref in refs), default=0), self.embed.emb_dim), np.uint16)
        hidden = self._splice_media(
            ttnn.unsqueeze_to_4D(self.embed(ids)),
            [PrefillChunk(0, 0, chunk_size)],
            refs,
            rows_of=lambda ref: zeros[: ref.num_tokens],
        )
        ttnn.deallocate(hidden)
        ttnn.deallocate(ids)

    def release_media(self) -> None:
        """Free the splice's device buffers, after the traces that read them. Idempotent."""
        buffers, self._media_buffers = self._media_buffers, None
        self.traces_media = False
        if buffers is not None:
            buffers.release()

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError("a packed forward does not run the GLM-5.4 loop; use forward() per chunk")
