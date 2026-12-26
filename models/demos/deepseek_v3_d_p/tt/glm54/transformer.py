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
* media (first rank, eager): image rows read from the media embedding store replace the token embeddings at the
  chunk's media refs before the first layer, with the 1D (``by_position``) splice of ``common/prefill/media``, since it
  embeds with DeepSeek's ``TtParallelEmbedding``. The rows are the GLM-5.3-Flash tower's at 6144
  (``glm53_flash/multimodal``). With ``mtp_media_rows`` they replace MTP's too, in its union's trunk and lookahead
  rows: on a single rank, or on a pipeline's last rank, which reads them itself while its layers run and keeps the
  token embeddings where they cannot be served.
"""

from __future__ import annotations

import functools
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.multimedia_store.reader import Missing, StoreUnavailable
from models.demos.common.prefill.media.fetch import fetch_media, image_rows, report_failed
from models.demos.common.prefill.media.plan import plan_media_splice, plan_media_splice_at
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners.runner_utils import num_mtp_tokens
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
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import loop_pass2_layers, pass1_index_set
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep
from models.demos.deepseek_v3_d_p.tt.mla.utils import mtp_lookahead_positions
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.device_windows import MTPUnionEmbedding
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.glm53_flash.multimodal import format as media_format

MTP_STORE_RETRY_S = 60


def stage_pass2_layers(config, first_layer_idx: int, num_layers: int, loop_passes: Optional[tuple]) -> list:
    """The GLM-5.4 loop layers this stage (layers [first_layer_idx, first_layer_idx + num_layers), ``loop_passes``)
    runs in loop pass 2 (two-bank attention, A2-A6): all of its loop layers when it runs pass 2 (every pass, or G2),
    else none."""
    if not runs_later_loop_pass(loop_passes):
        return []
    return [i for i in loop_pass2_layers(config) if first_layer_idx <= i < first_layer_idx + num_layers]


def mtp_lookahead_media_positions(
    chunk: PrefillChunk, sp: int, window_len: int, num_levels: int, num_rows: int, provided_levels: int
) -> torch.Tensor:
    """The positions of MTP's lookahead rows, ``[sp, num_rows]``, -1 = keep the row: slot k < num_levels of a chip holds
    its k-th ``mtp_lookahead_positions`` while that is a prompt token, below the chunk's end plus provided_levels."""
    slots = torch.tensor(mtp_lookahead_positions(chunk.actual_start, sp, window_len, chunk.actual_end, num_levels))
    positions = torch.full((sp, num_rows), -1)
    positions[:, :num_levels] = torch.where(slots < chunk.actual_end + provided_levels, slots, -1)
    return positions


class TtGlm54Transformer(TtPrefillTransformer):
    """``TtPrefillTransformer``'s arguments, plus ``loop_passes``: the loop passes this instance runs its loop layers
    in (None: every pass of the loop it holds), and ``state_dict["loop_gates"]``: the damp gates' host weights, one
    dict per loop pass (``reference.glm_5_4.synthetic_gates`` form)."""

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
        **kwargs,
    ):
        # A stage running only passes >= 2 (G2) builds its loop layers as 'shared' layers: it runs no indexer and takes
        # pass 1's top-k sets instead (A5), so its blocks see the stage's full/shared map. Pass 1's top-k sets are
        # numbered by the model's own map (pass1_index_set), so keep it too.
        self._loop_passes = None if loop_passes is None else tuple(loop_passes)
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
        # The loop's pass-1 top-k sets (A5), one persistent set per full loop layer in layer order, numbered by the
        # model's own indexer map (pass1_index_set). Pass 1 fills them as each full layer makes its top-k (its output
        # can alias scratch the next full layer reuses); pass 2 injects them into every layer of that reuse group;
        # the loop handoff sends them G1 -> G2 (tt.loop_handoff), so G2 receives straight into them.
        self.loop_index_sets = []
        if self.loop_gates:
            mla = self.layers[max(config.loop_first_layer, first_layer_idx) - first_layer_idx].mla
            num_sets = pass1_index_set(self._model_config, config.loop_last_layer) + 1
            spec = ttnn.TensorSpec(
                shape=ttnn.Shape(list(mla.indexer_indices_shape())),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                buffer_type=ttnn.BufferType.DRAM,
            )
            self.loop_index_sets = [ttnn.allocate_tensor_on_device(spec, self.mesh_device) for _ in range(num_sets)]

        # Media (first rank): the runtime arms media_refs_hook for one forward, whose image rows are read from
        # media_embedding_reader; a chunk whose rows cannot be served is reported to chunk_failure_sink (None raises).
        # With mtp_media_rows (last rank), MTP's union takes them too; a non-first rank splices only that union.
        self.media_embedding_reader = None
        self.media_refs_hook = None
        self.chunk_failure_sink = None
        self.mtp_media_rows = False
        self.media_failures = Counter()
        self._mtp_store_down_until = 0.0  # time.monotonic() before which MTP skips the store after an outage
        self._media_buffers: Optional[MediaSpliceBuffers] = None
        self._media_rows = 0  # rows per chip the splice's buffers were built for
        self._mtp_media_buffers: Optional[MediaSpliceBuffers] = None
        self._mtp_fetcher: Optional[ThreadPoolExecutor] = None  # a non-first rank's store reads
        self._mtp_fetch = None  # (chunk, Future of _fetch_mtp_rows) for this forward's run_mtp

    def _mtp_ack_base(self) -> int:
        # MTP follows all logical passes even though its local cache follows the physical layers.
        return len(self._ack_positions)

    def _get_sliding_window_cache(self, mla: TtGlm54LoopMLA) -> SlidingWindowCache:
        """Use the first loop MLA's resolved geometry. History belongs to this transformer alone."""
        if self.sliding_window_cache is None:
            self.sliding_window_cache = SlidingWindowCache(mla)
        return self.sliding_window_cache

    def _layer_mla_cls(self, layer_idx: int):
        if layer_idx not in self._pass2_layers:
            return super()._layer_mla_cls(layer_idx)
        return functools.partial(TtGlm54LoopMLA, get_sliding_window_cache=self._get_sliding_window_cache)

    def _build_schedule(self, config, state_dict: dict, num_links: int, tp_topology, tp_axis: int):
        """(steps, gates): the blocks' execution order as ``LoopStep``s and the damp gates, ``{loop pass: gate}``.

        Without loop fields in ``config`` every block runs once, in order. With them (GLM-5.4: layers
        loop_first_layer..loop_last_layer run loop_count times with shared weights), the order is the reference
        ``loop_schedule`` restricted to this instance's layers and loop passes: prelude, then per loop pass the
        loop's blocks (the same TtPrefillBlock objects every pass) and that pass's gate, then coda. Gate k reads the
        pass input x_{k-1} and the pass output h_k (A1c); its weights are ``state_dict["loop_gates"][k - 1]``
        (``synthetic_gates`` form), always host tensors.

        An instance holds the whole loop or none of it, and runs a contiguous run of its passes (``loop_passes``):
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
        if not (first <= loop_first and loop_last < end):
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
        if gate_weights is None or len(gate_weights) != count:
            raise ValueError(
                f"the loop runs {count} passes, so state_dict['loop_gates'] needs {count} gate weight "
                f"dicts, got {None if gate_weights is None else len(gate_weights)}"
            )
        steps = [
            s
            for s in loop_schedule(config.num_hidden_layers, loop_first, loop_last, count)
            if (s.loop_pass in passes if s.loop_pass else first <= s.layer < end)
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
        }
        logger.info(
            f"GLM-5.4 loop: layers {loop_first}..{loop_last} x{count}, this instance runs passes {passes}, "
            f"gate widths {[g.width for g in gates.values()]}"
        )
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
        # A loop pass-2 stage receives its top-k in the loop handoff, not as one inherited set.
        return super().receives_indexer_indices and not self.receives_loop_handoff

    @property
    def forwards_indexer_indices(self) -> bool:
        # A stage sending the loop handoff sends its top-k sets there.
        return super().forwards_indexer_indices and not self.sends_loop_handoff

    def _consecutive_pass2(self, k: int) -> bool:
        """One stage forward supplies one slot and chunk to every block."""
        if not 0 <= k < len(self.steps) - 1:
            return False
        step, nxt = self.steps[k : k + 2]
        return step.kind == nxt.kind == "layer" and step.loop_pass == nxt.loop_pass == 2 and nxt.layer == step.layer + 1

    def _pass2_presends_next(self, k: int) -> bool:
        return self._consecutive_pass2(k) and pass1_index_set(
            self._model_config, self.steps[k + 1].layer
        ) == pass1_index_set(self._model_config, self.steps[k].layer)

    def _run_layers(self, h, rope_tensors, kvpe_cache, *, seed_indexer_indices, intermediates, read_profiler, **kw):
        """The blocks in schedule order (``self.steps``): each loop pass's blocks then its gate, which reads the pass
        input x_{k-1} and the pass output. Pass 1's full loop layers keep their top-k in ``loop_index_sets``; a later
        pass reruns the pass-1 block with two-bank attention at its group's set and acks under the pass's own id."""
        reuse = self.indexer_types is not None
        if reuse:
            assert (
                self.indexer_types[self.first_layer_idx] == "full"
                or seed_indexer_indices is not None
                or self.receives_loop_handoff  # its loop layers take the received sets (self.loop_index_sets)
            ), (
                f"first layer {self.first_layer_idx} is '{self.indexer_types[self.first_layer_idx]}': "
                "a stack starting on a shared layer needs seed_indexer_indices from the upstream rank"
            )
        indexer_indices = seed_indexer_indices if reuse else None
        # The input of the loop pass in flight (x_{k-1}), held for that pass's gate.
        pass_input = None
        # Local to this forward (and thus to one trace body). Never keep a
        # prepared bit on the model across chunks, slots, or aborted calls.
        prepared = False
        writer_metadata = None
        for k, step in enumerate(self.steps):
            if step.kind == "gate":
                name = f"gate{step.loop_pass}"
                signpost(f"forward_{name}_start")
                h = self.loop_gates[step.loop_pass](pass_input, h)
                pass_input = None
                signpost(f"forward_{name}_end")
                if intermediates is not None:
                    ttnn.synchronize_device(self.mesh_device)
                    intermediates[name] = self._to_host(h)
                continue
            i = step.layer - self.first_layer_idx
            layer = self.layers[i]
            if step.loop_pass and pass_input is None:  # first block of a loop pass
                pass_input = h
            # A later loop pass reruns the pass-1 block (shared weights) and names its output by pass.
            name = f"layer_{i}" if step.loop_pass <= 1 else f"layer_{i}.pass{step.loop_pass}"
            signpost(f"forward_{name}_start")
            if step.loop_pass >= 2:
                # Loop pass 2 (A2-A6): two-bank attention at the pass-1 group's top-k; no indexer, no pass-1 writes.
                index_set = pass1_index_set(self._model_config, step.layer)
                # All fused boundaries use the same batch-zero write extent.
                # Derive it on device once inside this forward, so each replay
                # reads the current chunk. Host-only eager calls derive it in MLA.
                if writer_metadata is None and kw.get("metadata") is not None:
                    writer_metadata = layer.mla._two_bank.active_kv_metadata(kw["metadata"])
                prepare_next = self._consecutive_pass2(k)
                h, _ = layer(
                    h,
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    indexer_indices=self.loop_index_sets[index_set],
                    attention=functools.partial(
                        layer.mla.pass2_attention,
                        index_set=index_set,
                        writer_metadata=writer_metadata,
                        window_prepared=prepared,
                        prepare_next=prepare_next,
                    ),
                    ack_layer_idx=self._ack_positions[step.layer, step.loop_pass],
                    next_step=PresendStep(layer_offset=1) if self._pass2_presends_next(k) else None,
                    **{key: value for key, value in kw.items() if key != "index_kv_cache"},
                )
                prepared = prepare_next
            else:
                mode = self.indexer_types[step.layer] if reuse else "full"
                ret = layer(
                    h,
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    ack_layer_idx=self._ack_positions[step.layer, step.loop_pass],
                    indexer_indices=indexer_indices if (reuse and mode == "shared") else None,
                    return_indexer_indices=reuse,
                    **kw,
                )
                if reuse:
                    h, _, new_idx = ret
                    if mode == "full" and step.loop_pass == 1:
                        ttnn.copy(new_idx, self.loop_index_sets[pass1_index_set(self._model_config, step.layer)])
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
        embeddings at the refs' positions are replaced with image rows, then the layers run on that embedding. With
        ``input_is_embedded`` (MTP's union trunk) it splices that embedding, which the splice never writes, and with
        ``mtp_media_rows`` the union too. On a non-first rank (``mtp_media_rows``) it starts reading the rows for the
        union, which run_mtp splices once the layers are dispatched."""
        media_refs, self.media_refs_hook = self.media_refs_hook, None
        if media_refs:
            self._check_media()
            chunk = PrefillChunk(kwargs.get("cache_user_id", 0), kwargs["actual_start"], kwargs["actual_end"])
            mtp = {}
            if kwargs.get("mtp_union") is not None and self.mtp_media_rows:
                mtp = {"union": kwargs["mtp_union"], "provided_levels": kwargs.get("provided_levels", 0)}
            if self.is_first_rank:
                if not kwargs.get("input_is_embedded"):
                    token_ids = ttnn.unsqueeze_to_4D(self.embed(token_ids))
                token_ids = self._splice_media(token_ids, [chunk], media_refs, **mtp)
                kwargs["input_is_embedded"] = True
            elif mtp:
                if self.media_embedding_reader is None:
                    raise ValueError("media refs need a media_embedding_reader")
                if self._mtp_fetcher is None:
                    self._mtp_fetcher = ThreadPoolExecutor(1, thread_name_prefix="mtp-media")
                decode = image_rows(media_format, self.embed.emb_dim)
                self._mtp_fetch = (chunk, self._mtp_fetcher.submit(self._fetch_mtp_rows, chunk, media_refs, decode))
        try:
            return super().forward(token_ids, *args, **kwargs)
        finally:
            self._mtp_fetch = None

    def run_mtp(self, h_normed, *args, union, provided_levels=0, **kwargs):
        """``TtPrefillTransformer.run_mtp``, once the image rows its forward started reading are in ``union``."""
        if self._mtp_fetch is not None:
            (chunk, fetch), self._mtp_fetch = self._mtp_fetch, None
            refs, rows_of = fetch.result()
            if refs:
                self._splice_media(union.trunk, [chunk], refs, rows_of, union=union, provided_levels=provided_levels)
        return super().run_mtp(h_normed, *args, union=union, provided_levels=provided_levels, **kwargs)

    def _check_media(self) -> None:
        if not (self.is_first_rank or self.mtp_media_rows):
            raise ValueError("media is spliced on the first rank only, or into a last rank's MTP union")
        if self.is_balanced:
            # plan_media_splice places rows by the block-cyclic chunk layout; a balanced layout reorders positions.
            raise ValueError("a media splice needs the block-cyclic layout; is_balanced=True does not take media")

    def _splice_media(self, hidden, chunks, media_refs, rows_of=None, union=None, provided_levels=0):
        """``hidden`` (the embedding, ``[1, 1, rows, emb/tp]``) with the image rows of ``media_refs`` at their
        positions. ``rows_of(ref)`` gives a ref's rows; by default they are read from ``media_embedding_reader``, and a
        chunk whose rows cannot be served keeps its token embeddings and fails alone (fetch_media, report_failed).
        With MTP's ``union`` of the chunk (``hidden`` its trunk), the result becomes its trunk and its lookahead rows
        take the image rows too (mtp_lookahead_media_positions)."""
        rows = hidden.shape[2]
        if self._media_buffers is not None and rows != self._media_rows:
            raise ValueError(f"the media splice buffers were built for {self._media_rows} rows per chip, not {rows}")
        failed = {}
        if rows_of is None:
            if self.media_embedding_reader is None:
                raise ValueError("media refs need a media_embedding_reader")
            decode = image_rows(media_format, self.embed.emb_dim)
            media_refs, rows_of, failed = fetch_media(
                self.media_embedding_reader, media_refs, decode, self.chunk_failure_sink, self.media_failures
            )
        if media_refs:
            sp = tuple(self.mesh_device.shape)[self.sp_axis]
            plan = plan_media_splice(list(media_refs), list(chunks), rows_of, sp, rows // len(chunks), by_position=True)
            if self._media_buffers is None:
                self._media_buffers = self._new_media_buffers(plan.is_img.numel())
                self._media_rows = rows
            self._media_buffers.refill(plan)
            hidden = splice_media(hidden, self._media_buffers)
            if union is not None:
                union.replace_part(0, hidden)
                positions = mtp_lookahead_media_positions(
                    chunks[0], sp, union.window_len, union.num_levels, union.num_mtp_tokens, provided_levels
                )
                if self._mtp_media_buffers is None:
                    self._mtp_media_buffers = self._new_media_buffers(positions.numel())
                self._mtp_media_buffers.refill(plan_media_splice_at(list(media_refs), positions, rows_of))
                union.replace_part(1, splice_media(union.parts[1], self._mtp_media_buffers))
        report_failed(chunks, failed, self.chunk_failure_sink, self.media_failures)
        return hidden

    def _fetch_mtp_rows(self, chunk: PrefillChunk, media_refs, decode) -> tuple:
        """fetch_media's refs and rows_of for MTP's input alone, which only drafts: when any row cannot be served, no
        ref (the token embeddings stay), counted in media_failures and logged; the chunk does not fail. After the store
        is unavailable, MTP skips it for MTP_STORE_RETRY_S."""
        if time.monotonic() < self._mtp_store_down_until:
            self.media_failures["mtp_skipped"] += 1
            return [], None
        try:
            return fetch_media(self.media_embedding_reader, media_refs, decode, failures=self.media_failures)[:2]
        except (Missing, StoreUnavailable, ValueError) as e:
            if isinstance(e, StoreUnavailable):
                self._mtp_store_down_until = time.monotonic() + MTP_STORE_RETRY_S
            self.media_failures[f"mtp_{type(e).__name__}"] += 1
            logger.warning(
                f"prefill: MTP keeps the token embeddings at the image positions of slot {chunk.slot_id} chunk "
                f"[{chunk.actual_start}, {chunk.actual_end}): {e!r}; media failures so far: {dict(self.media_failures)}"
            )
            return [], None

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

    def warm_media(self, refs, chunk_size: int) -> None:
        """Compile the splice for one chunk (its shapes are fixed by the chunk, not by ``refs``): embed zeros, splice
        zero rows (with ``mtp_media_rows``, into an MTP union), free the result. Reads no store and runs no layer. The
        splice's buffers stay allocated."""
        shape = tuple(self.mesh_device.shape)
        sp = shape[self.sp_axis]

        def zero_ids(n):
            return ttnn.from_torch(
                torch.zeros(sp, 1, n, dtype=torch.int32),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh_device, mesh_shape=shape, dims=mesh_shard_dims(0, self.sp_axis)
                ),
            )

        ids = zero_ids(chunk_size // sp)
        zeros = np.zeros((max((ref.num_tokens for ref in refs), default=0), self.embed.emb_dim), np.uint16)
        chunks, rows_of = [PrefillChunk(0, 0, chunk_size)], lambda ref: zeros[: ref.num_tokens]
        if self.mtp_media_rows:
            lookahead_ids = zero_ids(num_mtp_tokens(self.num_mtp_levels))
            union = MTPUnionEmbedding.from_ids(ids, lookahead_ids, self.mtp_embed_ids, num_levels=self.num_mtp_levels)
            self._splice_media(union.trunk, chunks, refs, rows_of, union=union)
            union.deallocate()
            ttnn.deallocate(lookahead_ids)
        else:
            ttnn.deallocate(self._splice_media(ttnn.unsqueeze_to_4D(self.embed(ids)), chunks, refs, rows_of))
        ttnn.deallocate(ids)

    def release_media(self) -> None:
        """Free the splices' device buffers and stop the store reads. Idempotent."""
        fetcher, self._mtp_fetcher = self._mtp_fetcher, None
        if fetcher is not None:
            fetcher.shutdown()
        buffers = [b for b in (self._media_buffers, self._mtp_media_buffers) if b is not None]
        self._media_buffers = self._mtp_media_buffers = None
        for b in buffers:
            b.release()

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError("a packed forward does not run the GLM-5.4 loop; use forward() per chunk")
