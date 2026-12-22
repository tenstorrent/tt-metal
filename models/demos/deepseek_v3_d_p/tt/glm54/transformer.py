# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill transformer: GLM-5.3's stack with layers loop_first_layer..loop_last_layer run loop_count times.

``TtGlm54Transformer`` is the ``MODEL_CLS`` of ``TtGlm54Runtime``. What it adds to ``TtPrefillTransformer``:

* the block order (``_build_schedule``): prelude, then per loop pass the loop's blocks (the same blocks every pass,
  shared weights) and that pass's damp gate, then coda, restricted to the stage's layers and loop passes;
* loop pass 2 reuses the pass-1 blocks with two-bank attention. Each layer keeps its own history
  and shares one workspace for attention.
* stage placement (``loop_passes``): a stage running only passes >= 2 (G2) builds its loop layers as shared layers
  and receives the loop handoff (pass 1's KVPE rows and top-k sets); a stage ending on an earlier pass (G1) sends it.
"""

from __future__ import annotations

import functools
from typing import Optional

from loguru import logger
from tracy import signpost

import ttnn
from models.demos.common.prefill.runners.pass_schedule import loop_ack_id
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import (
    LoopStep,
    loop_count,
    loop_schedule,
    runs_later_loop_pass,
    runs_only_later_loop_passes,
    stage_config,
)
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import loop_pass2_layers, pass1_index_set
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SAME_CHUNK_NEXT_LAYER, PresendStep
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer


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
        self.visit = self.successor = None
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
        self._num_model_layers = config.num_hidden_layers
        self._loop_count = loop_count(config)
        # The loop's pass-1 top-k sets (A5), one persistent set per full loop layer in layer order, numbered by the
        # model's own indexer map (pass1_index_set). Pass 1 fills them as each full layer makes its top-k (its output
        # can alias scratch the next full layer reuses); pass 2 injects them into every layer of that reuse group;
        # the loop handoff sends them G1 -> G2 (tt.loop_handoff), so G2 receives straight into them.
        self.loop_index_sets = []
        if self.loop_gates or self._pass2_layers:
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
        if self._split_loop and self._loop_passes != (1, 2):
            raise ValueError("a split loop owner must run both passes")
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
                eps=config.rms_norm_eps,
                tp_axis=tp_axis,
                num_links=num_links,
                topology=tp_topology,
            )
            for k in passes
            if owns_gates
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
        if self.visit is not None and self.steps[0].loop_pass == 1 and seed_indexer_indices is not None:
            # This stage starts mid-group. The upstream full layer will not run again on pass 2.
            ttnn.copy(seed_indexer_indices, self.loop_index_sets[0])
        # Local to this forward (and thus to one trace body). Never keep a
        # prepared bit on the model across chunks, slots, or aborted calls.
        prepared = False
        writer_metadata = None
        for k, step in enumerate(self.steps):
            if step.kind == "gate":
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
                    indexer_indices=self.loop_index_sets[index_set - self._first_set],
                    attention=functools.partial(
                        layer.mla.pass2_attention,
                        index_set=index_set,
                        writer_metadata=writer_metadata,
                        window_prepared=prepared,
                        visit_start=k == 0,
                        visit_end=self.visit is not None
                        and k + 1 == len(self.steps)
                        and step.layer < self._model_config.loop_last_layer,
                        prepare_next=prepare_next,
                    ),
                    # A later loop pass acks under its own id, never under the pass-1 layer's (pass_schedule).
                    ack_layer_idx=loop_ack_id(step.layer, step.loop_pass, self._num_model_layers),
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
                    indexer_indices=indexer_indices if (reuse and mode == "shared") else None,
                    return_indexer_indices=reuse,
                    next_step=None if self.visit is not None and k + 1 == len(self.steps) else SAME_CHUNK_NEXT_LAYER,
                    **kw,
                )
                if reuse:
                    h, _, new_idx = ret
                    if mode == "full" and step.loop_pass == 1:
                        group = pass1_index_set(self._model_config, step.layer) - self._first_set
                        ttnn.copy(new_idx, self.loop_index_sets[group])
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

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError("a packed forward does not run the GLM-5.4 loop; use forward() per chunk")
