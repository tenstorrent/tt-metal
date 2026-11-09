# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced decode of the one-user-per-chip layout (Qwen38FlashNextModel.decode_slots on a captured trace).

A decode step is the same ops on fixed tensors (Qwen38FlashNextModel.decode_slots_device) for a given QSA width
(slot_attention.decode_width: the block columns the indexer scores, a power of two that grows with the longest
context). One trace is captured per width on first use and replayed for every later step at that width; before a
replay the step's inputs (token ids, RoPE, KV rows, QSA indexer inputs, PLE n-gram embeddings) are written into the
trace's input tensors. Everything a step reads or updates (KV and block caches, GDN state, PLE conv history, the
indexer's running block sum) stays at one device address across prefills and decode steps, so a prefill between
two replays needs no new capture.

Capture first runs the step once untraced to compile its programs, with every slot inactive so that no cache is
written and no user's GDN, PLE or n-gram state moves (slots.DecodeKeep); that state is still saved before and restored
after the warm-up, so a capture never depends on the masks being exact. Compiling and running a program that has
never run while a trace exists wedges the device's fetch queue, so a capture first releases the other traces, and the
model releases all of them before a prefill or eager decode that runs a program variant it has not run yet
(Qwen38FlashNextModel.ensure_warm); they are captured again on the next traced step.
"""

import os

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs

# Device memory reserved for the captured traces when the mesh opens (one trace per QSA width).
TRACE_REGION_SIZE = int(os.environ.get("QWEN38_TRACE_REGION_SIZE", str(512 << 20)))


class SlotDecodeTrace:
    def __init__(self, model):
        assert model.slots is not None, "a traced slot decode needs slot_users=True"
        self.model = model
        self.traces = {}  # QSA width -> (trace id, SlotDecodeInputs, device logits)
        self.captured = []  # widths in capture order (a later capture of a width means it was released before)
        self.releases = 0  # times live traces were released (each costs a capture on the next traced step)
        model.decode_trace = self  # the model releases the traces before it runs a shape that never ran

    def decode(self, tokens, active):
        """As Qwen38FlashNextModel.decode_slots, on the trace of the step's QSA width (captured on first use)."""
        model = self.model
        active = torch.as_tensor(active, dtype=torch.bool).reshape(model.rows, model.cols)
        width = model.decode_width(active)
        if width not in self.traces:
            self._capture(width)
        trace_id, inputs, logits = self.traces[width]
        model.decode_inputs(tokens, active, inputs=inputs, width=width)
        ttnn.execute_trace(model.mesh, trace_id, cq_id=0, blocking=False)
        out = model._logits_host(logits)  # waits for the replay
        model.slots.position[active] += 1
        return out

    def warm_up(self):
        """Capture the trace of the narrowest QSA width (every context short) now rather than on the first step."""
        width = self.model.decode_width(torch.zeros(self.model.rows, self.model.cols, dtype=torch.bool))
        if width not in self.traces:
            self._capture(width)

    def _capture(self, width):
        model = self.model
        # Any other trace was captured before the programs of this width existed: release them so that no new
        # program runs while a trace exists (Qwen38FlashNextModel.ensure_warm), then compile and capture.
        model.ensure_warm({("decode", width)})
        self.release()
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        inputs = SlotDecodeInputs()
        saved = self._save_state()
        try:
            model.decode_inputs(tokens, idle, inputs=inputs, width=width)  # allocates the trace's inputs
            # Every replay copies its inputs into them: run (compile) those copies now, before the trace exists.
            model.decode_inputs(tokens, idle, inputs=inputs, width=width)
            warm = model.decode_slots_device(inputs)  # compiles every program of the step
            ttnn.synchronize_device(model.mesh)
            ttnn.deallocate(warm)
        finally:
            self._restore_state(saved)
        trace_id = ttnn.begin_trace_capture(model.mesh, cq_id=0)
        try:
            logits = model.decode_slots_device(inputs)
        finally:
            ttnn.end_trace_capture(model.mesh, trace_id, cq_id=0)
        self.traces[width] = (trace_id, inputs, logits)
        self.captured.append(width)

    def _save_state(self):
        """Copies of the state an all-inactive step still changes: every user's GDN state, PLE conv history and n-gram
        context."""
        saved = []
        for layer in self.model.layers:
            if layer.is_linear:
                for t in layer.attention.state_buffers():
                    saved.append((t, ttnn.clone(t)))
            if layer.ple is not None:
                saved.append((layer.ple_history, ttnn.clone(layer.ple_history)))
                for state in layer.ple_states:
                    saved.append((state, state.token_context.clone()))
        return saved

    def _restore_state(self, saved):
        for target, copy in saved:
            if isinstance(copy, torch.Tensor):
                target.token_context = copy
            else:
                ttnn.copy(copy, target)
                ttnn.deallocate(copy)

    def events(self):
        """{"captures": traces captured so far, "releases": times live traces were released}: how often a serving
        session pays for a capture (the first one per QSA width, then one after each release)."""
        return {"captures": len(self.captured), "releases": self.releases}

    def release(self):
        if self.traces:
            self.releases += 1
        for trace_id, inputs, logits in self.traces.values():
            ttnn.release_trace(self.model.mesh, trace_id)
            inputs.free()
            ttnn.deallocate(logits)
        self.traces = {}
