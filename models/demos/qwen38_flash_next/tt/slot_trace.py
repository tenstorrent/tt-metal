# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced decode of the one-user-per-chip layout (Qwen38FlashNextModel.decode_slots on a captured trace).

A decode step is the same ops on fixed tensors (Qwen38FlashNextModel.decode_slots_device) for a given QSA width
(slot_attention.decode_width: the block columns the indexer scores, a power of two that grows with the longest
context). One trace is captured per width, all of them at once (capture_all: at startup through warm_up, or on the
first step), and replayed for every later step at that width; before a replay the step's inputs (token ids, RoPE, KV
rows, QSA indexer inputs, PLE n-gram embeddings) are written into the trace's input tensors. Everything a step reads or
updates (KV and block caches, GDN state, PLE conv history, the indexer's running block sum) stays at one device address
across prefills and decode steps, so a prefill between two replays needs no new capture, and a decode whose context
crosses into a wider QSA width replays that width's trace.

Compiling and running a program that has never run while a trace exists wedges the device's fetch queue, and the traces
are never released while serving. So capture_all first allocates every width's inputs and compiles every width's step
(one untraced step each, with every slot inactive so that no cache is written and no user's GDN, PLE or n-gram state
moves (slots.DecodeKeep); that state is still saved before and restored after, so a capture never depends on the masks
being exact), and only then captures them one after the other; every prefill variant must have run before
(Qwen38FlashNextModel.warm_up_prefill), and one that did not fails loudly (Qwen38FlashNextModel.ensure_warm). A capture
is all or nothing: when a width fails, the traces and inputs of the attempt are freed before the error propagates.
"""

import time

import torch
from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.tt.device_memory import dram_line
from models.demos.qwen38_flash_next.tt.run_config import trace_region_size
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs

# Device memory reserved for the captured traces when the mesh opens: the traces of every QSA width (capture_all checks
# the room left before each capture; the bytes of each trace are in SlotDecodeTrace.trace_bytes). The size and why it
# is what it is: run_config.DEFAULT_TRACE_REGION_SIZE (QWEN38_TRACE_REGION_SIZE overrides it).
TRACE_REGION_SIZE = trace_region_size()


def trace_region_bytes(mesh):
    """The trace region the mesh was opened with, per chip (its size over the DRAM banks)."""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    return v.num_banks * v.total_bytes_per_bank


def check_trace_region(mesh):
    """The mesh's trace region must be the one the model sizes its traces for (TRACE_REGION_SIZE). The vLLM server opens
    the mesh with the serving spec's override_tt_config trace_region_size, set apart from QWEN38_TRACE_REGION_SIZE: a
    smaller region fails in the middle of the start-up captures, a larger one wastes DRAM."""
    actual = trace_region_bytes(mesh)
    if abs(actual - TRACE_REGION_SIZE) > (1 << 20):  # the allocator aligns the region per bank
        raise ValueError(
            f"the mesh's trace region is {actual} bytes ({actual >> 20} MiB), the model expects {TRACE_REGION_SIZE} "
            f"({TRACE_REGION_SIZE >> 20} MiB, QWEN38_TRACE_REGION_SIZE): set the serving spec's override_tt_config "
            "trace_region_size to the same value"
        )
    return actual


class SlotDecodeTrace:
    def __init__(self, model):
        assert model.slots is not None, "a traced slot decode needs slot_users=True"
        self.model = model
        self.traces = {}  # QSA width -> (trace id, SlotDecodeInputs, device logits)
        self.captured = []  # widths in capture order (a later capture of a width means it was released before)
        self.releases = 0  # times live traces were released (release: teardown only)
        self.replays = {}  # QSA width -> replayed steps
        self.trace_bytes = {}  # QSA width -> bytes its trace takes in the trace region, per chip
        model.decode_trace = self  # the model refuses a program variant that never ran while traces exist

    def decode(self, tokens, active):
        """As Qwen38FlashNextModel.decode_slots, on the trace of the step's QSA width (every width is captured on the
        first step unless warm_up captured them)."""
        model = self.model
        active = torch.as_tensor(active, dtype=torch.bool).reshape(model.rows, model.cols)
        width = model.decode_width(active)
        if width not in self.traces:
            self.capture_all()
        trace_id, inputs, logits = self.traces[width]
        model.decode_inputs(tokens, active, inputs=inputs, width=width)
        ttnn.execute_trace(model.mesh, trace_id, cq_id=0, blocking=False)
        out = model._logits_host(logits)  # waits for the replay
        model.slots.position[active] += 1
        self.replays[width] = self.replays.get(width, 0) + 1
        return out

    def warm_up(self):
        """Capture the traces of every QSA width now (capture_all) rather than on the first step."""
        return self.capture_all()

    def capture_all(self):
        """Capture the trace of every QSA width a decode can take (Qwen38FlashNextModel.decode_widths) that is not
        captured yet. -> {"widths": captured now, "seconds", "trace_bytes": {width: bytes per chip}}"""
        widths = [w for w in self.model.decode_widths() if w not in self.traces]
        return self._capture(*widths)

    def _capture(self, *widths):
        """Capture these widths: allocate the inputs of all of them, compile all of them, then capture each, so that
        no program compiles while a trace exists and no trace's inputs come after (inside) another trace's
        temporaries. All or nothing: when any width fails (a step that raises, a trace the trace region cannot hold),
        every trace this call captured, the failing one included, and every input it allocated are freed before the
        error propagates, so no native trace or device buffer outlives the attempt."""
        model = self.model
        if not widths:
            return {"widths": [], "seconds": 0.0, "trace_bytes": {}}
        t0 = time.perf_counter()
        # Fails (before anything runs) when a width is new while traces exist: its programs would compile among them.
        keys = model.ensure_warm({("decode", w) for w in widths})
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        inputs = {w: SlotDecodeInputs() for w in widths}
        done = []  # widths this call captured
        try:
            saved = self._save_state()
            try:
                for w in widths:
                    model.decode_inputs(tokens, idle, inputs=inputs[w], width=w)  # allocates the trace's inputs
                    # Every replay copies its inputs into them: run (compile) those copies now, before any trace.
                    model.decode_inputs(tokens, idle, inputs=inputs[w], width=w)
                for w in widths:
                    warm = model.decode_slots_device(inputs[w])  # compiles every program of the step
                    ttnn.synchronize_device(model.mesh)
                    ttnn.deallocate(warm)
            finally:
                self._restore_state(saved)
            model._mark_warm(keys)  # every width's step has run (compiled) untraced
            compiled = time.perf_counter()
            for w in widths:
                self._check_room(w)
                self._capture_one(w, inputs[w])
                done.append(w)
        except BaseException:
            self._roll_back(done, inputs)
            raise
        out = {
            "widths": list(widths),
            "seconds": time.perf_counter() - t0,
            "compile_seconds": compiled - t0,
            "trace_bytes": {w: self.trace_bytes[w] for w in widths},
        }
        used, free = self._trace_region()
        logger.info(
            f"decode traces of QSA widths {list(widths)} captured in {out['seconds']:.1f} s "
            f"({out['compile_seconds']:.1f} s compiling): {sum(out['trace_bytes'].values()) / 2**20:.1f} MiB "
            f"({max(out['trace_bytes'].values()) / 2**20:.1f} MiB the largest), trace region {used / 2**20:.1f} MiB "
            f"used, {free / 2**20:.1f} MiB free; {dram_line(self.model.mesh)}"
        )
        return out

    def _capture_one(self, width, inputs):
        """Capture the step of this width on its inputs. A capture that fails (the step raises, or end_trace_capture
        does, e.g. when the trace region cannot hold the trace) releases its native trace before the error propagates:
        its id never reaches self.traces, so release() would not see it."""
        model = self.model
        before = self._trace_region()[0]
        trace_id = ttnn.begin_trace_capture(model.mesh, cq_id=0)
        logits = None
        try:
            try:
                logits = model.decode_slots_device(inputs)
            finally:
                ttnn.end_trace_capture(model.mesh, trace_id, cq_id=0)
        except BaseException as err:
            self._release_quietly(trace_id, f"the failed capture of QSA width {width}")
            if logits is not None:  # the step ran but its trace did not end
                ttnn.deallocate(logits)
            used, free = self._trace_region()
            raise RuntimeError(
                f"decode trace capture of QSA width {width} failed ({used} bytes of the trace region used, {free} "
                f"free; widths captured so far take {self.trace_bytes}). If the trace region is too small, open the "
                f"mesh with a larger trace_region_size (QWEN38_TRACE_REGION_SIZE, now {TRACE_REGION_SIZE})"
            ) from err
        self.trace_bytes[width] = self._trace_region()[0] - before
        self.traces[width] = (trace_id, inputs, logits)
        self.captured.append(width)

    def _roll_back(self, done, inputs):
        """Undo a failed _capture: release the traces it captured (widths `done`), free their logits, and free every
        input it allocated. Teardown errors are logged so the original error is the one raised."""
        for w in done:
            trace_id, _, logits = self.traces.pop(w)
            self.trace_bytes.pop(w, None)
            self.captured.remove(w)
            self._release_quietly(trace_id, f"the decode trace of QSA width {w}")
            try:
                ttnn.deallocate(logits)
            except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
                logger.error(f"rolling back the decode trace of QSA width {w}: freeing its logits failed: {err!r}")
        for w, inp in inputs.items():
            try:
                inp.free()
            except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
                logger.error(f"rolling back the decode traces: freeing the inputs of QSA width {w} failed: {err!r}")

    def _release_quietly(self, trace_id, what):
        try:
            ttnn.release_trace(self.model.mesh, trace_id)
        except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
            logger.error(f"rolling back {what}: release_trace failed: {err!r}")

    def _trace_region(self):
        """(bytes allocated, largest free block) of the trace region, per chip (over its DRAM banks)."""
        v = ttnn.get_memory_view(self.model.mesh, ttnn.BufferType.TRACE)
        return v.num_banks * v.total_bytes_allocated_per_bank, v.num_banks * v.largest_contiguous_bytes_free_per_bank

    def _check_room(self, width):
        """Before a capture, an early estimate (the allocation itself is the real check, _capture_one): room in the
        trace region for the largest trace so far plus the largest growth seen from one width to the next (the traces
        grow with the width: 75 to 83 MiB on the full model). It fails before a capture that clearly cannot fit; a
        trace that is larger than the estimate still fails cleanly when it is allocated."""
        if not self.trace_bytes:
            return
        used, free = self._trace_region()
        sizes = [self.trace_bytes[w] for w in sorted(self.trace_bytes)]
        growth = max([b - a for a, b in zip(sizes, sizes[1:])] + [0])
        need = max(sizes) + growth
        if free < need:
            raise RuntimeError(
                f"trace region full before the decode trace of QSA width {width}: {free} bytes free, the next trace "
                f"takes about {need} ({used} used by {len(self.traces)}); open the mesh with a larger "
                f"trace_region_size (QWEN38_TRACE_REGION_SIZE, now {TRACE_REGION_SIZE})"
            )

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
        """{"captures": traces captured so far, "releases": times live traces were released}: one capture per QSA
        width, and none after startup while serving."""
        return {"captures": len(self.captured), "releases": self.releases}

    def release(self):
        """Free every trace (teardown, or a test that starts over); the next step captures them again."""
        if self.traces:
            self.releases += 1
        for trace_id, inputs, logits in self.traces.values():
            ttnn.release_trace(self.model.mesh, trace_id)
            inputs.free()
            ttnn.deallocate(logits)
        self.traces = {}
