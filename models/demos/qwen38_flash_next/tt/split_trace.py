# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced row-split prefill steps of the one-user-per-chip layout (Qwen38FlashNextModel.prefill_slot_split).

The row-split steps are traced by default (TT_QWEN38_TRACE_SPLIT=0 or Qwen38FlashNextModel.trace_split = False turns it
off). Slot-prefill passes (prefill_slots) are not traced here: that is TEN-64.2 (#58).

A split step is the same ops on fixed tensors for a given key (RowSplitStep.key: chunk, first, last and the QSA
shape, not where the step starts, so the middle steps of one QSA width share a trace): the state it carries (conv halo
carries, the B = 1 GDN state, the PLE carry and history, the KV / block caches and the running block sum) stays at one
device address (row_split.py), and every host-made input (token ids, RoPE, n-gram embeddings, QSA index rows, masks
and the one-hot picks of where the prompt ends) is written in place into a persistent buffer before the step runs
(RowSplitStep.input). A replay therefore needs only: write the step's inputs into the buffers the trace reads
(RowSplitStep.write_recorded), execute the trace, and apply the step's host side (DecoderLayer.split_host_effects: the
indexer's running position, the n-gram context).

When a trace is captured: a prompt runs its untraced steps eagerly, which is also their warm-up (the programs compile,
the inputs and lazily made buffers are allocated) and is the real computation, so no state needs restoring around it.
After the last step, each untraced key is captured: its Python runs again inside begin/end_trace_capture, which records
the ops without running them, with the inputs looked up instead of written (RowSplitStep.capturing) and the host side
skipped; the host state is saved before the captures and restored after them anyway. Capturing after the prompt keeps
the rule that no program compiles while a trace exists: a prompt with a new key releases every trace first
(Qwen38FlashNextModel.ensure_warm), then compiles all its programs eagerly, and only then captures.

Robustness: a capture that fails (the mesh's trace region is full: a TT_FATAL from end_trace_capture) does not reach
the caller. The traces that fit stay live and keep replaying; the failed key stays eager (it is not captured again
until this kind's traces are released, which may free room), the rest of this prompt's captures are skipped (the
prompt itself already ran eagerly), a warning is logged once, and serving goes on. So a prompt with more step keys
than the region holds replays the ones that fit and runs the others eagerly, with no capture / release churn.
trace_memory() reports the trace region's use (ttnn.get_memory_view); every capture logs its time and the trace region
bytes its trace took (StepTrace.capture_stats).

Bounds: at most MAX_SPLIT_TRACES live traces (env QWEN38_MAX_SPLIT_TRACES; least recently used released first), and
after the captures the persistent step inputs not read by a live trace are freed (RowSplitMesh.retain_inputs), so the
inputs' DRAM follows the kept traces' chunk sizes instead of every chunk size ever seen. The traces share the mesh's
trace region with the decode traces (slot_trace.TRACE_REGION_SIZE).
"""

import os
import time
from collections import OrderedDict

from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.tt.step_inputs import recorded_keys

# Live traces kept at most per kind (each holds its step's commands in the trace region and pins its inputs).
MAX_SPLIT_TRACES = int(os.environ.get("QWEN38_MAX_SPLIT_TRACES", "8"))


def trace_memory(mesh):
    """{"allocated": bytes, "total": bytes} of the mesh's trace region (all DRAM banks, as trace_region_size counts
    it), or None when the device does not report it."""
    try:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
        return {
            "allocated": int(view.total_bytes_allocated_per_bank) * int(view.num_banks),
            "total": int(view.total_bytes_per_bank) * int(view.num_banks),
        }
    except Exception:  # noqa: BLE001 - a report only
        return None


def trace_split_enabled():
    """Trace the row-split prefill steps of the slot layout (TT_QWEN38_TRACE_SPLIT, default on; 0 turns it off).
    Prompts whose step traces all fit the trace region (up to ~4K tokens next to the decode traces) replay every step;
    a longer prompt replays the keys that fit and runs the others eagerly (StepTrace keeps what fits), until the
    trace key needs fewer traces per long prompt (TEN-61 follow-up: 8K / 32K)."""
    return os.environ.get("TT_QWEN38_TRACE_SPLIT", "1") == "1"


class StepTrace:
    """Traces of one kind of model step, keyed by step.key (the shared machinery; subclasses say how a step runs,
    what it changes on the host, and where its inputs live). A step provides key, capturing, recorded and
    write_recorded (step_inputs.StepInputs)."""

    default_max_traces = MAX_SPLIT_TRACES

    def __init__(self, model, max_traces=None):
        assert model.slots is not None, "traced prefill steps need slot_users=True"
        self.model = model
        self.max_traces = self.default_max_traces if max_traces is None else max_traces
        self.traces = OrderedDict()  # step key -> (trace id, recorded inputs, device output); least recent first
        self.captured = []  # keys in capture order
        self.replays = 0
        self.releases = 0
        self.failures = 0  # captures that failed (trace region full)
        self.unfit = set()  # keys whose capture failed (region full): eager until this kind's traces are released
        self.capture_stats = {}  # key -> {"seconds", "trace_bytes"} of its last capture (_record_capture)
        self._warned = False

    # ---- what a subclass provides
    def run(self, step):
        """The step's ops (eager, or recorded while capturing) -> its device output."""
        raise NotImplementedError

    def host_effects(self, step):
        """What the step changes on the host (no device work): all a replay does besides the trace."""
        raise NotImplementedError

    def input_store(self):
        raise NotImplementedError

    def host_state(self):
        """[(object, attribute)] of the host state the step's Python may touch while capturing (saved / restored)."""
        raise NotImplementedError

    # ---- shared
    def has(self, key):
        return key in self.traces

    def replay(self, step):
        """Run a step on its trace -> the trace's output (the trace's tensor: do not free it; the next replay of the
        key overwrites it)."""
        trace_id, recorded, out = self.traces[step.key]
        self.traces.move_to_end(step.key)
        step.write_recorded(recorded)
        ttnn.execute_trace(self.model.mesh, trace_id, cq_id=0, blocking=False)
        self.host_effects(step)
        self.replays += 1
        return out

    def capture(self, steps):
        """After a prompt: capture the steps (capturing=True) whose keys have no trace yet. The host state the steps'
        Python touches is saved before and restored after."""
        new, seen = [], set()
        for s in steps:
            if s.key not in self.traces and s.key not in seen and s.key not in self.unfit:
                new.append(s)
                seen.add(s.key)
        if not new:
            return
        saved = [(obj, name, _copy(getattr(obj, name))) for obj, name in self.host_state()]
        try:
            for step in new:
                while len(self.traces) >= self.max_traces:
                    self._release_one(next(iter(self.traces)))
                if not self._capture_one(step):
                    break  # the trace region is full: the rest of this prompt stays eager
        finally:
            for obj, name, value in saved:
                setattr(obj, name, value)
        self.retain_inputs()

    def _capture_one(self, step):
        """Capture one step -> whether it succeeded. A failure (the trace region is full) releases this kind's traces
        instead of raising: the prompt already ran eagerly, and the next prompts capture again into the freed region."""
        trace_id, out = None, None
        region_before = trace_memory(self.model.mesh)
        t0 = time.perf_counter()
        try:
            trace_id = ttnn.begin_trace_capture(self.model.mesh, cq_id=0)
            try:
                out = self.run(step)
            finally:
                ttnn.end_trace_capture(self.model.mesh, trace_id, cq_id=0)
        except Exception as error:  # noqa: BLE001 - TT_FATAL "only ...B is allocated for trace region", and the like
            self._capture_failed(step.key, trace_id, out, error)
            return False
        self._record_capture(step.key, time.perf_counter() - t0, region_before, trace_memory(self.model.mesh))
        self.traces[step.key] = (trace_id, dict(step.recorded), out)
        self.captured.append(step.key)
        return True

    def _record_capture(self, key, seconds, before, after):
        """Keep and log what one capture cost: host time of begin .. end_trace_capture, and the trace region bytes
        (all banks) the new trace took. bytes is None when the device does not report the region (trace_memory)."""
        trace_bytes = after["allocated"] - before["allocated"] if before and after else None
        self.capture_stats[key] = {"seconds": seconds, "trace_bytes": trace_bytes}
        region = f"{trace_bytes / 2**20:.1f} MiB, region {after['allocated'] / 2**20:.0f} / " if trace_bytes else ""
        total = f"{after['total'] / 2**20:.0f} MiB" if trace_bytes else "trace region not reported"
        logger.info(f"{type(self).__name__}: captured {key} in {seconds:.2f} s, {region}{total}")

    def _capture_failed(self, key, trace_id, out, error):
        self.failures += 1
        cleanups = []
        if trace_id is not None:
            cleanups.append(lambda: ttnn.release_trace(self.model.mesh, trace_id))
        if out is not None:
            cleanups.append(lambda: ttnn.deallocate(out))
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception:  # noqa: BLE001 - best effort on a failed capture
                pass
        # Keep the traces that fit (releasing them would make every later prompt capture and fail again, so nothing
        # would ever replay); this key stays eager until the kind's traces are released (release() clears unfit).
        self.unfit.add(key)
        if not self._warned:
            self._warned = True
            logger.warning(
                f"{type(self).__name__}: capturing {key} failed ({error}); keeping {len(self.traces)} live trace(s), "
                f"this step stays eager (trace region {trace_memory(self.model.mesh)}). Further failures are counted, "
                f"not logged."
            )

    def retain_inputs(self):
        """Free the persistent step inputs no live trace reads (the next eager step allocates what it needs)."""
        keys = set()
        for _, recorded, _ in self.traces.values():
            keys |= recorded_keys(recorded)
        self.input_store().retain(keys)

    def events(self):
        return {
            "captures": len(self.captured),
            "replays": self.replays,
            "releases": self.releases,
            "failures": self.failures,
            "live": len(self.traces),
        }

    def _release_one(self, key):
        trace_id, _, out = self.traces.pop(key)
        ttnn.release_trace(self.model.mesh, trace_id)
        ttnn.deallocate(out)

    def release(self):
        """Release every trace (before a program variant that never ran: Qwen38FlashNextModel.ensure_warm)."""
        if self.traces:
            self.releases += 1
        for key in list(self.traces):
            self._release_one(key)
        self.unfit.clear()  # the region has room again: keys that did not fit may now


def _copy(value):
    clone = getattr(value, "clone", None)
    return clone() if callable(clone) else value


class SplitStepTrace(StepTrace):
    """Row-split steps of prefill_slot_split (module docstring)."""

    def run(self, step):
        return self.model._prefill_split_step(step)

    def host_effects(self, step):
        for layer in self.model.layers:
            layer.split_host_effects(step)

    def input_store(self):
        return self.model._row_split.inputs

    def host_state(self):
        out = []
        for layer in self.model.layers:
            if layer.ple is not None:
                out.append((layer.ple_state, "token_context"))
            if not layer.is_linear:
                out += [(layer.attention.indexer, name) for name in ("_pos", "_rope_offset")]
        return out
