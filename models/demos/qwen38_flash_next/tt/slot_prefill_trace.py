# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Conservative execution signatures for Qwen38 one-user-per-chip prefill.

This module intentionally does not claim that the slot-prefill device graph is
replay-safe. It prevents unsafe reuse across Python-side execution variants.
"""

from dataclasses import dataclass

import torch

import ttnn


@dataclass(frozen=True)
class SlotPrefillSignature:
    start: int
    length: int
    # Branches in decoder_layer._ple_slots and _attend_slots.
    active_columns: tuple
    waiting_rows: tuple
    # Exact lengths are required outside isolated single-pass prefills.
    # For completed single-pass prompts, persistent GDN/PLE/QSA inputs
    # carry the actual lengths and this field records the active pattern.
    valid_lengths: tuple
    # Indexer accumulator/tail behavior depends on which prompts end here.
    ending_rows: tuple


def signature(start, length, valid, ends):
    valid = torch.as_tensor(valid, dtype=torch.int64, device="cpu")
    ends = torch.as_tensor(ends, dtype=torch.bool, device="cpu")
    if valid.ndim != 2 or ends.shape != valid.shape:
        raise ValueError("valid and ends must be [rows, cols] with matching shapes")
    if length <= 0 or start < 0:
        raise ValueError("invalid prefill chunk start or length")
    if bool(((valid < 0) | (valid > length)).any()):
        raise ValueError("valid lengths outside chunk")
    if bool((ends & (valid == 0)).any()):
        raise ValueError("cannot end a prompt with zero valid tokens")
    return SlotPrefillSignature(
        start=int(start),
        length=int(length),
        active_columns=tuple(bool(valid[:, c].any()) for c in range(valid.shape[1])),
        waiting_rows=tuple(tuple(bool(x) for x in (valid[:, c] == 0).tolist()) for c in range(valid.shape[1])),
        valid_lengths=tuple(
            tuple(int(x) for x in row)
            for row in ((valid > 0).to(torch.int64) if start == 0 and torch.equal(ends, valid > 0) else valid).tolist()
        ),
        ending_rows=tuple(tuple(bool(x) for x in row) for row in ends.tolist()),
    )


class SlotPrefillTrace:
    """Conservative trace controller for fixed slot-prefill signatures."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.trace_id = None
        self.captured_signature = None
        self.output = None

    def capture(self, sig, run):
        if self.trace_id is not None:
            raise RuntimeError("Prefill trace already captured")

        trace_id = ttnn.begin_trace_capture(self.mesh, cq_id=0)

        try:
            output = run()
            ttnn.end_trace_capture(self.mesh, trace_id, cq_id=0)
        except BaseException:
            try:
                ttnn.end_trace_capture(self.mesh, trace_id, cq_id=0)
            except Exception:
                pass
            ttnn.release_trace(self.mesh, trace_id)
            raise

        self.trace_id = trace_id
        self.captured_signature = sig
        self.output = output
        return output

    def replay(self, sig, blocking=True):
        if self.trace_id is None:
            raise RuntimeError("No captured prefill trace")

        if sig != self.captured_signature:
            raise ValueError("Prefill execution signature changed")

        ttnn.execute_trace(
            self.mesh,
            self.trace_id,
            cq_id=0,
            blocking=blocking,
        )
        return self.output

    def release(self):
        if self.trace_id is not None:
            # A failed release must retain the ID and all referenced buffers.
            # The caller may retry after recovering the device.
            ttnn.release_trace(self.mesh, self.trace_id)

        self.trace_id = None
        self.captured_signature = None
        self.output = None


class PersistentSlotPrefillTraceController:
    """Conservative owner for a reusable slot-prefill trace.

    Reuse is permitted only for an identical execution signature.
    Device-input lifetime and update correctness must be guaranteed
    by the caller before capture/replay is enabled.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.trace = SlotPrefillTrace(mesh)
        self.signature = None
        self.enabled = False

    def can_replay(self, sig):
        return self.enabled and self.trace.trace_id is not None and self.signature == sig

    def capture(self, sig, run):
        if self.trace.trace_id is not None:
            raise RuntimeError("Existing prefill trace must be invalidated before capture")
        output = self.trace.capture(sig, run)
        self.signature = sig
        self.enabled = True
        return output

    def replay(self, sig):
        if not self.can_replay(sig):
            raise RuntimeError("Prefill trace reuse rejected: missing or changed signature")
        return self.trace.replay(sig, blocking=True)

    def invalidate(self):
        # Preserve controller state if releasing the trace fails.
        self.trace.release()
        self.enabled = False
        self.signature = None

    def release(self):
        self.invalidate()

    def release_with_buffers(self, buffers):
        """Release trace first, then its persistent device buffers."""

        has_trace = self.trace.trace_id is not None

        if has_trace:
            if self.mesh is None:
                raise RuntimeError("Cannot release an active trace without a valid mesh")

            # Complete outstanding device operations.
            ttnn.synchronize_device(self.mesh)

        # If trace release fails, preserve referenced buffers.
        self.invalidate()

        # Release buffers only after successful trace invalidation.
        buffers.release()


class PersistentSlotPrefillBuffers:
    """Own device inputs referenced by a persistent prefill trace.

    Buffers must remain allocated while the trace is alive.
    Release the trace before releasing its input buffers.
    """

    def __init__(self):
        self.inputs = {}
        self.chunks = {}
        self.gdn = {}
        self.ple = {}
        self.output = None
        self._released = False
        self._registered = False

    def register(self, inputs, chunks, gdn, ple):
        if self._released:
            raise RuntimeError("Persistent prefill buffers already released")

        if self._registered:
            raise RuntimeError("Persistent prefill buffers already registered")

        # Take ownership of the mappings, not the caller's mutable dictionaries.
        # The referenced device objects themselves must remain alive until release.
        self.inputs = dict(inputs)
        self.chunks = dict(chunks)
        self.gdn = dict(gdn)
        self.ple = dict(ple)
        self._registered = True

    def register_output(self, output):
        """Take ownership of an output allocated before trace capture."""
        if self._released or not self._registered:
            raise RuntimeError("Cannot register output without persistent inputs")
        if self.output is not None:
            raise RuntimeError("Persistent prefill output already registered")
        if output is None:
            raise ValueError("Persistent prefill output cannot be None")
        self.output = output

    def run_into_output(self, run):
        """Record computation and copy into the prepared output address."""
        if self._released or self.output is None:
            raise RuntimeError("Persistent prefill output not prepared")
        temporary = run()
        if temporary is self.output:
            return self.output
        try:
            ttnn.copy(temporary, self.output)
        finally:
            ttnn.deallocate(temporary)
        return self.output

    def refresh(self, inputs, chunks, gdn, ple, mesh=None, ratio=None):
        """Refresh capture-owned device inputs before a compatible replay.

        No buffer is replaced: a captured graph references original addresses.
        Validate complete mapping structure before issuing any device writes.
        The caller must synchronize before replay and ensure the signature matches.
        """
        if self._released or not self._registered:
            raise RuntimeError("Cannot refresh unregistered or released prefill buffers")
        for name, old, new in (
            ("inputs", self.inputs, inputs),
            ("chunks", self.chunks, chunks),
            ("gdn", self.gdn, gdn),
            ("ple", self.ple, ple),
        ):
            if old.keys() != new.keys():
                raise ValueError(f"{name} keys changed; recapture required")
        if mesh is not None:
            if ratio is None:
                raise ValueError("chunk refresh requires compression ratio")
            for key, target in self.chunks.items():
                source = chunks[key]
                if target.length != source.length:
                    raise ValueError("chunk length changed")
            for key, target in self.chunks.items():
                source = chunks[key]
                target.copy_from(source)
        for key, target in self.inputs.items():
            source = inputs[key]
            target.update(source.ids_device, source.cos, source.sin)
        for key, target in self.gdn.items():
            target.update(gdn[key].inputs)
        for key, target in self.ple.items():
            source = ple[key]
            target.update(source.embeddings, source.selectors)
        for target in self.inputs.values():
            target.assert_stable()

    def release(self):
        if self._released:
            return

        # Remove each object only after successful free, so failures can be
        # retried without freeing already-released device objects twice.
        for collection in (
            self.ple,
            self.gdn,
            self.chunks,
            self.inputs,
        ):
            for key, obj in list(collection.items()):
                obj.free()
                del collection[key]

        if self.output is not None:
            ttnn.deallocate(self.output)
            self.output = None

        self._released = True


class SlotPrefillTraceCacheEntry:
    """Own one captured trace, persistent buffers and prepared RoPE keys."""

    def __init__(self, mesh, signature):
        self.mesh = mesh
        self.signature = signature
        self.controller = PersistentSlotPrefillTraceController(mesh)
        self.buffers = PersistentSlotPrefillBuffers()
        self.ready = False
        self.prepared_indexers = []
        self.prepared_rope_keys = []

    def matches(self, signature):
        return self.ready and self.signature == signature and self.controller.can_replay(signature)

    def release(self):
        self.ready = False

        # Release the graph before its referenced tensors.
        self.controller.release_with_buffers(self.buffers)

        for indexer, key in self.prepared_rope_keys:
            indexer.release_trace_block_rope(key)

        self.prepared_rope_keys.clear()
        self.prepared_indexers.clear()


class SlotPrefillTraceCache:
    """Bounded, signature-keyed cache of persistent prefill traces."""

    def __init__(self, mesh, max_entries=4):
        self.mesh = mesh
        self.max_entries = max_entries
        self.entries = {}

    @property
    def entry(self):
        """Compatibility accessor for existing single-entry callers."""
        return next(iter(self.entries.values()), None)

    def get(self, signature):
        entry = self.entries.get(signature)
        if entry is None or not entry.matches(signature):
            return None
        return entry

    def create(self, signature):
        if signature in self.entries:
            raise RuntimeError("trace signature already exists; " "explicitly invalidate before recapture")

        if len(self.entries) >= self.max_entries:
            raise RuntimeError("prefill trace cache is full; " "new traces must be captured during startup")

        entry = SlotPrefillTraceCacheEntry(self.mesh, signature)
        self.entries[signature] = entry
        return entry

    def invalidate(self, signature=None):
        if signature is None:
            for sig in list(self.entries):
                self.invalidate(sig)
            return

        entry = self.entries.get(signature)
        if entry is not None:
            entry.release()
            del self.entries[signature]

    def release(self):
        self.invalidate()


class SlotPrefillStateSnapshot:
    """Snapshot recurrent tensors mutated by eager prefill warm-up.

    Only restore while the original target tensors remain allocated.
    This does not snapshot Python-side allocation changes or attention KV caches.
    """

    def __init__(self, model):
        import torch

        import ttnn

        self._saved = []
        self._torch = torch
        self._ttnn = ttnn
        try:
            for layer in model.layers:
                if layer.is_linear:
                    for tensor in layer.attention.state_buffers():
                        self._save_device(tensor)
                if layer.ple is not None:
                    history = getattr(layer, "ple_history", None)
                    if history is not None:
                        self._save_device(history)
                    for state in layer.ple_states:
                        self._saved.append(("context", state, state.token_context.clone()))
                        # Some PLE implementations maintain a separate convolution history.
                        conv_history = getattr(state, "conv_history", None)
                        if isinstance(conv_history, ttnn.Tensor) and conv_history is not history:
                            self._save_device(conv_history)
                if not layer.is_linear:
                    # Preserve recurrent QSA accumulator state.
                    indexer = layer.attention.indexer
                    acc = getattr(indexer, "_acc", None)
                    if acc is not None:
                        self._save_device(acc)

        except BaseException:
            self.release()
            raise

    def _save_device(self, tensor):
        self._saved.append(("device", tensor, self._ttnn.clone(tensor)))

    def restore(self):
        for kind, target, saved in self._saved:
            if kind == "context":
                target.token_context = saved.clone()
            else:
                self._ttnn.copy(saved, target)

    def release(self):
        for kind, _, saved in self._saved:
            if kind == "device":
                self._ttnn.deallocate(saved)
        self._saved.clear()
