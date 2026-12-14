# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Segmented ttnn-trace capture across sub-device-manager swaps.

Problem: ttnn forbids loading/clearing a sub-device manager *inside* a trace capture
(`begin_trace_capture`..`end_trace_capture`) — it resets worker state. But the MoE wants to keep the
shared-expert/dispatch overlap, which loads a 2-sub-device manager around that region and clears it
after. So a single trace cannot span the whole forward.

Solution: capture the forward as *several* traces, split exactly at the load/clear points, and perform
the load/clear on the host *between* the trace segments (legal — we are not capturing at that instant).
At replay we walk the recorded program, executing each trace segment and doing the load/clear between
them. Validated bit-exact in scratch PoC (3 chained traces, load/clear between captures and replays).

Usage (capture once, replay many) — the forward runs ONCE during capture; this controller chops it:

    controller = SubDeviceTraceController(mesh_device)
    transformer.set_trace_controller(controller)   # MoE consults it for load/clear
    transformer.forward(...)                         # WARMUP (controller idle) -> compiles programs
    controller.begin_capture()
    transformer.forward(...)                         # captured + auto-split at each load/clear
    controller.end_capture()
    ...                                              # controller.trace_bytes() for memory
    for _ in range(n): controller.replay()           # each replay = full segmented forward
    controller.release()
    transformer.set_trace_controller(None)

Boundary tensors (produced in one segment, read by the next) stay valid because the forward keeps them
referenced across the end/begin split; trace replay reproduces them at the same addresses.

`CapturedCall` below applies the same idea to a single call: one region, one trace id.
"""

import ttnn


class SubDeviceTraceController:
    """Drives multi-segment trace capture/replay around sub-device-manager load/clear calls.

    MoE.forward calls `sub_device_load(mgr_id)` / `sub_device_clear()` instead of touching the mesh
    device directly. This object decides what those mean based on its mode:
      - idle (not capturing): pass straight through to the real device load/clear (eager behavior).
      - capturing: end the in-progress trace, do the real host load/clear, begin the next trace —
        i.e. split the capture here and record the boundary action.
    """

    # Program step kinds.
    _TRACE = "trace"
    _LOAD = "load"
    _CLEAR = "clear"
    _ACK = "ack"  # per-layer migration ack (host shm bump): split the capture here, call the callback at replay
    _VARIANTS = "variants"  # {name: sub-program}: alternative captures of one region, replay walks exactly one

    def __init__(self, mesh_device, cq_id=0):
        self.mesh_device = mesh_device
        self.cq_id = cq_id
        # ordered (kind, payload): (_TRACE, tid)|(_LOAD, mgr_id)|(_CLEAR, None)|(_ACK, layer_ids)|(_VARIANTS, dict)
        self._program = []
        self._current_tid = None
        self._capturing = False
        # Optional per-layer ack callback (runner: layer_ack_channel.inject(1)). When set, MLA routes its
        # on_layer_complete through layer_ack() so the migration ack stays correct under trace replay: the
        # capture splits the trace at the ack point (a host shm bump cannot be inside a trace), and replay
        # calls the callback BETWEEN the two trace segments (after the first segment's KV writes flush,
        # before the next). None => no ack boundaries (test path: pure sub-device-swap segmentation).
        self._on_layer_complete = None

    def set_layer_ack_callback(self, on_layer_complete):
        """Register the per-layer migration-ack callback. See layer_ack()."""
        self._on_layer_complete = on_layer_complete

    def has_layer_ack(self):
        return self._on_layer_complete is not None

    # ------------------------------------------------------------------ capture
    def begin_capture(self):
        """Open the first trace segment. The next forward() will be recorded and auto-split."""
        assert not self._capturing, "already capturing"
        self._program = []
        self._current_tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)
        self._capturing = True

    def end_capture(self):
        """Close the final trace segment."""
        assert self._capturing, "begin_capture() was not called"
        self._end_segment()
        self._capturing = False

    def _end_segment(self):
        """Ends the open segment, recorded first (the device registers its id even when ending it raises) and no longer
        current (never ended twice, e.g. by abort_capture)."""
        tid, self._current_tid = self._current_tid, None
        if tid is not None:
            self._program.append((self._TRACE, tid))
            ttnn.end_trace_capture(self.mesh_device, tid, cq_id=self.cq_id)

    def abort_capture(self):
        """Closes the segment a failed forward left open and clears a manager it left loaded, so release(), which
        starts from the default manager, frees every segment under its owner. No-op when idle."""
        if not self._capturing:
            return
        self._capturing = False
        try:
            self._end_segment()
        finally:
            if self._manager_left_loaded(self._program):
                self.mesh_device.clear_loaded_sub_device_manager()

    def _manager_left_loaded(self, program) -> bool:
        """Whether `program`'s last manager transition, in capture order (a failed variant's included), is a load."""
        loaded = False
        for kind, payload in program:
            if kind in (self._LOAD, self._CLEAR):
                loaded = kind == self._LOAD
            elif kind == self._VARIANTS:
                for sub in payload.values():
                    loaded = self._manager_left_loaded(sub) or loaded
        return loaded

    # ----------------------------------------------------- MoE-facing hooks
    def sub_device_load(self, sd_manager_id):
        """MoE entered the overlap region. Capturing -> split + record + real load; else just load."""
        if self._capturing:
            self._split(self._LOAD, sd_manager_id)
        else:
            self.mesh_device.load_sub_device_manager(sd_manager_id)

    def sub_device_clear(self):
        """MoE left the overlap region. Capturing -> split + record + real clear; else just clear."""
        if self._capturing:
            self._split(self._CLEAR, None)
        else:
            self.mesh_device.clear_loaded_sub_device_manager()

    def layer_ack(self, *layer_ids):
        """MLA finished this layer's KV write (post zero-pad). Capturing -> split + record the ack
        boundary (NO host action during capture: the capture pass is not a real chunk, so we must not
        bump the ack counter). Eager (not capturing) -> call the callback directly (matches the
        non-trace runner). At replay the ack callback fires between the two trace segments. No-op if no
        callback is registered.

        Several ids ack together at one boundary, in order: back-to-back splits would capture an empty
        segment, which end_trace_capture does not support."""
        if self._on_layer_complete is None:
            return
        if self._capturing:
            self._split(self._ACK, layer_ids)
        else:
            # Eager (idle controller): flush this layer's KV before the ack, same as the non-trace path —
            # the migration worker reads it out-of-band from the CQ.
            ttnn.synchronize_device(self.mesh_device)
            for layer_idx in layer_ids:
                self._on_layer_complete(layer_idx)

    def capture_variants(self, variants):
        """Record each ``variants`` callable as an alternative capture of the same region; ``replay(variant=)``
        then runs exactly one of them. Idle (not capturing), only the FIRST runs: it must use every program
        the others do, since a capture cannot absorb a program-cache miss, and must emit the same host-side
        acks as one replay of any variant would.

        The variants are captured back to back but never replayed together, so each may reuse the
        addresses of the temporaries the previous one freed. Each must leave the sub-device manager as it
        found it.

        The region must be the last device work of the capture: no segment is opened after it, because
        end_trace_capture on a trace with no commands is not supported. end_capture() is the only legal
        next call."""
        names = list(variants)
        if not self._capturing:
            variants[names[0]]()
            return
        self._end_segment()
        outer, recorded = self._program, {}
        try:
            for name in names:
                self._program = recorded[name] = []
                self._current_tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)
                variants[name]()
                self._end_segment()
        except BaseException:
            # Every list back under the outer program; the failing variant's open segment stays the current one, which
            # abort_capture() ends after it (release() walks it under the manager that variant left loaded).
            outer.append((self._VARIANTS, recorded))
            self._program = outer
            raise
        self._program = outer
        self._program.append((self._VARIANTS, recorded))

    def _split(self, kind, payload):
        # Close the current segment, perform the real host action (load/clear only; ACK has no
        # capture-time action), open the next segment.
        assert self._current_tid is not None, "device work after capture_variants(): it must end the capture"
        self._end_segment()
        if kind == self._LOAD:
            self.mesh_device.load_sub_device_manager(payload)
        elif kind == self._CLEAR:
            self.mesh_device.clear_loaded_sub_device_manager()
        # kind == _ACK: no host action at capture time (the ack fires at replay, between segments).
        self._program.append((kind, payload))
        self._current_tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)

    # ------------------------------------------------------------------ replay
    def replay(self, variant=None, sync=True):
        """Run the whole segmented forward: execute each trace, load/clear between segments.

        Segments are enqueued NON-blocking on one CQ: the device runs them in enqueue order, and the
        load/clear between them are host-side registry switches (they pick which manager's trace the next
        execute_trace looks up; per-manager trace buffers persist), so they do not need the prior segment
        to have finished on device. We force a device sync in only two places:
          - BEFORE each per-layer migration ack — the migration worker reads the just-written KV over NoC,
            out-of-band from the CQ, so that segment's writes must be on-device first; and
          - ONCE after the last segment — so the chunk's KV is fully written before replay() returns. With
            ``sync=False`` that last sync is left to the caller (for back-to-back replays on the same CQ).
        ``variant`` picks which capture of each capture_variants() region runs.
        This replaces the old block-every-segment (which serialized dispatch for no reason but the ack)."""
        assert not self._capturing, "still capturing"
        assert self._program, "nothing captured"
        self._replay_steps(self._program, variant)
        if sync:
            ttnn.synchronize_device(self.mesh_device)

    def _replay_steps(self, program, variant):
        for kind, payload in program:
            if kind == self._TRACE:
                ttnn.execute_trace(self.mesh_device, payload, cq_id=self.cq_id, blocking=False)
            elif kind == self._LOAD:
                self.mesh_device.load_sub_device_manager(payload)
            elif kind == self._CLEAR:
                self.mesh_device.clear_loaded_sub_device_manager()
            elif kind == self._VARIANTS:
                assert variant in payload, f"replay(variant={variant!r}): the capture recorded {sorted(payload)}"
                self._replay_steps(payload[variant], variant)
            else:  # _ACK: per-layer migration ack (callback set => non-None here). Flush the preceding
                # segment(s) so the out-of-band migration worker sees post-write KV, THEN fire the ack.
                ttnn.synchronize_device(self.mesh_device)
                for layer_idx in payload:
                    self._on_layer_complete(layer_idx)

    # ------------------------------------------------------------------ stats / cleanup
    @property
    def num_segments(self):
        def count(program):
            return sum(
                1 if kind == self._TRACE else sum(map(count, payload.values())) if kind == self._VARIANTS else 0
                for kind, payload in program
            )

        return count(self._program)

    def trace_bytes(self):
        """Total device memory used by all captured trace segments (bytes per device)."""
        mv = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.TRACE)
        return mv.total_bytes_allocated_per_bank * mv.num_banks

    def release(self):
        """Release every captured trace. Safe to call repeatedly."""
        if self._capturing:
            raise RuntimeError("cannot release traces while capture is active")

        # Trace buffers belong to the sub-device manager that was active during their capture. Walk
        # the same manager transitions used by replay so every trace ID is resolved under its owner.
        # ACKs are replay-only side effects and must not fire during cleanup.
        manager_loaded = False

        def release_steps(program):
            nonlocal manager_loaded
            for kind, payload in program:
                if kind == self._TRACE:
                    ttnn.release_trace(self.mesh_device, payload)
                elif kind == self._LOAD:
                    self.mesh_device.load_sub_device_manager(payload)
                    manager_loaded = True
                elif kind == self._CLEAR:
                    self.mesh_device.clear_loaded_sub_device_manager()
                    manager_loaded = False
                elif kind == self._VARIANTS:
                    for sub in payload.values():
                        release_steps(sub)

        try:
            release_steps(self._program)
        finally:
            if manager_loaded:
                self.mesh_device.clear_loaded_sub_device_manager()
            self._program = []


class CapturedCall:
    """A single device call recorded as its own ttnn trace, so it can be replayed instead of
    dispatched again."""

    def __init__(self, mesh_device, cq_id=0):
        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self._tid = None

    def capture(self, fn):
        """Record `fn`'s device work as a trace instead of running it now."""
        assert self._tid is None, "already captured"
        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)
        try:
            try:
                fn()
            finally:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=self.cq_id)
        except BaseException:
            # Nothing owns `tid` once this propagates -- self._tid stays None, so release() would not
            # reach it and the trace would sit on the device until teardown.
            ttnn.release_trace(self.mesh_device, tid)
            raise
        self._tid = tid

    def replay(self):
        assert self._tid is not None, "nothing captured"
        ttnn.execute_trace(self.mesh_device, self._tid, cq_id=self.cq_id, blocking=False)

    def release(self):
        """Release the captured trace. Safe to call repeatedly."""
        if self._tid is not None:
            ttnn.release_trace(self.mesh_device, self._tid)
            self._tid = None
