# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced decode of the one-user-per-chip layout (Qwen38FlashNextModel.decode_slots on a captured trace).

A decode step is the same ops on fixed tensors (Qwen38FlashNextModel.decode_slots_device) for a given QSA width
(slot_attention.decode_width: the block columns the indexer scores, a power of two that grows with the longest
context). One trace is captured per width, all of them at once (capture_all: at startup through warm_up, or on the
first step), and replayed for every later step at that width; before a replay the step's inputs (the packed per-chip
inputs and the PLE n-gram embeddings, Qwen38FlashNextModel.decode_inputs) are written from the host into the trace's
input tensors, and the trace unpacks them on device. With the model's device_token_feedback the token ids are not in
those inputs but in one tensor shared by every width's trace (token_ids, slots.DecodeTokenIds, allocated before the
widths' inputs), which the host writes only when a step's ids differ from the ones it holds. Everything a step reads or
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

import statistics
import time
from collections import deque

import torch
from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.tt.device_memory import dram_line
from models.demos.qwen38_flash_next.tt.run_config import trace_region_size
from models.demos.qwen38_flash_next.tt.slots import (
    DECODE_CQ,
    READ_CQ,
    DecodeTokenIds,
    SlotDecodeInputs,
    has_command_queue,
)

# Device memory reserved for the captured traces when the mesh opens: the traces of every QSA width (capture_all checks
# the room left before each capture; the bytes of each trace are in SlotDecodeTrace.trace_bytes). The size and why it
# is what it is: run_config.DEFAULT_TRACE_REGION_SIZE (QWEN38_TRACE_REGION_SIZE overrides it).
TRACE_REGION_SIZE = trace_region_size()
# Replayed steps whose host phases SlotDecodeTrace.step_times keeps.
STEP_TIMES_KEPT = 4096


def trace_region_bytes(mesh):
    """The trace region the mesh was opened with, per chip (its size over the DRAM banks)."""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    return v.num_banks * v.total_bytes_per_bank


def trace_region_usage(mesh):
    """(bytes allocated, largest free block) of the mesh's trace region, per chip (over its DRAM banks)."""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    return v.num_banks * v.total_bytes_allocated_per_bank, v.num_banks * v.largest_contiguous_bytes_free_per_bank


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
        self.traces = {}  # QSA width -> (trace id, SlotDecodeInputs, device outputs of decode_slots_device)
        self._prepared_capture_inputs = {}  # Allocated before prefill trace capture
        self.captured = []  # widths in capture order (a later capture of a width means it was released before)
        self.releases = 0  # times live traces were released (release: teardown only)
        self.replays = {}  # QSA width -> replayed steps
        self.trace_bytes = {}  # QSA width -> bytes its trace takes in the trace region, per chip
        self._ahead = None  # _key of the position inputs written ahead for the next step (_write_ahead)
        self.ahead_hits = 0  # steps whose position inputs were written ahead
        self.step_times = deque(maxlen=STEP_TIMES_KEPT)  # the last replayed steps' host phases in ms (split_summary)
        # The token ids every width's trace embeds (with the model's device_token_feedback; else unused), allocated by
        # _capture before the widths' inputs and freed by release.
        self.token_ids = DecodeTokenIds()
        model.decode_trace = self  # the model refuses a program variant that never ran while traces exist
        # The greedy id read on READ_CQ (model.plain_read_cq): not behind the write-ahead on DECODE_CQ (decode).
        use_read_cq = getattr(model, "plain_read_cq", False) and getattr(model, "device_token_feedback", False)
        self.read_cq = READ_CQ if use_read_cq and has_command_queue(model.mesh, READ_CQ) else None
        self._replayed = None  # the last replay's event (decode_outputs)

    def decode(self, tokens, active, greedy=False):
        """As Qwen38FlashNextModel.decode_slots, on the trace of the step's QSA width (every width is captured on the
        first step unless warm_up captured them). greedy: return the greedy token ids [rows, cols] (picked on device,
        the logits stay there) instead of the logits. Adds the read-back to the step's step_times entry."""
        outputs = self.decode_outputs(tokens, active)
        model, times = self.model, self.step_times[-1]
        t0 = time.perf_counter()
        if greedy:
            if self.read_cq is not None and self._replayed is not None:
                # The replay is done (decode_outputs waited for its event); on READ_CQ the read does not wait for the
                # next step's position inputs written ahead on DECODE_CQ (different buffers: the ids are the replay's
                # output, which only the next replay rewrites, enqueued after this blocking read returns).
                ttnn.wait_for_event(self.read_cq, self._replayed)
                out = outputs.greedy(cq_id=self.read_cq)
            else:
                out = outputs.greedy()  # the ids merged on device, or 2 values per user and chip merged on the host
            t1 = t2 = time.perf_counter()
        else:
            host = model.decode_logits_read(outputs.tensors[3])  # the step's ROW_MAJOR logits
            t1 = time.perf_counter()
            out = model._logits_compose(host)
            t2 = time.perf_counter()
        times["read_back_ms"] = 1e3 * (t1 - t0)  # the logits (or the greedy ids / candidates) device -> host
        times["logits_host_ms"] = 1e3 * (t2 - t1)  # composing the chips' logits on the host (0 for greedy)
        times["step_ms"] += 1e3 * (t2 - t0)
        return out

    def decode_outputs(self, tokens, active):
        """As Qwen38FlashNextModel.decode_slots_outputs, on the trace: the replay's outputs (owned by the trace), to
        read before the next replay. Returns once the replay has run.

        The inputs that depend only on the positions and on which users take the step (decode_position_inputs) were
        written for this step while the device ran the previous one (_write_ahead), assuming the same users take it;
        when that does not hold (a user joined, left or paused, a prefill moved positions, the QSA width changed)
        they are written now. Only the token ids and the n-gram embeddings wait for the tokens; with the model's
        device_token_feedback the ids go to the tensor every width shares (token_ids), and only when they differ from
        the ids it holds. The replay then writes its greedy ids there (device token feedback); the returned outputs'
        greedy() records them, so a next step whose tokens are those ids writes none."""
        from models.demos.qwen38_flash_next.tt.model import DecodeStepOutputs

        model = self.model
        # A replay runs no Python, so the plain step's settled-slot asserts cannot fire in it: settle here (eager, its
        # programs compiled by prepare_gdn_scan, nothing when settled) in case a verify step left a pending sel
        # (review2 finding 3: a caller mixing SlotVerifyTrace and this trace, or a speculative run that raised).
        model.settle_gdn_slots()
        t0 = time.perf_counter()
        active = torch.as_tensor(active, dtype=torch.bool).reshape(model.rows, model.cols)
        assert not (active & ~model.slots.live).any(), "decode of a slot without a user"
        width = model.decode_width(active)
        if width not in self.traces:
            self.capture_all()
        trace_id, inputs, outputs = self.traces[width]
        writes = self._writes()
        ids_writes = self.token_ids.writes
        hit = self._ahead is not None and self._ahead == self._key(width, model.slots.position, active)
        self._ahead = None
        if not hit:
            model.decode_position_inputs(active, inputs=inputs, width=width)
        t1 = time.perf_counter()
        model.decode_token_inputs(tokens, active, inputs)
        t2 = time.perf_counter()
        ids_written = self.token_ids.writes - ids_writes
        # The replay writes the ids (device token feedback): unknown until its outputs' greedy() reads them.
        stamp = self.token_ids.replayed() if model.device_token_feedback else None
        ttnn.execute_trace(model.mesh, trace_id, cq_id=DECODE_CQ, blocking=False)
        t3 = time.perf_counter()
        replayed = ttnn.record_event(model.mesh, DECODE_CQ)  # completes when the replay has (step_times; decode's read)
        self._replayed = replayed
        before_ahead = self._writes()
        # While the device runs this step: the next step's position inputs, written after this replay on DECODE_CQ
        # (a buffer write waits for the queue's programs enqueued before it), so this replay still reads this step's.
        # Only an optimization: a failure must not cut this step short (its replay is running), so the next step
        # writes again.
        try:
            self._write_ahead(active)
        except Exception as err:  # noqa: BLE001 - logged; the next step writes its position inputs on the critical path
            self._ahead = None
            logger.warning(f"writing the next decode step's position inputs ahead failed: {err!r}")
        t4 = time.perf_counter()
        after_ahead = self._writes()
        ttnn.event_synchronize(replayed)
        t5 = time.perf_counter()
        model.slots.position[active] += 1
        self.replays[width] = self.replays.get(width, 0) + 1
        self.ahead_hits += hit
        self.step_times.append(
            {
                "ahead_hit": hit,
                "ids_written": ids_written,  # token ids written from the host (0: the device's ids were the step's)
                "writes": before_ahead - writes,  # host-to-device writes before the replay (critical path)
                "ahead_writes": after_ahead - before_ahead,
                "position_inputs_ms": 1e3 * (t1 - t0),
                "token_inputs_ms": 1e3 * (t2 - t1),
                "launch_ms": 1e3 * (t3 - t2),
                "write_ahead_ms": 1e3 * (t4 - t3),
                # Launch to the replay's end as the host sees it (event): an upper bound of the device replay, with
                # the dispatch latency; wait_replay: the part the host still waits for after the write-ahead.
                "replay_ms": 1e3 * (t5 - t3),
                "wait_replay_ms": 1e3 * (t5 - t4),
                # Up to the replay's end; decode adds its read-back (read_back_ms, logits_host_ms). A caller of
                # decode_outputs reads the outputs itself, and its steps have no read-back phases.
                "step_ms": 1e3 * (t5 - t0),
            }
        )
        return DecodeStepOutputs(model, outputs, owned=False, token_ids=self.token_ids, stamp=stamp)

    def _writes(self):
        """Host-to-device writes made so far into the traces' inputs (SlotDecodeInputs.writes) and their shared token
        ids (token_ids)."""
        return sum(inputs.writes for _, inputs, _ in self.traces.values()) + self.token_ids.writes

    def _key(self, width, positions, active):
        """Everything the position inputs of a step depend on (Qwen38FlashNextModel.decode_fields): its QSA width, the
        positions of the users that take it, which users those are, and the indexer's RoPE offset (which tests
        change); the rest is fixed for the model (IndexerConfig is frozen, the RoPE table is built once). The positions
        of the others and who the users are do not enter the inputs: a prefill into an idle slot, or a slot given to a
        new user at the same position, keeps the inputs written ahead (test_decode_ahead)."""
        indexer = self.model._indexer()
        offset = indexer._rope_offset if indexer is not None else 0
        taking = torch.where(active, positions, torch.zeros_like(positions))
        return (width, offset, tuple(taking.flatten().tolist()), tuple(active.flatten().tolist()))

    def _write_ahead(self, active):
        """Write the position inputs of the next step, assuming the same users take it, into its width's trace inputs
        (nothing when that width has no trace or a user would reach max_seq_len)."""
        model = self.model
        positions = model.slots.position + active.long()
        if active.any() and int(positions[active].max()) >= model.args.max_seq_len:
            return
        width = model.decode_width(active, positions)
        if width not in self.traces:
            return
        model.decode_position_inputs(active, inputs=self.traces[width][1], width=width, positions=positions)
        self._ahead = self._key(width, positions, active)

    def split_summary(self, last=None):
        """Medians of the host phases of the last `last` replayed steps (default every kept one, step_times), the
        share of them whose position inputs were written ahead and the share whose token ids the host wrote: {"steps",
        "ahead_hit_rate", "ids_write_rate", <phase>_ms: median over the steps that have the phase (the read-back ones
        only steps decode read), "writes" / "ahead_writes": median host-to-device writes per step before the replay /
        written ahead}."""
        steps = list(self.step_times)[-last:] if last else list(self.step_times)
        if not steps:
            return {"steps": 0}
        out = {"steps": len(steps), "ahead_hit_rate": sum(s["ahead_hit"] for s in steps) / len(steps)}
        out["ids_write_rate"] = sum(s.get("ids_written", 0) for s in steps) / len(steps)
        keys = dict.fromkeys(k for s in steps for k in s)  # in first-seen order
        for k in keys:
            if k.endswith("_ms") or k in ("writes", "ahead_writes"):
                out[k] = statistics.median(s[k] for s in steps if k in s)
        return out

    def warm_up(self):
        """Capture the traces of every QSA width now (capture_all) rather than on the first step."""
        return self.capture_all()

    def prepare_capture_inputs(self):
        """Allocate persistent decode inputs before prefill trace capture."""
        model = self.model
        widths = [w for w in model.decode_widths() if w not in self.traces and w not in self._prepared_capture_inputs]

        if not widths:
            return {"widths": []}

        if self.traces:
            raise RuntimeError("Cannot allocate new decode inputs while decode traces are alive")

        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        allocated = {}

        try:
            if model.device_token_feedback:
                model.feed_token_ids(tokens, self.token_ids, idle)

            for w in widths:
                inp = SlotDecodeInputs(token_ids=self.token_ids)
                allocated[w] = inp
                model.decode_inputs(tokens, idle, inputs=inp, width=w)
        except BaseException:
            for inp in allocated.values():
                inp.free()
            raise

        self._prepared_capture_inputs.update(allocated)
        return {"widths": widths}

    def capture_all(self):
        """Capture the trace of every QSA width a decode can take (Qwen38FlashNextModel.decode_widths) that is not
        captured yet. -> {"widths": captured now, "seconds", "trace_bytes": {width: bytes per chip}}"""
        widths = [w for w in self.model.decode_widths() if w not in self.traces]
        return self._capture(*widths)

    def warm_up_programs(self):
        """Compile every decode width without capturing a trace.

        This must run before prefill trace capture. All device
        inputs are temporary and model state is restored afterward.
        """
        model = self.model
        widths = list(model.decode_widths())
        keys = model.ensure_warm({("decode", w) for w in widths})

        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        inputs = {w: SlotDecodeInputs(token_ids=self.token_ids) for w in widths}

        try:
            if model.device_token_feedback:
                model.feed_token_ids(tokens, self.token_ids, idle)

            saved = self._save_state()
            try:
                for w in widths:
                    model.decode_inputs(tokens, idle, inputs=inputs[w], width=w)

                for w in widths:
                    warm = None
                    try:
                        warm = model.decode_slots_device(inputs[w])
                        model.warm_sampling_candidates(warm[0], warm[3])
                        ttnn.synchronize_device(model.mesh)
                    finally:
                        if warm is not None:
                            for tensor in warm:
                                ttnn.deallocate(tensor)
            finally:
                self._restore_state(saved)
        finally:
            for inp in inputs.values():
                inp.free()

        self.token_ids.invalidate()
        model._mark_warm(keys)
        return {"widths": widths}

    def _capture(self, *widths):
        """Capture these widths: allocate the inputs of all of them, compile all of them, then capture each, so that
        no program compiles while a trace exists and no trace's inputs come after (inside) another trace's
        temporaries. Shared token IDs are allocated before capture.
        On failure, newly allocated inputs and captured traces are released.
        Previously prepared inputs remain owned by the controller until
        startup cleanup releases the prefill cache and those inputs.
        """
        model = self.model
        if not widths:
            return {"widths": [], "seconds": 0.0, "trace_bytes": {}}
        t0 = time.perf_counter()
        self._ahead = None
        # Fails (before anything runs) when a width is new while traces exist: its programs would compile among them.
        previously_warm = set(model._warm_shapes)
        keys = model.ensure_warm({("decode", w) for w in widths})
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        prepared_widths = set(widths) & set(self._prepared_capture_inputs)
        inputs = {
            w: (
                self._prepared_capture_inputs.pop(w)
                if w in prepared_widths
                else SlotDecodeInputs(token_ids=self.token_ids)
            )
            for w in widths
        }
        done = []  # widths this call captured
        try:
            if model.device_token_feedback:
                model.feed_token_ids(tokens, self.token_ids, idle)  # allocated before the widths' inputs
            saved = self._save_state()
            try:
                for w in widths:
                    if w not in prepared_widths:
                        # Legacy capture: allocate and initialize inputs here.
                        # Prepared inputs already have their device buffers.
                        model.decode_inputs(tokens, idle, inputs=inputs[w], width=w)
                for w in widths:
                    if ("decode", w) in previously_warm:
                        continue
                    warm = model.decode_slots_device(inputs[w])  # compiles every program of the step
                    # and the on-demand candidates' (run outside the trace)
                    model.warm_sampling_candidates(warm[0], warm[3], *warm[4:])  # (+ the device draw's)
                    ttnn.synchronize_device(model.mesh)
                    for t in warm:
                        ttnn.deallocate(t)
            finally:
                self._restore_state(saved)
            model._mark_warm(keys)  # every width's step has run (compiled) untraced
            compiled = time.perf_counter()
            for w in widths:
                self._check_room(w)
                self._capture_one(w, inputs[w])
                done.append(w)
        except BaseException:
            # Prepared inputs predate the prefill trace. Keep their
            # ownership until startup cleanup releases that trace.
            self._prepared_capture_inputs.update({w: inputs.pop(w) for w in prepared_widths})
            self._roll_back(done, inputs)
            raise
        # The captures ran the step, which with device_token_feedback writes the ids too: what the tensor holds is no
        # longer known, so the first replayed step writes its ids.
        self.token_ids.invalidate()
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
        trace_id = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
        outputs = None
        try:
            try:
                outputs = model.decode_slots_device(inputs)
            finally:
                ttnn.end_trace_capture(model.mesh, trace_id, cq_id=DECODE_CQ)
        except BaseException as err:
            self._release_quietly(trace_id, f"the failed capture of QSA width {width}")
            if outputs is not None:  # the step ran but its trace did not end
                for t in outputs:
                    ttnn.deallocate(t)
            used, free = self._trace_region()
            raise RuntimeError(
                f"decode trace capture of QSA width {width} failed ({used} bytes of the trace region used, {free} "
                f"free; widths captured so far take {self.trace_bytes}). If the trace region is too small, open the "
                f"mesh with a larger trace_region_size (QWEN38_TRACE_REGION_SIZE, now {TRACE_REGION_SIZE})"
            ) from err
        self.trace_bytes[width] = self._trace_region()[0] - before
        self.traces[width] = (trace_id, inputs, outputs)
        self.captured.append(width)

    def _roll_back(self, done, inputs):
        """Undo a failed _capture: release the traces it captured (widths `done`), free their outputs, and free every
        input it allocated. Teardown errors are logged so the original error is the one raised."""
        for w in done:
            trace_id, _, outputs = self.traces.pop(w)
            self.trace_bytes.pop(w, None)
            self.captured.remove(w)
            self._release_quietly(trace_id, f"the decode trace of QSA width {w}")
            try:
                for t in outputs:
                    ttnn.deallocate(t)
            except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
                logger.error(f"rolling back the decode trace of QSA width {w}: freeing its outputs failed: {err!r}")
        for w, inp in inputs.items():
            try:
                inp.free()
            except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
                logger.error(f"rolling back the decode traces: freeing the inputs of QSA width {w} failed: {err!r}")
        if not self.traces and not self._prepared_capture_inputs:
            # No captured or prepared inputs reference the shared token IDs.
            try:
                self.token_ids.free()
            except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
                logger.error(f"rolling back the decode traces: freeing the shared token ids failed: {err!r}")
        else:
            self.token_ids.invalidate()

    def _release_quietly(self, trace_id, what):
        try:
            ttnn.release_trace(self.model.mesh, trace_id)
        except Exception as err:  # noqa: BLE001 - logged; the capture error propagates
            logger.error(f"rolling back {what}: release_trace failed: {err!r}")

    def _trace_region(self):
        """(bytes allocated, largest free block) of the trace region, per chip (over its DRAM banks)."""
        return trace_region_usage(self.model.mesh)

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
        self._ahead = None
        if self.traces:
            self.releases += 1
        for trace_id, inputs, outputs in self.traces.values():
            ttnn.release_trace(self.model.mesh, trace_id)
            inputs.free()
            for t in outputs:
                ttnn.deallocate(t)
        self.traces = {}
        for inp in self._prepared_capture_inputs.values():
            inp.free()
        self._prepared_capture_inputs.clear()
        self.token_ids.free()
