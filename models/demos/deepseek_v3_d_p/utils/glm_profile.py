# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in evidence collection. Standard library only; never opens or recovers hardware.

RT callback timestamps are device cycles, NOT host times. Mapping and alignment are
separate inputs. Missing/ambiguous evidence must not turn into a passing gate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_realtime_records(path):
    """Expand native source dictionaries outside timed replay; accept legacy raw rows."""
    sources = {}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("kind") == "kernel_sources":
                key = row["source_id"]
                paths = row["kernel_sources"]
                if (not isinstance(key, int) or key != len(sources) or key >= 65536 or
                        not isinstance(paths, list) or not all(isinstance(p, str) for p in paths)):
                    raise ValueError("invalid or duplicate native kernel source definition")
                sources[key] = paths
                continue
            if "kernel_source_id" in row:
                key = row.pop("kernel_source_id")
                if key not in sources or "kernel_sources" in row:
                    raise ValueError("missing or conflicting native kernel source definition")
                row["kernel_sources"] = sources[key]
            if "runtime_id" not in row or "kernel_sources" not in row:
                raise ValueError("invalid real-time record")
            yield row


class NativeRealtimeCapture:
    """Native callback sink with no Python/GIL work on the record path.

    One MiB encoded buffer, 16 MiB source dictionary and bounded record formatter; backend ring
    losses, local bound violations and every chip/count remain hard failures.
    Direct callback I/O may still overrun the backend, so zero loss and matched
    instrumentation overhead must be measured on each accepted workload.
    """

    def __init__(self, path, chip_ids):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.chip_ids = set(chip_ids)
        if not self.chip_ids or len(self.chip_ids) != len(chip_ids):
            raise ValueError("unique physical chip IDs required")
        self.native = None
        self.closed = False

    def register(self):
        import ttnn
        if self.native is not None or self.closed:
            raise RuntimeError("collector already registered or closed")
        if not ttnn.device.IsProgramRealtimeProfilerActive():
            raise RuntimeError("real-time profiler inactive")
        self.native = ttnn._ttnn.profiler.GlmRealtimeSink(str(self.path), sorted(self.chip_ids))
        return self

    def finish(self, expected_counts, *, timeout_s=10.0):
        if self.closed or self.native is None:
            raise RuntimeError("native collector is not active")
        quality = self.native.finish({} if expected_counts is None else dict(expected_counts), timeout_s)
        self.closed = True
        quality.update(all_chip_coverage=set(quality["written"]) == self.chip_ids,
                       exact_counts=expected_counts is not None and dict(quality["written"]) == dict(expected_counts),
                       alignment="UNRESOLVED: callback has no host fit or fit error")
        write_json(self.path.with_suffix(".quality.json"), quality)
        return quality


class RealtimeCapture:
    """Bounded, asynchronous JSONL sink. Copies borrowed records before returning.

    Finish requires independently established counts per chip; silence alone does
    not establish completion. Register before dispatch, finish after device sync.
    All failures preserve raw records and a failed quality report.
    """

    def __init__(self, path, chip_ids, *, max_records=16384):
        if max_records <= 0 or not chip_ids or len(set(chip_ids)) != len(chip_ids):
            raise ValueError("positive bound and unique physical chip IDs required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.chip_ids = set(chip_ids)
        self.pending = queue.Queue(maxsize=max_records)
        self.lock = threading.Lock()
        self.received = Counter()
        self.written = Counter()
        self.dropped = 0
        self.local_dropped = 0
        self.invalid_records = 0
        self.errors = []
        self.handle = None
        self.api = None
        self.closed = False
        self.worker = threading.Thread(target=self._write, daemon=True)
        self.worker.start()

    def callback(self, batch):
        with self.lock:
            self.dropped += int(batch.dropped)
        try:
            for record in batch.records:
                row = {
                    "runtime_id": int(record.runtime_id),
                    "chip_id": int(record.chip_id),
                    "start_cycles": int(record.start_timestamp),
                    "end_cycles": int(record.end_timestamp),
                    "frequency_cycles_per_ns": float(record.frequency),
                    "kernel_sources": sorted(str(s) for s in record.kernel_sources),
                    "callback_monotonic_ns": time.monotonic_ns(),
                    "host_alignment": None,
                }
                with self.lock:
                    self.received[row["chip_id"]] += 1
                    if (row["end_cycles"] <= row["start_cycles"] or
                            not math.isfinite(row["frequency_cycles_per_ns"]) or
                            row["frequency_cycles_per_ns"] <= 0 or not row["kernel_sources"]):
                        self.invalid_records += 1
                try:
                    self.pending.put_nowait(row)
                except queue.Full:
                    with self.lock:
                        self.local_dropped += 1
        except Exception as exc:
            with self.lock:
                self.errors.append(f"callback: {exc!r}")

    def _write(self):
        stream = None
        try:
            stream = self.path.open("x")
        except Exception as exc:
            self.errors.append(f"open: {exc!r}")
        while True:
            row = self.pending.get()
            try:
                if row is None:
                    break
                if stream is not None:
                    try:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        self.written[row["chip_id"]] += 1
                    except Exception as exc:
                        self.errors.append(f"write: {exc!r}")
                        try:
                            stream.close()
                        except Exception:
                            pass
                        stream = None
            finally:
                self.pending.task_done()
        if stream is not None:
            try:
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
            except Exception as exc:
                self.errors.append(f"flush: {exc!r}")

    def register(self, api=None):
        if self.handle is not None or self.closed:
            raise RuntimeError("collector already registered or closed")
        if api is None:
            import ttnn
            api = ttnn.device
        self.api = api
        # This checks only at least one chip. finish() checks the full chip set.
        if not api.IsProgramRealtimeProfilerActive():
            self.finish(None)
            raise RuntimeError("real-time profiler inactive")
        try:
            self.handle = api.RegisterProgramRealtimeProfilerCallback(self.callback)
        except Exception:
            self.finish(None)
            raise
        return self

    def finish(self, expected_counts, *, timeout_s=10.0):
        if self.closed:
            raise RuntimeError("collector already closed")
        expected = None if expected_counts is None else dict(expected_counts)
        if expected is not None and (set(expected) != self.chip_ids or any(n <= 0 for n in expected.values())):
            self.errors.append("expected counts must be positive for every physical chip")
        deadline = time.monotonic() + timeout_s
        while expected is not None and time.monotonic() < deadline:
            with self.lock:
                done = all(self.received[c] >= n for c, n in expected.items())
            if done or self.errors or self.dropped or self.local_dropped:
                break
            time.sleep(0.01)
        if self.handle is not None:
            self.api.UnregisterProgramRealtimeProfilerCallback(self.handle)
            self.handle = None
        self.pending.put(None)
        self.pending.join()
        self.worker.join()
        self.closed = True
        quality = {
            "backend_dropped": self.dropped, "local_dropped": self.local_dropped,
            "invalid_records": self.invalid_records,
            "received": dict(self.received), "written": dict(self.written),
            "expected": expected, "errors": self.errors,
            "all_chip_coverage": set(self.written) == self.chip_ids,
            "exact_counts": expected is not None and dict(self.written) == expected,
            "alignment": "UNRESOLVED: callback has no host fit or fit error",
        }
        quality["status"] = "PASS" if (
            not self.errors and not self.dropped and not self.local_dropped and not self.invalid_records
            and quality["all_chip_coverage"] and quality["exact_counts"]
        ) else "FAIL"
        write_json(self.path.with_suffix(".quality.json"), quality)
        return quality


def calibrate_mesh_clock(mesh_device, phase):
    """Three independent all-chip handshakes, outside measured replay windows.

    These supply bracketing data, not a DVFS guarantee. Alignment still needs a
    checked drift bound; host wall duration never enters the calibration fit.
    """
    if mesh_device is None or os.getenv("GLM_PROFILE_AUDIT") != "1":
        return
    import ttnn
    import uuid
    expected = Counter({int(chip): 1 for chip in mesh_device.get_device_ids()})
    receipt = dict(phase=phase, status="FAIL", rounds=[], drift_bound_ns=None)
    path = Path(os.environ["GLM_PROFILE_OUT"]) / ("clock-sampling-" + uuid.uuid4().hex + ".json")
    try:
        drain_audit()
        for index in range(3):
            before = time.monotonic_ns()
            ttnn._ttnn.profiler.glm_profile_clock_sample(mesh_device)
            after = time.monotonic_ns()
            anchors = [row for row in drain_audit() if row["kind"] == "clock"
                       and row["source"] == "forced_finish_handshake"]
            counts = Counter(row["chip_id"] for row in anchors)
            receipt["rounds"].append(dict(index=index, request_before_ns=before,
                request_after_ns=after, received=dict(counts), expected=dict(expected)))
            if not expected or counts != expected:
                raise ValueError(f"clock sample missing/duplicate chips: {dict(counts)} vs {dict(expected)}")
        receipt["status"] = "PASS"
    except Exception as exc:
        receipt["error"] = repr(exc)
        raise
    finally:
        write_json(path, receipt)


class HostLedger:
    def __init__(self, path, *, mesh_device=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x")
        self.mesh_device = mesh_device
        self.clock_started = False
        self.replay_failed = False

    def event(self, kind, **metadata):
        self.stream.write(json.dumps({"kind": kind, "monotonic_ns": time.monotonic_ns(), **metadata}) + "\n")
        self.stream.flush()

    def replay(self, submit, sync, **identity):
        # Metadata writes and telemetry sampling must happen outside this window.
        if not self.clock_started:
            calibrate_mesh_clock(self.mesh_device, "before:" + str(self.path))
            self.clock_started = True
        import uuid
        window = "timed_replay:" + uuid.uuid4().hex
        try:
            with profile_context(-1, window):
                start = time.monotonic_ns()
                submit()
                submitted = time.monotonic_ns()
                sync_entry = time.monotonic_ns()
                sync()
                end = time.monotonic_ns()
        except BaseException:
            self.replay_failed = True
            raise
        drain_audit()
        row = dict(kind="replay_wall", submit_start_ns=start, submit_end_ns=submitted,
                   sync_entry_ns=sync_entry, sync_return_ns=end, wall_ns=end-start, window=window, **identity)
        self.stream.write(json.dumps(row) + "\n")
        self.stream.flush()
        return row

    def close(self):
        if self.stream.closed:
            return
        try:
            if self.clock_started and not self.replay_failed and sys.exc_info()[0] is None:
                calibrate_mesh_clock(self.mesh_device, "after:" + str(self.path))
        finally:
            self.stream.close()


class Telemetry:
    """Snapshots retain actual query intervals; never interpolate per-op clocks."""
    def __init__(self, directory, *, interval_s=2.0, timeout_s=15.0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.interval_s, self.timeout_s = interval_s, timeout_s
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        with (self.directory / "samples.jsonl").open("x") as log:
            seq = 0
            while not self.stop.is_set():
                start = time.monotonic_ns()
                try:
                    result = subprocess.run(["tt-smi", "-s", "--snapshot_no_tty"],
                                            capture_output=True, timeout=self.timeout_s)
                    raw = result.stdout + result.stderr
                    status = result.returncode
                except subprocess.TimeoutExpired as exc:
                    raw = (exc.stdout or b"") + (exc.stderr or b"")
                    status = "TIMEOUT"
                except OSError as exc:
                    raw, status = str(exc).encode(), "ERROR"
                end = time.monotonic_ns()
                name = f"{seq:06d}.txt"
                (self.directory / name).write_bytes(raw)
                log.write(json.dumps(dict(start_ns=start, end_ns=end, status=status, raw=name)) + "\n")
                log.flush()
                seq += 1
                self.stop.wait(max(0, self.interval_s - (end-start)/1e9))

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()


def normalize(records, capture, replay_id):
    """Join stable IDs and exact kernels, never completion order across streams.

    capture rows must come from an audited capture export and contain chip_id,
    runtime_id, op_id, layer, trace_id, segment, sub_device, stream_order, kernels.
    The pin truncates runtime IDs to 16 bits. Any collision is fatal; partition
    such a capture into independently identified windows before calling this.
    """
    fields = ("op_id", "layer", "trace_id", "segment", "sub_device", "stream_order")
    mapping = {}
    for row in capture:
        key = (row["chip_id"], row["runtime_id"])
        if key in mapping or any(row.get(k) is None for k in fields):
            raise ValueError(f"ambiguous/incomplete capture identity: {key}")
        mapping[key] = row
    seen, out = set(), []
    for row in records:
        key = (row["chip_id"], row["runtime_id"])
        if key not in mapping or key in seen:
            raise ValueError(f"unmatched/duplicate replay identity: {key}")
        ref = mapping[key]
        if sorted(row["kernel_sources"]) != sorted(ref["kernel_sources"]):
            raise ValueError(f"kernel identity mismatch: {key}")
        if row["end_cycles"] <= row["start_cycles"]:
            raise ValueError(f"invalid device interval: {key}")
        seen.add(key)
        out.append({**row, **{k: ref[k] for k in fields}, "replay_id": replay_id})
    if seen != set(mapping):
        raise ValueError(f"missing replay records: {len(set(mapping)-seen)}")
    streams = defaultdict(list)
    for row in out:
        streams[(row["chip_id"], row["segment"], row["sub_device"])].append(row)
    for stream in streams.values():
        order = [r["stream_order"] for r in sorted(stream, key=lambda r: r["start_cycles"])]
        if len(set(order)) != len(order) or order != sorted(order):
            raise ValueError("capture/replay order mismatch within sub-device stream")
    return out


def interval_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not all(math.isfinite(x) for x in (start, end)) or end < start:
            raise ValueError("invalid interval")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def occupancy(intervals):
    intervals = list(intervals)
    union = interval_union(intervals)
    if not union:
        raise ValueError("empty interval set")
    busy = sum(b-a for a, b in union)
    return dict(union=union, occupancy=busy, span=union[-1][1]-union[0][0],
                overlap=sum(b-a for a, b in intervals)-busy,
                gaps=[[a[1], b[0]] for a, b in zip(union, union[1:])])


def glm_flat_activation_code(name):
    """The native flat-expert ABI takes code 0 for GLM's SiLU, not its name."""
    if name != "silu":
        raise ValueError(f"recorded GLM probe only supports SiLU, got {name!r}")
    return 0


def gate_a(wall_ns, device_span_ns=None, exposed_host_ns=None, uncertainty_ns=None, *, evidence=None):
    if wall_ns <= 0:
        raise ValueError("positive wall time required")
    if any(v is None for v in (device_span_ns, exposed_host_ns, uncertainty_ns)) or not evidence:
        return dict(status="UNRESOLVED", reason="independent alignment/host boundaries unavailable")
    if min(device_span_ns, exposed_host_ns, uncertainty_ns) < 0:
        raise ValueError("negative duration/uncertainty")
    residual = wall_ns-device_span_ns-exposed_host_ns
    # Conservatively pass only if the entire uncertainty interval is within 10%.
    status = "PASS" if abs(residual)+uncertainty_ns <= .1*wall_ns else (
        "FAIL" if abs(residual)-uncertainty_ns > .1*wall_ns else "UNRESOLVED")
    return dict(status=status, residual_ns=residual, residual_fraction=residual/wall_ns,
                uncertainty_ns=uncertainty_ns, evidence=evidence)


MATCH_FIELDS = ("node", "commit", "prefix", "capacity", "kv_dtype", "chunk", "layers", "ack", "grid", "input_hash")


def gate_b(baseline, profiled):
    if any(k not in baseline or k not in profiled or baseline[k] != profiled[k] for k in MATCH_FIELDS):
        return dict(status="UNRESOLVED", reason="unmatched or incomplete experiment identity")
    if baseline["median_ns"] <= 0 or profiled["median_ns"] <= 0:
        raise ValueError("positive medians required")
    overhead = profiled["median_ns"] / baseline["median_ns"] - 1
    return dict(status="PASS" if abs(overhead) <= .05 else "FAIL", overhead_fraction=overhead)


def fit_clock(samples, *, independent_source):
    """Independent host/device handshake brackets, not replay wall duration.

    Residual + bracket is an observed error envelope, not a DVFS guarantee.
    Callers must bound drift and reject extrapolation outside the sample window.
    """
    if not independent_source or len(samples) < 3:
        raise ValueError("at least three independent calibration samples required")
    xs, ys, brackets = [], [], []
    for row in samples:
        lo, hi = row["host_before_ns"], row["host_after_ns"]
        if hi < lo:
            raise ValueError("reversed clock bracket")
        xs.append(row["device_cycles"])
        ys.append(lo+(hi-lo)/2)
        brackets.append((hi-lo)/2)
    xm, ym = sum(xs)/len(xs), sum(ys)/len(ys)
    denominator = sum((x-xm)**2 for x in xs)
    if denominator <= 0:
        raise ValueError("degenerate clock fit")
    scale = sum((x-xm)*(y-ym) for x, y in zip(xs, ys))/denominator
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid clock scale")
    residual = max(abs(ym+(x-xm)*scale-y) for x, y in zip(xs, ys))
    return dict(device_anchor_cycles=xm, host_anchor_ns=ym, ns_per_cycle=scale,
                max_residual_ns=residual, max_bracket_ns=max(brackets),
                observed_error_ns=residual+max(brackets), cycle_range=[min(xs), max(xs)],
                source=independent_source, drift_bound_ns=None)


def align_interval(start, end, fit):
    if fit.get("drift_bound_ns") is None:
        raise ValueError("clock drift not bounded; alignment unresolved")
    if start < fit["cycle_range"][0] or end > fit["cycle_range"][1] or end <= start:
        raise ValueError("invalid interval or clock extrapolation")
    anchor, host, scale = fit["device_anchor_cycles"], fit["host_anchor_ns"], fit["ns_per_cycle"]
    return dict(start_ns=host+(start-anchor)*scale, end_ns=host+(end-anchor)*scale,
                endpoint_error_ns=fit["observed_error_ns"]+fit["drift_bound_ns"])


def gate_c(class_counts, samples, whole_ns, *, matched_identity, uncertainty_ns=0):
    if not matched_identity or set(samples) != set(class_counts):
        return dict(status="UNRESOLVED", missing_classes=sorted(set(class_counts)-set(samples)),
                    reason="missing class samples or unmatched workload/ack policy")
    if whole_ns <= 0 or uncertainty_ns < 0 or any(v < 0 for v in samples.values()):
        raise ValueError("invalid projection inputs")
    projected = sum(class_counts[c]*samples[c] for c in class_counts)
    residual = projected-whole_ns
    status = "PASS" if abs(residual)+uncertainty_ns <= .1*whole_ns else (
        "FAIL" if abs(residual)-uncertainty_ns > .1*whole_ns else "UNRESOLVED")
    return dict(status=status, projected_ns=projected, residual_ns=residual, uncertainty_ns=uncertainty_ns)


def export_routes(raw_rows_by_home, token_ids_by_home, block_to_checkpoint, metadata):
    """Decode head uint32 routing rows with explicit ownership, not row-order inference.

    Only complete, unsplit, unpacked 5120-token GLM chunks are accepted. Caller
    supplies the independently captured token ownership and physical mesh mapping.
    """
    import struct
    required = ("source_commit", "prompt_id", "chunk_id", "layer", "checkpoint_id",
                "expert_mapping_artifact", "token_ownership_artifact", "physical_mesh_mapping")
    if any(k not in metadata or metadata[k] is None for k in required):
        raise ValueError("incomplete routing provenance")
    if not 3 <= metadata["layer"] <= 76 or sorted(block_to_checkpoint) != list(range(256)):
        raise ValueError("wrong executed layer or expert permutation")
    if set(raw_rows_by_home) != set(range(32)) or set(token_ids_by_home) != set(range(32)):
        raise ValueError("all 32 logical homes required")
    records, seen = [], set()
    for home in range(32):
        rows, tokens = raw_rows_by_home[home], token_ids_by_home[home]
        if len(rows) != 160 or len(tokens) != 160:
            raise ValueError("160 tokens per home required")
        for token, row in zip(tokens, rows):
            if token in seen or not isinstance(token, int) or not 0 <= token < 5120 or len(row) != 16:
                raise ValueError("bad token identity or routing row")
            ids = [int(x) & 0xFFFF for x in row[:8]]
            weights = [struct.unpack("!f", struct.pack("!I", (int(x) & 0xFFFF) << 16))[0] for x in row[8:]]
            if len(set(ids)) != 8 or max(ids) >= 256 or any(not math.isfinite(x) or x < 0 for x in weights):
                raise ValueError("invalid expert IDs/weights")
            seen.add(token)
            records.append(dict(prompt_id=metadata["prompt_id"], chunk_id=metadata["chunk_id"],
                                layer=metadata["layer"], token_id=token, home_chip=home,
                                experts=[block_to_checkpoint[i] for i in ids], weights=weights))
    return dict(expert_id_space="checkpoint", metadata=metadata, records=records)


def audit_event(kind, **fields):
    directory = os.getenv("GLM_PROFILE_OUT")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"capture-{os.getpid()}.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(kind=kind, monotonic_ns=time.monotonic_ns(), **fields),
                                    allow_nan=False) + "\n")


def timed_replay(controller, mesh_device, **identity):
    import ttnn
    import uuid
    window = "timed_replay:" + uuid.uuid4().hex
    calibrate_mesh_clock(mesh_device, "before:" + window)
    with profile_context(-1, window):
        start = time.monotonic_ns()
        controller.replay(sync=False)
        submitted = time.monotonic_ns()
        sync_entry = time.monotonic_ns()
        ttnn.synchronize_device(mesh_device)
        end = time.monotonic_ns()
    drain_audit()
    audit_event("replay_wall", submit_start_ns=start, submit_end_ns=submitted,
                sync_entry_ns=sync_entry, sync_return_ns=end, wall_ns=end-start, window=window, **identity)
    calibrate_mesh_clock(mesh_device, "after:" + window)
    return (end-start)/1e9


_captured_tensor_keys = set()


def capture_tensor(tensor, mesh, kind, *, layer, prefix, extra=None):
    """Explicit eager-only tap. Keep raw uint32 words and mesh order for auditing.

    These are raw captures, not normalized token ownership. The caller must
    prove the ownership mapping before export_routes() can produce replay input.
    """
    directory = os.getenv("GLM_PROFILE_CAPTURE_DIR")
    if not directory:
        return
    requested_prefix = os.environ.get("GLM_PROFILE_CAPTURE_PREFIX")
    if requested_prefix is None:
        raise ValueError("capture requires GLM_PROFILE_CAPTURE_PREFIX to bound real-data collection")
    if prefix != int(requested_prefix):
        return
    key = (directory, kind, layer, prefix)
    if key in _captured_tensor_keys:
        return
    if len(_captured_tensor_keys) >= 256:
        raise ValueError("capture limit exceeded; use one requested chunk per process")
    import hashlib
    import torch
    import ttnn
    import uuid
    prompt = os.environ["GLM_PROFILE_PROMPT_ID"]
    checkpoint = os.environ["GLM_PROFILE_CHECKPOINT_ID"]
    if prefix is None or prefix % 5120:
        raise ValueError("capture requires explicit whole-chunk eager prefix")
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    name = f"{kind}-L{layer}-p{prefix}-{uuid.uuid4().hex}.pt"
    shards = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(tensor)]
    torch.save(dict(shards=shards, mesh_device_ids=list(mesh.get_device_ids()),
                    mesh_shape=list(mesh.shape), prompt_id=prompt, checkpoint_id=checkpoint,
                    prefix=prefix, chunk_id=prefix//5120, layer=layer, kind=kind,
                    source_commit=os.environ["GLM_PROFILE_SOURCE_COMMIT"], extra=extra or {},
                    dtype=str(tensor.dtype), layout=str(tensor.layout),
                    ownership_status="requires audited logical-token/physical-mesh mapping"), path/name)
    digest = hashlib.sha256((path/name).read_bytes()).hexdigest()
    _captured_tensor_keys.add(key)
    audit_event("raw_capture", artifact=str(path/name), sha256=digest, kind_captured=kind,
                layer=layer, prefix=prefix, outside_timed_replay=True)
    if kind == "selected_indices":
        summary = selected_row_summary(shards, list(mesh.get_device_ids()), prefix, list(mesh.shape))
        summary.update(raw_artifact=str(path/name), raw_sha256=digest, layer=layer,
                       prompt_id=prompt, checkpoint_id=checkpoint,
                       source_commit=os.environ["GLM_PROFILE_SOURCE_COMMIT"])
        write_json((path/name).with_suffix(".U.json"),summary)
    return dict(path=str(path/name), sha256=digest, shards=shards, mesh_device_ids=list(mesh.get_device_ids()))


def selected_row_summary(shards, physical_ids, prefix, mesh_shape):
    """Production SP0/TP1, whole-chunk TP sequence shards; never infer a different layout.

    Natural key ownership follows sparse_sdpa.cpp's 32 stripes of 160 rows and
    block_cyclic_remap.hpp. Query rows follow the same whole-chunk ownership.
    Report selected candidates separately from causal reads and earlier-prefix U.
    """
    import torch
    if mesh_shape != [8,4] or len(shards) != 32 or len(set(physical_ids)) != 32 or prefix % 5120:
        raise ValueError("selected-row analysis requires whole-chunk production 8x4 ownership")
    per_requester = []
    for requester,shard in enumerate(shards):
        idx = shard.reshape(-1,2048).to(torch.int64)
        if tuple(idx.shape) != (160,2048):
            raise ValueError("selected rows must be TP sequence shards of 160 queries")
        present = idx != 0xFFFFFFFF
        if ((idx[present] < 0) | (idx[present] >= prefix+5120)).any():
            raise ValueError("selected key outside the recorded populated extent")
        query_position = prefix+requester*160+torch.arange(160,dtype=torch.int64).view(-1,1)
        causal = present & (idx <= query_position)
        earlier = causal & (idx < prefix)
        all_unique = idx[present].unique()
        causal_unique = idx[causal].unique()
        earlier_unique = idx[earlier].unique()
        per_requester.append(dict(requester=requester, physical_chip_id=physical_ids[requester],
            selected_candidates=int(present.sum()), causal_row_reads=int(causal.sum()),
            earlier_prefix_reads=int(earlier.sum()), candidate_U=all_unique.numel(),
            causal_U=causal_unique.numel(), earlier_prefix_U=earlier_unique.numel(),
            earlier_U_by_owner=torch.bincount((earlier_unique//160)%32,minlength=32).tolist(),
            causal_U_by_owner=torch.bincount((causal_unique//160)%32,minlength=32).tolist()))
    return dict(prefix=prefix, chunk=5120, mesh=mesh_shape, physical_chip_ids=physical_ids,
                requester_query_layout="SP0/TP1; requester*160 + row within the current whole chunk",
                owner_formula="(natural_key // 160) % 32", ownership_validation="source-derived; device capture required",
                per_requester=per_requester, representative_only_for="recorded prompt/chunk/layer",
                note="U counts distinct rows; no bandwidth or exposed-time inference")


@contextmanager
def optional_host_ledger(mesh_device=None):
    directory = os.getenv("GLM_PROFILE_OUT")
    ledger = HostLedger(Path(directory) / f"host-{os.getpid()}.jsonl", mesh_device=mesh_device) if directory else None
    try:
        yield ledger
    finally:
        if ledger:
            ledger.close()


@contextmanager
def profile_context(layer, phase):
    """Layer identity is attached at dispatch, outside trace replay."""
    if os.getenv("GLM_PROFILE_AUDIT") != "1":
        yield
        return
    import ttnn
    from contextvars import ContextVar
    if not hasattr(profile_context, "current"):
        profile_context.current = ContextVar("glm_profile_context", default=(-1, "outside_layer"))
    current = profile_context.current
    old = current.get()
    token = current.set((layer, phase))
    api = ttnn._ttnn.profiler
    api.glm_profile_set_context(layer, phase)
    try:
        yield
    finally:
        api.glm_profile_set_context(*old)
        current.reset(token)
        # Whole-model eager warm/capture passes can exceed the bounded C++
        # buffer. Drain at layer boundaries, outside traced replay timing.
        if layer >= 0:
            drain_audit()


def drain_audit():
    if os.getenv("GLM_PROFILE_AUDIT") != "1":
        return []
    import ttnn
    output = Path(os.environ["GLM_PROFILE_OUT"])
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(row) for row in ttnn._ttnn.profiler.glm_profile_drain_audit()]
    with (output / "dispatch-audit.jsonl").open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    if any(r["kind"] == "audit_quality" and (r["dropped"] or not r["enabled"]) for r in rows):
        raise ValueError("dispatch audit disabled or overflowed; mapping invalid")
    return rows


def execution_plan(events, *, first_sequence=0):
    """Expected executions from host dispatch/capture/replay, independent of RT counts.

    Repeated trace instances use their explicit enqueue sequence. Each (chip, truncated
    runtime ID) must resolve to one full runtime ID. Replays of an ID on multiple CQs
    cannot be distinguished by the RT API and are rejected, never guessed.
    """
    operations, traces, plan, full_ids, seen_seq = {}, defaultdict(list), [], {}, set()
    for event in events:
        if event["kind"] == "audit_quality":
            if event["dropped"] or not event["enabled"]:
                raise ValueError("incomplete dispatch audit")
            continue
        seq = event["sequence"]
        if seq in seen_seq:
            raise ValueError("duplicate audit sequence")
        seen_seq.add(seq)
        if event["kind"] == "operation":
            runtime = event["runtime_id_full"]
            if runtime in operations:
                raise ValueError("duplicate full operation ID")
            operations[runtime] = event
        elif event["kind"] == "dispatch":
            runtime = event["runtime_id_full"]
            op = operations.get(runtime)
            if op is None:
                raise ValueError(f"dispatch lacks operation identity: {runtime}")
            key = (event["chip_id"], runtime & 0xffff)
            if key in full_ids and full_ids[key] != runtime:
                raise ValueError(f"16-bit runtime ID collision: {key}")
            full_ids[key] = runtime
            row = {**event, "op_id": runtime, "operation": op["operation"],
                   "runtime_id": runtime & 0xffff, "layer": op["layer"],
                   "stream_order": seq, "segment": event["trace_id"], "dispatch_sequence": seq}
            if event["trace_id"] is None:
                if seq >= first_sequence:
                    plan.append({**row, "instance": seq, "window": "eager"})
            else:
                traces[(event["mesh_id"],event["trace_id"])].append(row)
        elif event["kind"] == "replay":
            rows = traces.get((event["mesh_id"],event["trace_id"]))
            if not rows:
                raise ValueError(f"replay lacks captured programs: {event['trace_id']}")
            for row in rows:
                if row["cq"] != event["cq"]:
                    raise ValueError("capture/replay command queue mismatch")
                if seq >= first_sequence:
                    plan.append({**row, "instance": seq, "window": event["phase"]})
    if not plan:
        raise ValueError("empty execution plan")
    # Audit sequence gaps indicate loss even when the last quality record is missing.
    if seen_seq and sorted(seen_seq) != list(range(max(seen_seq)+1)):
        raise ValueError("missing audit sequence")
    return plan


def normalize_executions(records, plan):
    expected, actual = defaultdict(list), defaultdict(list)
    for row in plan:
        expected[(row["chip_id"], row["runtime_id"])].append(row)
    for row in records:
        actual[(row["chip_id"], row["runtime_id"])].append(row)
    if set(expected) != set(actual):
        raise ValueError("unexpected/missing chip-program identities")
    normalized = []
    for key, refs in expected.items():
        rows = sorted(actual[key], key=lambda r:r["start_cycles"])
        if len(rows) != len(refs) or len({r["cq"] for r in refs}) != 1:
            raise ValueError(f"count mismatch or ambiguous concurrent replays: {key}")
        for row, ref in zip(rows, refs):
            if row["end_cycles"] <= row["start_cycles"] or sorted(row["kernel_sources"]) != sorted(ref["kernel_sources"]):
                raise ValueError(f"kernel/interval mismatch: {key}")
            normalized.append({**ref, **row})
    # Enqueue order is checked only inside each actual sub-device stream, including
    # repeated segments. Different sub-devices can overlap or finish in any order.
    streams = defaultdict(list)
    for row in normalized:
        streams[(row["chip_id"],row["cq"],row["manager"],row["sub_device"])].append(row)
    for rows in streams.values():
        ordered = sorted(rows,key=lambda r:(r["instance"],r["stream_order"]))
        if any(a["end_cycles"] > b["start_cycles"] for a,b in zip(ordered,ordered[1:])):
            raise ValueError("non-monotonic/overlapping work within one sub-device stream")
    return normalized


def validate_host_clock(api):
    # Prove that the C++ steady clock and Python monotonic clock share this host's
    # epoch, rather than assuming it. Bracket uncertainty is retained.
    rows=[]
    for _ in range(8):
        before=time.monotonic_ns()
        cpp=api.glm_profile_monotonic_ns()
        after=time.monotonic_ns()
        rows.append(dict(before_ns=before,cpp_ns=cpp,after_ns=after))
    if any(not r["before_ns"] <= r["cpp_ns"] <= r["after_ns"] for r in rows):
        raise ValueError("C++/Python monotonic clock epochs differ")
    return rows


def owner_token_ids(positions, tp, row_blocks):
    """The head's documented row-block/TP ownership, in block-chip order.

    positions is exported by the production input rotation helper. Head kernels
    write block b's owned rows consecutively (head_router_program.cpp); the same
    block/TP offset is passed as padded_row_args in head_chip_program.hpp.
    """
    if len(positions) != 8 or tp != 4 or row_blocks <= 0 or 160 % row_blocks:
        raise ValueError("unsupported ownership geometry")
    per_block = 160 // row_blocks
    if per_block % 32 or any(len(row) != 640 for row in positions):
        raise ValueError("owner blocks must contain whole row tiles")
    return {sp*tp+column:[positions[sp][b*tp*per_block+column*per_block+i]
                         for b in range(row_blocks) for i in range(per_block)]
            for sp in range(8) for column in range(tp)}


def capture_real_routes(tensor, mesh, *, layer, prefix, block_to_checkpoint, sp_axis, row_blocks):
    """Full F=1, unsplit, chunk-aligned eager capture, with explicit provenance."""
    import hashlib
    import torch
    from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_positions
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import to_mesh_order
    if tuple(mesh.shape) != (8,4) or sp_axis != 0 or prefix is None or prefix % 5120:
        raise ValueError("real route capture requires the production unsplit 8x4 layout")
    raw=capture_tensor(tensor,mesh,"routing_rows",layer=layer,prefix=prefix,
                       extra=dict(block_to_checkpoint=block_to_checkpoint,sp_axis=sp_axis,row_blocks=row_blocks,
                                  layout="16 uint16 words per token: 8 block expert IDs, 8 BF16 weight words"))
    if raw is None:
        return
    directory=Path(raw["path"]).parent
    stem=Path(raw["path"]).stem
    positions=[[position-prefix for position in row]
               for row in rotated_chip_positions(prefix,8,640)]
    owners=owner_token_ids(positions,4,row_blocks)
    mesh_to_block=to_mesh_order(list(range(32)),mesh.shape,sp_axis)
    physical={block:raw["mesh_device_ids"][mi] for mi,block in enumerate(mesh_to_block)}
    ownership_path=directory/(stem+"-ownership.json")
    write_json(ownership_path,dict(token_ids_by_home=owners,physical_mesh_mapping=physical,
                                  row_blocks=row_blocks,input_rotation="rotated_chip_positions",
                                  formula_sources=["tt/mla/utils.py:rotated_chip_positions",
                                  "moe_head/device/head_chip_program.hpp:padded_row_args",
                                  "moe_head/device/head_router_program.cpp:writer_args"],
                                  validation="source-derived; matched numerical replay still required"))
    expert_path=directory/(stem+"-expert-mapping.json")
    write_json(expert_path,dict(block_to_checkpoint=block_to_checkpoint))
    metadata=dict(source_commit=os.environ["GLM_PROFILE_SOURCE_COMMIT"],
                  prompt_id=os.environ["GLM_PROFILE_PROMPT_ID"],chunk_id=prefix//5120,layer=layer,
                  checkpoint_id=os.environ["GLM_PROFILE_CHECKPOINT_ID"],prefix=prefix,
                  physical_mesh_mapping=physical,raw_artifact=raw["path"],raw_sha256=raw["sha256"],
                  expert_mapping_artifact=str(expert_path),token_ownership_artifact=str(ownership_path),
                  expert_mapping_sha256=hashlib.sha256(expert_path.read_bytes()).hexdigest(),
                  ownership_sha256=hashlib.sha256(ownership_path.read_bytes()).hexdigest())
    raw_rows={block:raw["shards"][mi].reshape(-1,16).to(torch.int64).tolist()
              for mi,block in enumerate(mesh_to_block)}
    exported=export_routes(raw_rows,owners,block_to_checkpoint,metadata)
    route_path=directory/(stem+"-routes.json")
    write_json(route_path,exported)
    audit_event("normalized_routes",artifact=str(route_path),layer=layer,prefix=prefix,
                token_count=len(exported["records"]),sha256=hashlib.sha256(route_path.read_bytes()).hexdigest(),
                numerical_replay="NOT_RUN")
