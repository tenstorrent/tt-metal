# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""oqie.22 measurement plugin for test_sparse_mla_perf.py::test_sparse_mla_real_data_perf (load with -p oqie22_opalone).

Per test item it writes one JSON record to $OQIE22_OUT_DIR:
  * layer: the test's own samples (untraced: 10 timed forwards after 10 warm-up; traced: one replay), the PR table's
    metric (fastest untraced sample, the traced replay).
  * opalone: after the test's own measurement, one more untraced forward of the timed chunk (the chunk after the
    cache). At its sparse_sdpa call, before the call itself runs, the call is replayed alone on the same inputs and in
    the same L1 state (the q and output slots of the forward): one warm call with the plan readout enabled
    (OQIE22_LOG_PLAN, printed by the patched factory between OQIE22_PLAN_BEGIN/END markers), then traces of 1 and of
    OQIE22_BATCH back-to-back calls, each replayed OQIE22_REPLAYS times through a device sync. Per-call time:
    (median T_batch - median T_1) / (batch - 1), which cancels the trace launch and sync overhead; T_batch / batch is
    kept as an upper bound.
"""

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import pytest

import ttnn

BATCH = int(os.environ.get("OQIE22_BATCH", "10"))
REPLAYS = int(os.environ.get("OQIE22_REPLAYS", "10"))
OUT_DIR = Path(os.environ.get("OQIE22_OUT_DIR", "generated/oqie22"))


class _OpAlone:
    """Wraps ttnn.transformer.sparse_sdpa; replays the first call of an armed forward alone."""

    def __init__(self):
        self.real = ttnn.transformer.sparse_sdpa
        self.armed = False
        self.calls = 0
        self.result = None
        self.mesh_device = None

    def __call__(self, *args, **kwargs):
        if self.armed:
            self.calls += 1
            if self.calls == 1:
                self.result = self._replay(args, kwargs)
        return self.real(*args, **kwargs)

    def _timed_trace(self, n, args, kwargs):
        dev = self.mesh_device
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(n):
            ttnn.deallocate(self.real(*args, **kwargs))
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        samples = []
        try:
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)  # warm replay, untimed
            ttnn.synchronize_device(dev)
            for _ in range(REPLAYS):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                samples.append((time.perf_counter() - t0) * 1e6)
        finally:
            ttnn.release_trace(dev, tid)
        return samples

    def _replay(self, args, kwargs):
        dev = self.mesh_device
        ttnn.synchronize_device(dev)
        print("OQIE22_PLAN_BEGIN", flush=True)
        os.environ["OQIE22_LOG_PLAN"] = "1"
        try:
            ttnn.deallocate(self.real(*args, **kwargs))  # warm call: builds the program if new, logs its plan
            ttnn.synchronize_device(dev)
        finally:
            os.environ.pop("OQIE22_LOG_PLAN", None)
        print("OQIE22_PLAN_END", flush=True)
        t1 = self._timed_trace(1, args, kwargs)
        tb = self._timed_trace(BATCH, args, kwargs)
        m1, mb = statistics.median(t1), statistics.median(tb)
        # Per-replay estimates pair the i-th samples (for a spread); the headline is from the medians.
        per_call = [(b - a) / (BATCH - 1) for a, b in zip(t1, tb)]
        return {
            "batch": BATCH,
            "replays": REPLAYS,
            "t1_us": t1,
            "tbatch_us": tb,
            "per_call_us": (mb - m1) / (BATCH - 1),
            "per_call_paired_us": per_call,
            "batch_mean_us": mb / BATCH,
        }


_OPALONE = None
_LAYER = {}


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def pytest_configure(config):
    global _OPALONE
    _OPALONE = _OpAlone()
    ttnn.transformer.sparse_sdpa = _OPALONE
    import models

    print(f"OQIE22_IMPORTS ttnn={ttnn.__file__} models={list(models.__path__)} cwd={os.getcwd()}", flush=True)


def pytest_runtest_setup(item):
    mod = item.module
    if getattr(mod, "_oqie22_wrapped", False) or not hasattr(mod, "_measure_and_gate"):
        return
    mod._oqie22_wrapped = True
    orig_measure, orig_untraced, orig_traced = mod._measure_and_gate, mod._time_untraced, mod._time_traced

    def time_untraced(*a, **k):
        samples, ref = orig_untraced(*a, **k)
        _LAYER["untraced_ms"] = list(samples)
        return samples, ref

    def time_traced(*a, **k):
        samples, out = orig_traced(*a, **k)
        _LAYER["traced_ms"] = list(samples)
        return samples, out

    def measure_and_gate(request, mesh_device, device_params, variant, case, **kw):
        _LAYER.clear()
        error = None
        try:
            orig_measure(request, mesh_device, device_params, variant, case, **kw)
        except Exception as e:  # report the layer gate's verdict, still measure the op alone
            error = e
        _OPALONE.mesh_device, _OPALONE.armed, _OPALONE.calls, _OPALONE.result = mesh_device, True, 0, None
        try:
            ttnn.deallocate(case.forward(kw["cache"]))
            ttnn.synchronize_device(mesh_device)
        finally:
            _OPALONE.armed = False
        record = {
            "nodeid": request.node.nodeid,
            "variant_label": os.environ.get("OQIE22_VARIANT", "unlabelled"),
            "head": _git("rev-parse", "HEAD"),
            "dirty_diff_sha1": subprocess.run(
                "git diff HEAD -- . ':!oqie22' | sha1sum", shell=True, capture_output=True, text=True
            ).stdout.split()[0],
            "dirty_files": _git("diff", "--name-only", "HEAD", "--", ".", ":!oqie22").splitlines(),
            "label": kw["label"],
            "cache_tokens": kw["cache"],
            "layer": dict(_LAYER),
            "layer_gate_error": None if error is None else str(error)[:2000],
            "opalone_sparse_sdpa_calls_in_forward": _OPALONE.calls,
            "opalone": _OPALONE.result,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        name = request.node.name.replace("/", "_").replace("[", "-").replace("]", "")
        path = OUT_DIR / f"{name}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
        path.write_text(json.dumps(record, indent=1))
        print(f"OQIE22_RECORD {path}", flush=True)
        r = _OPALONE.result or {}
        print(
            f"OQIE22_SUMMARY {kw['label']} untraced_min_ms={min(_LAYER.get('untraced_ms', [float('nan')])):.4f} "
            f"traced_ms={_LAYER.get('traced_ms', [float('nan')])[0]:.4f} "
            f"opalone_per_call_us={r.get('per_call_us', float('nan')):.1f} calls={_OPALONE.calls}",
            flush=True,
        )
        if error is not None:
            raise error

    mod._measure_and_gate = measure_and_gate
    mod._time_untraced = time_untraced
    mod._time_traced = time_traced
