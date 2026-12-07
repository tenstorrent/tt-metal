# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""oqie.22 measurement plugin for test_sparse_mla_perf.py::test_sparse_mla_real_data_perf (load with -p oqie22_opalone).

Per test item it writes one JSON record to $OQIE22_OUT_DIR:
  * layer: the test's own samples (untraced: 10 timed forwards after 10 warm-up; traced: one replay), the PR table's
    metric (fastest untraced sample, the traced replay).
  * opalone: after the test's own measurement, one more untraced forward of the timed chunk (the chunk after the
    cache). At its sparse_sdpa call, before the call itself runs, the call is replayed alone on the same inputs and in
    the same L1 state (the q and output slots of the forward): one warm call with the plan readout enabled
    (OQIE22_LOG_PLAN, printed by the patched factory between OQIE22_PLAN_BEGIN/END markers). Then traces of a tiny
    op (ttnn.add on a 32x32 DRAM tensor), of 1 call and of 2 back-to-back calls are replayed in turn OQIE22_REPLAYS
    times, each after a 2 ms idle gap. Per-call time = median(T2) - median(T1): the marginal cost of one more call in
    a trace, in which launch and sync overhead cancel. T1 and a 10-call back-to-back trace (5 replays) are kept for
    reference: under sustained back-to-back load the per-call time drifts up within tens of ms.
"""

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import pytest
import torch

import ttnn

BATCH = int(os.environ.get("OQIE22_BATCH", "10"))
REPLAYS = int(os.environ.get("OQIE22_REPLAYS", "30"))
BATCH_REPLAYS = 5
IDLE_S = 0.002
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

    def _capture(self, fn, n):
        dev = self.mesh_device
        ttnn.deallocate(fn())  # program in the cache before capture
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)  # warm replay, untimed
        ttnn.synchronize_device(dev)
        return tid

    def _replay_us(self, tid):
        dev = self.mesh_device
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t0) * 1e6

    def _replay(self, args, kwargs):
        dev = self.mesh_device
        op = lambda: self.real(*args, **kwargs)
        ttnn.synchronize_device(dev)
        print("OQIE22_PLAN_BEGIN", flush=True)
        os.environ["OQIE22_LOG_PLAN"] = "1"
        try:
            ttnn.deallocate(op())  # warm call: builds the program if new, logs its plan
            ttnn.synchronize_device(dev)
        finally:
            os.environ.pop("OQIE22_LOG_PLAN", None)
        print("OQIE22_PLAN_END", flush=True)
        # Launch + sync overhead of a trace: a traced tiny op on a small DRAM tensor (no L1 used).
        small = ttnn.from_torch(
            torch.zeros(1, 1, 32, 32),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tids = {}
        try:
            tids["tiny"] = self._capture(lambda: ttnn.add(small, small, memory_config=ttnn.DRAM_MEMORY_CONFIG), 1)
            tids["one"] = self._capture(op, 1)
            tids["two"] = self._capture(op, 2)
            tids["batch"] = self._capture(op, BATCH)
            # Traces of 1 and 2 calls (and the tiny op), alternated, each after an idle gap: no sustained load.
            tiny, one, two = [], [], []
            for _ in range(REPLAYS):
                for key, acc in (("tiny", tiny), ("one", one), ("two", two)):
                    time.sleep(IDLE_S)
                    acc.append(self._replay_us(tids[key]))
            time.sleep(IDLE_S)
            batch = [self._replay_us(tids["batch"]) for _ in range(BATCH_REPLAYS)]  # back-to-back, for reference
        finally:
            for tid in tids.values():
                ttnn.release_trace(dev, tid)
            ttnn.deallocate(small)
        m_tiny, m_one, m_two = statistics.median(tiny), statistics.median(one), statistics.median(two)
        return {
            "replays": REPLAYS,
            "idle_s": IDLE_S,
            "tiny_us": tiny,
            "t1_us": one,
            "t2_us": two,
            # The marginal cost of one more call in a trace: launch and sync overhead cancel.
            "per_call_us": m_two - m_one,
            "per_call_paired_us": [b - a for a, b in zip(one, two)],
            "t1_median_us": m_one,
            "t2_median_us": m_two,
            "tiny_median_us": m_tiny,
            "batch": BATCH,
            "tbatch_us": batch,
            "batch_first_mean_us": batch[0] / BATCH,
            "batch_mean_us": statistics.median(batch) / BATCH,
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
