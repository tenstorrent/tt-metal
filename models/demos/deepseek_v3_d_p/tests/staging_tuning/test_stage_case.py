# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Op-alone sparse_sdpa on a captured call, per staging mode: device time, the device's staging counters, and the plan
replica's prediction (cases.py describes a case).

For each mode (off, auto, or a forced block count; TT_SPARSE_SDPA_STAGE) one call with TT_SPARSE_SDPA_STAGE_STATS=1
reads back the staged block count and every core's picks and staged hits (profiler data), which must equal the
replica's; then the counters are compiled out again, and a warm call and STAGING_REPS timed calls give the device
kernel duration (device profiler). One JSON per case and run goes to STAGING_OUT.

Environment:
  STAGING_CASES       case file (cases.py); every case in it is one test item (STAGING_CASE_NAMES: a comma list
                      to select some).
  STAGING_OUT         output directory (required).
  STAGING_MODES       modes, overriding the case's ("off,auto,0,4"; default: the case's modes, else off,auto).
  STAGING_REPS        timed calls per mode (default 3).
  STAGING_ALLOW_DIRTY 1 runs from a dirty checkout (trials only; the JSON records it).
  Device profiler: TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1.

Run under the device lock, e.g.:
  STAGING_CASES=cases.json STAGING_OUT=out TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 \
  TT_METAL_PROFILER_CPP_POST_PROCESS=1 scripts/run_safe_pytest.sh \
  models/demos/deepseek_v3_d_p/tests/staging_tuning/test_stage_case.py -vv
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import os
import time
from pathlib import Path

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.staging_tuning import cases as C
from models.demos.deepseek_v3_d_p.tests.staging_tuning import replica as R
from models.demos.deepseek_v3_d_p.tests.staging_tuning import runner as X

PROFILER_ENV = ("TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_MID_RUN_DUMP", "TT_METAL_PROFILER_CPP_POST_PROCESS")
KERNEL_DURATION = "DEVICE KERNEL DURATION [ns]"


def _selected_cases() -> list[dict]:
    path = os.environ.get("STAGING_CASES")
    if not path:
        return []
    cases = C.load_cases(path)
    names = [n for n in os.environ.get("STAGING_CASE_NAMES", "").split(",") if n]
    if names:
        unknown = set(names) - {c["name"] for c in cases}
        assert not unknown, f"STAGING_CASE_NAMES not in {path}: {sorted(unknown)}"
        cases = [c for c in cases if c["name"] in names]
    return cases


CASES = _selected_cases()


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}] {msg}", flush=True)


@contextlib.contextmanager
def staging_env(mode: str, stats: bool):
    saved = {k: os.environ.get(k) for k in ("TT_SPARSE_SDPA_STAGE", "TT_SPARSE_SDPA_STAGE_STATS")}
    os.environ["TT_SPARSE_SDPA_STAGE"] = mode
    os.environ["TT_SPARSE_SDPA_STAGE_STATS"] = "1" if stats else "0"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build_inputs(device, case: dict, shape: R.OpShape):
    """q (random, L1), the packed scaled-FP8 cache (random power-of-two scales, DRAM) and the chip's picks (DRAM)."""
    rm = ttnn.ROW_MAJOR_LAYOUT
    q = ttnn.rand(
        [1, shape.H, shape.S, shape.k_dim],
        device,
        dtype=ttnn.bfloat16,
        layout=rm,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        low=-1.0,
        high=1.0,
        seed=1,
    )
    latent = ttnn.rand(
        [1, 1, shape.kv_rows, shape.v_dim], device, dtype=ttnn.bfloat16, layout=rm, low=-1.0, high=1.0, seed=2
    )
    rope = ttnn.rand(
        [1, 1, shape.kv_rows, shape.k_dim - shape.v_dim],
        device,
        dtype=ttnn.bfloat16,
        layout=rm,
        low=-1.0,
        high=1.0,
        seed=3,
    )
    fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(latent, round_scale_to_power_of_two=True)
    kv = ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(fp8, scales, rope)
    for t in (latent, rope, fp8, scales):
        ttnn.deallocate(t)
    indices = C.chip_indices(case["dump"], case["chip"])
    import torch

    idx = ttnn.from_torch(
        torch.from_numpy(indices.astype("int64")).to(torch.int32).reshape(1, 1, shape.S, shape.topk),
        dtype=ttnn.uint32,
        layout=rm,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return q, kv, idx, indices


def program_durations_ns() -> list[float]:
    """Device kernel durations of the programs the latest ReadDeviceProfiler read."""
    out = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            res = program.program_analyses_results
            assert KERNEL_DURATION in res, f"no {KERNEL_DURATION} in {list(res)}"
            out.append(float(res[KERNEL_DURATION].duration))
    return out


@pytest.mark.skipif(not CASES, reason="set STAGING_CASES to a case file (see the module docstring)")
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_stage_case(device, case):
    missing = [k for k in PROFILER_ENV if os.environ.get(k) != "1"]
    assert not missing, f"the counters and timings need the device profiler: set {missing} to 1"
    out_dir = Path(os.environ["STAGING_OUT"])
    reps = int(os.environ.get("STAGING_REPS", "3"))
    allow_dirty = os.environ.get("STAGING_ALLOW_DIRTY") == "1"
    X.check_revision(allow_dirty)
    modes = C.parse_modes(os.environ.get("STAGING_MODES") or case.get("modes") or "off,auto")
    shape = C.op_shape(case)
    call = C.MODELS[case["model"]]
    grid = device.compute_with_storage_grid_size()
    assert grid.x >= call.grid_cols and grid.y >= call.grid_rows, f"grid {grid} < {call.grid_cols}x{call.grid_rows}"
    cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(call.grid_cols - 1, call.grid_rows - 1))]
    )
    log(f"case {case['name']}: {shape}, modes {modes}, reps {reps}, rev {X.IMPORT_REVISION}")

    q, kv, idx, indices = build_inputs(device, case, shape)
    log("inputs on device")

    def run_once():
        out = ttnn.transformer.sparse_sdpa(
            q,
            kv,
            idx,
            shape.v_dim,
            kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8,
            scale=shape.k_dim**-0.5,
            k_chunk_size=shape.k_chunk,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            sub_core_grids=cores,
        )
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)  # the next call's L1 output takes the same place: the same free L1, the same plan

    plog = X.ProfilerLog()
    ttnn.ReadDeviceProfiler(device)  # flush the input builds
    results, failures = {}, []
    for mode in modes:
        with staging_env(mode, stats=True):
            plog.mark()
            run_once()
            ttnn.ReadDeviceProfiler(device)
            dev = X.stage_stats(plog.new_rows())
        free_l1 = dev.core0.get("STAGE_FREE_L1")
        assert free_l1, f"mode {mode}: no STAGE_FREE_L1 from core 0 (is the profiler on?)"
        rep = R.replicate_call(indices, shape, free_l1, mode)
        checks = X.compare(dev, rep, shape.num_cores)
        times = []
        with staging_env(mode, stats=False):
            run_once()  # warm: compiles the uncounted program
            ttnn.ReadDeviceProfiler(device)
            for _ in range(reps):
                run_once()
                ttnn.ReadDeviceProfiler(device)
                durations = program_durations_ns()
                assert len(durations) == 1, f"mode {mode}: {len(durations)} programs in one read"
                times.append(durations[0] / 1000)
        summary = X.summarize_times(times)
        hits, picks = sum(dev.hits.values()), sum(dev.picks.values())
        results[mode] = {
            "device": {
                "n": dev.n,
                "core0": dev.core0,
                "picks": picks,
                "hits": hits,
                "per_core_picks": [dev.picks.get(c, 0) for c in range(shape.num_cores)],
                "per_core_hits": [dev.hits.get(c, 0) for c in range(shape.num_cores)],
            },
            "replica": {
                "n": rep.n,
                "staged": rep.staged,
                "plan": dataclasses.asdict(rep.plan),
                "picks": int(rep.picks.sum()),
                "hits": int(rep.hits.sum()),
            },
            "checks": checks,
            **summary,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            failures.append(f"{mode}: {bad}")
        log(
            f"mode {mode:>4}: N {dev.n:3d} (replica {rep.n:3d}) hits {hits}/{picks} (replica {int(rep.hits.sum())}) "
            f"median {summary['median_us']:.1f} us spread {summary['spread_pct']:.1f}% {'OK' if not bad else bad}"
        )

    record = {
        "case": case,
        "shape": dataclasses.asdict(shape),
        "knobs": dataclasses.asdict(R.read_knobs()),
        "reps": reps,
        "revision": dataclasses.asdict(X.check_revision(allow_dirty)),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "modes": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case['name']}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps(record, indent=1, default=int))
    log(f"wrote {path}")
    assert not failures, f"device != replica: {failures}"
