# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Op-alone sparse_sdpa as one 16-chip mesh call on a captured top-k chunk, per staging mode: the mesh call's time
(the mesh waits for its slowest chip), each chip planning from its own picks.

A case is a cases.py case whose ``chip`` is ignored: mesh chip (r, c) of the 4x4 mesh gets the dump's chip r * 4 + c
(its 160 query rows: SP rows 0-3 x TP 0-3 of the captured 8x4 prefill). q is random in L1; the scaled-FP8 cache is
random, interleaved in DRAM and replicated whole on every chip (the model shards it block-cyclic over TP; the plan
works on logical blocks either way); the worker grid is the model's (cases.MODELS).

Timing per mode: traces of 1 and of 2 back-to-back calls replayed in turn STAGING_REPLAYS times, each after a 2 ms idle
gap; the per-call time is the median of the paired differences (T2 - T1: launch and sync cancel). "auto" runs first
and again last (drift check). A forced count above a chip's cap fails at program creation: recorded, the sweep goes on.

Environment:
  STAGING_CASES       case file (cases.py); every case in it is one test item (STAGING_CASE_NAMES: a comma list).
  STAGING_OUT         output directory (required).
  STAGING_MODES       modes, overriding the case's (default: the case's modes, else off,auto).
  STAGING_REPLAYS     paired replays per mode (default 15).
  STAGING_ALLOW_DIRTY 1 runs from a dirty checkout (trials only; the JSON records it).

Run under the device lock on a Galaxy 4x4 subtorus, e.g.:
  STAGING_CASES=cases.json STAGING_OUT=out scripts/run_safe_pytest.sh \
  models/demos/deepseek_v3_d_p/tests/staging_tuning/test_stage_mesh.py -vv
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.staging_tuning import cases as C
from models.demos.deepseek_v3_d_p.tests.staging_tuning import runner as X
from models.demos.deepseek_v3_d_p.tests.staging_tuning.test_stage_case import _selected_cases, log, staging_env

MESH = (4, 4)
IDLE_S = 0.002
CASES = _selected_cases()


def build_inputs(mesh_device, case: dict, shape):
    """q (random, L1), the packed scaled-FP8 cache (random, DRAM, replicated) and each chip's picks (DRAM)."""
    rm = ttnn.ROW_MAJOR_LAYOUT
    q = ttnn.rand(
        [1, shape.H, shape.S, shape.k_dim],
        mesh_device,
        dtype=ttnn.bfloat16,
        layout=rm,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        low=-1.0,
        high=1.0,
        seed=1,
    )
    latent = ttnn.rand(
        [1, 1, shape.kv_rows, shape.v_dim], mesh_device, dtype=ttnn.bfloat16, layout=rm, low=-1.0, high=1.0, seed=2
    )
    rope = ttnn.rand(
        [1, 1, shape.kv_rows, shape.k_dim - shape.v_dim],
        mesh_device,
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
    chips = MESH[0] * MESH[1]
    indices = np.stack([C.chip_indices(case["dump"], chip) for chip in range(chips)])  # [chip, S, topk]
    idx = ttnn.from_torch(
        torch.from_numpy(indices.astype("int64")).to(torch.int32).reshape(chips, 1, shape.S, shape.topk),
        dtype=ttnn.uint32,
        layout=rm,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    return q, kv, idx


def capture(mesh_device, op, n: int) -> int:
    ttnn.deallocate(op())  # the program in the cache before capture
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(n):
        ttnn.deallocate(op())
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)  # warm replay, untimed
    ttnn.synchronize_device(mesh_device)
    return tid


def replay_us(mesh_device, tid: int) -> float:
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    return (time.perf_counter() - t0) * 1e6


@pytest.mark.skipif(not CASES, reason="set STAGING_CASES to a case file (see the module docstring)")
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_stage_mesh(mesh_device, case):
    out_dir = Path(os.environ["STAGING_OUT"])
    replays = int(os.environ.get("STAGING_REPLAYS", "15"))
    allow_dirty = os.environ.get("STAGING_ALLOW_DIRTY") == "1"
    X.check_revision(allow_dirty)
    modes = C.parse_modes(os.environ.get("STAGING_MODES") or case.get("modes") or "off,auto")
    modes = [m for m in modes if m != "auto"]
    modes = ["auto", *modes, "auto"]  # auto first and last: drift check
    shape = C.op_shape(case)
    call = C.MODELS[case["model"]]
    cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(call.grid_cols - 1, call.grid_rows - 1))]
    )
    log(f"case {case['name']}: {shape}, mesh {MESH}, modes {modes}, replays {replays}, rev {X.IMPORT_REVISION}")
    q, kv, idx = build_inputs(mesh_device, case, shape)
    ttnn.synchronize_device(mesh_device)
    log("inputs on device")

    def op():
        return ttnn.transformer.sparse_sdpa(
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

    results = {}
    for i, mode in enumerate(modes):
        key = "auto_last" if i == len(modes) - 1 else mode
        tids = []
        with staging_env(mode, stats=False):
            try:
                tids.append(capture(mesh_device, op, 1))
                tids.append(capture(mesh_device, op, 2))
                one, two = [], []
                for _ in range(replays):
                    for tid, acc in zip(tids, (one, two)):
                        time.sleep(IDLE_S)
                        acc.append(replay_us(mesh_device, tid))
                paired = [b - a for a, b in zip(one, two)]
                results[key] = {
                    "paired_us": paired,
                    "median_us": statistics.median(paired),
                    "t1_median_us": statistics.median(one),
                }
                log(f"mode {key:>9}: median {results[key]['median_us']:.1f} us (T1 {results[key]['t1_median_us']:.1f})")
            except Exception as e:  # a forced count over a chip's cap fails at program creation
                results[key] = {"error": str(e)[:500]}
                log(f"mode {key:>9}: error {str(e)[:200]}")
                ttnn.synchronize_device(mesh_device)
            finally:
                for tid in tids:
                    ttnn.release_trace(mesh_device, tid)

    record = {
        "case": case,
        "mesh": list(MESH),
        "dump_chips": list(range(MESH[0] * MESH[1])),
        "shape": dataclasses.asdict(shape),
        "replays": replays,
        "revision": dataclasses.asdict(X.check_revision(allow_dirty)),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "modes": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"mesh-{case['name']}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps(record, indent=1, default=int))
    log(f"wrote {path}")
    assert "median_us" in results["auto"] and "median_us" in results["auto_last"], f"auto failed: {results}"
