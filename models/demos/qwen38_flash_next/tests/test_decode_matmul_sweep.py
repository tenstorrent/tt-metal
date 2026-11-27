# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Decode matmul sweep: each serving-decode matmul of tt/matmul_configs.py (DECODE_MATMULS), at its per-chip shape and
dtype on one chip, under every candidate program config (sweep_variants). Random weights.

The shapes are per chip, so one Blackhole chip is enough: a single card, or one chip of the Galaxy (1x1 mesh).
For each variant, in one process:
- the first call compiles the program; a config the device rejects is recorded as an error, and the sweep continues;
- the output is checked against a torch fp32 reference (PCC), and against the default program's output;
- 2 warm-up calls, then 5 profiled calls between the start_<variant> / end_<variant> Tracy signposts;
- without the device profiler (a plain pytest run), the traced time per call: CALLS_PER_TRACE calls captured in one
  trace, the trace replayed TRACE_REPLAYS times between device synchronizations, as the serving decode runs (an eager
  loop would time the host dispatch). Under Tracy (TT_METAL_DEVICE_PROFILER=1) the replays are left out, so the
  profile holds only the signposted calls.
Every variant runs with the output dtype of the model's call (DecodeMatmul.output_dtype: fp32 for the router and the
LM head). For the
DECODE_CONFIGS matmuls the last variants are the model's own call (matmul_configs.production_variants): "selected",
the config decode_program_config() picks, at the call's input / output placement (L1 for the routed down projection
with QWEN38_MOE_DECODE_L1), and "default_production", the default program at that placement.

The results (shape, weight bytes, per-variant status, PCC against the reference and against the default program,
difference from the default, traced us per call) go to
generated/qwen38_matmul_sweep/<matmul>.json. Run one matmul per process under Tracy, then join the two with
perf/analyze_matmul_sweep.py:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_decode_matmul_sweep.py -k routed_gate
    python models/demos/qwen38_flash_next/perf/analyze_matmul_sweep.py \
        generated/qwen38_matmul_sweep/routed_gate.json generated/profiler/reports/<run>

A plain run prints (and stores) the traced time per call of every variant instead:

    pytest -s models/demos/qwen38_flash_next/tests/test_decode_matmul_sweep.py -k gdn_out

The test fails if the default program does not run, or if any variant that runs gives a wrong result
(PCC < MIN_PCC). Device errors from a variant do not fail it.
"""

import json
import os
import time
from pathlib import Path

import pytest
import torch
from tracy import signpost

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import _num_devices, pcc
from models.demos.qwen38_flash_next.tt.matmul_configs import DECODE_MATMULS, check, compute_config, sweep_variants

WARMUP_CALLS = 2
PROFILED_CALLS = 5
MIN_PCC = 0.999  # bf8_b weights over K = 2560 stay above it; a lower PCC means a wrong program, not rounding
# bfloat4_b weights: the quantization alone gives ~0.994 against the fp32 reference, for every program alike.
MIN_PCC_BY_WEIGHT = {ttnn.bfloat4_b: 0.99}
RESULTS_DIR = Path("generated/qwen38_matmul_sweep")
# Device ops of one call (_call issues one matmul); perf/analyze_matmul_sweep.py checks each profiled span against it.
OPS_PER_CALL = 1
CALLS_PER_TRACE, TRACE_REPLAYS = 20, 20
# The trace holds the commands of CALLS_PER_TRACE calls of one matmul: far below this.
TRACE_REGION_BYTES = 64 << 20
# `python -m tracy -r` sets it: the run is profiled, the traced timing is left out.
DEVICE_PROFILER_ON = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"


def _call(mm, variant, x, w, grid):
    """One matmul as the sweep runs it. The default variant is the model's call today. x: the input in DRAM and in L1
    ({False: dram, True: l1}), variant.in_l1 picks one."""
    kwargs = dict(
        compute_kernel_config=compute_config(mm, variant.fp32_acc),
        memory_config=ttnn.L1_MEMORY_CONFIG if variant.out_l1 else ttnn.DRAM_MEMORY_CONFIG,
        dtype=mm.output_dtype,
    )
    x = x[variant.in_l1]
    if variant.config is not None:
        return ttnn.matmul(x, w, program_config=variant.config, **kwargs)
    if mm.activation is not None:
        # tt/hyper_connection.py: core_grid makes the matmul program apply the activation before packing.
        core_grid = ttnn.CoreGrid(y=grid.y, x=grid.x)
        return ttnn.linear(x, w, activation=mm.activation, core_grid=core_grid, **kwargs)
    return ttnn.matmul(x, w, **kwargs)


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def _first_line(e):
    return f"{type(e).__name__}: {(str(e).strip().splitlines() or [''])[0][:300]}"


def _traced_us(mesh_device, call):
    """Mean device time per call (us): CALLS_PER_TRACE calls of call() in one trace, replayed TRACE_REPLAYS times.

    Each call's output is freed inside the capture, so every call writes the same buffer, as consecutive decode steps
    reuse theirs. Keeping all CALLS_PER_TRACE outputs alive would hold 20 outputs at once: with the output in L1, the
    LM head's (32 x 62080 fp32, ~7.9 MB) fill L1 and the next program's static circular buffers clash with them.
    Nothing is allocated between the capture and the release, so the replays write only that buffer. The capture is
    ended and the trace released on any error, so a failing call does not leave the device capturing."""
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        for _ in range(CALLS_PER_TRACE):
            ttnn.deallocate(call())
    finally:
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)  # warm-up
        t0 = time.perf_counter()
        for _ in range(TRACE_REPLAYS):
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t0) / (TRACE_REPLAYS * CALLS_PER_TRACE) * 1e6
    finally:
        ttnn.release_trace(mesh_device, trace)


@torch.no_grad()
@pytest.mark.skipif(_num_devices() < 1, reason="needs a Blackhole chip")
@pytest.mark.parametrize(
    "mesh_device, device_params", [((1, 1), {"trace_region_size": TRACE_REGION_BYTES})], ids=["1x1"], indirect=True
)
@pytest.mark.parametrize("name", list(DECODE_MATMULS))
def test_decode_matmul_sweep(mesh_device, name):
    mm = DECODE_MATMULS[name]
    grid = mesh_device.compute_with_storage_grid_size()
    torch.manual_seed(0)
    x = torch.randn(1, mm.batch, mm.m, mm.k).to(torch.bfloat16)
    w = torch.randn(1, mm.batch, mm.k, mm.n) * mm.k**-0.5
    ref = x.float() @ w
    if mm.activation is not None:
        ref = getattr(torch, mm.activation)(ref)
    x_tt = {
        in_l1: ttnn.from_torch(
            x,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG if in_l1 else ttnn.DRAM_MEMORY_CONFIG,
        )
        for in_l1 in (False, True)
    }
    w_tt = ttnn.from_torch(
        w, device=mesh_device, dtype=mm.weight_dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    records, default_out = [], None
    for variant in sweep_variants(mm, grid):
        record = {
            "variant": variant.name,
            "fp32_acc": variant.fp32_acc,
            "in_l1": variant.in_l1,
            "out_l1": variant.out_l1,
            "output_dtype": mm.output_dtype.name,
        }
        if variant.config is not None:
            record["config"] = str(variant.config)
            record["host_check"] = check(mm, variant.config, grid, fp32_acc=variant.fp32_acc)
        call = lambda: _call(mm, variant, x_tt, w_tt, grid)
        try:
            out = call()  # compiles; a rejected config raises here, before any profiled call
            got = _host(out)
            ttnn.deallocate(out)
        except Exception as e:  # noqa: BLE001 - the device's verdict on this config is the result
            records.append({**record, "status": "error", "error": _first_line(e)})
            continue
        if default_out is None:
            default_out = got  # the first variant is the default program
        record.update(
            status="ok",
            pcc=pcc(got, ref),
            pcc_to_default=pcc(got, default_out),
            bit_identical_to_default=bool(torch.equal(got, default_out)),
            max_abs_diff_to_default=float((got - default_out).abs().max()),
        )
        for _ in range(WARMUP_CALLS):
            ttnn.deallocate(call())
        ttnn.synchronize_device(mesh_device)
        signpost(f"start_{variant.name}")
        for _ in range(PROFILED_CALLS):
            ttnn.deallocate(call())
        ttnn.synchronize_device(mesh_device)
        signpost(f"end_{variant.name}")
        try:
            record["traced_us"] = None if DEVICE_PROFILER_ON else _traced_us(mesh_device, call)
        except Exception as e:  # noqa: BLE001 - a variant that runs eagerly but not traced is recorded, as above
            records.append({**record, "status": "error", "error": f"traced: {_first_line(e)}"})
            continue
        records.append(record)
        traced = "" if record["traced_us"] is None else f", traced {record['traced_us']:.1f} us"
        print(
            f"{name} {variant.name}: PCC {record['pcc']:.6f} (to default {record['pcc_to_default']:.6f}), "
            f"diff to default {record['max_abs_diff_to_default']:.3g}{traced}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "matmul": name,
        "m": mm.m,
        "k": mm.k,
        "n": mm.n,
        "batch": mm.batch,
        "weight_dtype": mm.weight_dtype.name,
        "output_dtype": mm.output_dtype.name,
        "weight_bytes": mm.weight_bytes,
        "floor_us": mm.floor_us(),
        "calls_per_step": mm.calls_per_step,
        "profiled_calls": PROFILED_CALLS,
        "ops_per_call": OPS_PER_CALL,
        "device_grid": [grid.x, grid.y],
        "variants": records,
    }
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(result, indent=2))

    assert records[0]["variant"] == "default" and records[0]["status"] == "ok", records[0]
    min_pcc = MIN_PCC_BY_WEIGHT.get(mm.weight_dtype, MIN_PCC)
    wrong = [(r["variant"], r["pcc"]) for r in records if r["status"] == "ok" and r["pcc"] < min_pcc]
    assert not wrong, f"variants with a wrong result: {wrong}"
