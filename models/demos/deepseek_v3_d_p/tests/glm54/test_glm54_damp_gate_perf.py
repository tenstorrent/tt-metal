# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 damp gate on a 5,120-token chunk. Each chunk runs two gates.

The gate is short, so its traced time is the mean over back-to-back replays: trace launch and sync are over a quarter
of a single replay's time. The per-op device breakdown is informational. Traced and eager outputs must agree at
PCC >= 0.9999.
"""

import time

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners.runner_utils import TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gates
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.measure.gate import MODES, gate
from models.demos.deepseek_v3_d_p.tests.measure.report import report_timings
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import BOX, CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.measure.timing import free
from tt_py_test_utils_common.measure.trace import TracedStep, measure_host
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

GATES_PER_CHUNK = 2  # gate 1 on G1, gate 2 on G2
INPUT_SEED = 7
_WARMUP = 3  # Warm the program cache before profiling.
_TRACED_SAMPLES, _REPLAYS = 5, 20  # Each traced sample is the mean of _REPLAYS replays.
CASE = "glm_5_4-damp_gate_scalar"
SCENARIO = f"chunk{CHUNK_TOKENS}"
# Galaxy 14 kW (untraced, traced) in ms, from local runs on one host. That host ran the previous gate about 20% slower
# untraced than its target, so SC1 CI may need a re-centre.
_TARGETS_MS = {"Galaxy": {CASE: (0.650, 0.106)}}
PERF_TARGETS_MS = {
    (case, box, SCENARIO, mode): ms
    for box, rows in _TARGETS_MS.items()
    for case, row in rows.items()
    for mode, ms in zip(MODES, row)
}
MARGIN_OVERRIDES = {(CASE, "Galaxy", SCENARIO, "untraced"): 0.08}
# First match wins. Count the norm's stats all-gather under norm.
_STAGES = (
    ("norm", ("rmsnorm", "rms_norm", "layernorm", "layer_norm", "pre_all_gather", "post_all_gather")),
    ("all_gather", ("all_gather", "ccl", "minimal_default", "fabric")),
    ("matmul", ("matmul", "bmm", "mcast")),
)


def _stage(kernel_sources) -> str:
    text = " ".join(kernel_sources).replace("\\", "/").lower()
    for stage, needles in _STAGES:
        if any(n in text for n in needles):
            return stage
    return "mix"  # sum, add + sigmoid, lerp


def _inputs(hidden):
    """Draw bf16 gate inputs x_{k-1} and h_k with shape [1, 1, CHUNK_TOKENS, hidden]."""
    g = torch.Generator().manual_seed(INPUT_SEED)
    common = torch.randn(hidden, generator=g)
    x = 0.5 * common + torch.randn(1, 1, CHUNK_TOKENS, hidden, generator=g)
    h = x + 0.5 * torch.randn(1, 1, CHUNK_TOKENS, hidden, generator=g)
    return x.to(torch.bfloat16), h.to(torch.bfloat16)


def _to_device(mesh_device, t):
    return ttnn.from_torch(
        t,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(-2, -1)),
    )


def _op_times(mesh_device, step):
    """Return (stage, kernel, slowest-chip time in ns) for each eager program in dispatch order."""
    out, per_program = profile_realtime_program_merged(mesh_device, step)
    free(out)
    ops = []
    for entry in per_program.values():
        names = sorted({s.replace("\\", "/").rsplit("/", 1)[-1] for s in entry["kernel_sources"]})
        ops.append((_stage(entry["kernel_sources"]), ",".join(names), entry["duration_ns"]))
    return ops


def _traced_ms(mesh_device, step):
    """Host ms per replay: _TRACED_SAMPLES means over _REPLAYS back-to-back replays through one sync."""
    samples = []
    with TracedStep(mesh_device, step) as traced:
        traced.capture()
        traced.replay()
        for _ in range(_TRACED_SAMPLES):
            t0 = time.perf_counter()
            for _ in range(_REPLAYS):
                traced.replay(sync=False)
            ttnn.synchronize_device(mesh_device)
            samples.append((time.perf_counter() - t0) / _REPLAYS * 1e3)
    return samples


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(trace_region_size=64 * 1024 * 1024),
            marks=[
                pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
                pytest.mark.skipif(BOX is None or BOX.name != "Galaxy", reason="the GLM-5.4 loop stage is Galaxy 8x4"),
            ],
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_glm54_damp_gate_perf(request, mesh_device, device_params):
    require_high_power("GLM-5.4 damp gate perf")
    require_realtime_profiler("the damp gate per-op device times")
    config = glm_5_4_hf_config()
    hidden = config.hidden_size
    gate_weights = synthetic_gates(hidden, 1, seed=GLM54_SYNTHETIC_SEED)[0]
    tt_gate = TtDampGate(
        mesh_device,
        gate_weights,
        eps=config.rms_norm_eps,
        tp_axis=TP_AXIS,
        num_links=2,
        topology=per_axis_topology(device_params["fabric_config"])[TP_AXIS],
    )
    x, h = _inputs(hidden)
    tt_x, tt_h = _to_device(mesh_device, x), _to_device(mesh_device, h)

    def step():
        return tt_gate(tt_x, tt_h)

    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    label = f"damp gate 8x4 chunk {CHUNK_TOKENS}"
    print(f"{label} host: {clock.status}")

    for _ in range(_WARMUP):
        free(step())
    ttnn.synchronize_device(mesh_device)
    ops = _op_times(mesh_device, step)
    by_stage = {}
    for stage, _, ns in ops:
        by_stage[stage] = by_stage.get(stage, 0.0) + ns
    for i, (stage, name, ns) in enumerate(ops):
        print(f"{label} op {i:2d} [{stage}] {name}: {ns / 1e3:.1f} us")
    print(
        f"{label} stages (sum of per-program slowest-chip times, us): "
        + ", ".join(f"{k} {v / 1e3:.1f}" for k, v in by_stage.items())
        + f"; total {sum(by_stage.values()) / 1e3:.1f}"
    )

    untraced, _, trace_pcc = measure_host(mesh_device, step)
    traced = _traced_ms(mesh_device, step)

    def chunk_metrics(mode, measured):
        per_chunk = GATES_PER_CHUNK * measured
        print(f"{label} {mode}: {measured:.3f} ms per gate, {per_chunk:.3f} ms per chunk ({GATES_PER_CHUNK} gates)")
        return {"ms_per_chunk": per_chunk}

    results = report_timings(
        label,
        key=(CASE, BOX.name, SCENARIO),
        samples={"untraced": untraced, "traced": traced},
        targets=PERF_TARGETS_MS,
        margins=MARGIN_OVERRIDES,
        run_name=f"{CASE.replace('-', '_')}_{BOX.name.lower()}",
        mode_metrics=chunk_metrics,
        metadata={
            "mesh": "8x4",
            "chunk_tokens": CHUNK_TOKENS,
            "fabric": device_params["fabric_config"].name,
            "stage_us": {k: v / 1e3 for k, v in by_stage.items()},
            "trace_pcc": trace_pcc,
        },
    )
    gate(label, results, trace_pcc=trace_pcc)
