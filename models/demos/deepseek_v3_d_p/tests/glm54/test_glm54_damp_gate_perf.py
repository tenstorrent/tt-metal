# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one GLM-5.4 damp gate on a 5,120-token chunk. Each chunk runs two gates.

Only the scalar gate has host-time targets. The production gate width is unknown (A1),
so per-channel timings and the per-op device breakdown are informational.
Both widths require traced and eager outputs to agree at PCC >= 0.9999.
"""

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners.runner_utils import TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gates
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import BOX, CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import MODES
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

GATES_PER_CHUNK = 2  # gate 1 on G1, gate 2 on G2
INPUT_SEED = 7
_WARMUP = 3  # Warm the program cache before profiling.
CASES = {"scalar": "glm_5_4-damp_gate_scalar", "per_channel": "glm_5_4-damp_gate_per_channel"}
SCENARIO = f"chunk{CHUNK_TOKENS}"
# Midpoint (untraced, traced) ms over two local 14 kW Galaxy runs. Earlier untraced runs varied by 6.7%.
_TARGETS_MS = {"Galaxy": {CASES["scalar"]: (0.804, 0.52)}}
PERF_TARGETS_MS = {
    (case, box, SCENARIO, mode): ms
    for box, rows in _TARGETS_MS.items()
    for case, row in rows.items()
    for mode, ms in zip(MODES, row)
}
MARGIN_OVERRIDES = {(CASES["scalar"], "Galaxy", SCENARIO, "untraced"): 0.08}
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
    return "mix"  # add, sigmoid, typecast, subtract, multiply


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


@pytest.mark.parametrize("width", ["scalar", "per_channel"])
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
def test_glm54_damp_gate_perf(request, mesh_device, device_params, width):
    require_realtime_profiler("the damp gate per-op device times")
    config = glm_5_4_hf_config()
    hidden = config.hidden_size
    gate_weights = synthetic_gates(hidden, 1, seed=GLM54_SYNTHETIC_SEED, per_channel=width == "per_channel")[0]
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
    label = f"damp gate {width} (width {tt_gate.width}) 8x4 chunk {CHUNK_TOKENS}"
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

    untraced, traced, trace_pcc = measure_host(mesh_device, step)
    samples = {"untraced": untraced, "traced": traced}
    case = CASES[width]
    results = {}
    for mode in MODES:
        measured = min(samples[mode])
        target = PERF_TARGETS_MS.get((case, BOX.name, SCENARIO, mode)) if width == "scalar" else None
        margin = MARGIN_OVERRIDES.get((case, BOX.name, SCENARIO, mode), MARGIN[mode])
        results[mode] = (samples[mode], measured, target, margin)
        print(
            f"{label} {mode}: {measured:.3f} ms per gate, {GATES_PER_CHUNK * measured:.3f} ms per chunk "
            f"({GATES_PER_CHUNK} gates)"
        )
        emit_perf_metrics(
            f"{case.replace('-', '_')}_{BOX.name.lower()}_{mode}",
            f"{label} ({mode})",
            {
                "box": BOX.name,
                "scenario": SCENARIO,
                "mode": mode,
                "mesh": "8x4",
                "chunk_tokens": CHUNK_TOKENS,
                "width": tt_gate.width,
                "fabric": device_params["fabric_config"].name,
                "samples_ms": samples[mode],
                "measured_ms": measured,
                "ms_per_chunk": GATES_PER_CHUNK * measured,
                "stage_us": {k: v / 1e3 for k, v in by_stage.items()},
                "target_ms": target,
                "margin_pct": margin * 100.0,
                "within_band": target is not None and band_failure(mode, measured, target, margin) is None,
                "trace_pcc": trace_pcc,
            },
        )
    gate(label, results, trace_pcc=trace_pcc)
