# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time perf gates for ttnn.experimental.all_to_all_matmul on a Blackhole QuietBox 2.

The two MLA call sites of Kimi K3.1 and GLM-5.3 at production precision, the whole box as a 1x4 ring:
  qstem     forward direction in q-stem mode: the unsplit q_b_proj output (1, 1, S, Hl*(K+R)) per device through the
            exchange and wkv_b1 (bfloat16) in one call, the caller's resources, prefix in L1 (DRAM above 40 MiB, as
            the model places it), rope_seq in DRAM.
  converse  the converse direction: sparse_sdpa's output (1, H, T, 512) per device through wkv_b2 (bfloat8_b) and the
            exchange back to heads.
At the per-device shapes of three 4x4-stage chunks: 2560 tokens (S = 640, T = 160: also the 8x4 at 5120), 10240 (S =
2560, T = 640) and 512 (S = 128, T = 32).
Each with its input interleaved in DRAM or in L1, on a ring (FABRIC_2D_TORUS_XY, topology=Ring) and on a line (the 1x4
[LINE, LINE] descriptor under FABRIC_2D, topology=Linear; see test_all_to_all_matmul_line_bh.py: a separate pytest
process with TT_MESH_GRAPH_DESC_PATH set, where the ring cases skip, as the line cases do without it). The model places both inputs in interleaved L1 whenever they fit (the
q_b_proj output and sparse_sdpa's row-major output, both under its 16 MiB cap at these shapes), so the l1 cases are the
model's call.
Each case: an eager call (compile; output checked), one traced call, one discarded replay, then REPLAYS back-to-back
replays in one real-time profiler window; the gate is the median device time of the op's program (the slowest device
per replay) at most MARGIN[pass] above the case's expected time. It fails only on a regression: a box faster than the
one the numbers come from passes, and a case more than its margin faster is logged so its number can be tightened.
"""

import statistics

import pytest
import torch
from loguru import logger

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import (
    CLUSTER_AXIS,
    G,
    GLM,
    KIMI,
    MESH,
    compute_config,
    qstem_inputs,
    qstem_reference,
    qstem_to_mesh,
    ring_device_params,
    weight_to_mesh,
)
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_line_bh import (
    line_descriptor_set,
    line_device_params,
)
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher

REPLAYS = 10
# The ring q-stem's median moves by up to ~10% between replays and CI boxes (three QB2s, Dec 2-3); the converse and
# the 512-token cases stay within ~1-2%. The cause of the q-stem spread is not yet understood.
MARGIN = {"qstem": 0.15, "converse": 0.05}
TRACE_REGION_BYTES = 1 << 20
QSTEM_KERNEL = "all_to_all_matmul/device/kernels/all_to_all_matmul_reader.cpp"
CONVERSE_KERNEL = "all_to_all_matmul/device/kernels/converse_reader.cpp"

# Per-chip shapes of a 4x4 prefill stage's chunk: 2560 tokens (the default case names, S = 640 rows per device into
# the q-stem, T = 160 into the converse), 10240 tokens (_10k: S = 2560, T = 640) and 512 tokens (_512: S = 128, T = 32).
# The 8x4 Galaxy at 5120 tokens runs the default shapes too.
CHUNK_ROWS = {"": 640, "_10k": 2560, "_512": 128}  # q-stem rows per device in; the converse takes a quarter
QSTEM_CASES = {
    f"{name}{suffix}": shape[:4] + (rows,)
    for name, shape in (("kimi_k31", KIMI), ("glm_53", GLM))
    for suffix, rows in CHUNK_ROWS.items()
}
# (attn per device, W with all heads)
CONVERSE_CASES = {
    f"{name}{suffix}": ((1, heads, rows // G, 512), (1, heads, 512, v))
    for name, heads, v in (("kimi_k31", 96, 128), ("glm_53", 64, 256))
    for suffix, rows in CHUNK_ROWS.items()
}

INPUT_BUFFERS = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}

# Expected device time [ns] per (topology, pass, case, input buffer): medians of back-to-back traced replays on a QuietBox 2,
# at the fabric payload ring_device_params opens. The ring q-stem cases: the mean of three runs on a local QuietBox 2 at
# b9e71cc0e17 (Dec 4), the box as a straight 1x4 ring (bh_qb_1_4_ring_ring.textproto, antipode split over both directions).
# The ring converse and line cases: from the Blackhole E2E job (bh-qb2-ttnn-all-to-all-matmul; the ring on the default 2x2
# view), the 2560-token ring converse from one CI run, the 512- and 10240-token ring converse from run 46935477845, every
# line case from run 46944779850; local runs at b9e71cc0e17 stay within about 5% of them. Cases without an entry measure
# and skip.
EXPECTED_NS = {
    ("ring", "qstem", "kimi_k31", "dram"): 76_000,
    ("ring", "qstem", "glm_53", "dram"): 60_400,
    ("ring", "converse", "kimi_k31", "dram"): 67_200,
    ("ring", "converse", "glm_53", "dram"): 80_900,
    ("ring", "qstem", "kimi_k31", "l1"): 71_000,
    ("ring", "qstem", "glm_53", "l1"): 56_800,
    ("ring", "converse", "kimi_k31", "l1"): 69_400,
    ("ring", "converse", "glm_53", "l1"): 81_000,
    ("ring", "qstem", "kimi_k31_512", "dram"): 38_000,
    ("ring", "qstem", "kimi_k31_512", "l1"): 37_100,
    ("ring", "qstem", "glm_53_512", "dram"): 36_200,
    ("ring", "qstem", "glm_53_512", "l1"): 35_100,
    ("ring", "converse", "kimi_k31_512", "dram"): 31_400,
    ("ring", "converse", "kimi_k31_512", "l1"): 26_200,
    ("ring", "converse", "glm_53_512", "dram"): 35_100,
    ("ring", "converse", "glm_53_512", "l1"): 31_000,
    ("ring", "converse", "kimi_k31_10k", "dram"): 221_000,
    ("ring", "converse", "kimi_k31_10k", "l1"): 240_400,
    ("ring", "converse", "glm_53_10k", "dram"): 308_900,
    ("ring", "converse", "glm_53_10k", "l1"): 308_200,
    ("ring", "qstem", "glm_53_10k", "dram"): 231_300,
    ("ring", "qstem", "glm_53_10k", "l1"): 261_700,
    ("ring", "qstem", "kimi_k31_10k", "dram"): 361_400,
    ("ring", "qstem", "kimi_k31_10k", "l1"): 339_400,
    ("line", "converse", "glm_53", "dram"): 141_100,
    ("line", "converse", "glm_53", "l1"): 133_000,
    ("line", "qstem", "glm_53", "dram"): 100_800,
    ("line", "qstem", "glm_53", "l1"): 103_200,
    ("line", "converse", "glm_53_10k", "dram"): 503_100,
    ("line", "converse", "glm_53_10k", "l1"): 500_400,
    ("line", "qstem", "glm_53_10k", "dram"): 368_800,
    ("line", "qstem", "glm_53_10k", "l1"): 395_600,
    ("line", "converse", "glm_53_512", "dram"): 40_500,
    ("line", "converse", "glm_53_512", "l1"): 38_800,
    ("line", "qstem", "glm_53_512", "dram"): 36_500,
    ("line", "qstem", "glm_53_512", "l1"): 35_700,
    ("line", "converse", "kimi_k31", "dram"): 101_700,
    ("line", "converse", "kimi_k31", "l1"): 102_100,
    ("line", "qstem", "kimi_k31", "dram"): 118_400,
    ("line", "qstem", "kimi_k31", "l1"): 119_400,
    ("line", "converse", "kimi_k31_10k", "dram"): 376_200,
    ("line", "converse", "kimi_k31_10k", "l1"): 376_200,
    ("line", "qstem", "kimi_k31_10k", "dram"): 475_600,
    ("line", "qstem", "kimi_k31_10k", "l1"): 457_900,
    ("line", "converse", "kimi_k31_512", "dram"): 33_200,
    ("line", "converse", "kimi_k31_512", "l1"): 30_800,
    ("line", "qstem", "kimi_k31_512", "dram"): 36_100,
    ("line", "qstem", "kimi_k31_512", "l1"): 35_500,
}


# (device_params, topology): the ring runs without the line descriptor, the line only with it.
# Skipped at collection, before the mesh fixture opens a fabric the process's descriptor cannot bring up.
TOPOLOGIES = [
    pytest.param(
        ring_device_params(trace_region_size=TRACE_REGION_BYTES),
        "ring",
        id="ring",
        marks=pytest.mark.skipif(line_descriptor_set(), reason="ring cases run without the 1x4 line descriptor"),
    ),
    pytest.param(
        line_device_params(trace_region_size=TRACE_REGION_BYTES),
        "line",
        id="line",
        marks=pytest.mark.skipif(not line_descriptor_set(), reason="line cases run with the 1x4 line descriptor"),
    ),
]
TOPOLOGY = {"ring": ttnn.Topology.Ring, "line": ttnn.Topology.Linear}


def prefix_memory_config(shape):
    """The prefix where the model puts it (mla.py _early_q_wkv_b1_kwargs): L1 while the whole prefix (H, S/G, N) of a
    device fits in 40 MiB, else DRAM (the 10240-token chunk)."""
    H, K, R, N, S = shape
    return ttnn.L1_MEMORY_CONFIG if H * (S // G) * N * 2 <= 40 << 20 else ttnn.DRAM_MEMORY_CONFIG


def require_topology(topology):
    if (topology == "line") != line_descriptor_set():
        pytest.skip(f"{topology} cases run {'with' if topology == 'line' else 'without'} the 1x4 line descriptor")


def traced_device_ns(mesh_device, run_once, kernel, label):
    """Median over REPLAYS back-to-back replays of the op's program time (the slowest device per replay)."""
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = run_once()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:

        def replay():
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)

        replay()  # first-replay jitter
        ttnn.synchronize_device(mesh_device)

        def replays():
            for _ in range(REPLAYS):
                replay()

        # Every replay of a trace reports the same program id, so the replays are told apart per device by arrival
        # order: replay i is the i-th of each device's last REPLAYS records, its time the slowest device's.
        _, records = profile_realtime_program(mesh_device, replays, collect_all=True)
        per_chip = {}
        for record in records:
            if any(kernel in source.replace("\\", "/") for source in record["kernel_sources"]):
                per_chip.setdefault(record["chip_id"], []).append(record["duration_ns"])
        # The chips this process drives: all of them, except on a mesh two hosts share.
        num_chips = sum(1 for _ in mesh_device.get_view().get_local_mesh_coord_range())
        assert len(per_chip) == num_chips and all(REPLAYS <= len(d) <= REPLAYS + 1 for d in per_chip.values()), (
            f"expected {REPLAYS} all_to_all_matmul records on each of {num_chips} devices, got "
            f"{ {chip: len(d) for chip, d in per_chip.items()} }"
        )
        durations = [max(d[len(d) - REPLAYS + i] for d in per_chip.values()) for i in range(REPLAYS)]
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    return statistics.median(durations), durations, traced


def gate(label, median_ns, durations, expected_ns, margin):
    logger.info(
        f"A2AMM-PERF {label}: median {median_ns / 1e3:.2f} us over {REPLAYS} replays "
        f"(min {min(durations) / 1e3:.2f}, max {max(durations) / 1e3:.2f}), expected "
        f"{'none' if expected_ns is None else f'{expected_ns / 1e3:.2f} us'}"
    )
    if expected_ns is None:
        pytest.skip(f"{label}: no expected device time yet; measured {median_ns:.0f} ns")
    upper = expected_ns * (1 + margin)
    assert median_ns <= upper, (
        f"{label}: device time {median_ns:.0f} ns above {upper:.0f} ns (expected {expected_ns} ns + {margin:.0%}): "
        "a regression"
    )
    if median_ns < expected_ns * (1 - margin):
        logger.warning(
            f"{label}: device time {median_ns:.0f} ns is more than {margin:.0%} below the expected {expected_ns} ns; "
            "update the expected time if this box is the reference"
        )


@run_for_blackhole("all_to_all_matmul perf gates are Blackhole numbers")
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("LLK asserts perturb kernel timing; perf checks are not meaningful with them.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.parametrize("device_params, topology", TOPOLOGIES, indirect=["device_params"])
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize("input_buffer", INPUT_BUFFERS.keys())
@pytest.mark.parametrize("case_name", QSTEM_CASES.keys())
def test_qstem_perf(mesh_device, case_name, input_buffer, topology):
    require_topology(topology)
    require_realtime_profiler("all_to_all_matmul perf checks")
    shape = QSTEM_CASES[case_name]
    q, w = qstem_inputs(shape, seed=0)
    q_tt = qstem_to_mesh(q, mesh_device, memory_config=INPUT_BUFFERS[input_buffer])
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(
        cluster_axis=CLUSTER_AXIS,
        memory_config=prefix_memory_config(shape),
        compute_kernel_config=compute_config(),
        qk_rope_head_dim=shape[2],
        topology=TOPOLOGY[topology],
    )
    resources = ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, **kw)

    def run_once():
        return ttnn.experimental.all_to_all_matmul(
            q_tt, w_tt, resources=resources, rope_memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw
        )

    def check(prefix, rope_seq, tag):
        for d, (want_p, want_r) in enumerate(qstem_reference(q, w, shape)):
            got_p = ttnn.to_torch(ttnn.get_device_tensors(prefix)[d]).float()
            got_r = ttnn.to_torch(ttnn.get_device_tensors(rope_seq)[d])
            assert torch.equal(got_r.view(torch.int16), want_r.view(torch.int16)), f"{tag} device {d}: rope_seq"
            ok, pcc = comp_pcc(want_p, got_p, 0.999)
            assert ok, f"{tag} device {d}: prefix PCC {pcc}"

    prefix, rope_seq = run_once()  # compile + program cache
    ttnn.synchronize_device(mesh_device)
    check(prefix, rope_seq, "eager")
    ttnn.deallocate(prefix)
    ttnn.deallocate(rope_seq)

    label = f"qb2 {topology} qstem {case_name} {input_buffer} input"
    median_ns, durations, traced = traced_device_ns(mesh_device, run_once, QSTEM_KERNEL, label)
    check(*traced, "traced")
    for t in traced:
        ttnn.deallocate(t)
    gate(label, median_ns, durations, EXPECTED_NS.get((topology, "qstem", case_name, input_buffer)), MARGIN["qstem"])


@run_for_blackhole("all_to_all_matmul perf gates are Blackhole numbers")
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("LLK asserts perturb kernel timing; perf checks are not meaningful with them.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.parametrize("device_params, topology", TOPOLOGIES, indirect=["device_params"])
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize("input_buffer", INPUT_BUFFERS.keys())
@pytest.mark.parametrize("case_name", CONVERSE_CASES.keys())
def test_converse_perf(mesh_device, case_name, input_buffer, topology):
    require_topology(topology)
    require_realtime_profiler("all_to_all_matmul perf checks")
    attn_shape, w_shape = CONVERSE_CASES[case_name]
    H = attn_shape[1]
    torch.manual_seed(0)
    chips = [torch.randn(attn_shape, dtype=torch.float32).to(torch.bfloat16) for _ in range(G)]
    w = (torch.randn(w_shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    attn_tt = ttnn.from_torch(
        torch.cat(chips, dim=2),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=INPUT_BUFFERS[input_buffer],
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 2)),
    )
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat8_b)
    w_dev = ttnn.to_torch(ttnn.get_device_tensors(w_tt)[0]).to(torch.float64)
    hpc = H // G
    expected = []
    for r in range(G):
        heads = slice(r * hpc, (r + 1) * hpc)
        a = torch.cat([x[:, heads].to(torch.float64) for x in chips], dim=2)
        expected.append(torch.matmul(a, w_dev[:, heads]).to(torch.float32))

    kw = dict(
        cluster_axis=CLUSTER_AXIS,
        compute_kernel_config=compute_config(),
        in_dim=2,
        out_dim=1,
        topology=TOPOLOGY[topology],
    )
    resources = ttnn.experimental.all_to_all_matmul_resources(attn_tt, w_tt, **kw)

    def run_once():
        return ttnn.experimental.all_to_all_matmul(attn_tt, w_tt, resources=resources, **kw)

    def check(out, tag):
        for r, t in enumerate(ttnn.get_device_tensors(out)):
            ok, pcc = comp_pcc(expected[r], ttnn.to_torch(t).float(), 0.9995)
            assert ok, f"{tag} device {r}: PCC {pcc}"

    out = run_once()  # compile + program cache
    ttnn.synchronize_device(mesh_device)
    check(out, "eager")
    ttnn.deallocate(out)

    label = f"qb2 {topology} converse {case_name} {input_buffer} input"
    median_ns, durations, traced = traced_device_ns(mesh_device, run_once, CONVERSE_KERNEL, label)
    check(traced, "traced")
    ttnn.deallocate(traced)
    gate(
        label,
        median_ns,
        durations,
        EXPECTED_NS.get((topology, "converse", case_name, input_buffer)),
        MARGIN["converse"],
    )
