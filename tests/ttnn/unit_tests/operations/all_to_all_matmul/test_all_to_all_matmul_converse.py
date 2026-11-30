# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.all_to_all_matmul in the converse direction (in_dim=2, out_dim=1): the per-head matmul first, then
sequence-sharded -> head-sharded over the ring (MLA's sparse_sdpa output through wkv_b2 in one op; migrated from the
code-gen a2a_wkv_b2 op, whose unit and pre-migration tests these are).

For the chip at ring position r along cluster_axis (n = 4 chips), with attn_j the input of ring chip j:
    out_r[0, h, T*j + t, :] = attn_j[0, H/n*r + h, t, :] @ W[0, H/n*r + h, :, :]
attn (1, 96, 160, 512) bf16 ROW_MAJOR DRAM per chip (all heads, its own tokens); W (1, 96, 512, 128) bf8_b TILE DRAM,
ALL heads, replicated. Output (1, 24, 640, 128) bf8_b TILE L1 interleaved.

Gate (the a2a_wkv_b2 golden suite's): PCC >= 0.9995 over all chips against an fp64 torch reference built from the
bfloat8_b W the device holds, plus a least-squares scale bound (PCC is blind to a uniform scale error).

Mesh: a 1x4 ring under FABRIC_2D_TORUS_XY (on a LoudBox: one 2x2 half, TT_VISIBLE_DEVICES=0,1,2,3, opened as 1x4; the
fabric falls back to a 2x2 mesh and the op folds the ring onto it). Timing tests print CONVERSE_TIMING lines.
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params

MESH = (1, 4)
CLUSTER_AXIS = 1
NUM_LINKS = 2
N = MESH[CLUSTER_AXIS]
ATTN_SHAPE = (1, 96, 160, 512)
W_SHAPE = (1, 96, 512, 128)
PCC = 0.9995  # eval/golden_tests/a2a_wkv_b2/helpers.py TOLERANCES[(bfloat8_b, False)]
SCALE_BOUND = 0.03
WEIGHT_SCALE = 0.05  # keeps |out| ~ 1 for unit-variance attn over L = 512

MESH_PARAMS = [pytest.param(MESH, torus_xy_device_params(), id="ring4")]
TRACE_MESH_PARAMS = [pytest.param(MESH, torus_xy_device_params(trace_region_size=1 << 20), id="ring4-trace")]

_mesh = pytest.mark.parametrize("mesh_device, device_params", MESH_PARAMS, indirect=True)
_trace_mesh = pytest.mark.parametrize("mesh_device, device_params", TRACE_MESH_PARAMS, indirect=True)


def compute_config(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest_acc_en
    cfg.math_approx_mode = False
    return cfg


def converse(attn, w, **kwargs):
    kwargs.setdefault("cluster_axis", CLUSTER_AXIS)
    return ttnn.all_to_all_matmul(attn, w, in_dim=2, out_dim=1, **kwargs)


# --------------------------------------------------------------------------- inputs and reference


def host_attn(seed, *, shape=ATTN_SHAPE, scale=1.0):
    """One distinct bf16 attn per chip, ring order (a misrouted block cannot pass)."""
    g = torch.Generator().manual_seed(1000 + seed)
    return [(torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16) for _ in range(N)]


def host_weight(seed, *, shape=W_SHAPE):
    g = torch.Generator().manual_seed(2000 + seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * WEIGHT_SCALE).to(torch.bfloat16)


def attn_to_mesh(chips, mesh_device, *, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mem=None):
    """Chip c of the 1x4 mesh gets chips[c] (sequence-sharded along the ring, as MLA's sparse_sdpa output is)."""
    return ttnn.from_torch(
        torch.cat(chips, dim=2),
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=mem or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 2)),
    )


def weight_to_mesh(w, mesh_device, *, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mem=None):
    return ttnn.from_torch(
        w,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=mem or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def reference(chips, w_dev):
    """fp64 reference per ring position r (fp32)."""
    hpc = chips[0].shape[1] // N
    w64 = w_dev.to(torch.float64)
    outs = []
    for r in range(N):
        heads = slice(r * hpc, (r + 1) * hpc)
        attn = torch.cat([x[:, heads].to(torch.float64) for x in chips], dim=2)
        outs.append(torch.matmul(attn, w64[:, heads]).to(torch.float32))
    return outs


class Case:
    def __init__(
        self, mesh_device, seed, *, scale=1.0, attn_kw=None, w_kw=None, attn_shape=ATTN_SHAPE, w_shape=W_SHAPE
    ):
        self.attn_shape, self.w_shape = attn_shape, w_shape
        self.chips = host_attn(seed, shape=attn_shape, scale=scale)
        self.w = host_weight(seed, shape=w_shape)
        self.attn_tt = attn_to_mesh(self.chips, mesh_device, **(attn_kw or {}))
        self.w_tt = weight_to_mesh(self.w, mesh_device, **(w_kw or {}))
        self._expected = None

    def expected(self):
        if self._expected is None:
            w_dev = ttnn.to_torch(ttnn.get_device_tensors(self.w_tt)[0])  # the bfloat8_b values the op multiplies
            self._expected = reference(self.chips, w_dev)
        return self._expected


def read_back(t):
    return [ttnn.to_torch(x).to(torch.float32) for x in ttnn.get_device_tensors(t)]


def addresses(t):
    return tuple(x.buffer_address() for x in ttnn.get_device_tensors(t))


def _pcc(a, b):
    a, b = a.flatten().to(torch.float64), b.flatten().to(torch.float64)
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float("nan")


def check_output(out, case, tag=""):
    want = [1, case.attn_shape[1] // N, case.attn_shape[2] * N, case.w_shape[-1]]
    assert list(out.shape) == want, f"{tag} shape {list(out.shape)} != {want}"
    assert out.dtype == ttnn.bfloat8_b
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.L1 and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc
    actual = read_back(out)
    expected = case.expected()
    assert len(actual) == N
    for i, a in enumerate(actual):
        assert torch.isfinite(a).all(), f"{tag} chip {i}: non-finite output"
    a_all, e_all = torch.stack(actual), torch.stack(expected)
    pcc = _pcc(a_all, e_all)
    per_chip = [_pcc(a, e) for a, e in zip(actual, expected)]
    assert pcc >= PCC, f"{tag} PCC {pcc:.6f} < {PCC}; per chip {per_chip}"
    a64, e64 = a_all.to(torch.float64).flatten(), e_all.to(torch.float64).flatten()
    slope = float((a64 @ e64) / (e64 @ e64))
    assert abs(slope - 1.0) < SCALE_BOUND, f"{tag} output/reference scale {slope:.4f}"
    print(f"CONVERSE_PCC {tag} all-chip PCC {pcc:.6f} min per-chip {min(per_chip):.6f} scale {slope:.4f}")
    return actual


def assert_inputs_untouched(case):
    for i, got in enumerate(read_back(case.attn_tt)):
        assert torch.equal(got, case.chips[i].to(torch.float32)), f"chip {i}: attn modified by the op"


# --------------------------------------------------------------------------- correctness


@_mesh
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_converse_vs_reference(mesh_device, device_params, seed):
    case = Case(mesh_device, seed)
    out = converse(case.attn_tt, case.w_tt)
    assert tuple(out.device().shape) == MESH
    check_output(out, case, tag=f"seed{seed}")
    assert_inputs_untouched(case)


# Shapes beyond Kimi K3.1's: the contract is generic (H divisible by the ring, T/L/V tile-aligned, V <= 256).
CONVERSE_SHAPES = [
    pytest.param((1, 64, 160, 512), (1, 64, 512, 256), id="glm5_3"),  # GLM-5.3: 64 heads, v_head_dim 256
    pytest.param((1, 128, 160, 512), (1, 128, 512, 128), id="h128"),
    pytest.param((1, 96, 128, 512), (1, 96, 512, 64), id="t128_v64"),
    pytest.param((1, 32, 64, 256), (1, 32, 256, 192), id="small_h32_v192"),
    pytest.param((1, 8, 32, 512), (1, 8, 512, 128), id="tiny_h8_t32"),
    pytest.param((1, 64, 320, 512), (1, 64, 512, 256), id="glm_t320"),
]


@_mesh
@pytest.mark.parametrize("attn_shape, w_shape", CONVERSE_SHAPES)
def test_converse_shapes(mesh_device, device_params, attn_shape, w_shape):
    case = Case(mesh_device, 5, attn_shape=attn_shape, w_shape=w_shape)
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case, tag=f"{attn_shape}x{w_shape}")
    out2 = converse(case.attn_tt, case.w_tt)
    for chip, (a, b) in enumerate(zip(read_back(out), read_back(out2))):
        assert torch.equal(a, b), f"chip {chip}: back-to-back differs"


@_mesh
@pytest.mark.parametrize(
    "scale, kwargs",
    [
        (1.0, {"num_links": NUM_LINKS, "topology": ttnn.Topology.Ring}),
        (1.0, {"memory_config": ttnn.L1_MEMORY_CONFIG}),
        (0.01, {"num_links": NUM_LINKS, "compute_kernel_config": compute_config()}),
        (8.0, {"compute_kernel_config": compute_config()}),
        (1.0, {"compute_kernel_config": compute_config(ttnn.MathFidelity.HiFi4)}),
    ],
    ids=["kw_links_topology", "kw_l1_memory_config", "small_values", "large_values", "hifi4"],
)
def test_converse_keywords_and_values(mesh_device, device_params, scale, kwargs):
    case = Case(mesh_device, 3, scale=scale)
    out = converse(case.attn_tt, case.w_tt, **kwargs)
    check_output(out, case, tag=f"scale{scale}")


@_mesh
def test_converse_back_to_back_bit_identical(mesh_device, device_params):
    """Two input sets alternately: each call matches its reference and is bit-identical to the first call on the same
    inputs (the per-mesh semaphores and block counters reset, nothing leaks between calls)."""
    sets = [Case(mesh_device, s) for s in (60, 61)]
    first = []
    for case in sets:
        out = converse(case.attn_tt, case.w_tt)
        first.append(check_output(out, case))
        ttnn.deallocate(out)
    for i in range(6):
        k = i % 2
        out = converse(sets[k].attn_tt, sets[k].w_tt)
        got = read_back(out)
        ttnn.deallocate(out)
        for chip, (a, b) in enumerate(zip(got, first[k])):
            assert torch.equal(a, b), f"call {i}: chip {chip} differs from the first call on input set {k}"


@_mesh
def test_converse_and_forward_share_the_mesh(mesh_device, device_params):
    """Both directions on one mesh, interleaved: two cached programs, each still correct (separate semaphores)."""
    case = Case(mesh_device, 5)
    torch.manual_seed(7)
    x = torch.randn(1, 96, 640, 128).to(torch.bfloat16)  # forward: (1, Hl=24, S=640, K=128) per chip
    wf = (torch.randn(1, 96, 128, 512) / 128**0.5).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 1)),
    )
    wf_tt = weight_to_mesh(wf, mesh_device, dtype=ttnn.bfloat16)
    mesh_device.enable_program_cache()
    n0 = mesh_device.num_program_cache_entries()
    fwd_first = None
    for i in range(3):
        out_c = converse(case.attn_tt, case.w_tt)
        check_output(out_c, case, tag=f"interleaved {i}")
        out_f = ttnn.all_to_all_matmul(x_tt, wf_tt, cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config())
        got = read_back(out_f)
        if fwd_first is None:
            fwd_first = got
            Mq = 640 // N
            for q in range(N):
                a = torch.cat([x[:, 24 * p : 24 * (p + 1), q * Mq : (q + 1) * Mq] for p in range(N)], dim=1).float()
                assert _pcc(got[q], a @ wf.float()) > 0.999, f"forward device {q}"
        else:
            for a, b in zip(got, fwd_first):
                assert torch.equal(a, b), "forward output changed after a converse call"
        ttnn.deallocate(out_c)
        ttnn.deallocate(out_f)
    assert mesh_device.num_program_cache_entries() - n0 == 2, "one program per direction"


# --------------------------------------------------------------------------- program cache


@_mesh
def test_converse_cache_miss_then_hits_on_fresh_buffers(mesh_device, device_params):
    """New attn AND new W per call, all alive: one program, each hit reads the current inputs, writes the current
    output (buffer bindings patched on the merged program)."""
    mesh_device.enable_program_cache()
    mesh_device.clear_program_cache()
    cases, outs = [], []
    for i, seed in enumerate((10, 11, 12)):
        case = Case(mesh_device, seed)
        case.expected()
        before = mesh_device.num_program_cache_entries()
        out = converse(case.attn_tt, case.w_tt)
        added = mesh_device.num_program_cache_entries() - before
        assert added == (1 if i == 0 else 0), f"call {i}: added {added} cache entries"
        cases.append(case)
        outs.append(out)
    for prev, cur in zip(cases, cases[1:]):
        assert set(addresses(prev.attn_tt)).isdisjoint(addresses(cur.attn_tt))
    for case, out in zip(cases, outs):
        check_output(out, case)
    assert mesh_device.num_program_cache_entries() == 1


@_mesh
def test_converse_cache_hit_same_buffers_new_data(mesh_device, device_params):
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 20)
    out1 = converse(case.attn_tt, case.w_tt)
    check_output(out1, case)
    n1 = mesh_device.num_program_cache_entries()
    case.chips = host_attn(21)
    case._expected = None
    before = addresses(case.attn_tt)
    ttnn.copy_host_to_device_tensor(_attn_host(case.chips, mesh_device), case.attn_tt)
    assert addresses(case.attn_tt) == before
    out2 = converse(case.attn_tt, case.w_tt)
    assert mesh_device.num_program_cache_entries() == n1
    check_output(out2, case)


def _attn_host(chips, mesh_device):
    return ttnn.from_torch(
        torch.cat(chips, dim=2),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 2)),
    )


@_mesh
def test_converse_cache_configs(mesh_device, device_params):
    """None == the explicit default (HiFi2, 16-bit DEST): one program; math_fidelity selects a program (HiFi2 ->
    HiFi4 -> HiFi2 = miss, miss, hit)."""
    mesh_device.enable_program_cache()
    mesh_device.clear_program_cache()
    seq = [(None, 1), (compute_config(), 0), (None, 0), (compute_config(ttnn.MathFidelity.HiFi4), 1)]
    seq.append((compute_config(), 0))
    for i, (cfg, want) in enumerate(seq):
        case = Case(mesh_device, 30 + i)
        before = mesh_device.num_program_cache_entries()
        kwargs = {} if cfg is None else {"compute_kernel_config": cfg}
        out = converse(case.attn_tt, case.w_tt, **kwargs)
        assert mesh_device.num_program_cache_entries() - before == want, f"step {i}"
        check_output(out, case, tag=f"cfg step {i}")
    assert mesh_device.num_program_cache_entries() == 2


# --------------------------------------------------------------------------- trace


@_trace_mesh
def test_converse_trace_replay_follows_input_buffer(mesh_device, device_params):
    """Captured in a trace: replays match eager bit for bit, and after the input buffer is rewritten in place a replay
    computes from the new data (the cross-call semaphores reset inside the replayed program)."""
    case = Case(mesh_device, 70)
    eager = converse(case.attn_tt, case.w_tt)
    eager_host = check_output(eager, case)
    ttnn.deallocate(eager)

    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = converse(case.attn_tt, case.w_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        for replay in range(3):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            for chip, (a, b) in enumerate(zip(read_back(traced), eager_host)):
                assert torch.equal(a, b), f"replay {replay}: chip {chip} differs from eager"
        case.chips = host_attn(71)
        case._expected = None
        ttnn.copy_host_to_device_tensor(_attn_host(case.chips, mesh_device), case.attn_tt)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        check_output(traced, case, tag="replay after rewrite")
    finally:
        ttnn.release_trace(mesh_device, tid)


# --------------------------------------------------------------------------- contract errors

_BAD_INPUTS = [
    # (id, Case overrides, call kwargs, exception, message regex)
    ("attn_tokens_100", {"attn_shape": (1, 96, 100, 512)}, {}, ValueError, "(?i)tokens"),
    ("attn_latent_256", {"attn_shape": (1, 96, 160, 256)}, {}, ValueError, "(?i)attn|input"),
    ("attn_heads_92", {"attn_shape": (1, 92, 160, 512)}, {}, ValueError, "(?i)attn|input"),
    ("w_heads_24", {"w_shape": (1, 24, 512, 128)}, {}, ValueError, "(?i)\\bW\\b|weight"),
    ("w_v_288", {"w_shape": (1, 96, 512, 288)}, {}, ValueError, "(?i)\\bW\\b|weight"),
    ("cluster_axis_2", {}, {"cluster_axis": 2}, ValueError, "cluster_axis"),
    ("cluster_axis_neg1", {}, {"cluster_axis": -1}, ValueError, "cluster_axis"),
    ("ring_axis_not_4", {}, {"cluster_axis": 1 - CLUSTER_AXIS}, ValueError, "(?i)4 chips|ring|axis"),
    ("attn_in_l1", {"attn_kw": {"mem": ttnn.L1_MEMORY_CONFIG}}, {}, ValueError, "(?i)attn.*DRAM|DRAM"),
    ("w_in_l1", {"w_kw": {"mem": ttnn.L1_MEMORY_CONFIG}}, {}, ValueError, "(?i)DRAM"),
    ("num_links_1", {}, {"num_links": 1}, NotImplementedError, "num_links"),
    ("num_links_3", {}, {"num_links": 3}, NotImplementedError, "num_links"),
    ("attn_float32", {"attn_kw": {"dtype": ttnn.float32}}, {}, NotImplementedError, "dtype"),
    ("attn_tile_layout", {"attn_kw": {"layout": ttnn.TILE_LAYOUT}}, {}, NotImplementedError, "layout"),
    ("w_bfloat16", {"w_kw": {"dtype": ttnn.bfloat16}}, {}, NotImplementedError, "weight_dtype|dtype"),
    (
        "fp32_dest_acc",
        {},
        {"compute_kernel_config": compute_config(fp32_dest_acc_en=True)},
        NotImplementedError,
        "fp32_dest_acc_en",
    ),
    ("output_in_dram", {}, {"memory_config": ttnn.DRAM_MEMORY_CONFIG}, NotImplementedError, "memory_config"),
    ("topology_linear", {}, {"topology": ttnn.Topology.Linear}, NotImplementedError, "topology"),
]


@_mesh
@pytest.mark.parametrize("overrides, kwargs, exc, message", [pytest.param(*c[1:], id=c[0]) for c in _BAD_INPUTS])
def test_converse_refused(mesh_device, device_params, expect_error, overrides, kwargs, exc, message):
    """Every refusal, one fault at a time, raised before anything is compiled."""
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 80, **overrides)
    before = mesh_device.num_program_cache_entries()
    with expect_error(exc, message):
        converse(case.attn_tt, case.w_tt, **kwargs)
    assert mesh_device.num_program_cache_entries() == before, "a refused call compiled a program"


@_mesh
def test_converse_direction_and_mode_errors(mesh_device, device_params, expect_error):
    case = Case(mesh_device, 81)
    with expect_error(ValueError, "in_dim, out_dim"):
        ttnn.all_to_all_matmul(case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=2)
    with expect_error(ValueError, "in_dim, out_dim"):
        ttnn.all_to_all_matmul(case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=3, out_dim=1)
    with expect_error(ValueError, "q-stem"):
        converse(case.attn_tt, case.w_tt, qk_rope_head_dim=64)
    with expect_error(ValueError, "scratch_tensor"):
        converse(case.attn_tt, case.w_tt, scratch_tensor=case.w_tt)
    # a warmed op still refuses, and the next valid call hits and is right
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case)
    with expect_error(NotImplementedError, "num_links"):
        converse(case.attn_tt, case.w_tt, num_links=1)
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case)


# --------------------------------------------------------------------------- timing (LoudBox 1x4; not a gate)

TIMING_N = int(os.environ.get("CONVERSE_TIMING_N", 50))


@_trace_mesh
def test_converse_timing(mesh_device, device_params):
    """Per cached call: host time (device synchronized before and after, so only the host's own dispatch work is
    counted) and trace-replay wall time per call (dispatch off the critical path: close to the device time of the
    slowest chip plus cross-chip skew). No scratch or persistent tensor besides the op's own per-mesh semaphores."""
    case = Case(mesh_device, 90)
    for _ in range(3):
        ttnn.deallocate(converse(case.attn_tt, case.w_tt))
    host = []
    for _ in range(TIMING_N):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        out = converse(case.attn_tt, case.w_tt)
        host.append((time.perf_counter() - t0) * 1e6)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = converse(case.attn_tt, case.w_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(TIMING_N):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    replay_us = (time.perf_counter() - t0) / TIMING_N * 1e6
    check_output(traced, case, tag="timing trace")
    ttnn.release_trace(mesh_device, tid)
    print(
        f"CONVERSE_TIMING host per cached call: median {statistics.median(host):.1f} us, min {min(host):.1f} us "
        f"(n={TIMING_N}); trace replay {replay_us:.1f} us per call"
    )


KERNEL_DURATION = "DEVICE KERNEL DURATION [ns]"


@_trace_mesh
def test_converse_device_kernel_time(mesh_device, device_params):
    """DEVICE KERNEL DURATION per chip of one traced call (needs TT_METAL_DEVICE_PROFILER=1, TT_METAL_PROFILER_MID_RUN_DUMP=1,
    TT_METAL_PROFILER_CPP_POST_PROCESS=1)."""
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        pytest.skip("needs TT_METAL_DEVICE_PROFILER=1 (+ MID_RUN_DUMP, CPP_POST_PROCESS)")
    case = Case(mesh_device, 91)
    ttnn.deallocate(converse(case.attn_tt, case.w_tt))
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = converse(case.attn_tt, case.w_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.ReadDeviceProfiler(mesh_device)
    per_call = []
    for _ in range(10):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        ttnn.ReadDeviceProfiler(mesh_device)
        durs = []
        for _dev, ps in (ttnn.get_latest_programs_perf_data() or {}).items():
            for p in ps:
                d = p.program_analyses_results[KERNEL_DURATION].duration
                # On the LoudBox some worker columns report timestamps on another timer base, which makes the program
                # span meaningless; then read the per-core zones of generated/profiler/.logs/profile_log_device.csv.
                if 0 < d < 10**9:
                    durs.append(d / 1000.0)
        if durs:
            per_call.append(max(durs))
    ttnn.release_trace(mesh_device, tid)
    check_output(out, case, tag="profiled")
    if per_call:
        print(
            f"CONVERSE_TIMING device kernel (max over chips): median {statistics.median(per_call):.2f} us, "
            f"min {min(per_call):.2f} us ({len(per_call)} traced calls)"
        )
    else:
        print("CONVERSE_TIMING device kernel: program spans unusable (mixed core timer bases); see the device CSV")
