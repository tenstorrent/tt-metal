# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.all_to_all_matmul in the converse direction (in_dim=2, out_dim=1) on a Blackhole QuietBox 2: the
per-head matmul first, then sequence-sharded -> head-sharded over the ring (MLA's sparse_sdpa output through wkv_b2).

For the device at ring position r along cluster_axis (n = 4 devices), with attn_j the input of ring device j:
    out_r[0, h, T*j + t, :] = attn_j[0, H/n*r + h, t, :] @ W[0, H/n*r + h, :, :]
Kimi K3.1: attn (1, 96, 160, 512) bf16 ROW_MAJOR DRAM per device (all heads, its own tokens); W (1, 96, 512, 128) bf8_b
TILE DRAM, all heads, replicated; output (1, 24, 640, 128) bf8_b TILE L1 interleaved. GLM-5.3 and generic shapes too.

Gate: PCC >= 0.9995 over all devices against an fp64 torch reference built from the bfloat8_b W the device holds, plus
a least-squares scale bound (PCC is blind to a uniform scale error). The whole box runs as one 1x4 ring under
FABRIC_2D_TORUS_XY.
"""

from __future__ import annotations

import functools

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import (
    a2amm,
    forward_inputs,
    forward_to_mesh,
)
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import (
    weight_to_mesh as forward_weight_to_mesh,
)
from tt_py_test_utils_common.utility_functions import skip_for_wormhole_b0

MESH = (1, 4)
CLUSTER_AXIS = 1
NUM_LINKS = 2
N = MESH[CLUSTER_AXIS]
ATTN_SHAPE = (1, 96, 160, 512)
W_SHAPE = (1, 96, 512, 128)
PCC = 0.9995
SCALE_BOUND = 0.03
WEIGHT_SCALE = 0.05  # keeps |out| ~ 1 for unit-variance attn over L = 512

# Plumbing tests (cache, trace, topology, refusals): a small converse that still meets the contract.
SMALL = dict(attn_shape=(1, 16, 64, 512), w_shape=(1, 16, 512, 128))

_blackhole = skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
# Every test in this module runs on one shared 1x4 ring (conftest.a2amm_ring_mesh, opened once per module, with a
# trace region).
_mesh = pytest.mark.usefixtures("mesh_device")
_trace_mesh = _mesh


@pytest.fixture(scope="module")
def mesh_device(a2amm_ring_mesh):
    return a2amm_ring_mesh


def compute_config(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest_acc_en
    cfg.math_approx_mode = False
    return cfg


def converse(attn, w, **kwargs):
    kwargs.setdefault("cluster_axis", CLUSTER_AXIS)
    return a2amm(attn, w, in_dim=2, out_dim=1, **kwargs)


# --------------------------------------------------------------------------- inputs and reference


@functools.lru_cache(maxsize=None)  # shared across tests: callers must not modify the returned tensors
def host_attn(seed, *, shape=ATTN_SHAPE, scale=1.0):
    """One distinct bf16 attn per chip, ring order (a misrouted block cannot pass)."""
    g = torch.Generator().manual_seed(1000 + seed)
    return tuple((torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16) for _ in range(N))


@functools.lru_cache(maxsize=None)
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


def check_output(out, case, tag="", buffer=ttnn.BufferType.L1):
    want = [1, case.attn_shape[1] // N, case.attn_shape[2] * N, case.w_shape[-1]]
    assert list(out.shape) == want, f"{tag} shape {list(out.shape)} != {want}"
    assert out.dtype == ttnn.bfloat8_b
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == buffer and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc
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


@_blackhole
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
    pytest.param((1, 8, 32, 512), (1, 8, 512, 128), id="tiny_h8_t32", marks=pytest.mark.post_commit),
    pytest.param((1, 64, 320, 512), (1, 64, 512, 256), id="glm_t320"),
]


@_blackhole
@_mesh
@pytest.mark.parametrize("attn_shape, w_shape", CONVERSE_SHAPES)
def test_converse_shapes(mesh_device, device_params, attn_shape, w_shape):
    case = Case(mesh_device, 5, attn_shape=attn_shape, w_shape=w_shape)
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case, tag=f"{attn_shape}x{w_shape}")
    out2 = converse(case.attn_tt, case.w_tt)
    for chip, (a, b) in enumerate(zip(read_back(out), read_back(out2))):
        assert torch.equal(a, b), f"chip {chip}: back-to-back differs"


@_blackhole
@_mesh
def test_converse_shapes_on_one_mesh(mesh_device, device_params):
    """One mesh: 8 heads (one per worker core), then 256 (several per core: more block counters), then 8 again, each
    with its own resources; every call stays correct."""
    shapes = [
        ((1, 8, 32, 512), (1, 8, 512, 128)),
        ((1, 256, 32, 512), (1, 256, 512, 128)),
        ((1, 8, 32, 512), (1, 8, 512, 128)),
    ]
    for i, (attn_shape, w_shape) in enumerate(shapes):
        case = Case(mesh_device, 30 + i, attn_shape=attn_shape, w_shape=w_shape)
        out = converse(case.attn_tt, case.w_tt)
        check_output(out, case, tag=f"call {i}: H={attn_shape[1]}")
        ttnn.deallocate(out)


@_blackhole
@_mesh
@pytest.mark.parametrize(
    "scale, kwargs",
    [
        (1.0, {"num_links": NUM_LINKS, "topology": ttnn.Topology.Ring}),
        (1.0, {"memory_config": ttnn.L1_MEMORY_CONFIG}),
        (1.0, {"memory_config": ttnn.DRAM_MEMORY_CONFIG}),
        (0.01, {"num_links": NUM_LINKS, "compute_kernel_config": compute_config()}),
        (8.0, {"compute_kernel_config": compute_config()}),
        (1.0, {"compute_kernel_config": compute_config(ttnn.MathFidelity.HiFi4)}),
    ],
    ids=["kw_links_topology", "kw_l1_memory_config", "kw_dram_memory_config", "small_values", "large_values", "hifi4"],
)
def test_converse_keywords_and_values(mesh_device, device_params, scale, kwargs):
    case = Case(mesh_device, 3, scale=scale)
    out = converse(case.attn_tt, case.w_tt, **kwargs)
    buffer = kwargs.get("memory_config", ttnn.L1_MEMORY_CONFIG).buffer_type
    check_output(out, case, tag=f"scale{scale}", buffer=buffer)


@_blackhole
@_mesh
def test_converse_back_to_back_bit_identical(mesh_device, device_params):
    """Two input sets alternately: each call matches its reference and is bit-identical to the first call on the same
    inputs (the per-mesh semaphores and block counters reset, nothing leaks between calls)."""
    sets = [Case(mesh_device, s, **SMALL) for s in (60, 61)]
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


@_blackhole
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
    mesh_device.clear_program_cache()  # the shared mesh may already hold these programs
    n0 = mesh_device.num_program_cache_entries()
    fwd_first = None
    for i in range(3):
        out_c = converse(case.attn_tt, case.w_tt)
        check_output(out_c, case, tag=f"interleaved {i}")
        out_f = a2amm(x_tt, wf_tt, cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config())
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


@_blackhole
@_mesh
def test_converse_cache_miss_then_hits_on_fresh_buffers(mesh_device, device_params):
    """New attn AND new W per call, all alive: one program, each hit reads the current inputs, writes the current
    output (buffer bindings patched on the merged program)."""
    mesh_device.enable_program_cache()
    mesh_device.clear_program_cache()
    cases, outs = [], []
    for i, seed in enumerate((10, 11, 12)):
        case = Case(mesh_device, seed, **SMALL)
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


@_blackhole
@_mesh
def test_converse_cache_hit_same_buffers_new_data(mesh_device, device_params):
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 20, **SMALL)
    out1 = converse(case.attn_tt, case.w_tt)
    check_output(out1, case)
    n1 = mesh_device.num_program_cache_entries()
    case.chips = host_attn(21, shape=SMALL["attn_shape"])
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


@_blackhole
@_mesh
def test_converse_cache_configs(mesh_device, device_params):
    """None == the explicit default (HiFi2, 16-bit DEST): one program; math_fidelity selects a program (HiFi2 ->
    HiFi4 -> HiFi2 = miss, miss, hit)."""
    mesh_device.enable_program_cache()
    mesh_device.clear_program_cache()
    seq = [(None, 1), (compute_config(), 0), (None, 0), (compute_config(ttnn.MathFidelity.HiFi4), 1)]
    seq.append((compute_config(), 0))
    # One resources object for every call: the semaphores do not depend on the compute config, so only it decides.
    first = Case(mesh_device, 29, **SMALL)
    resources = ttnn.experimental.all_to_all_matmul_resources(
        first.attn_tt, first.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=1
    )
    for i, (cfg, want) in enumerate(seq):
        case = Case(mesh_device, 30 + i, **SMALL)
        before = mesh_device.num_program_cache_entries()
        kwargs = {} if cfg is None else {"compute_kernel_config": cfg}
        out = converse(case.attn_tt, case.w_tt, resources=resources, **kwargs)
        assert mesh_device.num_program_cache_entries() - before == want, f"step {i}"
        check_output(out, case, tag=f"cfg step {i}")
    assert mesh_device.num_program_cache_entries() == 2


# --------------------------------------------------------------------------- trace


@_blackhole
@_trace_mesh
def test_converse_trace_replay_follows_input_buffer(mesh_device, device_params):
    """Captured in a trace: replays match eager bit for bit, and after the input buffer is rewritten in place a replay
    computes from the new data (the cross-call semaphores reset inside the replayed program)."""
    case = Case(mesh_device, 70, **SMALL)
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
        case.chips = host_attn(71, shape=SMALL["attn_shape"])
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
    (
        "output_sharded",
        {},
        {"memory_config": ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG},
        NotImplementedError,
        "memory_config",
    ),
    ("topology_mesh", {}, {"topology": ttnn.Topology.Mesh}, NotImplementedError, "topology"),
    # Linear on this ring: the fabric routes the far end over the wrap link
    ("topology_linear_on_ring", {}, {"topology": ttnn.Topology.Linear}, ValueError, "does not wrap"),
]


@_blackhole
@_mesh
@pytest.mark.parametrize("overrides, kwargs, exc, message", [pytest.param(*c[1:], id=c[0]) for c in _BAD_INPUTS])
@pytest.mark.post_commit
def test_converse_refused(mesh_device, device_params, expect_error, overrides, kwargs, exc, message):
    """Every refusal, one fault at a time, raised before anything is compiled."""
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 80, **overrides)
    before = mesh_device.num_program_cache_entries()
    with expect_error(exc, message):
        converse(case.attn_tt, case.w_tt, **kwargs)
    assert mesh_device.num_program_cache_entries() == before, "a refused call compiled a program"


@_blackhole
@_mesh
@pytest.mark.post_commit
def test_converse_direction_and_mode_errors(mesh_device, device_params, expect_error):
    case = Case(mesh_device, 81, **SMALL)
    with expect_error(ValueError, "in_dim, out_dim"):
        a2amm(case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=2)
    with expect_error(ValueError, "in_dim, out_dim"):
        a2amm(case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=3, out_dim=1)
    with expect_error(ValueError, "q-stem"):
        converse(case.attn_tt, case.w_tt, qk_rope_head_dim=64)
    x, w = forward_inputs(1, 4, 256, 64, 128, seed=0)
    forward_resources = ttnn.experimental.all_to_all_matmul_resources(
        forward_to_mesh(x, mesh_device),
        forward_weight_to_mesh(w, mesh_device, ttnn.bfloat16),
        cluster_axis=CLUSTER_AXIS,
    )
    with expect_error(ValueError, "resources were made for in_dim=1, out_dim=2"):
        converse(case.attn_tt, case.w_tt, resources=forward_resources)
    with expect_error(ValueError, "concat_heads needs the converse"):
        ttnn.experimental.all_to_all_matmul(
            case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, resources=forward_resources, concat_heads=True
        )
    # a warmed op still refuses, and the next valid call hits and is right
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case)
    with expect_error(NotImplementedError, "num_links"):
        converse(case.attn_tt, case.w_tt, num_links=1)
    out = converse(case.attn_tt, case.w_tt)
    check_output(out, case)


@_blackhole
@_mesh
def test_converse_too_large_for_l1_refused(mesh_device, device_params, expect_error):
    """T=4096 tokens per chip (GLM-5.3 heads): the circular buffers alone (cb::OUT holds every output block of a core)
    exceed L1, so the call is refused up front, not at program creation, with the output in L1 or in DRAM."""
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 90, attn_shape=(1, 64, 4096, 512), w_shape=(1, 64, 512, 256))
    before = mesh_device.num_program_cache_entries()
    for mem in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
        with expect_error(NotImplementedError, "use fewer tokens per device"):
            converse(case.attn_tt, case.w_tt, memory_config=mem)
    assert mesh_device.num_program_cache_entries() == before, "a refused call compiled a program"


@_blackhole
@_mesh
def test_converse_output_topology(mesh_device, device_params):
    """The output is labelled head-sharded along the ring, as all_to_all_async_generic labels the same exchange
    (not the input's sequence sharding)."""
    case = Case(mesh_device, 91, **SMALL)
    out = converse(case.attn_tt, case.w_tt)
    chain = ttnn.experimental.all_to_all_async_generic(
        case.attn_tt, 2, 1, num_links=NUM_LINKS, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=CLUSTER_AXIS
    )
    got = [repr(p) for p in out.tensor_topology().placements()]
    want = [repr(p) for p in chain.tensor_topology().placements()]
    assert got == want, f"output {got}, the exchange gives {want}"


@_blackhole
@_mesh
@pytest.mark.post_commit
def test_converse_non_default_weight_tile_refused(mesh_device, device_params, expect_error):
    """The converse counts 32x32 bfloat8_b weight tiles: a 16x32-tile weight is refused, not misread."""
    case = Case(mesh_device, 92, **SMALL)
    w_small = ttnn.from_torch(
        case.w,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([16, 32]),
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with expect_error(NotImplementedError, "weight \\(in_dim=2, out_dim=1\\) tile="):
        converse(case.attn_tt, w_small)


@_blackhole
@_mesh
@pytest.mark.parametrize(
    "attn_shape, w_shape",
    [((1, 96, 160, 512), (1, 96, 512, 128)), ((1, 64, 160, 512), (1, 64, 512, 256))],
    ids=["kimi_k31", "glm_53"],
)
def test_converse_attn_in_l1(mesh_device, device_params, attn_shape, w_shape):
    """sparse_sdpa's output in interleaved L1 (as the model writes it when it fits): correct, and bit-identical to the
    same call with the attn in DRAM."""
    in_l1 = Case(mesh_device, 93, attn_shape=attn_shape, w_shape=w_shape, attn_kw={"mem": ttnn.L1_MEMORY_CONFIG})
    assert in_l1.attn_tt.memory_config().buffer_type == ttnn.BufferType.L1
    out_l1 = converse(in_l1.attn_tt, in_l1.w_tt)
    got_l1 = check_output(out_l1, in_l1, tag="attn in L1")
    in_dram = attn_to_mesh(in_l1.chips, mesh_device)
    out_dram = converse(in_dram, in_l1.w_tt)
    for chip, (a, b) in enumerate(zip(read_back(out_dram), got_l1)):
        assert torch.equal(a, b), f"chip {chip}: attn in L1 differs from attn in DRAM"


@_blackhole
@_mesh
@pytest.mark.parametrize(
    "attn_shape, w_shape",
    [((1, 96, 160, 512), (1, 96, 512, 128)), ((1, 64, 160, 512), (1, 64, 512, 256))],
    ids=["kimi_k31", "glm_53"],
)
def test_converse_output_in_dram(mesh_device, device_params, attn_shape, w_shape):
    """memory_config=DRAM: the output lands in DRAM-interleaved memory, correct, and bit-identical to the default L1
    output (the same tiles, only the destination addresses differ)."""
    case = Case(mesh_device, 94, attn_shape=attn_shape, w_shape=w_shape)
    out_dram = converse(case.attn_tt, case.w_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got_dram = check_output(out_dram, case, tag="output in DRAM", buffer=ttnn.BufferType.DRAM)
    out_l1 = converse(case.attn_tt, case.w_tt)
    for chip, (a, b) in enumerate(zip(read_back(out_l1), got_dram)):
        assert torch.equal(a, b), f"chip {chip}: the DRAM output differs from the L1 output"
    ttnn.deallocate(out_dram)
    ttnn.deallocate(out_l1)


@_blackhole
@_mesh
@pytest.mark.parametrize("row_blocks", [1, 2], ids=["rb1", "rb2-T192"])
@pytest.mark.parametrize("mem", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["l1", "dram"])
@pytest.mark.parametrize(
    "attn_shape, w_shape",
    [((1, 96, 160, 512), (1, 96, 512, 128)), ((1, 64, 160, 512), (1, 64, 512, 256))],
    ids=["kimi_k31", "glm_53"],
)
def test_converse_concat_heads(mesh_device, device_params, attn_shape, w_shape, mem, row_blocks):
    """concat_heads=True: (1, 1, T*G, H/G*V), bit-identical to nlp_concat_heads of the per-head output, labelled
    sharded along the width."""
    if row_blocks == 2:  # T/32 must split into the row blocks
        attn_shape = (*attn_shape[:2], 192, attn_shape[3])
    case = Case(mesh_device, 100, attn_shape=attn_shape, w_shape=w_shape)
    resources = ttnn.experimental.all_to_all_matmul_resources(
        case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=1, row_blocks=row_blocks
    )
    kw = dict(resources=resources, memory_config=mem, row_blocks=row_blocks)
    per_head = converse(case.attn_tt, case.w_tt, **kw)
    want = ttnn.experimental.nlp_concat_heads(per_head, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = converse(case.attn_tt, case.w_tt, concat_heads=True, **kw)
    hpc, rows = attn_shape[1] // N, attn_shape[2] * N
    assert list(out.shape) == [1, 1, rows, hpc * w_shape[-1]], list(out.shape)
    assert out.dtype == ttnn.bfloat8_b and out.memory_config().buffer_type == mem.buffer_type
    for chip, (a, b) in enumerate(zip(read_back(out), read_back(want))):
        assert torch.equal(a, b), f"chip {chip}: differs from nlp_concat_heads of the per-head output"
    placements = [repr(p) for p in out.tensor_topology().placements()]
    labels = ["PlacementReplicate()"] * len(placements)
    labels[CLUSTER_AXIS] = "PlacementShard(3)"
    assert placements == labels, f"not labelled width-sharded along the ring: {placements}"
    for t in (per_head, want, out):
        ttnn.deallocate(t)


@_blackhole
@_mesh
def test_converse_resources_from_larger_chunk(mesh_device, device_params):
    """Resources made for a larger chunk (more tokens per chip) serve smaller converse calls: correct, and
    bit-identical to the same call with its own resources."""
    kw = dict(cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=1, compute_kernel_config=compute_config())
    big = Case(mesh_device, 95, attn_shape=(1, 64, 320, 512), w_shape=(1, 64, 512, 256))
    big_res = ttnn.experimental.all_to_all_matmul_resources(big.attn_tt, big.w_tt, **kw)
    for t in (160, 64, 32):
        case = Case(mesh_device, 96, attn_shape=(1, 64, t, 512), w_shape=(1, 64, 512, 256))
        own_res = ttnn.experimental.all_to_all_matmul_resources(case.attn_tt, case.w_tt, **kw)
        want = read_back(ttnn.experimental.all_to_all_matmul(case.attn_tt, case.w_tt, resources=own_res, **kw))
        out = ttnn.experimental.all_to_all_matmul(case.attn_tt, case.w_tt, resources=big_res, **kw)
        got = check_output(out, case, tag=f"T={t} with larger resources")
        for chip, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a, b), f"T={t} chip {chip}: differs from the call with its own resources"
        ttnn.deallocate(out)


@_blackhole
@_mesh
@pytest.mark.parametrize("row_blocks", [2, 4, 5])
@pytest.mark.parametrize(
    "attn_shape, w_shape",
    [((1, 96, 640, 512), (1, 96, 512, 128)), ((1, 64, 640, 512), (1, 64, 512, 256))],
    ids=["kimi_k31_10k", "glm_53_10k"],
)
def test_converse_row_blocks(mesh_device, device_params, attn_shape, w_shape, row_blocks):
    """Row blocks (T = 640: 20 tile rows): the reference, bit-identical to one block, twice in a row (the "row block
    pulled" counters return to zero) and from a replayed trace."""
    case = Case(mesh_device, 97, attn_shape=attn_shape, w_shape=w_shape)
    one = read_back(converse(case.attn_tt, case.w_tt))
    resources = ttnn.experimental.all_to_all_matmul_resources(
        case.attn_tt, case.w_tt, cluster_axis=CLUSTER_AXIS, in_dim=2, out_dim=1, row_blocks=row_blocks
    )

    def run():
        return converse(case.attn_tt, case.w_tt, resources=resources, row_blocks=row_blocks)

    def same_as_one(out, tag):
        got = check_output(out, case, tag=tag)
        for chip, (a, b) in enumerate(zip(got, one)):
            assert torch.equal(a, b), f"{tag} chip {chip}: differs from one block"

    for i in range(2):
        same_as_one(run(), f"{row_blocks} row blocks #{i}")
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = run()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for i in range(2):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            same_as_one(traced, f"{row_blocks} row blocks replay #{i}")
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@_blackhole
@_mesh
def test_converse_row_blocks_fit_larger_chunk(mesh_device, device_params, expect_error):
    """T = 4096 tokens per chip (GLM-5.3 heads, DRAM output): refused with one block (cb_out holds all 128 tile rows of
    a core's heads), runs with row blocks (two blocks of 32 or 16 tile rows) and matches the reference."""
    mesh_device.enable_program_cache()
    case = Case(mesh_device, 98, attn_shape=(1, 64, 4096, 512), w_shape=(1, 64, 512, 256))
    with expect_error(NotImplementedError, "more row_blocks"):
        converse(case.attn_tt, case.w_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for row_blocks in (4, 8):
        out = converse(case.attn_tt, case.w_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, row_blocks=row_blocks)
        check_output(out, case, tag=f"T=4096 {row_blocks} row blocks", buffer=ttnn.BufferType.DRAM)
        ttnn.deallocate(out)


@_blackhole
@_mesh
@pytest.mark.post_commit
def test_converse_row_blocks_refused(mesh_device, device_params, expect_error):
    case = Case(mesh_device, 99, **SMALL)  # T = 64: 2 tile rows
    for row_blocks in (0, 3):
        with expect_error(ValueError, f"row_blocks={row_blocks} must be >= 1 and split the 2 token tile rows"):
            converse(case.attn_tt, case.w_tt, row_blocks=row_blocks)
