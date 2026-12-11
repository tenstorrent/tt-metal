# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.all_to_all_matmul, forward direction (in_dim=1, out_dim=2), on a Blackhole QuietBox 2.

The whole box runs as one 1x4 ring under FABRIC_2D_TORUS_XY. Within the ring along cluster_axis 1 (G = 4 devices),
device q ends with rows [q*S/G, (q+1)*S/G) of every source's chunk for all H = G*Hl heads, each head multiplied by
its own (K, N) matrix of a replicated weight:

    a2a[q] = cat_p(x[p][:, :, q*S/G:(q+1)*S/G], dim=1);   out[q] = a2a[q] @ w   (per head)

q-stem mode (qk_rope_head_dim set) takes the unsplit MLA q_b_proj output (1, 1, S, Hl*(K+R)) per device: head j's
columns [j*(K+R), j*(K+R)+K) go through the exchange and the matmul (prefix), its R rope columns through the same
exchange only (rope_seq, an exact copy).

Shapes: the MLA early-Q stem of Kimi K3.1 (H=96, K=128, R=64, N=512) and GLM-5.3 (H=64, K=192, R=64, N=512) at S=640
per device, plus small, re-tiled (S/G not a multiple of 32) and batched cases. HiFi2 with 16-bit DEST as MLA runs it.
"""

from __future__ import annotations

import functools

import pytest
import torch

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tt_py_test_utils_common.utility_functions import skip_for_wormhole_b0

G = 4
CLUSTER_AXIS = 1
MESH = (1, 4)

# (H, K, R, N, S)
KIMI = (96, 128, 64, 512, 640)
GLM = (64, 192, 64, 512, 640)
QSTEM_SMALL = (16, 64, 32, 128, 256)  # plumbing tests (cache, resources, placement, topology): no model numerics

PCC = {ttnn.bfloat16: 0.999, ttnn.bfloat8_b: 0.998}


def router_config(payload=None):
    config = ttnn._ttnn.fabric.FabricRouterConfig()
    config.max_packet_payload_size_bytes = payload or 14 * 1024 + 64  # the production Blackhole payload
    return config


def ring_device_params(payload=None, trace_region_size=None):
    """The whole box as one ring (a QuietBox 2 opened as 1x4 under FABRIC_2D_TORUS_XY closes its snake cycle)."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": router_config(payload),
        "require_exact_physical_num_devices": True,
    }
    if trace_region_size is not None:
        params["trace_region_size"] = trace_region_size
    return params


def compute_config(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest_acc_en
    cfg.math_approx_mode = False
    return cfg


# Every test in this module runs on one shared 1x4 ring (conftest.a2amm_ring_mesh, opened once per module).
RING = pytest.mark.usefixtures("mesh_device")


@pytest.fixture(scope="module")
def mesh_device(a2amm_ring_mesh):
    return a2amm_ring_mesh


def quantize_like_device(w, w_dtype):
    """The weight as the device holds it, so the reference measures the op, not the block-float rounding."""
    if w_dtype == ttnn.bfloat16:
        return w
    return ttnn.to_torch(ttnn.from_torch(w, dtype=w_dtype, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)


def weight_to_mesh(w, mesh_device, w_dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        w,
        dtype=w_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def per_device(t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


# --------------------------------------------------------------------------- forward (plain)


@functools.lru_cache(maxsize=None)  # shared across tests: callers must not modify the returned tensors
def forward_inputs(B, Hl, S, K, N, seed):
    torch.manual_seed(seed)
    x = torch.randn(B, G * Hl, S, K, dtype=torch.float32).to(torch.bfloat16)  # device p: heads [p*Hl, (p+1)*Hl)
    w = (torch.randn(1, G * Hl, K, N, dtype=torch.float32) / K**0.5).to(torch.bfloat16)
    return x, w


def forward_to_mesh(x, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 1)),
    )


def forward_reference(x, w_dev, Hl, S):
    """Per destination q: (B, H, S/G, N) fp32. x holds every source's heads in ring order, so the exchange is a slice."""
    Mq = S // G
    return [x[:, :, q * Mq : (q + 1) * Mq].float() @ w_dev.float() for q in range(G)]


_RESOURCE_KWARGS = (
    "cluster_axis",
    "topology",
    "num_links",
    "memory_config",
    "compute_kernel_config",
    "qk_rope_head_dim",
    "in_dim",
    "out_dim",
    "row_blocks",
)
_RESOURCES = {}


def _key_value(v):
    if isinstance(v, ttnn.ComputeConfigDescriptor):
        return ("compute", str(v.math_fidelity), v.fp32_dest_acc_en, v.math_approx_mode)
    return str(v)


def resources_for(x_tt, w_tt, **kwargs):
    """The resources of a call with these arguments: made on first use, then reused on the same mesh (as a model
    holds them), so repeated calls share one cached program."""
    mesh = x_tt.device()
    kw = {k: v for k, v in kwargs.items() if k in _RESOURCE_KWARGS}
    key = (
        mesh.id(),
        tuple(x_tt.shape),
        x_tt.dtype,
        x_tt.layout,
        x_tt.memory_config().buffer_type,
        tuple(w_tt.shape),
        w_tt.dtype,
        tuple(sorted((k, _key_value(v)) for k, v in kw.items())),
    )
    for stale in [k for k in _RESOURCES if k[0] != mesh.id()]:  # another test's mesh
        del _RESOURCES[stale]
    if key not in _RESOURCES:
        _RESOURCES[key] = ttnn.experimental.all_to_all_matmul_resources(x_tt, w_tt, **kw)
    return _RESOURCES[key]


def a2amm(x_tt, w_tt, **kwargs):
    """ttnn.experimental.all_to_all_matmul with the call's resources (resources_for) unless given."""
    if "resources" not in kwargs:
        kwargs["resources"] = resources_for(x_tt, w_tt, **kwargs)
    return ttnn.experimental.all_to_all_matmul(x_tt, w_tt, **kwargs)


def forward(x_tt, w_tt, **kwargs):
    kwargs.setdefault("cluster_axis", CLUSTER_AXIS)
    kwargs.setdefault("compute_kernel_config", compute_config())
    return a2amm(x_tt, w_tt, **kwargs)


def check_forward(out, ref, w_dtype, tag):
    got = per_device(out)
    for q, (g, r) in enumerate(zip(got, ref)):
        assert tuple(g.shape) == tuple(r.shape), f"{tag} device {q}: shape {tuple(g.shape)} != {tuple(r.shape)}"
        ok, pcc = comp_pcc(r, g.float(), PCC[w_dtype])
        assert ok, f"{tag} device {q}: PCC {pcc} < {PCC[w_dtype]}"
    return got


# (B, Hl, S, K, N)
FORWARD_SHAPES = [
    pytest.param((1, 24, 640, 128, 512), id="kimi_k31"),
    pytest.param((1, 16, 640, 192, 512), id="glm_53"),
    pytest.param((1, 4, 256, 64, 128), id="small", marks=pytest.mark.post_commit),
    pytest.param((1, 8, 192, 64, 128), id="retile_rows48"),  # S/G = 48: each quarter starts mid-tile
    pytest.param((2, 4, 256, 64, 128), id="batch2"),
]


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["w_bf16", "w_bfp8"])
@pytest.mark.parametrize("shape", FORWARD_SHAPES)
def test_forward_vs_reference(mesh_device, device_params, shape, w_dtype):
    B, Hl, S, K, N = shape
    x, w = forward_inputs(B, Hl, S, K, N, seed=0)
    w = quantize_like_device(w, w_dtype)
    out = forward(forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, w_dtype))
    check_forward(out, forward_reference(x, w, Hl, S), w_dtype, f"{shape} {w_dtype}")


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_l1_output_and_cache_hits_with_resources(mesh_device, device_params):
    """One resources object and an L1 output, three calls on one cached program with new data each time."""
    mesh_device.clear_program_cache()
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    _, w = forward_inputs(B, Hl, S, K, N, seed=0)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    x0, _ = forward_inputs(B, Hl, S, K, N, seed=1)
    kw = dict(memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=compute_config())
    resources = ttnn.experimental.all_to_all_matmul_resources(
        forward_to_mesh(x0, mesh_device), w_tt, cluster_axis=CLUSTER_AXIS, **kw
    )
    n0 = mesh_device.num_program_cache_entries()
    for seed in (1, 2, 3):
        x, _ = forward_inputs(B, Hl, S, K, N, seed=seed)
        out = forward(forward_to_mesh(x, mesh_device), w_tt, resources=resources, **kw)
        assert out.memory_config().buffer_type == ttnn.BufferType.L1
        check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, f"seed {seed}")
        ttnn.deallocate(out)
    assert mesh_device.num_program_cache_entries() - n0 == 1, "the calls should share one cached program"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_forward_caller_errors(mesh_device, device_params, expect_error):
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=0)
    x_tt = forward_to_mesh(x, mesh_device)
    with expect_error(ValueError, "weight K"):
        forward(x_tt, weight_to_mesh(torch.zeros(1, G * Hl, 2 * K, N).to(torch.bfloat16), mesh_device, ttnn.bfloat16))
    with expect_error(ValueError, "heads"):
        forward(x_tt, weight_to_mesh(torch.zeros(1, G * Hl + G, K, N).to(torch.bfloat16), mesh_device, ttnn.bfloat16))
    with expect_error(ValueError, "cluster_axis"):
        forward(x_tt, weight_to_mesh(w, mesh_device, ttnn.bfloat16), cluster_axis=2)
    with expect_error(ValueError, "in_dim, out_dim"):
        forward(x_tt, weight_to_mesh(w, mesh_device, ttnn.bfloat16), in_dim=1, out_dim=1)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize("shape", [(1, 24, 640, 128, 512), (1, 4, 256, 64, 128)], ids=["kimi_k31", "small"])
def test_forward_default_compute_config(mesh_device, device_params, shape):
    """No compute_kernel_config: the op's default (HiFi4, fp32 DEST: 4-tile DEST subblocks, the fp32 pack path)."""
    B, Hl, S, K, N = shape
    x, w = forward_inputs(B, Hl, S, K, N, seed=2)
    out = a2amm(
        forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, ttnn.bfloat16), cluster_axis=CLUSTER_AXIS
    )
    check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, f"{shape} default config")


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_l1_input(mesh_device, device_params):
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=3)
    out = forward(
        forward_to_mesh(x, mesh_device, memory_config=ttnn.L1_MEMORY_CONFIG),
        weight_to_mesh(w, mesh_device, ttnn.bfloat16),
    )
    check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, "L1 input")


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_traced(mesh_device, device_params):
    """A captured call replays with new input data written into the same tensors (the caller's resources)."""
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x0, w = forward_inputs(B, Hl, S, K, N, seed=4)
    x_tt = forward_to_mesh(x0, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=compute_config())
    resources = ttnn.experimental.all_to_all_matmul_resources(x_tt, w_tt, cluster_axis=CLUSTER_AXIS, **kw)
    ttnn.deallocate(forward(x_tt, w_tt, resources=resources, **kw))  # compile + program cache, outside the trace
    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = forward(x_tt, w_tt, resources=resources, **kw)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (5, 6):
            x, _ = forward_inputs(B, Hl, S, K, N, seed=seed)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    x,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 1)),
                ),
                x_tt,
            )
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, f"replay seed {seed}")
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_forward_refused(mesh_device, device_params, expect_error):
    """Valid calls outside the supported configuration raise NotImplementedError; malformed ones ValueError."""
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=0)
    x_tt = forward_to_mesh(x, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    with expect_error(NotImplementedError, "topology=Mesh not supported"):
        forward(x_tt, w_tt, topology=ttnn.Topology.Mesh)
    with expect_error(ValueError, "does not wrap"):  # this ring's fabric routes the far end over the wrap link
        forward(x_tt, w_tt, topology=ttnn.Topology.Linear)
    with expect_error(NotImplementedError, "num_links=1 not supported"):
        forward(x_tt, w_tt, num_links=1)
    with expect_error(NotImplementedError, "dtype="):
        a2amm(
            ttnn.typecast(x_tt, ttnn.float32), w_tt, cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config()
        )
    with expect_error(ValueError, "nothing to exchange"):
        forward(x_tt, w_tt, cluster_axis=0)  # extent 1 on a 1x4 mesh


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_forward_resources_for_other_arguments(mesh_device, device_params, expect_error):
    """Resources made for other arguments (a plan with more head slots per core) are refused, not silently used. The
    other direction's resources: test_converse_direction_and_mode_errors."""
    x4, w4 = forward_inputs(1, 4, 256, 64, 128, seed=0)
    x64, w64 = forward_inputs(1, 64, 256, 64, 128, seed=0)
    x4_tt, w4_tt = forward_to_mesh(x4, mesh_device), weight_to_mesh(w4, mesh_device, ttnn.bfloat16)
    x64_tt, w64_tt = forward_to_mesh(x64, mesh_device), weight_to_mesh(w64, mesh_device, ttnn.bfloat16)
    small = ttnn.experimental.all_to_all_matmul_resources(
        x4_tt, w4_tt, cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config()
    )
    with expect_error(ValueError, "make the resources with this call's arguments"):
        forward(x64_tt, w64_tt, resources=small)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_two_resources_same_arguments(mesh_device, device_params):
    """Two resources objects for the same arguments sit at different L1 addresses: each gets its own cached program
    (the addresses are in the key), and alternating between them stays correct."""
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=7)
    x_tt, w_tt = forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config())
    first = ttnn.experimental.all_to_all_matmul_resources(x_tt, w_tt, **kw)
    second = ttnn.experimental.all_to_all_matmul_resources(x_tt, w_tt, **kw)
    mesh_device.clear_program_cache()
    n0 = mesh_device.num_program_cache_entries()
    ref = forward_reference(x, w, Hl, S)
    for i, resources in enumerate((first, second, first, second)):
        out = forward(x_tt, w_tt, resources=resources)
        check_forward(out, ref, ttnn.bfloat16, f"call {i}")
        ttnn.deallocate(out)
    assert mesh_device.num_program_cache_entries() - n0 == 2, "one cached program per resources object"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_resources_refused_during_trace_capture(mesh_device, device_params, expect_error):
    """Making resources writes to the device and synchronizes it: refused with a clear error while a trace is being
    captured (they must be made before begin_trace_capture)."""
    x, w = forward_inputs(1, 4, 256, 64, 128, seed=0)
    x_tt, w_tt = forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        with expect_error(RuntimeError, "make them before begin_trace_capture"):
            ttnn.experimental.all_to_all_matmul_resources(x_tt, w_tt, cluster_axis=CLUSTER_AXIS)
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.release_trace(mesh_device, trace_id)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_plans_on_one_mesh(mesh_device, device_params):
    """One mesh, a plan with one head per core, then one with several, then the first again: each with its own
    resources, every call correct."""
    shapes = [(1, 4, 256, 64, 128), (1, 64, 256, 64, 128), (1, 4, 256, 64, 128)]
    for i, (B, Hl, S, K, N) in enumerate(shapes):
        x, w = forward_inputs(B, Hl, S, K, N, seed=10 + i)
        out = forward(forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, ttnn.bfloat16))
        check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, f"call {i}: Hl={Hl}")
        ttnn.deallocate(out)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize("S", [200, 72], ids=["S200", "S72"])
def test_forward_unaligned_s(mesh_device, device_params, S):
    """S not a multiple of 32 (S/G = 50 and 18 rows: quarters start mid-tile and the last tile row is partial)."""
    B, Hl, K, N = 1, 4, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=20)
    out = forward(forward_to_mesh(x, mesh_device), weight_to_mesh(w, mesh_device, ttnn.bfloat16))
    check_forward(out, forward_reference(x, w, Hl, S), ttnn.bfloat16, f"S={S}")


def placements(t):
    return [repr(p) for p in t.tensor_topology().placements()]


def a2a_chain(x_tt, in_dim, out_dim):
    """The op the fused call replaces, for its output label."""
    return ttnn.experimental.all_to_all_async_generic(
        x_tt, in_dim, out_dim, num_links=2, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=CLUSTER_AXIS
    )


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_forward_output_topology(mesh_device, device_params):
    """The output is labelled sequence-sharded along the ring, as all_to_all_async_generic labels the same exchange
    (not the input's head sharding)."""
    x, w = forward_inputs(1, 4, 256, 64, 128, seed=30)
    x_tt = forward_to_mesh(x, mesh_device)
    out = forward(x_tt, weight_to_mesh(w, mesh_device, ttnn.bfloat16))
    want = placements(a2a_chain(x_tt, 1, 2))
    assert placements(out) == want, f"output {placements(out)}, the exchange gives {want}"
    assert placements(out) != placements(x_tt), "the output kept the input's label"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_forward_non_default_tiles_refused(mesh_device, device_params, expect_error):
    """The planner and kernels count 32x32 tiles: a 16x32 tile on either operand is refused, not misread."""
    B, Hl, S, K, N = 1, 4, 256, 64, 128
    x, w = forward_inputs(B, Hl, S, K, N, seed=0)
    small = ttnn.Tile([16, 32])
    x_small = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=small,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 1)),
    )
    w_small = ttnn.from_torch(
        w,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=small,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with expect_error(NotImplementedError, "input_tensor tile="):
        forward(x_small, weight_to_mesh(w, mesh_device, ttnn.bfloat16))
    with expect_error(NotImplementedError, "weight tile="):
        forward(forward_to_mesh(x, mesh_device), w_small)


# --------------------------------------------------------------------------- q-stem mode


@functools.lru_cache(maxsize=None)  # shared across tests: callers must not modify the returned tensors
def qstem_inputs(shape, seed):
    H, K, R, N, S = shape
    torch.manual_seed(seed)
    q = torch.randn(1, G, S, (H // G) * (K + R), dtype=torch.float32).to(torch.bfloat16)  # device c: q[:, c]
    w = (torch.randn(1, H, K, N, dtype=torch.float32) / K**0.5).to(torch.bfloat16)
    return q, w


def qstem_split(q, shape):
    """(1, G, S, Hl*(K+R)) -> nope (G, Hl, S, K), rope (G, Hl, S, R): each device's own head split."""
    H, K, R, N, S = shape
    heads = q[0].view(G, S, H // G, K + R).permute(0, 2, 1, 3)
    return heads[..., :K].contiguous(), heads[..., K:].contiguous()


def qstem_reference(q, w_dev, shape):
    """Per destination q: (prefix (1, H, S/G, N) fp32, rope_seq (1, H, S/G, R) bf16)."""
    H, K, R, N, S = shape
    Mq = S // G
    nope, rope = qstem_split(q, shape)
    out = []
    for d in range(G):
        a = torch.cat([nope[p, :, d * Mq : (d + 1) * Mq] for p in range(G)], dim=0).unsqueeze(0)
        r = torch.cat([rope[p, :, d * Mq : (d + 1) * Mq] for p in range(G)], dim=0).unsqueeze(0)
        out.append((a.float() @ w_dev.float(), r))
    return out


def qstem_to_mesh(q, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        q,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=(None, 1)),
    )


def qstem(q_tt, w_tt, shape, **kwargs):
    kwargs.setdefault("compute_kernel_config", compute_config())
    return a2amm(q_tt, w_tt, cluster_axis=CLUSTER_AXIS, qk_rope_head_dim=shape[2], **kwargs)


def check_qstem(prefix, rope_seq, ref, w_dtype, tag):
    got_p, got_r = per_device(prefix), per_device(rope_seq)
    for d, (want_p, want_r) in enumerate(ref):
        assert tuple(got_p[d].shape) == tuple(want_p.shape), f"{tag} prefix shape {got_p[d].shape}"
        assert tuple(got_r[d].shape) == tuple(want_r.shape), f"{tag} rope shape {got_r[d].shape}"
        assert torch.equal(got_r[d].view(torch.int16), want_r.view(torch.int16)), f"{tag} device {d}: rope_seq"
        ok, pcc = comp_pcc(want_p, got_p[d].float(), PCC[w_dtype])
        assert ok, f"{tag} device {d}: prefix PCC {pcc} < {PCC[w_dtype]}"
    return got_p


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["w_bf16", "w_bfp8"])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(KIMI, id="kimi_k31"),
        pytest.param(GLM, id="glm_53"),
        pytest.param(QSTEM_SMALL, id="small", marks=pytest.mark.post_commit),
    ],
)
def test_qstem_vs_reference_and_plain(mesh_device, device_params, shape, w_dtype):
    """Torch reference (rope_seq bit-exact), and prefix bit-identical to the plain op on the pre-split nope."""
    H, K, R, N, S = shape
    q, w = qstem_inputs(shape, seed=0)
    w = quantize_like_device(w, w_dtype)
    w_tt = weight_to_mesh(w, mesh_device, w_dtype)
    prefix, rope_seq = qstem(qstem_to_mesh(q, mesh_device), w_tt, shape)
    got_p = check_qstem(prefix, rope_seq, qstem_reference(q, w, shape), w_dtype, f"H{H} K{K} {w_dtype}")

    nope, _ = qstem_split(q, shape)
    plain = forward(forward_to_mesh(nope.reshape(1, H, S, K), mesh_device), w_tt)
    for d, got in enumerate(per_device(plain)):
        assert torch.equal(got.view(torch.int16), got_p[d].view(torch.int16)), f"device {d}: q-stem != plain"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_qstem_cache_hits_with_resources(mesh_device, device_params):
    """MLA's call: one resources object, three calls on the cached program with new data each time."""
    shape = QSTEM_SMALL
    mesh_device.clear_program_cache()
    _, w = qstem_inputs(shape, seed=0)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    q0, _ = qstem_inputs(shape, seed=1)
    resources = ttnn.experimental.all_to_all_matmul_resources(
        qstem_to_mesh(q0, mesh_device),
        w_tt,
        cluster_axis=CLUSTER_AXIS,
        compute_kernel_config=compute_config(),
        qk_rope_head_dim=shape[2],
    )
    n0 = mesh_device.num_program_cache_entries()
    for seed in (1, 2, 3):
        q, _ = qstem_inputs(shape, seed=seed)
        prefix, rope_seq = qstem(qstem_to_mesh(q, mesh_device), w_tt, shape, resources=resources)
        check_qstem(prefix, rope_seq, qstem_reference(q, w, shape), ttnn.bfloat16, f"seed {seed}")
        ttnn.deallocate(prefix)
        ttnn.deallocate(rope_seq)
    assert mesh_device.num_program_cache_entries() - n0 == 1, "the q-stem calls should share one cached program"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_qstem_output_topology(mesh_device, device_params):
    """prefix and rope_seq both carry the exchange's label (sequence-sharded along the ring), as the plain call."""
    q, w = qstem_inputs(QSTEM_SMALL, seed=31)
    q_tt = qstem_to_mesh(q, mesh_device)
    prefix, rope_seq = qstem(q_tt, weight_to_mesh(w, mesh_device, ttnn.bfloat16), QSTEM_SMALL)
    want = placements(a2a_chain(q_tt, 1, 2))
    assert placements(prefix) == want, f"prefix {placements(prefix)}, the exchange gives {want}"
    assert placements(rope_seq) == want, f"rope_seq {placements(rope_seq)}, the exchange gives {want}"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
def test_qstem_l1_placements(mesh_device, device_params):
    """The q_b_proj output in L1, prefix and rope_seq in L1."""
    q, w = qstem_inputs(QSTEM_SMALL, seed=5)
    prefix, rope_seq = qstem(
        qstem_to_mesh(q, mesh_device, memory_config=ttnn.L1_MEMORY_CONFIG),
        weight_to_mesh(w, mesh_device, ttnn.bfloat16),
        QSTEM_SMALL,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        rope_memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    assert prefix.memory_config().buffer_type == ttnn.BufferType.L1
    assert rope_seq.memory_config().buffer_type == ttnn.BufferType.L1
    check_qstem(prefix, rope_seq, qstem_reference(q, w, QSTEM_SMALL), ttnn.bfloat16, "L1")


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_qstem_caller_errors(mesh_device, device_params, expect_error):
    H, K, R, N, S = KIMI
    q, w = qstem_inputs(KIMI, seed=0)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    q_tt = qstem_to_mesh(q, mesh_device)
    with expect_error(ValueError, "q-stem input must be"):
        qstem(q_tt, w_tt, (H, K, 2 * R, N, S))  # width != Hl*(K+R)
    with expect_error(ValueError, "multiple of 32"):
        qstem(q_tt, w_tt, (H, K, 48, N, S))
    qstem_resources = resources_for(
        q_tt, w_tt, cluster_axis=CLUSTER_AXIS, compute_kernel_config=compute_config(), qk_rope_head_dim=R
    )
    with expect_error(ValueError, "rope_memory_config needs qk_rope_head_dim"):
        forward(q_tt, w_tt, rope_memory_config=ttnn.DRAM_MEMORY_CONFIG, resources=qstem_resources)
    for in_dim, out_dim in ((1, 1), (3, 2), (2, 1)):  # q-stem mode is the forward direction only
        with expect_error(ValueError, "q-stem mode\\) needs in_dim=1, out_dim=2"):
            forward(q_tt, w_tt, qk_rope_head_dim=R, resources=qstem_resources, in_dim=in_dim, out_dim=out_dim)
    q_odd = torch.randn(1, G, 96, (H // G) * (K + R)).to(torch.bfloat16)  # S/G = 24: not tile-aligned
    with expect_error(ValueError, "S/G to be a multiple of 32"):
        qstem(qstem_to_mesh(q_odd, mesh_device), w_tt, KIMI)
    # S/G = 160 rows: 5 tiles, so only 5 blocks of one tile (or 1) split it
    for rb in (2, 3):
        with expect_error(ValueError, f"row_blocks={rb} needs S/G=160"):
            qstem(q_tt, w_tt, KIMI, row_blocks=rb, resources=qstem_resources)
    with expect_error(ValueError, "row_blocks must be >= 1"):
        qstem(q_tt, w_tt, KIMI, row_blocks=0, resources=qstem_resources)
    with expect_error(ValueError, "needs q-stem mode \\(qk_rope_head_dim\\) or the converse"):
        forward(q_tt, w_tt, row_blocks=2, resources=qstem_resources)


def _qstem_call(shape, mesh_device, resources, seed):
    q, w = qstem_inputs(shape, seed=seed)
    q_tt = qstem_to_mesh(q, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(cluster_axis=CLUSTER_AXIS, qk_rope_head_dim=shape[2], compute_kernel_config=compute_config())
    if resources is None:
        resources = ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, **kw)
    return q, w, q_tt, w_tt, kw, resources


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_resources_semaphore_buffer_type(mesh_device, device_params, expect_error):
    """The caller picks where the semaphores live: L1 by default; a buffer type other than L1 or L1_SMALL is refused
    before anything is allocated."""
    H, K, R, N, S = QSTEM_SMALL
    q, w = qstem_inputs(QSTEM_SMALL, seed=45)
    q_tt = qstem_to_mesh(q, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(cluster_axis=CLUSTER_AXIS, qk_rope_head_dim=R, compute_kernel_config=compute_config())
    res = ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, semaphore_buffer_type=ttnn.BufferType.L1, **kw)
    check_qstem(
        *ttnn.experimental.all_to_all_matmul(q_tt, w_tt, resources=res, **kw),
        qstem_reference(q, w, QSTEM_SMALL),
        ttnn.bfloat16,
        "L1 semaphores",
    )
    with expect_error(ValueError, "semaphore_buffer_type"):
        ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, semaphore_buffer_type=ttnn.BufferType.DRAM, **kw)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.post_commit
def test_qstem_resources_keep_no_landing_l1(mesh_device, device_params):
    """The resources hold only global semaphores (a word per core each; L1_SMALL when the mesh has it): the landing
    ring is a circular buffer of the call's program, so no L1 stays occupied below the semaphores between calls, and
    a call leaves L1 as it found it apart from its outputs."""
    shape = KIMI
    H, K, R, N, S = shape
    q, w = qstem_inputs(shape, seed=44)
    q_tt = qstem_to_mesh(q, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(cluster_axis=CLUSTER_AXIS, qk_rope_head_dim=R, compute_kernel_config=compute_config())
    before = mesh_device.lowest_occupied_compute_l1_address()
    resources = ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, **kw)
    with_res = mesh_device.lowest_occupied_compute_l1_address()
    if before is not None and with_res is not None:
        # a few semaphore words per core (none in L1 with an L1_SMALL region), not a landing ring of the S/G rows
        assert before - with_res <= 4096, f"resources took {before - with_res} B of L1 per core"
    outs = ttnn.experimental.all_to_all_matmul(q_tt, w_tt, resources=resources, **kw)
    check_qstem(*outs, qstem_reference(q, w, shape), ttnn.bfloat16, "semaphore-only resources")
    for t in outs:
        ttnn.deallocate(t)
    assert mesh_device.lowest_occupied_compute_l1_address() == with_res, "a call left L1 occupied"


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize("shape", [KIMI, GLM], ids=["kimi_k31", "glm_53"])
def test_qstem_resources_from_larger_chunk(mesh_device, device_params, shape):
    """One resources object made for the largest chunk of a call site serves its smaller chunks: each smaller call is
    bit-identical to the same call with its own resources, eager and from a replayed trace."""
    H, K, R, N, S = shape
    *_, big_res = _qstem_call((H, K, R, N, 2 * S), mesh_device, None, seed=42)
    for s in (S, 512, 256, 128):  # S/G a multiple of 32
        small = (H, K, R, N, s)
        q, w, q_tt, w_tt, kw, own_res = _qstem_call(small, mesh_device, None, seed=43)

        def run(res):
            return ttnn.experimental.all_to_all_matmul(q_tt, w_tt, resources=res, **kw)

        want = [[t.view(torch.int16) for t in per_device(x)] for x in run(own_res)]
        got_outs = run(big_res)
        check_qstem(*got_outs, qstem_reference(q, w, small), ttnn.bfloat16, f"S={s} with larger resources")
        got = [[t.view(torch.int16) for t in per_device(x)] for x in got_outs]
        assert all(
            torch.equal(a, b) for x, y in zip(got, want) for a, b in zip(x, y)
        ), f"S={s}: differs from own resources"
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        traced = run(big_res)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        try:
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            rep = [[t.view(torch.int16) for t in per_device(x)] for x in traced]
            assert all(torch.equal(a, b) for x, y in zip(rep, want) for a, b in zip(x, y)), f"S={s}: replay differs"
        finally:
            ttnn.release_trace(mesh_device, trace_id)


@skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")
@RING
@pytest.mark.parametrize(
    "S, row_blocks", [(1280, 2), (2560, 4), (2560, 2)], ids=["S1280_rb2", "S2560_rb4", "S2560_rb2"]
)
@pytest.mark.parametrize("shape", [KIMI, GLM], ids=["kimi_k31", "glm_53"])
def test_qstem_row_blocks(mesh_device, device_params, shape, S, row_blocks):
    """Row blocks: the torch reference, bit-identical to one block, twice in a row (the "slots freed" counters return to
    zero) and from a replayed trace, on resources made with the call's row_blocks (a plan with more row blocks can need
    more arrival counters: with the antipode split, Kimi at S=1280 in 2 blocks needs 2 per core, in 1 block 1)."""
    H, K, R, N, _ = shape
    shape = (H, K, R, N, S)
    q, w = qstem_inputs(shape, seed=50)
    q_tt = qstem_to_mesh(q, mesh_device)
    w_tt = weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    ref = qstem_reference(q, w, shape)
    one = [per_device(x) for x in qstem(q_tt, w_tt, shape)]
    resources = resources_for(
        q_tt,
        w_tt,
        cluster_axis=CLUSTER_AXIS,
        compute_kernel_config=compute_config(),
        qk_rope_head_dim=R,
        row_blocks=row_blocks,
    )

    def same_as_one(outs, tag):
        check_qstem(*outs, ref, ttnn.bfloat16, tag)
        for x, y in zip((per_device(t) for t in outs), one):
            for d, (a, b) in enumerate(zip(x, y)):
                assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"{tag} device {d}: differs from 1 block"

    for i in range(2):
        same_as_one(qstem(q_tt, w_tt, shape, resources=resources, row_blocks=row_blocks), f"{row_blocks} blocks #{i}")
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = qstem(q_tt, w_tt, shape, resources=resources, row_blocks=row_blocks)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for i in range(2):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            same_as_one(traced, f"{row_blocks} blocks replay #{i}")
    finally:
        ttnn.release_trace(mesh_device, trace_id)
