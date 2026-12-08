# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""t1511: dense ring-joint SDPA with lazy_rescale=False against lazy_rescale=True on the same inputs.

Run from the repo root (TT_METAL_HOME, PYTHONPATH=$TT_METAL_HOME):
    pytest -svv tt-project/t1511/test_lazy_ring_sdpa.py

Mesh, fabric, ring config and the op call are the nightly test's (tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py):
Galaxy -> 4x8 mesh (TP=4 head shards, SP=8 ring), 1D ring fabric, 11x10 SDPA grid; 4/8 devices -> one ring of
SP=num_devices. Every ring has more than one iteration (SP >= 4), and each ring iteration holds several K chunks.

Cases (data x shape), each runs exact then lazy on the same device tensors and compares the two outputs:
  flash:  the Flash-H3 dense cell (56 heads, d=128, q/k chunk 320/384, Sq_chunk_t=10, 5 K chunks per ring iteration)
  sq1:    Sq_chunk_t=1 (q chunk 32, k chunk 128, 4 K chunks per ring iteration): the no-redo reject path
Data:
  accept: Q, K, V standard normal; the running max grows slowly after the first chunks (accept path)
  reject: same Q, V; K magnitude grows 1.5x per K chunk along the sequence, so the row max jumps by more than the
          lazy threshold (16 ln2 / scale in raw QK units, ~125) on many chunks (redo path), early chunks still accept
"""

import os
import sys
import time

import pytest
import torch
from loguru import logger

import ttnn

_ROOT = os.environ.get("TT_METAL_HOME") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (  # noqa: E402
    MESH_CONFIG,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    fence_persistent_buffers,
    open_ring_joint_sdpa_runtime,
)
from ttnn.operations.transformer_golden import torch_sdpa_reference  # noqa: E402

PCC_MIN = 0.999
REF_PCC_MIN = 0.99  # exact path against torch, accept data of the small case only (sanity that both are not garbage)
GROWTH_PER_K_CHUNK = 1.5
D = 128
SEED = 1234


class Shape:
    def __init__(self, name, nhq, local_seq, q_chunk, k_chunk, check_reference):
        self.name, self.nhq, self.local_seq = name, nhq, local_seq
        self.q_chunk, self.k_chunk, self.check_reference = q_chunk, k_chunk, check_reference

    def __repr__(self):
        return self.name


# local_seq = per-device rows: a multiple of both chunk sizes (flash: lcm(320, 384) = 1920 = 6 Q x 5 K chunks).
# flash heads: MiniMax-H3 has 56 heads, 14 per device at TP=4. With TP=1 (4/8-device box) keep them all on one device.
SHAPES = [
    Shape("flash_q320_k384", 56, 1920, 320, 384, check_reference=False),
    Shape("sq1_q32_k128", 8, 512, 32, 128, check_reference=True),
]
DATA = ["accept", "reject"]


@pytest.fixture(scope="module")
def runtime():
    rt = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        yield rt
    finally:
        close_ring_joint_sdpa_runtime(rt)


def make_inputs(shape, sq, data):
    torch.manual_seed(SEED)
    q = torch.randn(1, shape.nhq, sq, D, dtype=torch.bfloat16)
    k = torch.randn(1, shape.nhq, sq, D, dtype=torch.bfloat16)
    v = torch.randn(1, shape.nhq, sq, D, dtype=torch.bfloat16)
    if data == "reject":
        chunk_idx = torch.arange(sq) // shape.k_chunk
        mag = (GROWTH_PER_K_CHUNK ** chunk_idx.float()).to(torch.bfloat16).view(1, 1, sq, 1)
        k = k * mag
    return q, k, v


def pcc(a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    a = a - a.mean()
    b = b - b.mean()
    num = (a * b).sum(dtype=torch.float64)
    den = torch.sqrt((a * a).sum(dtype=torch.float64) * (b * b).sum(dtype=torch.float64))
    return (num / den).item() if den > 0 else float("nan")


@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize("shape", SHAPES, ids=[s.name for s in SHAPES])
def test_lazy_matches_exact(runtime, shape, data):
    mc = MESH_CONFIG
    mesh_device = runtime.mesh_device
    if shape.nhq % mc.tp_size != 0:
        pytest.skip(f"{shape.nhq} heads do not divide over TP={mc.tp_size}")
    sq = shape.local_seq * mc.sp_size
    k_chunks_per_iter = shape.local_seq // shape.k_chunk
    logger.info(
        f"{shape.name}/{data}: nhq={shape.nhq} sq={sq} (local {shape.local_seq}) q_chunk={shape.q_chunk} "
        f"k_chunk={shape.k_chunk} Sq_chunk_t={shape.q_chunk // 32} ring={mc.sp_size} tp={mc.tp_size} "
        f"K chunks/ring iteration={k_chunks_per_iter}"
    )
    assert mc.sp_size > 1 and k_chunks_per_iter > 1 and shape.local_seq % shape.k_chunk == 0

    q, k, v = make_inputs(shape, sq, data)

    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    in_dims = [None, None]
    in_dims[sp_axis] = 2
    if mc.tp_size > 1:
        in_dims[tp_axis] = 1
    buf_dims = [None, None]  # persistent gathered K/V: full sequence on every device, heads split over TP
    if mc.tp_size > 1:
        buf_dims[tp_axis] = 1
    mesh_shape = tuple(mesh_device.shape)

    def to_dev(t, dims):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
        )

    tt_q, tt_k, tt_v = to_dev(q, in_dims), to_dev(k, in_dims), to_dev(v, in_dims)
    buf_k = to_dev(torch.zeros(1, shape.nhq, sq, D, dtype=torch.bfloat16), buf_dims)
    buf_v = to_dev(torch.zeros(1, shape.nhq, sq, D, dtype=torch.bfloat16), buf_dims)
    fence_persistent_buffers(mesh_device)

    row_dim = in_dims[0] if in_dims[0] is not None else -1
    col_dim = in_dims[1] if in_dims[1] is not None else -1
    composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(row_dim, col_dim))

    def run(lazy):
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=shape.q_chunk,
            k_chunk_size=shape.k_chunk,
            exp_approx_mode=False,
            lazy_rescale=lazy,
        )
        t0 = time.time()
        out = call_sdpa(
            tt_q,
            tt_k,
            tt_v,
            sq,
            is_causal=False,
            is_balanced=False,
            p_buf_k=buf_k,
            p_buf_v=buf_v,
            program_config=cfg,
            compute_kernel_config=runtime.compute_kernel_config,
            ccl_semaphore_handles=runtime.ccl_semaphore_handles,
            num_links=runtime.num_links,
            sp_axis=sp_axis,
            mesh_device=mesh_device,
            topology=runtime.topology,
            worker_sub_device_id=runtime.worker_sub_device_id,
            ccl_column=runtime.ccl_column,
        )
        host = ttnn.to_torch(out, mesh_composer=composer)[:, :, :sq, :].float()
        logger.info(f"{shape.name}/{data} lazy={lazy}: {time.time() - t0:.1f} s (incl. JIT on first call)")
        return host

    exact = run(False)
    lazy = run(True)

    assert torch.isfinite(exact).all(), "exact output has non-finite values"
    assert torch.isfinite(lazy).all(), "lazy output has non-finite values"
    diff = (exact - lazy).abs()
    max_abs = diff.max().item()
    max_ref = exact.abs().max().item()
    p = pcc(exact, lazy)
    n_diff = int((diff > 0).sum().item())
    print(
        f"RESULT {shape.name}/{data}: pcc(exact,lazy)={p:.6f} max_abs_diff={max_abs:.6g} "
        f"max|exact|={max_ref:.6g} rel_max_err={max_abs / max(max_ref, 1e-30):.6g} "
        f"differing_elements={n_diff}/{diff.numel()} bit_identical={n_diff == 0}",
        flush=True,
    )

    if shape.check_reference and data == "accept":
        ref = torch_sdpa_reference(q.float(), k.float(), v.float(), is_causal=False)
        p_exact, p_lazy = pcc(ref, exact), pcc(ref, lazy)
        print(f"RESULT {shape.name}/{data}: pcc(torch,exact)={p_exact:.6f} pcc(torch,lazy)={p_lazy:.6f}", flush=True)
        assert p_exact >= REF_PCC_MIN and p_lazy >= REF_PCC_MIN

    assert p >= PCC_MIN, f"lazy vs exact PCC {p} < {PCC_MIN} (max abs diff {max_abs})"

    for t in (tt_q, tt_k, tt_v, buf_k, buf_v):
        ttnn.deallocate(t)
