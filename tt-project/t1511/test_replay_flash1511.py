# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1511: the dumped Flash dense ring calls (real Q/K/V of jobs 133 and later) replayed through
ring_joint_scaled_dot_product_attention with lazy_rescale off and on. The exact replay is set beside the output the
model call wrote into the dump; both device outputs are saved for the CPU frame-to-frame read (temporal1511.py).
The dump keeps 2 of 14 local heads of one TP row: they are repeated to 14 heads on every TP row, so the copies
must agree."""

import os
import sys
import time

import pytest
import torch
from loguru import logger

import ttnn

_ROOT = os.environ.get("TT_METAL_HOME") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import emul1511 as E  # noqa: E402
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (  # noqa: E402
    MESH_CONFIG,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    fence_persistent_buffers,
    open_ring_joint_sdpa_runtime,
)

DATA = "/home/smarton/fasth3/data/t1511"
CASES = os.environ.get("T1511_REPLAY", "dump/f4_b23,dump15/f4_b23,dump/f1_b00").split(",")
# heads per device as in the model call (14), so each core gets the model's share of Q chunks
HEADS_PER_DEV = int(os.environ.get("T1511_REPLAY_HEADS", "14"))
OUT = os.environ.get("T1511_REPLAY_OUT", DATA + "/out/replay1")


@pytest.fixture(scope="module")
def runtime():
    rt = open_ring_joint_sdpa_runtime(MESH_CONFIG)
    try:
        yield rt
    finally:
        close_ring_joint_sdpa_runtime(rt)


def stats(a, b):
    """b against a: pcc, rms(b - a) / rms(a), least-squares gain of b on a, share of elements that differ."""
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    am, bm = a - a.mean(), b - b.mean()
    pcc = float((am * bm).sum() / torch.sqrt((am * am).sum() * (bm * bm).sum()))
    rel = float((b - a).pow(2).mean().sqrt() / a.pow(2).mean().sqrt())
    gain = float((a * b).sum() / (a * a).sum())
    return f"pcc={pcc:.6f} rel_rms={rel:.5f} gain={gain:.5f} differ={float((a != b).double().mean()):.4f}"


@pytest.mark.parametrize("case", CASES)
def test_replay(runtime, case):
    mc = MESH_CONFIG
    mesh_device = runtime.mesh_device
    folder = os.path.join(DATA, case)
    m = E.read_meta(folder)
    ring, rows = m["ring"], m["rows"]
    assert ring == mc.sp_size, f"dump ring {ring}, mesh {mc.sp_size}"
    sq = ring * rows

    def cat(tag):
        parts = [torch.load(os.path.join(folder, f), map_location="cpu", weights_only=True) for f in m["files"][tag]]
        return torch.cat([p.reshape(1, -1, rows, p.shape[-1]) for p in parts], dim=2).to(torch.bfloat16)

    q1, k1, v1, model_out = cat("q"), cat("k"), cat("v"), cat("out")
    heads, dim = q1.shape[1], q1.shape[3]
    copies = max(1, HEADS_PER_DEV // heads) * mc.tp_size
    nhq = heads * copies
    q, k, v = (t.repeat(1, copies, 1, 1) for t in (q1, k1, v1))
    logger.info(
        f"{case}: heads {heads} x {copies} copies (TP {mc.tp_size}), sq {sq} (local {rows}), logical_n {m['logical_n']}, "
        f"q_chunk {m['q_chunk']}, k_chunk {m['k_chunk']}, topology {m['topology']}"
    )

    sp_axis, tp_axis = runtime.sp_axis, runtime.tp_axis
    in_dims = [None, None]
    in_dims[sp_axis] = 2
    in_dims[tp_axis] = 1
    buf_dims = [None, None]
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
    buf_k = to_dev(torch.zeros(1, nhq, sq, dim, dtype=torch.bfloat16), buf_dims)
    buf_v = to_dev(torch.zeros(1, nhq, sq, dim, dtype=torch.bfloat16), buf_dims)
    fence_persistent_buffers(mesh_device)
    composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(in_dims[0], in_dims[1]))

    def run(lazy):
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=runtime.sdpa_compute_grid,
            q_chunk_size=m["q_chunk"],
            k_chunk_size=m["k_chunk"],
            exp_approx_mode=False,
            max_cores_per_head_batch=16,
            min_blocked_pack_tiles=2,
            lazy_rescale=lazy,
        )
        t0 = time.time()
        out = call_sdpa(
            tt_q,
            tt_k,
            tt_v,
            m["logical_n"],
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
        logger.info(f"{case} lazy={lazy}: {time.time() - t0:.1f} s (incl. JIT on first call)")
        return host

    tag = case.replace("/", "-")
    os.makedirs(OUT, exist_ok=True)
    n = m["logical_n"]
    res = {}
    for name, lazy in (("exact", False), ("lazy", True)):
        full = run(lazy)
        full = run(lazy) if os.environ.get("T1511_REPLAY_TWICE") else full
        row0 = full[0, :heads]
        spread = max(float((full[0, c * heads : (c + 1) * heads] - row0).abs().max()) for c in range(copies))
        print(
            f"RESULT {case} {name}: finite={bool(torch.isfinite(full).all())} max diff between head copies={spread:.6g}"
        )
        torch.save(row0.to(torch.bfloat16).clone(), os.path.join(OUT, f"{tag}-{name}.pt"))
        res[name] = row0[:, :n]
    ref = model_out[0, :, :n].float()
    print(f"RESULT {case} replay exact against the model call's output: {stats(ref, res['exact'])}", flush=True)
    print(f"RESULT {case} lazy against exact: {stats(res['exact'], res['lazy'])}", flush=True)
    print(f"RESULT {case} lazy against the model call's output: {stats(ref, res['lazy'])}", flush=True)
    for j in range(ring):
        lo, hi = j * rows, min((j + 1) * rows, n)
        print(f"RESULT {case} device {j} lazy against exact: {stats(res['exact'][:, lo:hi], res['lazy'][:, lo:hi])}")
    assert torch.isfinite(res["lazy"]).all() and torch.isfinite(res["exact"]).all()
