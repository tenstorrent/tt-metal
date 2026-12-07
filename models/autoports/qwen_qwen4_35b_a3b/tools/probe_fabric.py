# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Platform probe for the in-program all-reduce (run via tools/devjob.sh):
  1. fabric write+atomic-inc ping-pong between chip 0 and chip d, d hops along E (and W), payload 64 B / 4 KB:
     one-way latency = round trip / 2 (worker -> router -> ethernet -> ... -> NoC write + inc on the receiver);
  2. ttnn.all_reduce of [1,1,32,2048] bf16 (and [1,1,1,2048]) on the 1x4 mesh, traced, per call.
usage: python tools/probe_fabric.py [torus|line] [MHZ]
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

TOPO = sys.argv[1] if len(sys.argv) > 1 else "torus"
MHZ = float(sys.argv[2]) if len(sys.argv) > 2 else 1350.0
KSRC = os.path.join(os.path.dirname(__file__), "..", "kernels", "probe", "fabric_ping.cpp")

import torch  # noqa: E402

import ttnn  # noqa: E402


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


def l1_words(mesh, core, nbytes):
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs([core]), [1, nbytes // 4], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.zeros(1, nbytes // 4, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def ping(mesh, dst, direction, length, iters=2000, core=(0, 0)):
    """chip 0 <-> chip dst; direction +1 = E (increasing mesh column), -1 = W; hops = distance along that direction"""
    n = 4
    hops = (dst - 0) % n if direction > 0 else (0 - dst) % n
    sync = l1_words(mesh, core, 256)
    buf = l1_words(mesh, core, 4096)
    v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))
    mpd = ttnn.MeshProgramDescriptor()
    with open(KSRC) as f:
        src = f.read()
    for c in range(n):
        role = 0 if c == 0 else (1 if c == dst else 2)
        prog = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        d = direction if role == 0 else -direction
        nb = mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, (c + d) % n))
        route = [hops, nb.chip_id, int(nb.mesh_id), 0 if d > 0 else 1]
        args = [sync.buffer_address(), buf.buffer_address(), role] + route + [v.x, v.y, length, iters]
        if role < 2:
            me = mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c))
            args += list(ttnn.setup_fabric_connection(mesh, me, nb, 0, prog, ttnn.CoreCoord(*core)))
        rt = ttnn.RuntimeArgs()
        rt[core[0]][core[1]] = args
        k = ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=crs([core]),
            compile_time_args=[],
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog.kernels = [k]
        m = ttnn.MeshCoordinate(0, c)
        mpd[ttnn.MeshCoordinateRange(m, m)] = prog
    ttnn.generic_op([sync, buf], mpd)
    ttnn.synchronize_device(mesh)
    w = ttnn.to_torch(ttnn.get_device_tensors(sync)[0]).to(torch.int64).reshape(-1)[::4] & 0xFFFFFFFF
    cyc = ((int(w[2]) - int(w[1])) & 0xFFFFFFFF) / iters
    ttnn.deallocate(sync)
    ttnn.deallocate(buf)
    return hops, cyc / MHZ  # round trip us


def ccl_time(mesh, rows, topo, iters=50):
    x = ttnn.from_torch(
        torch.randn(4, 1, rows, 2048).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    kw = dict(cluster_axis=1, topology=topo, memory_config=ttnn.L1_MEMORY_CONFIG)
    y = ttnn.all_reduce(x, **kw)  # compile
    ref = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(x)]).sum(0)
    got = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()
    err = (got - ref).abs().max().item()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(iters):
        y2 = ttnn.all_reduce(x, **kw)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(5):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t) / (5 * iters) * 1e6
    ttnn.release_trace(mesh, tid)
    return dt, err


def main():
    mesh = open_mesh(TOPO, trace_region_size=64 << 20)
    try:
        print("mesh", mesh.shape, [str(mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c))) for c in range(4)])
        cases = [(1, +1), (2, +1), (3, -1), (2, -1)] if TOPO == "torus" else [(1, +1), (2, +1), (3, +1)]
        for length in (64, 4096):
            for dst, d in cases:
                hops, rtt = ping(mesh, dst, d, length)
                print(
                    f"PING topo={TOPO} 0->{dst} dir={'E' if d > 0 else 'W'} hops={hops} len={length}: "
                    f"rtt {rtt:.3f} us, one-way {rtt / 2:.3f} us"
                )
        for topo_name in ("Linear", "Ring") if TOPO == "torus" else ("Linear",):
            for rows in (1, 32):
                try:
                    dt, err = ccl_time(mesh, rows, getattr(ttnn.Topology, topo_name))
                    print(
                        f"CCL ttnn.all_reduce [1,1,{rows},2048] bf16 topology={topo_name}: {dt:.2f} us/call (maxerr {err:.3g})"
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"CCL ttnn.all_reduce rows={rows} topology={topo_name}: FAILED {type(e).__name__}: {e}"[:400])
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
