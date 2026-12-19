# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One rank of a two-host ttnn open/workload/close under tt-run: each rank opens its own mesh (the dual-galaxy
MGD gives every host one 4x8 mesh), runs a checked all-gather over the local mesh for --work-seconds, and closes.

Knobs through the environment (tt-run forwards TT_* variables to every rank):
  TT_PROBE_CASE      collective (default) | idle
  TT_PROBE_FABRIC    FABRIC_2D (default) | FABRIC_1D | FABRIC_1D_RING
  TT_PROBE_MUX       0 (default) | 1: FabricTensixConfig.MUX
  TT_PROBE_SHAPE     rows,cols of the local mesh (default 4,8)
  TT_PROBE_FAULT     none (default) | raise | exit1 | sigkill | hang: injected on the victim after the op
  TT_PROBE_VICTIM    the MPI rank that injects the fault (default 1)
  TT_PROBE_CHECK     1 (default): compare the gathered tensor with the host input; 0 on a mock (nothing computes)
Prints `[probe r=R] <event> t=<unix>` lines so the driver can time the open, the op and the close per rank.
"""

import argparse
import json
import os
import signal
import time

import torch
import ttnn


def say(rank, event, **fields):
    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    print(f"[probe r={rank}] {event} t={time.time():.3f} {extra}".rstrip(), flush=True)


def check_collective(mesh, iteration, rows, cols, check=True):
    shape = (1, 1, 32, 32 * cols)
    golden = ((torch.arange(shape[-1] * 32).reshape(shape) + iteration) % 97).to(torch.bfloat16)
    mapper = ttnn.ShardTensor2dMesh(mesh, dims=(None, 3), mesh_shape=(rows, cols))
    local = ttnn.from_torch(golden, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    gathered = ttnn.all_gather(local, dim=3, cluster_axis=1)
    shards = ttnn.get_device_tensors(gathered)
    if len(shards) != rows * cols:
        raise AssertionError(f"all-gather returned {len(shards)} shards, expected {rows * cols}")
    if check and not all(torch.equal(ttnn.to_torch(s), golden) for s in shards):
        raise AssertionError("all-gather readback differs from the host input")


def inject(rank, fault):
    say(rank, f"fault {fault}")
    if fault == "raise":
        raise RuntimeError(f"injected failure on rank {rank}")
    if fault == "exit1":
        raise SystemExit(1)
    if fault == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if fault == "hang":
        while True:
            time.sleep(3600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-seconds", type=float, default=10.0)
    args = parser.parse_args()
    env = os.environ.get
    rank = int(env("OMPI_COMM_WORLD_RANK", "0"))
    case = env("TT_PROBE_CASE", "collective")
    rows, cols = (int(x) for x in env("TT_PROBE_SHAPE", "4,8").split(","))
    fault, victim = env("TT_PROBE_FAULT", "none"), int(env("TT_PROBE_VICTIM", "1"))
    check = env("TT_PROBE_CHECK", "1") == "1"
    config = getattr(ttnn.FabricConfig, env("TT_PROBE_FABRIC", "FABRIC_2D"))
    mux = ttnn.FabricTensixConfig.MUX if env("TT_PROBE_MUX", "0") == "1" else ttnn.FabricTensixConfig.DISABLED
    say(rank, "start", case=case, fabric=config.name, mux=int(mux == ttnn.FabricTensixConfig.MUX), fault=fault)
    ttnn.set_fabric_config(config, fabric_tensix_config=mux)
    t0 = time.monotonic()
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols), l1_small_size=32768)
    say(rank, "open_done", open_s=f"{time.monotonic() - t0:.3f}")
    iterations = 0
    try:
        if case != "idle":
            started = time.monotonic()
            while True:
                check_collective(mesh, iterations, rows, cols, check)
                iterations += 1
                if time.monotonic() - started >= args.work_seconds:
                    break
            say(rank, "op_done", collectives=iterations)
        if fault != "none" and rank == victim:
            inject(rank, fault)
    finally:
        say(rank, "close_start")
        t1 = time.monotonic()
        ttnn.close_mesh_device(mesh)
        say(rank, "close_done", close_s=f"{time.monotonic() - t1:.3f}")
    print(json.dumps({"rank": rank, "collectives": iterations}), flush=True)
    say(rank, "exit")


if __name__ == "__main__":
    main()
