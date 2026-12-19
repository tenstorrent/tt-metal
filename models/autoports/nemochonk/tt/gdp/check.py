# SPDX-License-Identifier: Apache-2.0
"""Test recurrence, history and gated output at real teacher-forced positions."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..probe import traced_us
from .cases import fixtures, parameters, state_tiles
from .op import BF16, FP32, HERE, dram, stage, worker_coords


def l1(mesh, ranks):
    source = ttnn.CoreCoord(0, 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(source, source)])
    width = ranks[0].numel()
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (1, width), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.stack([rank.flatten() for rank in ranks]),
        device=mesh,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=config,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def boundary(mesh, workers):
    src = ttnn.CoreCoord(0, 1)
    rt = ttnn.RuntimeArgs()
    coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy)) for xy in workers]
    rt[0][1] = [(c.x << 16) | c.y for c in coords]
    return ttnn.KernelDescriptor(
        kernel_source=str(HERE / "boundary.cpp"),
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(src, src)]),
        runtime_args=rt,
        compile_time_args=[len(workers)],
        config=ttnn.ReaderConfigDescriptor(),
    )


def verify(name, device, refs, limit, *, unpack=None):
    shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(device)]
    if unpack is not None:
        shards = [unpack(s) for s in shards]
    actual = torch.cat([s.float().flatten() for s in shards])
    expected = torch.cat([r.flatten() for r in refs])
    diff = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
    gain = actual.dot(expected) / expected.dot(expected).clamp_min(1e-12)
    corr = torch.corrcoef(torch.stack((actual, expected)))[0, 1]
    print(
        f"{name} PCC={corr:.7f} rel={diff:.6f} gain={gain:.6f} first={actual[:4].tolist()} fp32={expected[:4].tolist()}"
    )
    return bool(diff <= limit and (limit == 0 or (corr > 0.999 and abs(1 - gain) < 0.02)))


def check(mesh, w, gold, positions, timing, compact, parallel):
    rows = len(positions)
    p, h, s, y, new_h, new_s = fixtures(w, gold["attention_input"], positions)
    packed = dram(mesh, parameters(w).chunk(4), BF16)
    history = dram(mesh, [a.reshape(-1, 2112) for a in h.chunk(4, dim=1)], BF16)
    state = dram(mesh, [state_tiles(a) for a in s.chunk(4, dim=1)], FP32)
    projected = l1(mesh, p.chunk(4, dim=1))
    output = l1(mesh, torch.zeros_like(y).chunk(4, dim=1))
    excluded = None
    if parallel:
        assert compact
        # Reserve 33 workers to emulate the two projections plus wide residual.
        excluded = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 2))])
    workers = worker_coords(mesh, rows, excluded)
    print(len(workers), "workers")
    kernels, cbs, sems = stage(
        mesh, packed, history, state, projected, output, rows, compact=compact, excluded=excluded
    )
    program = ttnn.ProgramDescriptor(kernels=[boundary(mesh, workers), *kernels], cbs=cbs, semaphores=sems)

    def run():
        ttnn.generic_op([packed, history, state, projected, output], program)

    run()
    good = verify("history", history, new_h.bfloat16().float().chunk(4, dim=1), 0)
    good &= verify("state", state, [state_tiles(a) for a in new_s.chunk(4, dim=1)], 0.03)
    good &= verify("gated", output, y.chunk(4, dim=1), 0.04)
    if good and timing:
        print(f"batch {rows} recurrence plus standalone handshake {traced_us(mesh,run,group=4):.3f} us")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 70])
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 17])
    parser.add_argument("--batch", action="store_true", help="run all positions in one invocation")
    parser.add_argument(
        "--goldens",
        type=Path,
        default=Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short",
    )
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        for index in args.layers:
            gold = torch.load(args.goldens / f"layer_{index:02d}.pt", weights_only=True, mmap=True)

            def w(name):
                return ckpt(f"layers.{index}.attention." + name)

            groups = [args.positions] if args.batch else [[p] for p in args.positions]
            for i, group in enumerate(groups):
                print("GDP mixer", index, "positions", group)
                good &= check(mesh, w, gold, group, i == len(groups) - 1, args.compact, args.parallel)
                if not good:
                    break
            if not good:
                break
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
