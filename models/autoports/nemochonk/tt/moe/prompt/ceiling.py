# SPDX-License-Identifier: Apache-2.0
"""Timing only. Masked standalone runs produce invalid outputs. The fused control runs in full."""

import argparse
from pathlib import Path

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...dispatch import DEFAULT_RING_KIB, worker_l1_size
from ...gdp.check_connection import upload
from ...gdp.connection import Exchange
from ...gdp.mixer import allocate
from ...probe import traced_us
from ...runtime import Runtime
from .. import MoE
from .front import Prompt
from .grouped import Pipeline, expert_parts


def run_full(mesh, args, index, exchange):
    n = args.rows
    assert Pipeline.partition and not Pipeline.pairs and n == 4096
    print("fused timing only, layer", index, "rows", n, flush=True)
    layer = MoE(mesh, Checkpoint(snapshot_path()), index, args.cache)
    gold = torch.load(args.folder / f"layer_{index:02}.pt", mmap=True, weights_only=True)
    assert len(gold["input"]) >= n
    old = upload(mesh, gold["input"][:n].reshape(-1, 3072))
    res = upload(mesh, gold["post_attention"][:n].reshape(-1, 3072))
    out = allocate(mesh, n * 3, 3072)
    prompt = Prompt(layer, exchange, old, res, out, n)
    assert args.masks == [0]
    op, _ = prompt.bind()
    elapsed = traced_us(mesh, op, group=2)
    print(f"timing only group 32 suppress 0 us {elapsed:.2f}", flush=True)


def run(mesh, args, index):
    rt = Runtime(mesh, sampler=False)
    n = args.rows
    print("layer", index, "rows", n, flush=True)
    layer = MoE(mesh, Checkpoint(snapshot_path()), index, args.cache)
    ids = torch.load(args.folder / f"layer_{index:02}.pt", mmap=True, weights_only=True)["expert_ids"]
    data = torch.zeros(n, 32, dtype=torch.int32)
    data[:, :10] = ids[torch.arange(n) % len(ids)]
    selected = rt.zeros(n, 32)
    rt.put(selected, data)

    def alloc(m, w):
        return ttnn.zeros(
            (m, w),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    inputs = alloc(n, 768)
    out = alloc(10 * n, 1024)
    Pipeline.ahead = 8
    Pipeline.partition = args.partition
    Pipeline.pairs = args.pairs
    for group in args.groups:
        for mask in args.masks:
            kernels, cbs, semaphores, tensors = expert_parts(layer, n, selected, inputs, out, group_rows=group)
            for k in kernels:
                if args.partition:
                    if Path(k.kernel_source).name.startswith("partition_"):
                        k.defines = [*k.defines, ("NEMO_TIMING_MASK", str(mask))]
                    continue
                for bit, name, kernel in [
                    (1, "WEIGHTS", "weights.cpp"),
                    (2, "GATHER", "exchange.cpp"),
                    (4, "MATH", "experts.cpp"),
                    (8, "NODEBUG", "exchange.cpp"),
                    (16, "REORDER", "exchange.cpp"),
                    (32, "SCATTER", "exchange.cpp"),
                    (64, "UP_GATHER", "exchange.cpp"),
                    (128, "DOWN_GATHER", "exchange.cpp"),
                ]:
                    if mask & bit and Path(k.kernel_source).name == kernel:
                        k.defines = [*k.defines, ("NEMO_PROBE_" + name, "1")]
            pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores)
            elapsed = traced_us(mesh, lambda tensors=tensors, pd=pd: ttnn.generic_op(tensors, pd), group=2)
            print(f"timing only group {group} suppress {mask} us {elapsed:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[5])
    parser.add_argument("--rows", type=int, choices=(2048, 4096), default=2048)
    parser.add_argument("--groups", type=int, nargs="+", default=[16, 32])
    parser.add_argument(
        "--partition",
        action="store_true",
        help="Three-way pipelines. Mask 256 omits W1 activation. Combine 2048 with 2 to decouple after warmup.",
    )
    parser.add_argument("--pairs", type=int, choices=range(7), default=0)
    parser.add_argument("--masks", type=int, nargs="+", default=[0, 1, 2, 3, 4, 7])
    args = parser.parse_args()
    if args.rows == 4096:
        assert args.partition and not args.pairs and args.groups == [32]
        if args.masks != [0]:
            parser.error("4096 rows require a fused program. Use --masks 0 for full timing or prompt.check --stalls.")
    if any(mask & 2048 for mask in args.masks):
        assert args.partition and not args.pairs
        assert all(mask & 2 for mask in args.masks if mask & 2048)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        exchange = Exchange(mesh, links=2).reserve(args.rows) if args.rows == 4096 else None
        for index in args.layers:
            if exchange is not None:
                run_full(mesh, args, index, exchange)
            else:
                run(mesh, args, index)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
