# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Timing fixture with physically replicated KV blocks, or a full measured prefill."""

import argparse
import json
import statistics
import time

import torch

import ttnn

from ..roofline import DRAM, SPEC, decode
from .layer import KERNELS
from .model import Model, host_tensor


def seed(m):
    cache = [t for layer in m.layers if layer["mode"] == "ATTENTION" for t in layer["aux"]]
    assert len(cache) == 12
    grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 8)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(5, 9)),
        ]
    )
    rt = ttnn.RuntimeArgs()
    for i in range(96):
        rt[i % 10][i // 10] = [i, m.pages, *[t.buffer_address() for t in cache]]
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)
    cb = ttnn.CBDescriptor(total_size=2048, core_ranges=grid, format_descriptors=[fmt])
    cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "seed.cpp"), core_ranges=grid, runtime_args=rt, config=cfg
    )
    ttnn.generic_op(cache, ttnn.ProgramDescriptor(cbs=[cb], kernels=[kernel]))
    ttnn.synchronize_device(m.mesh)


def weight_tiles(m):
    pairs = [layer["aux"][:2] for layer in m.layers if layer["mode"] == "MOE"]

    def size(t):
        return 1088 if t.dtype == ttnn.bfloat8_b else 2048

    head_bytes = (15 * size(m.head[0]) + size(m.head[1])) // 16 if isinstance(m.head, tuple) else size(m.head)

    def tile(index):
        sizes = [size(pair[index]) for pair in pairs]
        return sizes[0] if len(set(sizes)) == 1 else sizes

    return dict(head_tile=head_bytes, up_tile=tile(0), down_tile=tile(1))


def counts(log, batch):
    result = []
    for t in log:
        raw = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).view(16, 16)
        current = raw[:batch, :6].long()
        assert (current >= 0).all() and (current < 128).all()
        result.append(len(torch.unique(current)))
    return result


def run(mesh, options):
    data = torch.load("/tmp/cascade-reference/long.pt", mmap=True, weights_only=True)
    tokens = data["tokens"].flatten()
    m = Model(mesh, 16, 1048576)
    try:
        m.allocate_cache(8208, 128)
        arange = torch.arange(8192, dtype=torch.int32)
        if not options.real:
            # Eagerly seed the first cache page and compile the timing fixture.
            m._table(arange.view(1, -1))
            for start in range(0, 128, 32):
                m.prompt.inputs(tokens[start : start + 32], start, 0)
                m.prompt.forward(False)
            seed(m)
        m.prompt.warmup()
        log = []
        for layer in m.layers:
            if layer["mode"] == "MOE":
                buf = ttnn.to_device(host_tensor(mesh, torch.full((16, 16), -1, dtype=torch.int32)), mesh)
                log.append(buf)
                layer["routes"] = buf
            elif layer["mode"] == "ATTENTION":
                layer["full_cache"] = 1048576 in options.contexts
        for batch in options.batch:
            m.warmup(batch)
        if options.real:
            assert options.contexts == [32768] and options.batch == [1]
            m.prefill(tokens[:128], 0, 0, arange)
            start = time.perf_counter()
            for i in range(0, 32768, 4096):
                last = m.prefill(tokens[i : i + 4096], i, 0, arange)
                print("real prefix", i + 4096, time.perf_counter() - start, flush=True)
            gold = data["logits"][0]
            print(
                "prompt final KL",
                float(torch.nn.functional.kl_div(last.log_softmax(-1), gold.softmax(-1), reduction="sum")),
                flush=True,
            )
        else:
            for slot in range(max(options.batch)):
                page = torch.tensor([slot], dtype=torch.int32)
                m.prefill(tokens[slot * 128 : slot * 128 + 128], 0, slot, page)
        for batch in options.batch:
            slots = list(range(batch))
            trace = m._trace(batch, True)
            for context in sorted(options.contexts, reverse=True):
                assert context % 128 == 0
                table = arange.expand(batch, -1).clone()
                if context < 1048576:
                    table[:, context // 128] = torch.arange(8192, 8192 + batch, dtype=torch.int32)
                m._table(table)
                pos = torch.full((batch,), context, dtype=torch.int32)
                values = tokens[context : context + batch] if options.real else tokens[4096 : 4096 + batch]
                m._inputs(values, pos, slots)
                samples = []
                union = []
                for i in range(options.samples + 1):
                    ttnn.synchronize_device(mesh)
                    start = time.perf_counter()
                    for _ in range(options.reps):
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    elapsed = 1e3 * (time.perf_counter() - start) / options.reps
                    if i:
                        samples.append(elapsed)
                        union.append(counts(log, batch))
                duration = statistics.median(samples)
                floor = (
                    statistics.mean(sum(decode(batch, context, u, **weight_tiles(m)).values()) for u in union)
                    * 1000
                    / DRAM
                )
                print(
                    json.dumps(
                        dict(
                            batch=batch,
                            context=context,
                            real_prefix=options.real,
                            ms=duration,
                            samples=samples,
                            unions=union,
                            floor_ms=floor,
                            util=floor / duration,
                        )
                    ),
                    flush=True,
                )
                assert torch.isfinite(m.read(batch)).all()
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", nargs="+", type=int, default=SPEC["batch_sizes"])
    parser.add_argument("--contexts", nargs="+", type=int, default=SPEC["decode_contexts"])
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--reps", type=int, default=2)
    options = parser.parse_args()
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        run(mesh, options)
    finally:
        ttnn.close_mesh_device(mesh)
