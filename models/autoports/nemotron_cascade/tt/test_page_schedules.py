# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Time single-page MoE schedules inside a full prompt trace with identical real and synthetic inputs."""

import argparse
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from ..serving.measure import prompt
from . import prompt as prompt_module
from .model import Model


def inputs(root, seed, length):
    if length > 128:
        tokens = torch.load(root / "bench-context.pt", weights_only=True, mmap=True)["tokens"].int().flatten()
        for i in range(5):
            yield f"bench-{i}", tokens[i * 4096 : i * 4096 + length]
        for n in (length - 31, length - 1):
            yield f"partial-{n}", tokens[:n]
        yield "repeated", tokens[:1].repeat(length)
        return
    for i in range(5):
        yield f"point-{i}", torch.tensor(prompt(128, seed + i + 1), dtype=torch.int32)
    for name in ("short", "swe-full", "agent", "bench-context"):
        tokens = torch.load(root / (name + ".pt"), weights_only=True, mmap=True)["tokens"].int().flatten()
        assert len(tokens) >= 128
        for i in range(min(4, len(tokens) // 128)):
            start = i * ((len(tokens) - 128) // 3)
            yield f"{name}-{i}", tokens[start : start + 128]
    for n in (33, 48, 64, 65, 80, 96, 97, 112, 127):
        yield f"partial-{n}", tokens[:n]


def compare(m, seed, root, length, faces, packing, bursts, paired=False):
    mesh = m.mesh
    m.allocate_cache(8225, 128)
    page = next(p for p in (m.prompt.wide, *m.prompt.intermediate, m.prompt.bulk) if p.length == length)
    m._table(torch.arange(8192, dtype=torch.int32).view(1, -1))
    page.inputs(torch.zeros(length, dtype=torch.int32), 0, 0)
    original = prompt_module.run
    modes = ["control", "packed"] if faces else ["control", "rank", "separate", "staged"]
    if packing:
        modes = ["control", "early", "offset", "both", "packet"]
    if bursts:
        modes = [12, 7, 14, 21, 28, 42]
    if paired:
        assert length == 128
        modes = ["page-7", "page-15", "independent-7", "independent-23", "independent-31"]
    traces = []

    def schedule(mode):
        if faces:
            return patch.dict(os.environ, CASCADE_EXPERT_FACES=str(int(mode == "packed")))

        def step(*args, **kwargs):
            if kwargs.get("prompt_groups"):
                if paired:
                    assert kwargs["wide_expert"] and kwargs["packed_rank"]
                    buckets, relay = mode.split("-")
                    if buckets == "independent":
                        kwargs.update(
                            shared_tail=0,
                            local_relay=2,
                            share_up=3,
                            reader_gather=3,
                            early_scatter=1,
                            page_pack=0,
                            overlap_prefix=1,
                            local_moves=3,
                            row_offsets=3,
                            independent_rows=True,
                        )
                    with patch.dict(os.environ, CASCADE_EXPERT_RELAY=relay):
                        return original(*args, **kwargs)
                if bursts:
                    kwargs.update(expert_burst=mode)
                    return original(*args, **kwargs)
                if packing:
                    kwargs.update(page_pack=min(3, modes.index(mode)), local_moves=int(mode == "packet"))
                    return original(*args, **kwargs)
                independent = mode in ("separate", "staged")
                kwargs.update(
                    packed_rank=mode != "control",
                    ring_finish=3,
                    relay_packet=2,
                    page_pack=0,
                    local_moves=None,
                    independent_rows=independent,
                    shared_tail=0 if independent else 3,
                    local_relay=2 if independent else 0,
                    row_offsets=3 if independent else 0,
                    reader_gather=3 if independent else 0,
                    share_up=3 if independent and kwargs["aux"][0].dtype == ttnn.bfloat16 else 0,
                    early_scatter=int(mode == "staged"),
                )
            return original(*args, **kwargs)

        return patch.object(prompt_module, "run", step)

    # Compile every GenericOp before taking the first trace so all
    # persistent program-cache allocations precede all captures.
    for mode in modes:
        with schedule(mode):
            page.forward(True)
            ttnn.synchronize_device(mesh)
    for mode in modes:
        with schedule(mode):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                page.forward(True)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            m.traces["page", mode] = trace
            traces.append(trace)
    print("modes", modes, flush=True)
    for name, tokens in inputs(root, seed, length):
        page.inputs(tokens, 0, 0)
        clocks = [[] for t in traces]
        row = (tokens.numel() - 1) % 32
        for i, tr in enumerate(traces):
            ttnn.execute_trace(mesh, tr, cq_id=0, blocking=True)
            result = m.read(row + 1)
            if i == 0:
                expected = result.clone()
                assert torch.isfinite(expected).all() and expected.abs().sum() > 0
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
        for trial in range(8):
            for idx in range(len(traces)):
                i = (trial + idx) % len(traces)
                start = time.perf_counter()
                ttnn.execute_trace(mesh, traces[i], cq_id=0, blocking=True)
                clocks[i].append((time.perf_counter() - start) * 1000)
        torch.testing.assert_close(m.read(row + 1), expected, atol=0, rtol=0)
        print("page", name, len(tokens), *[round(statistics.median(ts), 4) for ts in clocks], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--root", type=Path, default=Path("/tmp/cascade-reference"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--bursts", type=int, choices=[128, 256, 512, 1024])
    group.add_argument("--packing", action="store_true")
    group.add_argument("--paired", action="store_true")
    group.add_argument("--faces", type=int, choices=[128, 256, 512, 1024])
    args = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        model = Model(dev, 16, 1048576, prefix_slots=128)
        try:
            compare(
                model,
                args.seed,
                args.root,
                args.faces or args.bursts or 128,
                bool(args.faces),
                args.packing,
                bool(args.bursts),
                args.paired,
            )
        finally:
            model.close()
    finally:
        ttnn.close_mesh_device(dev)
