# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare the same 128 recurrent steps including TP and all peer exchanges."""

import argparse
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from . import model
from .timeline import Timeline


def test(mesh, modes, compact, selective, norm=False, network=False, mamba=False, publish=False):
    tokens = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["tokens"].int().flatten()
    m = model.Model(mesh, 16, 1048576, prefix_slots=128)
    original = model.run
    try:
        m.allocate_cache(8208, 128)
        timeline = Timeline(m, 1350)
        timeline.index = 0
        timeline.tick()
        m.warmup(1, sample=True)
        m._table(torch.tensor([[31]], dtype=torch.int32))
        configurations = [(0, None, 0)]
        if publish:
            configurations = [(0, False, i) for i in range(4)]
        elif mamba:
            configurations = [(0, False, 36)] + [(cut, False, k) for cut in modes for k in (0, 12, 24, 36)]
        elif network:
            configurations = [(0, False, 0)] + [(cut, False, lead) for cut in modes for lead in (0, 1)]
        elif norm:
            configurations = [(1, True, cfg) for cfg in modes]
        elif selective:
            configurations = [(1, True, 0), (1, True, 1), (1, True, 2), (1, True, 3), (2, True, 3)]
        elif compact:
            configurations.extend((modes[0], True, c) for c in (0, 1, 2, 3))
        else:
            configurations.extend((mode, True, 0) for mode in modes)

        def run(*args, **kwargs):
            if norm:
                return original(*args, **kwargs, norm_group=io)
            family = kwargs.get("mode", args[2] if len(args) > 2 else None)
            if publish:
                if family == "MOE":
                    return original(*args, **kwargs, gate_publish=io)
                return original(*args, **kwargs)
            if mamba:
                if family == "MAMBA":
                    return original(*args, **kwargs, split=mode, mamba_probe=1 | ((io // 12) << 3))
                return original(*args, **kwargs)
            if network:
                if family == "MOE":
                    return original(*args, **kwargs, split=mode, shared_io=io)
                return original(*args, **kwargs)
            packed = 0 if selective and family in ("MAMBA", "LM_HEAD") else io
            return original(*args, **kwargs, pair_read=mode, early_collect=early, compact_io=packed)

        for mode, early, io in configurations:
            print("compile", mode, early, io, flush=True)
            with patch.object(model, "run", run):
                m.warmup(1)
        for number, (mode, early, io) in enumerate(configurations):
            with patch.object(model, "run", run):
                m.traces["timed", number] = timeline.capture(lambda: m._forward(1), False)
                m._trace(1, True)
                m.traces["plain", number] = m.traces.pop((1, True))

        for number, cfg in enumerate(configurations):
            samples = []
            rows = []
            for pos in range(len(tokens)):
                m._inputs(tokens[pos : pos + 1], torch.tensor([pos]), [0])
                ttnn.synchronize_device(mesh)
                marked = pos == len(tokens) - 1
                trace = m.traces["timed" if marked else "plain", number]
                start = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                samples.append((time.perf_counter() - start) * 1000)
                rows.append(m.read(1))
            data = torch.cat(rows)
            if number == 0:
                reference = data
            torch.testing.assert_close(data, reference, atol=0, rtol=0)
            print(
                "matched", list(data.shape), "config", cfg, "ms", round(statistics.median(samples[1:-1]), 5), flush=True
            )
            timeline.report(1, pos)
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--modes", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--norm", action="store_true")
    parser.add_argument("--network", action="store_true")
    parser.add_argument("--mamba", action="store_true")
    args = parser.parse_args()
    if args.mamba and (
        args.network
        or args.norm
        or args.compact
        or args.selective
        or any(not (i == 1 or 6 <= i <= 84) for i in args.modes)
    ):
        parser.error("Use --mamba --modes with primary reader cuts 6..84, or 1 for interleaved")
    if args.network and (args.norm or args.compact or args.selective or any(not 1 <= i <= 100 for i in args.modes)):
        parser.error("Network test requires --network --modes followed by the primary reader cuts")
    if args.norm and not set(args.modes) <= set(range(4)):
        parser.error("Use --norm --modes 0 1 2 3")
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(mesh, args.modes, args.compact, args.selective, args.norm, args.network, args.mamba, args.publish)
    finally:
        ttnn.close_mesh_device(mesh)
