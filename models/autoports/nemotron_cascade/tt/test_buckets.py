# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Choose decode graph widths on identical states, routing inputs and sampler draws."""

import argparse
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from . import model
from .timeline import Timeline


def run(mesh, options):
    tokens = torch.load("/tmp/cascade-reference/bench-context.pt", weights_only=True, mmap=True)
    if isinstance(tokens, dict):
        tokens = tokens["tokens"]
    tokens = tokens.flatten().int()
    widths = sorted({16, *options.widths}, reverse=True)
    m = model.Model(mesh, 16, 1048576, prefix_slots=128)
    base = model.run

    def candidate(mesh, batch, *args, **kwargs):
        if batch in (2, 4, 6, 8):
            mode = kwargs.get("mode", args[0] if args else None)
            if mode == "MOE":
                kwargs.update(omit_padding=True, union_gate=3, split=4, decode_ring=False, active_math=True)
            if mode == "MAMBA":
                kwargs.update(mamba_probe={2: 25, 4: 304, 6: 368, 8: 368}[batch], active_math=True, decode_ring=False)
        return base(mesh, batch, *args, **kwargs)

    try:
        m.allocate_cache(8225, 128)
        t = Timeline(m, 1350)
        t.index = 0
        t.tick()
        with patch.object(model, "run", candidate):
            for b in widths:
                print("warm", b, flush=True)
                m.warmup(b, sample=True)
            m.prompt.warmup()
            for p in (m.prompt, m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate):
                for head in (False, True):
                    p.trace(head)
            for b in widths:
                m._trace(b, True, True)
                m.traces["stamp", b] = t.capture(lambda b=b: m._forward(b), False)

        for length in options.contexts:
            # Fork immediately before the final input page. Keep shared KV
            # read-only and copy the recurrent state to a fresh physical slot.
            start = length - 128
            pages = length // 128
            table = torch.arange(pages + 1, dtype=torch.int32).repeat(16, 1)
            table[:, pages - 1 :] = torch.arange(8000, 8032, dtype=torch.int32).reshape(16, 2)
            m.prompt.prefill(tokens[:start], 0, 0, table[0], save=18, save_at=start)
            slots = [(7 * k + 3) % 16 for k in range(16)]
            ends = torch.arange(length, length - 128 * 16, -128)
            for live in options.live:
                for b in widths:
                    if b < live or (b != 16 and b - live > 1):
                        continue
                    for j in range(live):
                        m.prompt.prefill(tokens[ends[j] - 128 : ends[j]], start, slots[j], table[j], restore=18)
                    m._table(table[:b])
                    m.sampler.set_params([1.0] * b, [0.95] * b, list(range(b)))
                    times = []
                    logits = []
                    ids = []
                    for k in range(options.steps + 1):
                        pos = torch.full((b,), length + k, dtype=torch.int32)
                        pos[live:] = -1
                        m._inputs(tokens[ends[:b] + k], pos, slots[:b])
                        marked = k == options.steps
                        trace = m.traces[("stamp", b) if marked else (b, True, True)]
                        ttnn.synchronize_device(mesh)
                        begin = time.perf_counter()
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                        if not marked:
                            times.append((time.perf_counter() - begin) * 1000)
                            ids.append(ttnn.to_torch(ttnn.get_device_tensors(m.ids)[0]).flatten()[:live].clone())
                        logits.append(m.read(b)[:live].bfloat16())
                    outputs = torch.stack(logits), torch.stack(ids)
                    if b == 16:
                        expected = outputs
                        assert outputs[0].isfinite().all()
                    for actual, gold in zip(outputs, expected, strict=True):
                        torch.testing.assert_close(actual, gold, atol=0, rtol=0)
                    print(
                        "bucket",
                        length,
                        live,
                        b,
                        "ms",
                        round(statistics.median(times[1:]), 5),
                        "equal",
                        outputs[0].numel(),
                        outputs[1].numel(),
                        flush=True,
                    )
                    t.report(b, length + k)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--widths", nargs="+", type=int, choices=(2, 4, 6, 8), default=[2, 4, 6, 8])
    p.add_argument("--live", nargs="+", type=int, choices=range(2, 9), default=[2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--contexts", nargs="+", type=int, choices=(4096, 32768, 131072), default=[4096, 32768])
    p.add_argument("--steps", type=int, default=12)
    args = p.parse_args()
    assert 3 <= args.steps < 128
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=480000000,
    )
    try:
        run(device, args)
    finally:
        ttnn.close_mesh_device(device)
