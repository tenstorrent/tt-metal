# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Time TP readback and exact samplers on identical 52-layer trajectories."""

import argparse
import copy
import os
import statistics
import time

import torch

import ttnn

from .collective import Collective
from .model import Model


def variants(width, handoff, rms, publish):
    if publish:
        return ("control", "targeted") if width > 1 else ("control",)
    if rms:
        return ("control", "stripes" if rms == 2 else "multicast")
    if handoff:
        return ("control", "active", "full")
    return ("control", "draw") if width == 1 else ("control", "tp", "draw")


def prepare(m, widths, handoff, rms, publish):
    # Share the sampler inbox, gates, parameters and LUT. Rebuild only
    # descriptors so every trace has exactly the serving L1 layout.
    candidate = m.sampler
    control = copy.copy(candidate)
    control.programs = {}
    control.sharded_batches = {2}
    control.groups = set()
    control.singleton_bound = set()
    control.counted = False

    def select(width, name):
        if publish:
            m.union_publish = 7 if name == "targeted" else 0
            return
        if rms:
            os.environ["CASCADE_RMS_MULTICAST"] = "1" if name == "multicast" else "0"
            os.environ["CASCADE_PACK_RMS"] = "1" if name == "stripes" else "0"
            return
        if handoff:
            assert m.ring_pool.worker_gates and m.residual_dtype == ttnn.float32
            m.handoff = {"control": 0, "active": 1, "full": 2}[name]
            return
        m.sampler = candidate if name == "draw" else control
        mode = 0 if width == 1 or name == "control" else 1 if width == 16 else 2
        m.rings[width] = Collective(m.mesh, width, m.ring_pool, readback=mode)

    for width in widths:
        for name in variants(width, handoff, rms, publish):
            print("warming", width, name, flush=True)
            select(width, name)
            m.warmup(width, sample=True)
    m.prompt.warmup()
    for p in (m.prompt, m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate):
        for head in (False, True):
            p.trace(head)
    for width in widths:
        for name in variants(width, handoff, rms, publish):
            select(width, name)
            m._trace(width, True, True)
            m.traces[("test", width, name)] = m.traces.pop((width, True, True))


def compare(m, tokens, context, widths, handoff, rms, publish, *, custom=None):
    if custom is not None:
        assert len(custom) > 1 and custom[0] == "control"
    # Shared read-only pages, private last page and private decode block.
    start = context - 128
    pages = context // 128
    table = torch.arange(pages + 1, dtype=torch.int32).repeat(16, 1)
    table[:, -2:] = torch.arange(270, 302, dtype=torch.int32).reshape(16, 2)
    m.prompt.prefill(tokens[:start], 0, 0, table[0], save=18, save_at=start)
    ends = torch.arange(context, context - 128 * 16, -128)
    slots = [(7 * i + 3) % 16 for i in range(16)]

    def traffic():
        assert m.id_pages == 24
        values = torch.stack([ttnn.to_torch(t).view(24, 16)[1:, 0].clone() for t in ttnn.get_device_tensors(m.ids)])
        assert torch.equal(values, values[:1].expand_as(values))
        assert ((values >= 6) & (values <= 6 * live)).all()
        return values

    for b in widths:
        m.sampler.set_params([1.0] * b, [0.95] * b, [2**58 + 786 * i for i in range(b)])
        for live in [b, b - 1] if b in (6, 16) and context == 4096 else [b]:
            control = {}
            counts = {}
            for name in custom or variants(b, handoff, rms, publish):
                for i in range(live):
                    m.prompt.prefill(tokens[ends[i] - 128 : ends[i]], start, slots[i], table[i], restore=18)
                m._table(table[:b])
                elapsed = []
                for step in range(13):
                    pos = torch.full((b,), context + step, dtype=torch.int32)
                    pos[live:] = -1
                    m._inputs(tokens[ends[:b] + step], pos, slots[:b])
                    trace = m.traces[("test", b, name)]
                    ttnn.synchronize_device(m.mesh)
                    begin = time.perf_counter()
                    ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=True)
                    elapsed.append(1e6 * (time.perf_counter() - begin))
                    logits = m.read(b)[:live].bfloat16()
                    ids = torch.stack(
                        [ttnn.to_torch(t).reshape(-1)[:b].clone() for t in ttnn.get_device_tensors(m.ids)]
                    )
                    assert torch.equal(ids, ids[:1].expand_as(ids))
                    if name == "control":
                        assert logits.isfinite().all()
                        control[step] = (logits, ids)
                        if publish and b > 1:
                            counts[step] = traffic()
                    else:
                        torch.testing.assert_close(logits, control[step][0], atol=0, rtol=0)
                        torch.testing.assert_close(ids, control[step][1], atol=0, rtol=0)
                        if publish:
                            torch.testing.assert_close(traffic(), counts[step], atol=0, rtol=0)
                if name == "control":
                    baseline = elapsed
                delta = [x - y for x, y in zip(baseline[1:], elapsed[1:], strict=True)]
                print(
                    "joint",
                    context,
                    b,
                    live,
                    name,
                    "median us",
                    round(statistics.median(elapsed[1:]), 2),
                    "paired gain",
                    round(statistics.median(delta), 2),
                    "mean gain",
                    round(statistics.mean(delta), 2),
                    "exact",
                    13 * live * 131072,
                    "logits",
                    13 * 4 * b,
                    "IDs",
                    flush=True,
                )

                if live == b and (custom is not None or ((handoff or rms) and b in (1, 6, 16)) or (publish and b > 1)):
                    # Continue the identical thirteen-step trajectory with
                    # no uploads, completions or synchronization in the loop.
                    begin = time.perf_counter()
                    for _ in range(96):
                        ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=False)
                    ttnn.synchronize_device(m.mesh)
                    us = 1e6 * (time.perf_counter() - begin) / 96
                    final = m.read(b).bfloat16()
                    ids = torch.stack(
                        [ttnn.to_torch(t).reshape(-1)[:b].clone() for t in ttnn.get_device_tensors(m.ids)]
                    )
                    if name == "control":
                        reference = final, ids
                        before = us
                        if publish:
                            last_counts = traffic()
                    if publish:
                        torch.testing.assert_close(traffic(), last_counts, atol=0, rtol=0)
                    torch.testing.assert_close(final, reference[0], atol=0, rtol=0)
                    torch.testing.assert_close(ids, reference[1], atol=0, rtol=0)
                    for meta in ttnn.get_device_tensors(m.meta):
                        assert (ttnn.to_torch(meta).view(-1, 2)[:b, 1] == context + 109).all()
                    print(
                        "persistent",
                        context,
                        b,
                        name,
                        "step us",
                        round(us, 2),
                        "gain",
                        round(before - us, 2),
                        flush=True,
                    )


def run(mesh, handoff=False, rms=False, publish=False):
    data = torch.load("/tmp/cascade-reference/bench-context.pt", weights_only=True, mmap=True)
    tokens = (data["tokens"] if isinstance(data, dict) else data).flatten().int()
    m = Model(mesh, 16, 1048576, prefix_slots=2)
    widths = (1, 2, 4, 6, 8, 16)
    try:
        m.allocate_cache(320, 128)
        prepare(m, widths, handoff, rms, publish)
        for context in (4096, 32768):
            compare(m, tokens, context, widths, handoff, rms, publish)
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--packed-rms",
        action="store_const",
        const=2,
        dest="rms",
        help="Pack the RMS partials before the final reduction",
    )
    mode.add_argument(
        "--rms", action="store_const", const=1, help="Compare 12 RMS multicasts with the 84-by-12 peer reads"
    )
    mode.add_argument(
        "--handoff",
        action="store_true",
        help="Compare pinned worker residuals with DRAM at the configured TP and sampler settings",
    )
    mode.add_argument("--publish", action="store_true", help="Compare targeted score and gate transfers")
    args = parser.parse_args()
    if args.publish:
        os.environ["CASCADE_PROFILE_UNIONS"] = "1"
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=256000000,
    )
    try:
        run(device, args.handoff, args.rms, args.publish)
    finally:
        ttnn.close_mesh_device(device)
