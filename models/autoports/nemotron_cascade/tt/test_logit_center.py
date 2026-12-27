# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate the LM head and sampler on the same hidden rows in both precision modes."""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import ttnn

from ..serving.sampling_fidelity import Q, exact, exponential, nucleus, stats
from .layer import Weights, run, upload
from .model import Model, host_tensor, vocabulary
from .sampler import Sampler, random_u32


def draw(row, table, seed, pos):
    ids, endpoints, _ = nucleus(row.numpy(), table)
    return int(ids[np.searchsorted(endpoints, random_u32(seed, pos) / Q, side="right")])


def bench(mesh, launch, traces, center, batch, repeat, timed_sampler):
    # Synchronize every sampler invocation. Two isolated selector
    # launches lack the 52 intervening layers that protect the inbox.
    key = (center, batch, timed_sampler)
    if key not in traces:
        ttnn.synchronize_device(mesh)
        tr = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            launch()
        finally:
            ttnn.end_trace_capture(mesh, tr, cq_id=0)
        traces[key] = tr
    ttnn.synchronize_device(mesh)
    start = time.perf_counter_ns()
    for _ in range(repeat):
        ttnn.execute_trace(mesh, traces[key], cq_id=0, blocking=timed_sampler)
    if not timed_sampler:
        ttnn.synchronize_device(mesh)
    return (time.perf_counter_ns() - start) / (1000 * repeat)


def task(mesh, weights, item, name, center, traces):
    data = torch.load(item / (name + ".pt"), weights_only=True, mmap=True)
    mask = data["score_mask"]
    if name == "agent":
        states = torch.load(item / "hiddenA.pt", weights_only=True, mmap=True)
        x = states[-1, data["positions"]][mask]
    else:
        x = data["hidden"][-1][mask]
    norm = weights["backbone.norm_f.weight"].float()
    gold = F.linear(F.rms_norm(x, (2688,), norm, 1e-5), weights["lm_head.weight"].float())
    assert torch.equal(gold.argmax(-1), data["logits"][mask].argmax(-1))
    ref = exact(gold)
    table = exponential()
    centers = (0, center)
    norm_device = upload(mesh, norm.expand(32, -1))
    head = vocabulary(mesh, weights)
    scores = upload(mesh, torch.zeros(4, 32, 32768), True)
    ids = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 16, dtype=torch.int32)), mesh)
    state = torch.stack((torch.arange(16), torch.arange(16) + 130), 1).int().reshape(1, -1)
    meta = ttnn.to_device(host_tensor(mesh, state), mesh)
    samples = {c: Sampler(mesh, logit_center=c) for c in centers}
    seeds = [(1 << 60) + i for i in range(16)]
    for sm in samples.values():
        sm.set_params([1.0] * 16, [0.95] * 16, seeds)
    batches = (1, 2, 4, 6, 8, 16)

    def project(c, b=32):
        run(mesh, b, "LM_HEAD", 1024, hidden, norm_device, head, None, scores, logit_center=c)

    def select(c, b):
        samples[c].run(scores, ids, meta, b)

    def read(c, b):
        return Model.read(SimpleNamespace(logit_center=c, logits=scores), b)

    def reset():
        ttnn.copy_host_to_device_tensor(host_tensor(mesh, state), meta)

    outputs = {c: [] for c in centers}
    for start in range(0, len(x), 32):
        chunk = x[start : start + 32]
        hidden = upload(mesh, F.pad(chunk, (0, 0, 0, 32 - len(chunk))), dtype=ttnn.float32)
        for c in centers:
            project(c)
            absolute = read(c, 32)
            assert torch.isfinite(absolute).all()
            packed = read(0, 32)
            torch.testing.assert_close(absolute, packed + c, rtol=0, atol=0)
            outputs[c].append(packed[: len(chunk)].clone())
            if start:
                continue
            expected = torch.tensor([draw(packed[i], table, seeds[i], i + 130) for i in range(16)])
            for b in batches:
                project(c, b)
                torch.testing.assert_close(read(0, b), packed[:b], rtol=0, atol=0)
                reset()
                select(c, b)
                ttnn.synchronize_device(mesh)
                for shard in ttnn.get_device_tensors(ids):
                    observed = ttnn.to_torch(shard).reshape(-1)[:b].long()
                    torch.testing.assert_close(observed, expected[:b], rtol=0, atol=0)
                target = state.clone()
                target[:, 1 : 2 * b : 2] += 1
                for shard in ttnn.get_device_tensors(meta):
                    torch.testing.assert_close(ttnn.to_torch(shard), target, rtol=0, atol=0)
            project(c)
            for i in (0, 1, 15, 16, 31):
                seed = (1 << 59) + i
                got = samples[c].sample_prompt(scores, ids, meta, i, 1048575 - i, 1.0, 0.95, seed)
                assert got.item() == draw(packed[i], table, seed, 1048575 - i)
            reset()
            print("Exact active logits, Q40 draws, prompt positions and increments", name, c, flush=True)

        if start:
            continue
        # Compile all kernels and allocate persistent buffers before any capture.
        for timed_sampler in (False, True):
            for b in (1, 16) if timed_sampler else (1, 16, 32):
                times = {c: [] for c in centers}
                for rep in range(7):
                    for c in centers if rep % 2 == 0 else centers[::-1]:
                        if timed_sampler:
                            project(c, b)
                            reset()
                        fn = select if timed_sampler else project
                        elapsed = bench(mesh, partial(fn, c, b), traces, c, b, 20, timed_sampler)
                        times[c].append(elapsed)
                print(
                    json.dumps(
                        dict(
                            name=name,
                            phase="selector_blocking" if timed_sampler else "head",
                            batch=b,
                            center=center,
                            medians_us=[statistics.median(v) for v in times.values()],
                            delta_us=statistics.median(y - x for x, y in zip(*times.values(), strict=True)),
                            times=times,
                        )
                    ),
                    flush=True,
                )
        for tr in traces.values():
            ttnn.release_trace(mesh, tr)
        traces.clear()
    for c in centers:
        scores_cpu = torch.cat(outputs[c])
        print(json.dumps(dict(name=name, rows=len(x), center=c, **stats(ref, scores_cpu, table))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--center", type=int, choices=(20, 24), default=20)
    p.add_argument("--goldens", type=Path, default=Path("/tmp/cascade-reference"))
    p.add_argument("--agent", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=32000000,
    )
    traces = {}
    try:
        weights = Weights()
        task(mesh, weights, args.goldens, "short", args.center, traces)
        if args.agent:
            task(mesh, weights, args.goldens, "agent", args.center, traces)
    finally:
        for tr in traces.values():
            ttnn.release_trace(mesh, tr)
        ttnn.close_mesh_device(mesh)
