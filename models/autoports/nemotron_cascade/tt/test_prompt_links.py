# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Time TP schedules in the grouped expert and mixer post kernels on identical inputs."""

import argparse
import os
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .attention import projection_mode
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .prompt_projection import post
from .sampler import Sampler


def benchmark(mesh, ring, layer, index, x, settings, reps):
    length = x.shape[0]
    expert = layer["mode"] == "MOE"
    wide = int(length > 128)
    inp = upload(mesh, x, dtype=ttnn.float32)
    out = upload(mesh, torch.zeros_like(x), dtype=ttnn.float32)
    meta = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
    if not expert:
        values = torch.randn(4, length, 1024)
        wide_input = (layer["mode"] == "MAMBA" and layer["aux"][2].dtype == ttnn.float32) or (
            layer["mode"] == "ATTENTION" and projection_mode() >= 2
        )
        if wide_input:
            high = values.bfloat16().float()
            values = torch.cat((high, values - high), dim=-1)
        mixed = upload(mesh, values.bfloat16(), True)

    def valid(n):
        host = torch.zeros(1, 32, dtype=torch.int32)
        host[0, 2] = n
        host[0, 6] = int(n < length)
        ttnn.copy_host_to_device_tensor(host_tensor(mesh, host), meta)

    def launch():
        if not expert:
            post(mesh, inp, mixed, layer, out, ring)
            return
        run(
            mesh,
            32,
            x=inp,
            output=out,
            prompt_groups=True,
            prompt_tp=ring,
            share_up=3 if wide and layer["aux"][0].dtype == ttnn.bfloat16 else 0,
            shared_tail=0 if wide else 3,
            row_offsets=3 * wide,
            local_relay=2 * wide,
            reader_gather=3 * wide,
            early_scatter=wide,
            overlap_prefix=wide,
            packed_rank=True,
            ring_finish=3,
            relay_packet=2,
            metadata=meta,
            **layer,
        )

    def check(reference):
        for t in ttnn.get_device_tensors(out):
            torch.testing.assert_close(ttnn.to_torch(t).reshape_as(x), reference, rtol=0, atol=0)

    valid(length)
    trials = []
    for label in settings:
        if label.startswith("prefetch"):
            if expert or not wide_input or length == 128 or os.getenv("CASCADE_WIDE_RETURN") not in ("3", "4"):
                raise ValueError("Prefetch requires a grouped wide post with K-column relays")
            trials.append(dict(CASCADE_WIDE_PREFETCH=label.removeprefix("prefetch"), CASCADE_TP_OWNER="2"))
            continue
        if label.startswith("return"):
            if expert or not wide_input:
                raise ValueError("Wide returns require a wide mixer or attention post")
            trials.append(dict(CASCADE_WIDE_RETURN=label.removeprefix("return"), CASCADE_TP_OWNER="2"))
            continue
        if ring.pool.fp32_partials:
            if label not in ("owner2", "prime"):
                raise ValueError("FP32 partials use owner2 or prime")
            trials.append(dict(CASCADE_TP_OWNER="2", CASCADE_TP_FP32_PRIME=str(int(label == "prime"))))
            continue
        spec = label.removeprefix("owner").split(",") if label.startswith("owner") else ["0"]
        if len(spec) not in (1, 4, 6):
            raise ValueError("Expected ownerMODE[,step,early,granule[,first,second]]")
        owner, step, early, granule, s0, s1 = list(map(int, spec)) + [0, 0, 1, 8, 9][len(spec) - 1 :]
        fields = [0, 0, 0] if owner else list(map(int, label.split(",")))
        if len(fields) not in (3, 4, 5, 7):
            raise ValueError("Expected lead,balance,store[,chunk[,rotate[,first,second]]]")
        lead, phase, mode, chunk, rotate, first, second = fields + [0, 0, 8, 9][len(fields) - 3 :]
        trials.append(
            dict(
                CASCADE_TP_OWNER=str(owner),
                CASCADE_TP_OWNER_STEP=str(step),
                CASCADE_TP_OWNER_EARLY=str(early),
                CASCADE_POST_GRANULE=str(granule),
                CASCADE_TP_LEAD=str(lead),
                CASCADE_TP_BALANCE=str(phase),
                CASCADE_TP_STORE=str(mode),
                CASCADE_TP_CHUNK=str(chunk),
                CASCADE_TP_ROTATE=str(rotate),
                CASCADE_TP_HELPERS=f"{s0},{s1}" if owner else f"{first},{second}",
            )
        )
    # Warm the complete program cache before capturing the first variant.
    for i, knobs in enumerate(trials):
        with patch.dict(os.environ, knobs):
            launch()
        if not i:
            expected = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape_as(x).clone()
            assert torch.isfinite(expected).all() and expected.abs().sum() > 0
        check(expected)
    traces = []
    times = [[] for _ in settings]
    try:
        for knobs in trials:
            with patch.dict(os.environ, knobs):
                ttnn.synchronize_device(mesh)
                tr = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    launch()
                finally:
                    ttnn.end_trace_capture(mesh, tr, cq_id=0)
                traces.append(tr)
        if expert:
            for n in [33, 127, length] if not wide else [max(129, length // 2 + 1), length - 1, length]:
                valid(n)
                for i, tr in enumerate(traces):
                    ttnn.execute_trace(mesh, tr, cq_id=0, blocking=True)
                    if not i:
                        control = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape_as(x).clone()
                        torch.testing.assert_close(control[:n], expected[:n], rtol=0, atol=0)
                    check(control)
        for repetition in range(reps + 1):
            for j in range(len(settings)):
                i = (j + repetition) % len(settings)
                ttnn.synchronize_device(mesh)
                start = time.perf_counter()
                for _ in range(5):
                    ttnn.execute_trace(mesh, traces[i], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                elapsed = (time.perf_counter() - start) * 2e5
                if repetition:
                    times[i].append(elapsed)
                check(expected)
    finally:
        for tr in traces:
            ttnn.release_trace(mesh, tr)
    for mode, t in zip(settings, times, strict=True):
        gain = statistics.median(a - b for a, b in zip(times[0], t, strict=True))
        print(
            "link",
            index,
            length,
            mode,
            "median us",
            round(statistics.median(t), 3),
            "paired gain",
            round(gain, 3),
            "samples",
            [round(a, 3) for a in t],
            flush=True,
        )


def test(mesh, options):
    pool = CollectivePool(mesh, prompt_pairs=True)
    ring = Collective(mesh, 32, pool)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    weights = Weights()
    gold = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    for idx in options.layers:
        kind = {0: "M", 5: "*"}.get(idx, "E")
        layer = load_layer(mesh, weights, idx, kind, 16)
        base = gold[idx].float().reshape(128, 2688)
        for length in options.lengths:
            x = base.repeat(length // 128, 1)
            if length > 128:
                x[128:] += 0.12 * torch.randn_like(x[128:]) * base.std()
            control = "owner2" if pool.fp32_partials else "0,0,0"
            benchmark(mesh, ring, layer, idx, x, [control, *options.settings], options.reps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 5, 1, 51])
    parser.add_argument("--lengths", type=int, nargs="+", choices=[128, 256, 512, 1024], default=[128, 1024])
    parser.add_argument(
        "--settings",
        nargs="+",
        required=True,
        help="Use returnN or prefetchN for wide posts, prime for FP32 partials or owner1, owner2, "
        "lead,balance,store[,chunk[,rotate[,y0,y1]]]",
    )
    parser.add_argument("--reps", type=int, default=9)
    options = parser.parse_args()
    torch.manual_seed(7003)
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=32000000,
    )
    try:
        test(mesh, options)
    finally:
        ttnn.close_mesh_device(mesh)
