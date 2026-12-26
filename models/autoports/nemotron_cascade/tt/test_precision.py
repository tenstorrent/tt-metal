# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check hardware BFP8_B decoding and profile up and down independently.

The BF16 emulation isolates storage-format errors. Accuracy always uses
the original, unrounded checkpoint's FP32 outputs.
"""

import os
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from ..reference.bfp import quantizer
from .layer import Weights, check, run, upload
from .model import load_layer


class Rounded:
    # Synthetic control weights must neither read nor populate the original archive.
    path = None

    def __init__(self, weights):
        self.weights = weights
        self.quantize = quantizer(4)

    def layer(self, index):
        gamma, state = self.weights.layer(index)
        for name, w in state.items():
            if name.endswith("_proj.weight"):
                state[name] = self.quantize(w.float().contiguous()).bfloat16()
        return gamma, state


def probe(mesh, data):
    w = Weights()
    with patch.dict(os.environ, CASCADE_EXPERT_PRECISION="bf16"):
        original = load_layer(mesh, w, 1, "E", 16)
        rounded = load_layer(mesh, Rounded(w), 1, "E", 16)
    with patch.dict(os.environ, CASCADE_EXPERT_PRECISION="both"):
        packed = load_layer(mesh, w, 1, "E", 16)

    for size in (1, 16, 128):
        x = data["hidden"][1, : max(size, 32)]
        inp = upload(mesh, x, dtype=ttnn.float32)
        out = upload(mesh, torch.zeros((4, len(x), 2688)), True)
        for up, down in [(False, False), (True, False), (False, True), (True, True)]:
            print("precision", size, up, down, flush=True)

            def step(candidate):
                args = original.copy()
                aux = original["aux"].copy()
                for i, enabled in enumerate([up, down]):
                    if enabled:
                        aux[i] = candidate["aux"][i]
                args["aux"] = aux
                run(mesh, min(32, size), x=inp, output=out, prompt_groups=size == 128, route_union=size == 16, **args)

            def read():
                return torch.stack(
                    [ttnn.to_torch(t).view(-1, 2688)[:size].clone() for t in ttnn.get_device_tensors(out)]
                )

            step(rounded)
            control = read()
            step(packed)
            actual = read()
            torch.testing.assert_close(actual, control, rtol=0, atol=0)
            check(actual.float().sum(0), data["hidden"][2, :size] - x[:size])
            steps = 20 if size == 1 else 5
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step(packed)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(steps):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                samples.append((time.perf_counter() - start) * 1e6 / steps)
            ttnn.release_trace(mesh, trace)
            torch.testing.assert_close(read(), control, rtol=0, atol=0)
            print("expert us", size, up, down, round(statistics.median(samples), 3), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        probe(device, torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True))
    finally:
        ttnn.close_mesh_device(device)
