# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare vocabulary stripes with the same BF16 weights and active inputs."""

import os
import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload


def time_head(mesh, inp, gamma, weight, out, n, depth, workers):
    def step():
        run(mesh, n, "LM_HEAD", 1024, inp, gamma, weight, None, out, head_workers=workers, head_depth=depth)

    step()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(4):
            step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(8):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 1e6 / 32)
    ttnn.release_trace(mesh, trace)
    print("head", n, weight.shape[-1], depth, workers, round(statistics.median(samples), 3), flush=True)
    return torch.stack([ttnn.to_torch(t).view(32, -1)[:n] for t in ttnn.get_device_tensors(out)])


def test(mesh):
    w = Weights()
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    gamma = upload(mesh, w["backbone.norm_f.weight"].expand(32, -1))
    matrix = w["lm_head.weight"].view(4, 32768, 2688).transpose(1, 2)
    dtype = ttnn.bfloat8_b if os.environ.get("CASCADE_BFP8_HEAD", "0") == "1" else ttnn.bfloat16
    print("head dtype", dtype, flush=True)
    standard = upload(mesh, matrix, True, dtype=dtype)
    cols = upload(
        mesh, matrix.reshape(4, 84, 32, 1024, 32).permute(0, 3, 1, 2, 4).reshape(4, -1, 32), True, dtype=dtype
    )
    inp = upload(mesh, data["hidden"][-1, :32])
    out = upload(mesh, torch.zeros(4, 32, 32768), True)
    for n in (1, 16):
        ref = time_head(mesh, inp, gamma, standard, out, n, 84, 100)
        assert ref.isfinite().all()
        logits = ref.permute(1, 0, 2).reshape(n, -1).float()
        gold = data["logits"][:n]
        kl = torch.nn.functional.kl_div(logits.log_softmax(-1), gold.softmax(-1), reduction="none").sum(-1)
        print(
            "head KL",
            kl.mean().item(),
            kl.quantile(0.95).item(),
            (logits.argmax(-1) == gold.argmax(-1)).sum().item(),
            n,
            flush=True,
        )
        from .layer import check

        check(logits, gold)
        for m in (standard, cols):
            for depth in (84, 168):
                for workers in (100, 96, 94, 86, 64):
                    actual = time_head(mesh, inp, gamma, m, out, n, depth, workers)
                    torch.testing.assert_close(ref, actual, atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(6)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        test(dev)
    finally:
        ttnn.close_mesh_device(dev)
