# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare paged prefill with dense FP32 causal SDPA and time the traced kernel."""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

import ttnn

from . import attention_prefill, layer
from .test_attention import pack_weights


def sdpa(qkv, kv, start, rows):
    k, v = (t.float() for t in kv)
    q = qkv[rows, :1024].float().reshape(-1, 8, 128)
    result = []
    for x, idx in zip(q.split(64), rows.split(64), strict=True):
        scores = (x.flatten(0, 1) @ k.T).view(-1, 8, len(k)) * 128**-0.5
        mask = torch.arange(len(k))[None, :] > (start + idx[:, None])
        scores.masked_fill_(mask[:, None], -torch.inf)
        result.append((scores.softmax(-1).flatten(0, 1) @ v).view(-1, 1024))
    return torch.cat(result)


def test(mesh, start, length, reps, real=None):
    print(f"Attention prefill start={start} length={length} real={real}", flush=True)
    total = start + length
    padded = (length + 31) // 32 * 32
    if real is not None:
        assert (start, length) == (0, 128)
        hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
        x = hidden[real, :length]
        gamma, w = layer.Weights().layer(real)
        up, down = pack_weights(w)
        qkv = (F.rms_norm(x, (2688,), gamma.float(), eps=1e-5) @ up.float()).bfloat16()
    else:
        qkv = torch.randn(padded, 1280, dtype=torch.bfloat16)
        qkv[length:] = float("nan")
    pages = (total + 127) // 128
    table = torch.zeros(16, 8192, dtype=torch.int32)
    order = torch.randperm(pages)
    table[0, :pages] = order
    pos = torch.full((1, 32), -1, dtype=torch.int32)
    pos[0, :2] = torch.tensor([11, start])
    if padded == 32:
        pos[0, 2] = length
    uploaded = layer.upload(mesh, qkv, real is not None)
    out = layer.upload(mesh, torch.zeros(padded, 1024))
    prior = torch.randn(2, pages * 128, 128, dtype=torch.bfloat16)
    prior[:, start:] = float("nan")
    cache = [layer.upload(mesh, z.view(pages, 128, 128)[order.argsort()]) for z in prior]

    def metadata(value):
        return ttnn.from_torch(
            value,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            device=mesh,
        )

    meta = metadata(pos)
    block_table = metadata(table)

    def step():
        attention_prefill.run(mesh, uploaded, out, cache, meta, block_table, max(length, 32))

    step()
    ttnn.synchronize_device(mesh)
    if reps:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            step()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        samples = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            begin = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter() - begin) * 1e6 / reps)
        ttnn.release_trace(mesh, trace)
        print("traced us", statistics.median(samples), samples, flush=True)
    result = torch.stack([ttnn.to_torch(t).view(padded, 1024).float() for t in ttnn.get_device_tensors(out)])
    assert torch.isfinite(result).all()
    sample_count = min(length, max(16, 16000000 // total))
    rows = torch.linspace(0, length - 1, sample_count).round().long()
    for rank, y in enumerate(result):
        if real is None and rank:
            assert torch.equal(y, result[0])
            continue
        src = qkv if real is None else qkv[rank]
        prior[:, start:total] = src[:length, 1024:].view(length, 2, 128).transpose(0, 1)
        expected = sdpa(src, prior[:, :total], start, rows)
        layer.check(y[rows], expected)
        for buf, gold in zip(cache, prior, strict=True):
            read = ttnn.to_torch(ttnn.get_device_tensors(buf)[rank])[order].view(-1, 128)
            torch.testing.assert_close(read, gold, atol=0, rtol=0, equal_nan=True)
    if real is not None:
        residual = hidden[real + 1, :length] - x
        delta = (result @ down.float()).sum(0)
        layer.check(delta, residual)
        layer.check(delta + x, hidden[real + 1, :length])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", default=["0,128", "127,129", "3141,31", "0,1536", "0,4096", "32768,4096"])
    parser.add_argument("--layers", type=int, nargs="*", default=[5, 12, 19, 26, 33, 42])
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(316)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        for case in args.cases:
            start, length = map(int, case.split(","))
            test(mesh, start, length, args.reps)
        for index in args.layers:
            test(mesh, 0, 128, 0, index)
    finally:
        ttnn.close_mesh_device(mesh)
