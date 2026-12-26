# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare paged prefill with dense FP32 causal SDPA and time the traced kernel."""

import argparse
import os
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


def metadata(mesh, value):
    return ttnn.from_torch(
        value,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        device=mesh,
    )


def measure(mesh, step, reps):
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


def sweep(mesh, reps, lengths, wide=True):
    """Profile the same live cache across chunk sizes at two long prefixes."""
    total = 1048576
    pages = total // 128
    prior = torch.randn(2, total, 128, dtype=torch.bfloat16)
    table = torch.zeros(16, pages, dtype=torch.int32)
    order = torch.randperm(pages)
    table[0] = order
    inverse = order.argsort()
    print("Populate one million cached rows", flush=True)
    cache = [layer.upload(mesh, z.view(pages, 128, 128)[inverse]) for z in prior]
    block_table = metadata(mesh, table)
    for end_at_limit in (False, True):
        for length in lengths:
            assert length % 32 == 0 and 0 < length <= 4096
            start = total - length if end_at_limit else 131072
            print(f"Long prefix={start} length={length}", flush=True)
            pos = torch.full((1, 32), -1, dtype=torch.int32)
            pos[0, :2] = torch.tensor([11, start])
            meta = metadata(mesh, pos)
            qkv = torch.randn(length, 1280, dtype=torch.bfloat16)
            uploaded = layer.upload(mesh, qkv)
            out = layer.upload(mesh, torch.zeros(length, 1024))

            def step():
                attention_prefill.run(mesh, uploaded, out, cache, meta, block_table, length, wide=wide)

            measure(mesh, step, reps)
            prior[:, start : start + length] = qkv[:, 1024:].view(length, 2, 128).transpose(0, 1)
            rows = torch.linspace(0, length - 1, 4).round().long()
            expected = sdpa(qkv, prior[:, : start + length], start, rows)
            targets = [ttnn.to_torch(t).view(length, 1024) for t in ttnn.get_device_tensors(out)]
            assert all(torch.equal(t, targets[0]) for t in targets)
            assert torch.isfinite(targets[0]).all()
            layer.check(targets[0][rows], expected)


def test(mesh, start, length, reps, real=None, tail=None, wide=True, tail_capacity=128):
    print(
        f"Attention prefill start={start} length={length} real={real} tail={tail} tail_capacity={tail_capacity}",
        flush=True,
    )
    total = start + length
    padded = tail_capacity if tail is not None else (length + 31) // 32 * 32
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
    if tail is not None:
        pos[0, 2], pos[0, 6] = tail
    uploaded = layer.upload(mesh, qkv, real is not None)
    out = layer.upload(mesh, torch.full((padded, 1024), float("nan")))
    prior = torch.randn(2, pages * 128, 128, dtype=torch.bfloat16)
    prior[:, start:] = -42 if tail is not None else float("nan")
    cache = [layer.upload(mesh, z.view(pages, 128, 128)[order.argsort()]) for z in prior]

    meta = metadata(mesh, pos)
    block_table = metadata(mesh, table)

    def step():
        attention_prefill.run(
            mesh, uploaded, out, cache, meta, block_table, padded if tail is not None else max(length, 32), wide=wide
        )

    measure(mesh, step, reps)
    result = torch.stack([ttnn.to_torch(t).view(padded, 1024).float() for t in ttnn.get_device_tensors(out)])
    assert torch.isfinite(result).all()
    if tail is not None:
        assert torch.count_nonzero(result[:, length:]) == 0
    if (length in (128, 256, 512, 1024) and real is None) or tail is not None:
        stride = 32 if (tail is not None and padded == 128) or length == 128 else 128
        # Compare the resident program with separately launched
        # shorter programs on a fresh shuffled cache. This includes ranks and
        # rows omitted by the long FP32 sample.
        short_cache = [layer.upload(mesh, z.view(pages, 128, 128)[order.argsort()]) for z in prior]
        for i in range(0, length, stride):
            valid = min(stride, length - i)
            pos[0, 1] = start + i
            pos[0, 2] = valid
            pos[0, 6] = int(stride == 128 and valid < 128)
            short = layer.upload(mesh, qkv[i : i + stride])
            target = layer.upload(mesh, torch.zeros(stride, 1024))
            attention_prefill.run(mesh, short, target, short_cache, metadata(mesh, pos), block_table, stride)
            for rank, t in enumerate(ttnn.get_device_tensors(target)):
                expected = ttnn.to_torch(t).view(stride, 1024)[:valid]
                assert torch.equal(result[rank, i : i + valid], expected)
                bits = result[rank, i : i + valid].bfloat16().view(torch.int16)
                assert torch.equal(bits, expected.view(torch.int16))
        for full, short in zip(cache, short_cache, strict=True):
            for x, y in zip(ttnn.get_device_tensors(full), ttnn.get_device_tensors(short), strict=True):
                a, b = ttnn.to_torch(x), ttnn.to_torch(y)
                torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)
                assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        print(f"All {length} output rows and full KV exactly match T{stride} launches on four ranks", flush=True)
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
    parser.add_argument(
        "--cases",
        nargs="*",
        default=["0,128", "127,129", "0,256", "127,512", "3141,31", "0,1536", "0,4096", "32768,4096"],
    )
    parser.add_argument("--long-tails", action="store_true")
    parser.add_argument("--tails", action="store_true")
    parser.add_argument("--layers", type=int, nargs="*", default=[5, 12, 19, 26, 33, 42])
    parser.add_argument("--sweep-lengths", nargs="+", type=int)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--wide", action=argparse.BooleanOptionalAction, default=True)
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
        if args.sweep_lengths:
            sweep(mesh, args.reps, args.sweep_lengths, args.wide)
        if args.long_tails:
            os.environ["CASCADE_LONG_TAILS"] = "1"
            for capacity, lengths in (
                (256, (129, 161, 192, 255, 256)),
                (512, (129, 289, 320, 383, 511, 512)),
                (1024, (129, 641, 672, 767, 896, 929, 1023, 1024)),
            ):
                for i, length in enumerate(lengths):
                    start = (0, 128, 4096, 32768)[i % 4]
                    test(mesh, start, length, args.reps, tail=(length, 1), wide=args.wide, tail_capacity=capacity)
                for tail in [(128, 1), (capacity + 1, 1), (161, 0), (161, 2)]:
                    test(mesh, 128, capacity, args.reps, tail=tail, wide=args.wide, tail_capacity=capacity)
        if args.tails:
            for i, length in enumerate((1, 17, 32, 33, 63, 64, 65, 80, 95, 96, 97, 117, 127, 128)):
                start = (0, 127, 128, 4096, 32768, 3173)[i % 6]
                test(mesh, start, length, args.reps, tail=(length, 1))
            for length, flag in [(0, 1), (129, 1), (65, 0), (31, 2)]:
                test(mesh, 127, 128, args.reps, tail=(length, flag))
        for case in args.cases:
            start, length = map(int, case.split(","))
            test(mesh, start, length, args.reps, wide=args.wide)
        for index in args.layers:
            test(mesh, 0, 128, 0, index)
    finally:
        ttnn.close_mesh_device(mesh)
