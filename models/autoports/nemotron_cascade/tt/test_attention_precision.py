# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure fused compensated projections against FP32 on real residuals and paired TP."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import ttnn

from . import attention, attention_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .max_attention import compare, load, query_rows
from .model import host_tensor, load_layer
from .sampler import Sampler


def download(t, width):
    return torch.stack([ttnn.to_torch(a).view(-1, width).clone() for a in ttnn.get_device_tensors(t)])


def timing(mesh, call, n):
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        call()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        reps = 4 if n >= 128 else 16
        times = []
        for _ in range(5):
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append(1e6 * (time.perf_counter() - start) / (2 * reps))
        return statistics.median(times)
    finally:
        ttnn.release_trace(mesh, trace)


def cpu(x, w, i):
    g, state = w.layer(i)
    norm = F.rms_norm(x, (2688,), g.float(), 1e-5)

    def linear(y, letter):
        return F.linear(y, state[f"{letter}_proj.weight"].float())

    q = linear(norm, "q").view(len(x), 32, 128)
    k, v = [linear(norm, a).view(len(x), 2, 128) for a in "kv"]
    mixed = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True, enable_gqa=True
    )
    mixed = mixed.transpose(0, 1).reshape(len(x), -1)
    return dict(q=q, k=k, v=v, mixed=mixed, y=x + linear(mixed, "o"))


def verify_layout(mesh, z, m, mapping, projected, width, n, split_value, paired):
    """Replay packed offsets and traced partial lengths against the full launch."""
    assert n in (32, 128, 256, 512, 1024)
    baseline = download(m, width)
    sentinel = -13.25
    offsets = (1024, 1152, 2304) if projected.shape[-1] == 2560 else (1024, 1152)
    if split_value:
        offsets += (2432,)

    def reset(count, packed):
        cache = [upload(mesh, torch.full((4, 8, 128, 128), sentinel, dtype=torch.bfloat16), True) for _ in offsets]
        result = upload(mesh, torch.full((4, n, width), sentinel, dtype=torch.bfloat16), True)
        metadata = []
        for start in range(0, n, 128) if packed else (0,):
            info = torch.full((1, 32), -1, dtype=torch.int32)
            info[0, 0], info[0, 1], info[0, 2], info[0, 6] = 0, start, 128 if packed else count, 1
            metadata.append(ttnn.to_device(host_tensor(mesh, info), mesh))
            attention_prefill.run(
                mesh,
                z,
                result,
                cache,
                metadata[-1],
                mapping,
                128 if packed else n,
                packed_start=start if packed else None,
                paired_output=paired,
            )
        actual = download(result, width)
        torch.testing.assert_close(actual[:, :count], baseline[:, :count], atol=0, rtol=0)
        if n >= 128:
            assert not torch.count_nonzero(actual[:, count:]), "Nonzero padded mixed output"
        for j, offset in enumerate(offsets):
            values = download(cache[j], 128)
            expected = projected[:, :count, offset : offset + 128]
            torch.testing.assert_close(values[:, :count], expected, atol=0, rtol=0)
            assert torch.all(values[:, count:] == sentinel), "Cache overrun"

    if n > 128:
        reset(n, True)
    reset({32: 15, 128: 33, 256: 161, 512: 289, 1024: 641}[n], False)
    print("packed and counted projection check", n, flush=True)


def measure(mesh, pool, layer, x, ref, index, n, mode, seed, timed, args):
    first = args.decode_prefix if n < 32 else 0
    assert first >= 0 and first + n <= len(x)
    os.environ["CASCADE_WIDE_ATTENTION"] = str(mode)
    b = min(n, 32)
    r = max(n, 32)
    ring = Collective(mesh, b, pool)
    padded = torch.zeros(r, 2688, dtype=torch.float32)
    padded[:n] = x[first : first + n]
    inputs = upload(mesh, padded, dtype=ttnn.float32)
    output = upload(mesh, torch.zeros(r, 2688), dtype=ttnn.float32)
    meta = torch.full((1, 32), -1, dtype=torch.int32)
    table = torch.zeros(16, 8192, dtype=torch.int32)
    mixed_width = 2048 if mode >= 2 else 1024
    names = ("k", "v", "k_low", "v_low")[: 2 + int(args.split_key) + int(args.split_value)]
    if n >= 32:
        q_width = 2560 if args.split_key else 2304 if mode >= 3 else 1280
        z = upload(mesh, torch.zeros(4, r, q_width), True)
        mixed = upload(mesh, torch.zeros(4, r, mixed_width), True)
        meta[0, :2] = 0
        table[0, :8] = torch.arange(8, dtype=torch.int32)
        cache = attention.prepare(mesh, 8, 128, split_key=args.split_key, split_value=args.split_value)
    else:
        # User i sees the same causal prefix as query first+i in prefill.
        # Clear the appended row to independently verify decode writes.
        assert seed is not None and first + n <= len(seed["y"])
        stride = (first + n + 127) // 128
        pages = [torch.zeros(4, n, stride * 128, 128, dtype=torch.bfloat16) for _ in names]
        for row in range(n):
            position = first + row
            meta[0, 2 * row] = row
            meta[0, 2 * row + 1] = position
            table[row, :stride] = torch.arange(row * stride, (row + 1) * stride)
            for p, name in zip(pages, names, strict=True):
                p[:, row, :position] = seed[name][:, :position]
        cache = [upload(mesh, v.reshape(4, n * stride, 128, 128), True) for v in pages]
    metadata = ttnn.to_device(host_tensor(mesh, meta), mesh)
    mapping = ttnn.to_device(host_tensor(mesh, table), mesh)

    paired = n > 32 and "prompt_down" in layer

    def pair():
        for site in (0, 1):
            if n < 32:
                run(
                    mesh,
                    n,
                    x=inputs,
                    output=output,
                    aux=cache,
                    metadata=metadata,
                    pages=mapping,
                    collective=ring,
                    site=site,
                    **layer,
                )
                continue
            if n > 32:
                prompt_projection.project(mesh, inputs, layer, z)
            else:
                run(mesh, 32, "PROJECTION_ONLY", 40, inputs, layer["gamma"], layer["up"], None, z)
            attention_prefill.run(mesh, z, mixed, cache, metadata, mapping, n, paired_output=paired)
            if n > 32:
                prompt_projection.post(mesh, inputs, mixed, layer, output, ring)
            else:
                run(mesh, 32, "POST_ONLY", 84, inputs, None, mixed, layer["down"], output, collective=ring, site=site)

    print("attention", index, mode, n, flush=True)
    pair()
    observed = download(output, 2688)[:, :n]
    assert torch.isfinite(observed).all() and torch.equal(observed, observed[:1].expand_as(observed))
    us = timing(mesh, pair, n) if timed else None
    if timed:
        torch.testing.assert_close(download(output, 2688)[:, :n], observed, atol=0, rtol=0)
    result = dict(y=observed[0])
    if n >= 32:
        qkv = download(z, q_width)
        if args.split_key and attention.qk_clip():
            check_clipped(qkv)
        result["q"] = query_rows(qkv[..., :1280])
        if mode >= 3:
            assert torch.count_nonzero(qkv[..., 1280:]) > 0
            result["q"] += query_rows(qkv[..., 1280:])
        m = download(mixed, mixed_width).float()
        if mode >= 2:
            h, l = m.chunk(2, -1)
            assert torch.count_nonzero(l) > 0
            m = h + l
        result["mixed"] = m.transpose(0, 1).reshape(n, -1)
        if args.verify_joins:
            verify_layout(mesh, z, mixed, mapping, qkv, mixed_width, n, args.split_value, paired)
    err = {name: compare(val, ref[name][first : first + n])["rel"] for name, val in result.items()}
    for i, name in enumerate(names):
        values = download(cache[i], 128)
        if n >= 32:
            values = values[:, :n]
            offset = (1024, 1152, 2304, 2432)[i]
            torch.testing.assert_close(values, qkv[:, :, offset : offset + 128], atol=0, rtol=0)
        else:
            values = values[:, first :: stride * 128 + 1]
            torch.testing.assert_close(values, seed[name][:, first : first + n], atol=0, rtol=0)
        assert torch.equal(values[::2], values[1::2])
        if name not in ("k_low", "v_low"):
            err[name] = compare(values[::2].transpose(0, 1), ref[name][first : first + n])["rel"]
        result[name] = values
    if args.split_key:
        reconstructed = result["k"].float() + result["k_low"].float()
        err["reconstructed_k"] = compare(reconstructed[::2].transpose(0, 1), ref["k"][first : first + n])["rel"]
    if args.split_value:
        projected = result["v"].float() + result["v_low"].float()
        err["reconstructed_v"] = compare(projected[::2].transpose(0, 1), ref["v"][first : first + n])["rel"]
    print(json.dumps(dict(index=index, n=n, mode=mode, us=us, err=err)), flush=True)
    return result


def decode_history(mesh, pool, layer, cache, mapping, args):
    """Replay identical one-user steps with every requested gather scheme."""
    original = load(args.teacher / "full4.pt")
    collective = Collective(mesh, 1, pool)
    output = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
    for position in (1048575, 32768, 128, 0):
        inputs = upload(mesh, original[position : position + 1].expand(32, -1), dtype=ttnn.float32)
        info = torch.full((1, 32), -1, dtype=torch.int32)
        info[0, 0], info[0, 1] = 0, position
        metadata = ttnn.to_device(host_tensor(mesh, info), mesh)

        def pair():
            for site in (0, 1):
                run(
                    mesh,
                    1,
                    x=inputs,
                    output=output,
                    aux=cache,
                    metadata=metadata,
                    pages=mapping,
                    collective=collective,
                    site=site,
                    **layer,
                )

        expected = None
        for gather in args.gathers:
            os.environ["CASCADE_ATTENTION_GATHER"] = str(gather)
            print("B1 history", position, gather, flush=True)
            pair()
            got = download(output, 2688)[:, 0]
            assert torch.isfinite(got).all() and torch.equal(got, got[:1].expand_as(got))
            if expected is None:
                expected = got
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
            us = timing(mesh, pair, 1)
            torch.testing.assert_close(download(output, 2688)[:, 0], expected, atol=0, rtol=0)
            print("B1 exact us", position, gather, us, flush=True)


def prefill_history(mesh, z, mixed, baseline, cache, positions, mapping, share, paired):
    """Run both V schedules at the last page and compare all ranks."""
    for writer in (1, 0, 1):
        os.environ["CASCADE_GQA_SHARE" if share else "CASCADE_GQA_V_WRITER"] = str(writer)
        for n in (1024, 128):
            scratch = upload(mesh, torch.zeros_like(baseline), True)

            def call():
                attention_prefill.run(
                    mesh,
                    z,
                    scratch,
                    cache,
                    positions[-1 if n == 128 else 0],
                    mapping,
                    n,
                    packed_start=896 if n == 128 else None,
                    paired_output=paired,
                )

            call()
            ttnn.synchronize_device(mesh)
            samples = []
            for _ in range(5):
                begin = time.perf_counter()
                call()
                ttnn.synchronize_device(mesh)
                samples.append(1000 * (time.perf_counter() - begin))
            obs = download(scratch, mixed.shape[-1])
            torch.testing.assert_close(obs[:, -n:], baseline[:, -n:], atol=0, rtol=0)
            print(
                "KV share exact ms" if share else "V writer exact ms",
                n,
                writer,
                statistics.median(samples),
                samples,
                flush=True,
            )


def check_clipped(qkv):
    """A nonzero group has a peak high coefficient in 32..63. Check its grid and residual."""
    for plane in (qkv[..., :1024], qkv[..., 1024:1152]):
        hi = plane.float().reshape(-1, 8)
        offset = 1280 if plane.shape[-1] == 1024 else 2304
        lo = qkv[..., offset : offset + plane.shape[-1]].float().reshape_as(hi)
        step = torch.exp2(torch.frexp(hi.abs().amax(-1, keepdim=True)).exponent.float() - 6)
        coeff = hi / step
        assert (coeff == coeff.round()).all() and (coeff.abs() <= 63).all()
        assert (lo.abs() <= step).all()
        # A rounding across an exponent boundary would produce ±64 instead.
        assert ((coeff.abs() == 63) & (lo.abs() > step * 0.5)).any()


def teacher_key(values, bits, low):
    """Prepare a pre-existing K cache on the same grid as current projected keys."""
    result = torch.empty_like(values, dtype=torch.bfloat16)
    for out, src in zip(result.split(4096), values.split(4096), strict=True):
        group = src.float().reshape(-1, 8)
        peak = group.abs().amax(-1, keepdim=True)
        step = torch.exp2((torch.frexp(peak).exponent - 1 - bits).float().clamp_min(-126))
        coeff = (group / step).round()
        if attention.qk_clip():
            coeff.clamp_(-63, 63)
        high = (coeff * step).view_as(src)
        out.copy_(src - high if low else high)
    return result


def max_teacher(mesh, pool, weights, args):
    """Compare the last 1024 prompt rows to the exact 1M FP32 trajectory."""
    directory = args.teacher
    n = 1024
    total = 1048576
    start = total - n
    print("Loading teacher L5", start, flush=True)
    x = load(directory / "full4.pt")[-n:]
    truth = load(directory / "5.pt")[-n:]
    assert x.shape == truth.shape == (n, 2688)
    inputs = upload(mesh, x, dtype=ttnn.float32)
    output = upload(mesh, torch.zeros_like(x), dtype=ttnn.float32)
    layer = load_layer(mesh, weights, 5, "*", 16)
    paired = "prompt_down" in layer
    ring = Collective(mesh, 32, pool)
    gamma, params = weights.layer(5)
    qref = F.linear(F.rms_norm(x, (2688,), gamma.float(), 1e-5), params["q_proj.weight"].float()).view(n, 32, 128)
    cache = []
    kv = []
    names = ("k", "v", "k_low", "v_low")[: 2 + int(args.split_key) + int(args.split_value)]
    for name in names:
        values = load(directory / f"{name[0]}5.pt")
        assert values.shape == (total, 2, 128)
        if name not in ("k_low", "v_low"):
            kv.append(values[-n:].clone())
        if name in ("k", "k_low") and args.split_key and args.modes == [4] and attention.key_bits():
            values = teacher_key(values, attention.key_bits(), name == "k_low")
        elif name in ("k_low", "v_low"):
            values = values - values.bfloat16().float()
        source = values.bfloat16().transpose(0, 1).repeat_interleave(2, dim=0).view(4, total // 128, 128, 128)
        source[:, start // 128 :].zero_()
        cache.append(upload(mesh, source, True))
        del source
    table = torch.zeros(16, 8192, dtype=torch.int32)
    table[0] = torch.arange(8192, dtype=torch.int32)
    mapping = ttnn.to_device(host_tensor(mesh, table), mesh)
    positions = []
    for pos in range(start, total, 128):
        meta = torch.full((1, 32), -1, dtype=torch.int32)
        meta[0, 0], meta[0, 1] = 0, pos
        positions.append(ttnn.to_device(host_tensor(mesh, meta), mesh))

    controls = {}
    for mode in args.modes:
        print("L5 1048576 precision", mode, flush=True)
        os.environ["CASCADE_WIDE_ATTENTION"] = str(mode)
        q_width = 2560 if args.split_key else 2304 if mode >= 3 else 1280
        m_width = 2048 if mode >= 2 else 1024
        z = upload(mesh, torch.zeros(4, n, q_width), True)
        mixed = upload(mesh, torch.zeros(4, n, m_width), True)

        def mix():
            attention_prefill.run(mesh, z, mixed, cache, positions[0], mapping, n, paired_output=paired)

        def step():
            prompt_projection.project(mesh, inputs, layer, z)
            mix()
            prompt_projection.post(mesh, inputs, mixed, layer, output, ring)

        step()
        observed = download(output, 2688)
        assert torch.isfinite(observed).all() and torch.equal(observed, observed[:1].expand_as(observed))
        y = observed[0]
        qkv = download(z, q_width)
        if args.split_key and attention.qk_clip():
            check_clipped(qkv)
        query = query_rows(qkv)
        if mode >= 3:
            query += query_rows(qkv[..., 1280:])
        if mode:
            key = "k8" if mode == 4 else "projected"
            if key in controls:
                torch.testing.assert_close(qkv[..., 1024:1280], controls[key], atol=0, rtol=0)
            else:
                controls[key] = qkv[..., 1024:1280].clone()
        baseline = download(mixed, m_width)
        result = dict(mode=mode, post=compare(y, truth), update=compare(y - x, truth - x), query=compare(query, qref))
        for index, name in enumerate(("k", "v")):
            values = qkv[:, :, 1024 + index * 128 : 1152 + index * 128]
            assert torch.equal(values[::2], values[1::2])
            result[name] = compare(values[::2].transpose(0, 1), kv[index])
        if args.split_key:
            projected = qkv[..., 1024:1152].float() + qkv[..., 2304:2432].float()
            assert torch.equal(projected[::2], projected[1::2])
            result["reconstructed_k"] = compare(projected[::2].transpose(0, 1), kv[0])
        if args.split_value:
            projected = qkv[..., 1152:1280].float() + qkv[..., 2432:2560].float()
            assert torch.equal(projected[::2], projected[1::2])
            result["reconstructed_v"] = compare(projected[::2].transpose(0, 1), kv[1])
        print("L5 errors", json.dumps(result), flush=True)
        samples = []
        for _ in range(5):
            ttnn.synchronize_device(mesh)
            begin = time.perf_counter()
            mix()
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter() - begin) * 1000)
        print("L5 SDPA ms", mode, statistics.median(samples), samples, flush=True)
        if args.probe_pv_overlap:
            torch.testing.assert_close(download(mixed, m_width), baseline, atol=0, rtol=0)
            for overlap in ("1", "0"):
                os.environ["CASCADE_PV_OVERLAP"] = overlap
                mixed = upload(mesh, torch.full((4, n, m_width), -37.0), True)
                print("PV pipeline", overlap, flush=True)
                mix()
                trial = download(mixed, m_width)
                if not torch.equal(trial, baseline):
                    diff = (trial.float() - baseline.float()).abs().view(4, n, 2, 8, 128)
                    per_head = diff.permute(2, 3, 0, 1, 4).reshape(16, -1)
                    print("PV mismatch counts", (per_head != 0).sum(1).tolist(), flush=True)
                    print("PV mismatch maxima", per_head.amax(1).tolist(), flush=True)
                torch.testing.assert_close(trial, baseline, atol=0, rtol=0)
                samples = []
                for _ in range(5):
                    ttnn.synchronize_device(mesh)
                    begin = time.perf_counter()
                    mix()
                    ttnn.synchronize_device(mesh)
                    samples.append((time.perf_counter() - begin) * 1000)
                torch.testing.assert_close(download(mixed, m_width), baseline, atol=0, rtol=0)
                print("PV pipeline exact ms", overlap, statistics.median(samples), samples, flush=True)
            os.environ["CASCADE_PV_OVERLAP"] = "1"
        torch.testing.assert_close(download(mixed, m_width), baseline, atol=0, rtol=0)
        if args.verify_joins:
            # Poison all output tiles before the independently dispatched
            # sequence of eight 128-row appends.
            scratch = upload(mesh, torch.full((4, n, m_width), -37.0), True)
            for offset, meta in enumerate(positions):
                attention_prefill.run(
                    mesh, z, scratch, cache, meta, mapping, 128, packed_start=offset * 128, paired_output=paired
                )
            torch.testing.assert_close(download(scratch, m_width), baseline, atol=0, rtol=0)
            print("L5 T1024 and eight T128 exact", mode, flush=True)
        if args.probe_v or args.probe_peers:
            prefill_history(mesh, z, mixed, baseline, cache, positions, mapping, args.probe_peers, paired)
        if args.gathers:
            decode_history(mesh, pool, layer, cache, mapping, args)


def ragged(mesh, pool, layer, x, seed, args):
    """Compare mixed rows and sparse slot maps to single-query launches on shuffled pages."""
    positions = [1023, 0, 128, 1, 127, 896, 641, 895, 512, 129, 636, 383, 320, 1022, 7, 224]
    rng = torch.Generator().manual_seed(353)
    sizes = [p // 128 + 1 for p in positions]
    count = sum(sizes)
    maps = torch.zeros(16, 8192, dtype=torch.int32)
    names = ("k", "v", "k_low", "v_low")[: 2 + int(args.split_key) + int(args.split_value)]
    # Keep page 0 as a canary for any writes from inactive slots.
    pages = {name: torch.zeros(4, count + 1, 128, 128, dtype=torch.bfloat16) for name in names}
    order = torch.randperm(count, generator=rng) + 1
    for i, partition in enumerate(order.split(sizes)):
        maps[i, : sizes[i]] = partition
        for name in names:
            pages[name][:, partition] = seed[name][:, : sizes[i] * 128].reshape(4, -1, 128, 128)
    cache = [upload(mesh, pages[name], True) for name in names]
    buffers = {b: Collective(mesh, b, pool) for b in (1, 2, 4, 6, 8, 16)}

    def launch(b, users, selected, timed):
        output = upload(mesh, torch.full((32, 2688), float("nan")), dtype=ttnn.float32)
        row = torch.as_tensor(selected)
        index = torch.as_tensor(users)
        state = torch.full((16, 2), -1, dtype=torch.int32)
        absolute = [positions[i] for i in users]
        state[row, 0] = (15 - index).int()
        state[row, 1] = torch.tensor(absolute, dtype=torch.int32)
        table = torch.zeros_like(maps)
        table[row] = maps[index]
        data = torch.zeros(32, 2688)
        data[row] = x[absolute]
        inputs = upload(mesh, data, dtype=ttnn.float32)
        metadata = ttnn.to_device(host_tensor(mesh, state.view(1, 32)), mesh)
        mapping = ttnn.to_device(host_tensor(mesh, table), mesh)

        def pair():
            for site in (0, 1):
                run(
                    mesh,
                    b,
                    x=inputs,
                    output=output,
                    aux=cache,
                    metadata=metadata,
                    pages=mapping,
                    collective=buffers[b],
                    site=site,
                    **layer,
                )

        pair()
        got = download(output, 2688)[:, row]
        assert torch.isfinite(got).all() and torch.equal(got, got[:1].expand_as(got))
        us = timing(mesh, pair, b) if timed else None
        if timed:
            torch.testing.assert_close(download(output, 2688)[:, row], got, rtol=0, atol=0)
        return got[0], us

    os.environ["CASCADE_ATTENTION_GATHER"] = "0"
    solo = torch.cat([launch(1, [i], [0], False)[0] for i in range(16)])
    for b in (1, 2, 4, 6, 8, 16):
        # Test every occupancy without changing placement across variants.
        placement = torch.randperm(b, generator=rng)
        for mode in [*args.gathers, "auto"]:
            os.environ["CASCADE_ATTENTION_GATHER"] = str(mode)
            for active in range(b, 0, -1):
                users = list(range(active))
                timed = active in (b, max(1, b - 1))
                observed, us = launch(b, users, placement[:active], timed)
                if not torch.equal(observed.view(torch.int32), solo[users].view(torch.int32)):
                    raise AssertionError((b, active, mode, (observed - solo[users]).abs().max().item()))
                if timed:
                    print("ragged us", b, active, mode, us, flush=True)
            for t, name in zip(cache, names, strict=True):
                torch.testing.assert_close(download(t, 128).view_as(pages[name]), pages[name], atol=0, rtol=0)
        print("exact for all occupancies", b, flush=True)


def cold(mesh, pool, layer, x, ref, index, n, mode, seed, args):
    expected = None
    for stream, peer in ((0, 0), (1, 0), (0, 1), (1, 0), (0, 0)):
        os.environ["CASCADE_GQA_V_WRITER"] = str(stream)
        os.environ["CASCADE_GQA_SHARE"] = str(peer)
        result = measure(mesh, pool, layer, x, ref, index, n, mode, seed, True, args)
        if expected is None:
            expected = result
        else:
            for key in expected:
                torch.testing.assert_close(result[key], expected[key], atol=0, rtol=0)
        print("cold exact", n, stream, peer, flush=True)
    return expected


def exercise(mesh, args):
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=True)
    sampler = Sampler(mesh)
    print("worker L1 and sampler", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    w = Weights()
    if args.teacher:
        max_teacher(mesh, pool, w, args)
    assert max(args.sizes) >= 32
    for i in args.layers:
        layer = load_layer(mesh, w, i, "*", 16)
        x = load(args.snapshot / f"residual-{i-1}.pt")[-1024:]
        ref = cpu(x, w, i)
        for mode in args.modes:
            seed = None
            decode = None
            for n in sorted(set(args.sizes), reverse=True):
                expected = None
                for gather in args.gathers if args.gathers and n < 32 else [None]:
                    if gather is not None:
                        print("gather", gather, flush=True)
                        os.environ["CASCADE_ATTENTION_GATHER"] = str(gather)
                    if args.cold and n in (128, 1024):
                        result = cold(mesh, pool, layer, x, ref, i, n, mode, seed, args)
                    else:
                        result = measure(mesh, pool, layer, x, ref, i, n, mode, seed, i == args.layers[0], args)
                    if expected is None:
                        expected = result
                    else:
                        for key in expected:
                            torch.testing.assert_close(result[key], expected[key], atol=0, rtol=0)
                if n >= 32:
                    if seed is None:
                        seed = result
                    else:
                        for key, val in result.items():
                            want = seed[key][:, :n] if key in ("k", "v", "k_low", "v_low") else seed[key][:n]
                            torch.testing.assert_close(val, want, atol=0, rtol=0)
                else:
                    if decode is None:
                        decode = result["y"]
                    else:
                        torch.testing.assert_close(result["y"], decode[:n], atol=0, rtol=0)
            print("exact across tested prompt widths and decode buckets", i, mode, flush=True)
            if args.ragged:
                ragged(mesh, pool, layer, x, seed, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[19, 33])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 128, 32, 16, 1])
    parser.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--decode-prefix", type=int, default=0)
    parser.add_argument("--verify-joins", action="store_true")
    parser.add_argument("--teacher", type=Path, help="Also measure T1024 at the million-token limit using exact L5")
    parser.add_argument(
        "--split-key", action="store_true", help="Exercise a third K residual buffer for all test layers"
    )
    parser.add_argument("--gathers", type=int, nargs="+", choices=range(4))
    parser.add_argument("--probe-v", action="store_true")
    parser.add_argument("--probe-peers", action="store_true")
    parser.add_argument("--query-bits", nargs="+", type=int, choices=range(7))
    parser.add_argument("--key-bits", nargs="+", type=int, choices=range(7))
    parser.add_argument("--qk-clip", nargs="+", type=int, choices=(0, 1))
    parser.add_argument("--round-query", nargs="+", type=int, choices=(0, 1))
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--split-value", action="store_true")
    parser.add_argument("--pv-grids", choices=sorted(attention.PV_GRIDS), nargs="+")
    parser.add_argument("--probe-pv-overlap", action="store_true")
    args = parser.parse_args()
    if args.probe_pv_overlap and (
        not args.teacher
        or not args.verify_joins
        or not args.split_value
        or args.modes != [4]
        or not args.query_bits
        or len(args.query_bits) != 1
        or args.pv_grids
        or os.getenv("CASCADE_PV_MODE") != "2"
        or os.getenv("CASCADE_PV_GRID") != "5x0"
        or os.getenv("CASCADE_PV_OVERLAP", "0") != "0"
    ):
        parser.error("Probe paired 5x0 from a single non-overlapped configuration with teacher and join checks")
    if args.pv_grids and (not args.query_bits or not args.split_value or os.getenv("CASCADE_PV_MODE") != "2"):
        parser.error("Probability grids require --query-bits, --split-value and CASCADE_PV_MODE=2")
    if args.split_value and not args.split_key:
        parser.error("A low V plane requires --split-key")
    if args.qk_clip and (not args.key_bits or len(args.key_bits) != len(args.qk_clip)):
        parser.error("Pass one QK clipping flag per key width")
    if args.round_query and (not args.key_bits or len(args.key_bits) != len(args.round_query)):
        parser.error("Pass one rounded query flag per key width")
    if args.key_bits and (not args.split_key or not args.query_bits or len(args.key_bits) != len(args.query_bits)):
        parser.error("Pass a key grid for each query grid, with --split-key")
    if args.split_key and attention.key_bits() and args.modes != [4]:
        parser.error("Key grids require --modes 4")
    if args.cold and (not args.split_key or not {1024, 128}.issubset(args.sizes)):
        parser.error("--cold requires --split-key and both T128 and T1024")
    if args.ragged and (not args.gathers or max(args.sizes) != 1024):
        parser.error("--ragged requires a gather trial with a T1024 prefix")
    if args.probe_peers and (not args.teacher or not args.split_key or args.probe_v):
        parser.error("--probe-peers requires --teacher, --split-key and no --probe-v")
    if args.probe_v and (not args.teacher or not args.split_key):
        parser.error("--probe-v requires --teacher and --split-key")
    if args.gathers and (args.gathers[0] != 0 or len(args.modes) != 1 or args.modes[0] < 3):
        parser.error("Gather trials require a leading 0 control and one split-query mode")
    if args.split_key and min(args.modes) < 3:
        parser.error("--split-key requires --modes 3 or 4")
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        if args.query_bits:
            if args.modes != [4]:
                raise ValueError("Query precision sweep requires --modes 4")
            keys = args.key_bits or [attention.key_bits()] * len(args.query_bits)
            combined = args.round_query or [int(attention.round_query())] * len(keys)
            clips = args.qk_clip or [int(os.getenv("CASCADE_QK_CLIP", "0"))] * len(keys)
            os.environ["CASCADE_WIDE_ATTENTION"] = str(args.modes[0])
            for bits, kbits, rounded, clip in zip(args.query_bits, keys, combined, clips, strict=True):
                if rounded and not kbits:
                    raise ValueError("The rounded third operand requires a shared K grid")
                os.environ["CASCADE_ROUND_QUERY"] = str(rounded)
                os.environ["CASCADE_QUERY_BITS"] = str(bits)
                os.environ["CASCADE_KEY_BITS"] = str(kbits)
                os.environ["CASCADE_QK_CLIP"] = str(clip)
                print(
                    "query bits", bits, "key bits", kbits, "rounded", rounded, "clip", attention.qk_clip(), flush=True
                )
                for grid in args.pv_grids or (None,):
                    if grid:
                        os.environ["CASCADE_PV_GRID"] = grid
                        print("PV grid", grid, flush=True)
                    exercise(dev, args)
                    ttnn.synchronize_device(dev)
        else:
            exercise(dev, args)
    finally:
        ttnn.close_mesh_device(dev)
