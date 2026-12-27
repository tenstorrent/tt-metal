# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate the standalone mixer with HF input/output projection boundaries."""

import argparse
import os
import statistics
import time

import torch


@torch.inference_mode()
def exercise(
    mesh,
    index,
    length,
    benchmark,
    prefix=False,
    read_noc0=True,
    compact=False,
    counted=False,
    broadcast=False,
    split_norm=False,
    lookahead=False,
    wide_carry=False,
    gather_pipeline=False,
    fold_norm=False,
    defer_write=False,
    push_bc=0,
    pair_carry=False,
    share_decay=0,
    scan_overlap=0,
    scan_release=0,
):
    from transformers import DynamicCache

    import ttnn

    from ..reference.goldens import Checkpoint
    from . import mamba, mamba_prefill
    from .layer import Weights, check, upload
    from .test_mamba import pack_cache

    weights = Weights()
    gold = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    capacity = (length + 31) // 32 * 32
    padded = gold[index].repeat((length + 127) // 128, 1)[:capacity]
    x = padded[:length]
    model = Checkpoint(weights.path)
    layer = model.block(index)
    cache = DynamicCache(config=model.config)
    values = []
    layer.mixer.out_proj.register_forward_pre_hook(lambda mod, inp: values.append(inp[0][0].clone()))
    for chunk in x.split(128):
        layer(chunk[None], past_key_values=cache)
    reference = torch.cat(values)
    past = cache.layers[index]
    history, state = pack_cache(past.conv_states[0], past.recurrent_states[0], 1)
    w = layer.mixer.state_dict()
    projected = layer.norm(padded) @ mamba.pack_in(w).float()
    inp = upload(mesh, projected, True)
    out = upload(mesh, torch.zeros(4, capacity, 1024), True)
    aux = mamba.prepare(mesh, w, 1)
    meta = torch.zeros(1, 32, dtype=torch.int32)
    meta[0, 2] = length % 32
    metadata = ttnn.from_torch(meta, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def run(timer=None):
        mamba_prefill.run(
            mesh,
            inp,
            out,
            aux,
            metadata,
            capacity,
            read_noc0=read_noc0,
            compact=compact,
            broadcast_prefix=broadcast,
            split_norm=split_norm,
            lookahead=lookahead,
            wide_carry=wide_carry,
            gather_pipeline=gather_pipeline,
            fold_norm=fold_norm,
            defer_write=defer_write,
            push_bc=push_bc,
            pair_carry=pair_carry,
            share_decay=share_decay,
            scan_overlap=scan_overlap,
            scan_release=scan_release,
            timing=timer,
        )

    def download(t):
        return torch.stack([ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(t)])

    print(f"Launch SSD layer={index} T={length}", flush=True)
    run()

    def active():
        return download(out).float().reshape(4, capacity, 1024).transpose(0, 1).reshape(capacity, 4096)[:length]

    actual = active()
    got_history = download(aux[2]).reshape_as(history)
    got_state = download(aux[3]).reshape_as(state)
    print("history", flush=True)
    check(got_history, history)
    print("final state", flush=True)
    print(got_state.abs().max(), state.abs().max(), flush=True)
    for i in range(0, length, 32):
        r = reference[i : i + 32]
        a = actual[i : i + 32]
        print(
            f"block={i} rel={(a-r).norm()/r.norm():.6g} maxerr={(a-r).abs().max():.6g} first={a[0,:4]} ref={r[0,:4]}",
            flush=True,
        )
    check(got_state, state)
    check(actual, reference)
    if capacity != length:
        # Even a different projected padding must give identical active
        # output rows, convolution histories and carried matrices.
        projected[:, length:].zero_()
        inp = upload(mesh, projected, True)
        run()
        assert torch.equal(actual, active())
        assert torch.equal(got_history, download(aux[2]).reshape_as(history))
        assert torch.equal(got_state, download(aux[3]).reshape_as(state))
        print("Trailing-row invariance verified", flush=True)
    if prefix:
        if length <= 32:
            raise ValueError("Prefix replay requires at least 33 valid tokens")
        # Live slot zero, one reserved slot and two saved prefixes.
        saved = mamba.prepare(mesh, w, 4)
        split = 128 if length > 128 else 32

        def part(begin, end, restore=-1, save=-1, rows=-1):
            n = end - begin
            labels = torch.zeros(1, 32, dtype=torch.int32)
            labels[0, :6] = torch.tensor([0, begin, 0 if end < capacity else length % 32, restore, save, rows])
            tags = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            start = upload(mesh, projected[:, begin:end], True)
            result = upload(mesh, torch.zeros(4, n, 1024), True)
            mamba_prefill.run(
                mesh,
                start,
                result,
                saved,
                tags,
                n,
                read_noc0=read_noc0,
                compact=compact,
                broadcast_prefix=broadcast,
                split_norm=split_norm,
                lookahead=lookahead,
                wide_carry=wide_carry,
                gather_pipeline=gather_pipeline,
                fold_norm=fold_norm,
                defer_write=defer_write,
                push_bc=push_bc,
                pair_carry=pair_carry,
                share_decay=share_decay,
                scan_overlap=scan_overlap,
                scan_release=scan_release,
            )
            return download(result).float().reshape(4, n, 1024).transpose(0, 1).reshape(n, 4096)

        first = part(0, split, save=3)
        assert torch.equal(first, actual[:split])
        snapshots = []
        for cache in saved[2:]:
            slots = download(cache).reshape(4, 5, -1)
            assert torch.equal(slots[:, 1], slots[:, 3])
            assert not slots[:, 2].any()
            assert not slots[:, 4].any()
            snapshots.append(slots[:, 3].clone())
        # Capture at an interior boundary while continuing the scan.
        # A fresh slot makes an accidentally skipped snapshot observable.
        merged = part(0, capacity, save=4, rows=split)
        assert torch.equal(merged[:length], actual)
        for cache, snap in zip(saved[2:], snapshots, strict=True):
            slots = download(cache).reshape(4, 5, -1)
            assert torch.equal(slots[:, 4], snap)
        # Overwrite the live slot, then resume from a different DRAM row.
        assert torch.equal(part(0, capacity, restore=3)[:length], actual)
        resumed = part(split, capacity, restore=3)
        assert torch.equal(resumed[: length - split], actual[split:])
        for cache, final, snap in zip(saved[2:], (got_history, got_state), snapshots, strict=True):
            slots = download(cache).reshape(4, 5, -1)
            assert torch.equal(slots[:, 1], final.reshape(4, 2, -1)[:, 1])
            assert torch.equal(slots[:, 3], snap)
            assert not slots[:, 0].any() and not slots[:, 2].any()
            assert torch.equal(slots[:, 4], snap)
        print(f"Prefix restore at {split} exactly agrees with cold prefill", flush=True)
    if counted:
        long_case = length in (256, 512, 1024) and os.getenv("CASCADE_LONG_TAILS", "1") == "1"
        if length != 128 and not long_case:
            raise ValueError("Counted scan requires T128 or opt-in long projected input")
        # Prime slot 1 (physical slot 2), restore from physical slot 3
        # into slot 0. The fourth slot captures the final or interior state.
        saved = mamba.prepare(mesh, w, 4)
        small_in = [upload(mesh, projected[:, j : j + 32].contiguous(), True) for j in range(0, length, 32)]
        small_out = upload(mesh, torch.zeros(4, 32, 1024), True)

        def call(source, target, physical, fields):
            labels = torch.zeros(1, 32, dtype=torch.int32)
            labels[0, : len(fields)] = torch.tensor(fields)
            tags = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            mamba_prefill.run(
                mesh,
                source,
                target,
                saved,
                tags,
                physical,
                read_noc0=read_noc0,
                compact=compact,
                broadcast_prefix=broadcast,
                split_norm=split_norm and physical == length,
                lookahead=lookahead and physical == length,
                wide_carry=wide_carry and physical == length,
                gather_pipeline=gather_pipeline and physical == length,
                fold_norm=fold_norm and physical == length,
                defer_write=defer_write and physical == length,
                push_bc=push_bc if physical == length else 0,
                pair_carry=pair_carry and physical == length,
                share_decay=share_decay if physical == length else 0,
                scan_overlap=scan_overlap if physical == length else 0,
                scan_release=scan_release if physical == length else 0,
            )
            return download(target).reshape(4, physical, 1024)

        cases = (1, 2, 31, 32, 33, 63, 64, 65, 66, 79, 95, 96, 97, 127, 128)
        if long_case:
            cases = sorted(
                {129, 159, 160, 161, length // 2 + 1, length - 33, length - 32, length - 31, length - 1, length}
                | {v for v in (255, 256, 257, 289, 511, 512, 513, 641, 769, 896, 897) if v <= length}
            )
        for n in cases:
            if long_case:
                origin = 128
                for j in range(4):
                    call(small_in[3 - j], small_out, 32, [1, j * 32, 0, -1, 3 if j == 3 else -1])
                split = ((n - 1) // 128) * 128 if n % 3 != 0 else 0
            else:
                origin = 32
                call(small_in[3], small_out, 32, [1, 0, 0, -1, 3])
                split = 32 if n in (65, 97) else 0
            reference_rows = []
            for start in range(0, n, 32):
                tail = min(32, n - start)
                reference_rows.append(
                    call(small_in[start // 32], small_out, 32, [1, origin + start, tail])[:, :tail].clone()
                )
                if split == start + 32:
                    interior = [download(c).reshape(4, 5, -1)[:, 2].clone() for c in saved[2:]]
            observed = call(inp, out, length, [0, origin, n, 3, 4, split, 1])
            last = (n - 1) // 32 * 32
            for pos in range(last + 32, length, 32):
                torch.testing.assert_close(observed[:, pos : pos + 32], observed[:, last : last + 32], atol=0, rtol=0)
            torch.testing.assert_close(observed[:, :n], torch.cat(reference_rows, dim=1), atol=0, rtol=0)
            for j, c in enumerate(saved[2:]):
                slots = download(c).reshape(4, 5, -1)
                assert torch.equal(slots[:, 1], slots[:, 2])
                assert torch.equal(slots[:, 4], interior[j] if split else slots[:, 2])
                assert not slots[:, 0].any()
            print(
                f"Counted T{length} live={n} split={split} matched T32 output, history, state and snapshot", flush=True
            )
    if benchmark:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(32):
                run()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        try:
            for _ in range(7):
                start = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                times.append((time.perf_counter() - start) * 1e6 / 32)
        finally:
            ttnn.release_trace(mesh, trace)
        print(f"SSD mixer layer={index} T={length} median us={statistics.median(times):.3f} samples={times}")

        timer = ttnn.from_torch(
            torch.zeros(100, 32, dtype=torch.int32), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        run(timer)
        all_stamps = download(timer).long()
        stamps = all_stamps[:, :32, :]
        if split_norm:
            if share_decay == 2:
                for tag, lo, hi in (("state", 0, 32), ("BC", 32, 48), ("dt", 48, 49), ("X", 49, 81), ("decay", 81, 97)):
                    part = all_stamps[:, lo:hi, :]
                    if length >= 128:
                        offsets = (part[:, :, 11:17] - all_stamps[:, :1, 11:12] + 2**31) % 2**32 - 2**31
                        peaks = offsets.flatten(0, 1).max(0).values
                        print("SSD prior", tag, peaks[: 6 if tag == "X" else 5].tolist())
                    for i, j in ((1, 9), (9, 2), (2, 10)):
                        d = (part[:, :, j] - part[:, :, i]) % 2**32
                        print(f"SSD {tag} {i}..{j} median={d.median()} max={d.max()}")
            norm = all_stamps[:, 49:81, :]
            for a, b in ((2, 5), (5, 6), (6, 8)):
                elapsed = (norm[:, :, b] - norm[:, :, a]) % 2**32
                print(f"SSD norm {a}..{b} median cycles {elapsed.median()} maximum {elapsed.max()}")
        stages = [0, 1, 2, 3, 4, 7, 8] if split_norm else list(range(9))
        for i, j in zip(stages, stages[1:]):
            d = (stamps[:, :, j] - stamps[:, :, i]) % 2**32
            print(f"SSD final block {i}..{j} median cycles {d.median()} maximum {d.max()}")

    return actual, got_history, got_state


def main():
    import ttnn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length", nargs="+", type=int, default=[128, 256])
    p.add_argument("--layer", nargs="+", type=int, default=[0])
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--counted", action="store_true")
    p.add_argument("--read-noc0", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compare-noc", action="store_true")
    p.add_argument("--compare-compact", action="store_true")
    p.add_argument("--compare-split", action="store_true")
    p.add_argument("--compare-pipeline", action="store_true")
    p.add_argument("--compare-recommended", action="store_true")
    p.add_argument("--compare-fold", action="store_true")
    p.add_argument("--compare-defer", action="store_true")
    p.add_argument("--compare-push", type=int, choices=(0, 1, 2), nargs="+", default=[])
    p.add_argument("--push-defer", action="store_true")
    p.add_argument("--push-lookahead", action="store_true")
    p.add_argument("--compare-pair-carry", action="store_true")
    p.add_argument("--compare-release", type=int, choices=range(18), nargs="+", default=[])
    p.add_argument("--compare-overlap", type=int, choices=(0, 1, 2, 3), nargs="+", default=[])
    p.add_argument("--compare-decay", type=int, choices=(0, 1, 2), nargs="+", default=[])
    p.add_argument("--compare-broadcast", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        for i in args.layer:
            for n in args.length:
                print("SSD NoC", int(not args.read_noc0), flush=True)
                fast = not (args.compare_compact or args.compare_broadcast)
                first = exercise(dev, i, n, args.benchmark, args.prefix, args.read_noc0, fast, args.counted, fast)
                if args.compare_compact:
                    print("SSD compact", flush=True)
                    second = exercise(dev, i, n, args.benchmark, args.prefix, args.read_noc0, True, args.counted)
                    for a, b in zip(first, second, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                if args.compare_broadcast:
                    print("SSD compact with prefix broadcast", flush=True)
                    second = exercise(dev, i, n, args.benchmark, args.prefix, args.read_noc0, True, args.counted, True)
                    for a, b in zip(first, second, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                if args.compare_split:
                    print("SSD separate normalization workers", flush=True)
                    second = exercise(
                        dev, i, n, args.benchmark, args.prefix, args.read_noc0, True, args.counted, True, True
                    )
                    for a, b in zip(first, second, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                if args.compare_pipeline or args.compare_recommended:
                    schedules = (
                        (False, True, False),
                        (True, False, False),
                        (True, True, False),
                        (False, False, True),
                        (True, False, True),
                        (True, True, True),
                    )
                    if not args.compare_pipeline:
                        schedules = ((96 < n <= 128, False, True),)
                    for lookahead, wide_carry, gather in schedules:
                        print(f"SSD split workers {lookahead=} {wide_carry=} {gather=}", flush=True)
                        other = exercise(
                            dev,
                            i,
                            n,
                            args.benchmark,
                            args.prefix,
                            args.read_noc0,
                            True,
                            args.counted,
                            True,
                            True,
                            lookahead,
                            wide_carry,
                            gather,
                        )
                        for a, b in zip(first, other, strict=True):
                            torch.testing.assert_close(a, b, rtol=0, atol=0)
                schemes = [
                    (delay, 0, 96 < n <= 128)
                    for delay, enabled in ((False, args.compare_fold), (True, args.compare_defer))
                    if enabled
                ]
                schemes.extend(
                    (args.push_defer, push, 96 < n <= 128 or args.push_lookahead) for push in args.compare_push
                )
                for delay, push, ahead, pair in (
                    (*entry, pair)
                    for entry in schemes
                    for pair in ((False, True) if args.compare_pair_carry else (False,))
                ):
                    print(f"SSD grouped square accumulation, {delay=} {push=} {ahead=} {pair=}", flush=True)
                    other = exercise(
                        dev,
                        i,
                        n,
                        args.benchmark,
                        args.prefix,
                        args.read_noc0,
                        True,
                        args.counted,
                        True,
                        True,
                        lookahead=ahead,
                        gather_pipeline=True,
                        fold_norm=True,
                        defer_write=delay,
                        push_bc=push,
                        pair_carry=pair,
                    )
                    for a, b in zip(first, other, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                schedules = [(share, 0, 0) for share in args.compare_decay] + [
                    (2, mask, 0) for mask in args.compare_overlap
                ]
                schedules.extend(
                    (2, case // 4, case % 4) if case < 8 else (2, 0, case - 4) for case in args.compare_release
                )
                for share, mask, release in schedules:
                    print(f"SSD shared B {share=} {mask=} {release=}", flush=True)
                    other = exercise(
                        dev,
                        i,
                        n,
                        args.benchmark,
                        args.prefix,
                        args.read_noc0,
                        True,
                        args.counted,
                        True,
                        split_norm=True,
                        lookahead=True,
                        gather_pipeline=True,
                        fold_norm=True,
                        defer_write=True,
                        push_bc=1,
                        pair_carry=True,
                        share_decay=share,
                        scan_overlap=mask,
                        scan_release=release,
                    )
                    for a, b in zip(first, other, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                if args.compare_noc:
                    print("SSD NoC", int(args.read_noc0), flush=True)
                    second = exercise(
                        dev, i, n, args.benchmark, args.prefix, not args.read_noc0, fast, args.counted, fast
                    )
                    for a, b in zip(first, second, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
