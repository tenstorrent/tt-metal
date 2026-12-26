# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay short layer goldens and test a recurrent handoff from a CPU-prefilled state."""

import argparse
import json
import statistics
import time

import torch

from . import mamba


def pack_cache(history, state, capacity):
    # HF cache [1,6144,4] is the pre-convolution x/B/C stream, newest on the right.
    parts = history[0, :, -3:].split((4096, 1024, 1024))
    past = torch.cat([x.reshape(4, -1, 3) for x in parts], dim=1)
    history = torch.zeros(4, capacity + 1, 48, 3, 32, dtype=torch.bfloat16)
    history[:, 1] = past.reshape(4, 48, 32, 3).transpose(2, 3)
    # HF state [1,64,64,128] to [rank, half-head, state tile, 4 faces, 16, 16].
    packed = torch.zeros(4, capacity + 1, 32, 4, 4, 16, 16)
    faces = state.reshape(4, 32, 2, 16, 4, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)
    packed[:, 1] = faces.reshape(4, 32, 4, 4, 16, 16)
    return history.reshape(-1, 96), packed.reshape(-1, 1024)


@torch.inference_mode()
def prefill(weights, i, x):
    from transformers import DynamicCache

    from ..reference.goldens import Checkpoint

    model = Checkpoint(weights.path)
    layer = model.block(i)
    cache = DynamicCache(config=model.config)
    layer(x[None], past_key_values=cache)
    return pack_cache(cache.layers[i].conv_states[0], cache.layers[i].recurrent_states[0], 1)


def exercise(
    mesh,
    layer_index,
    steps,
    batch,
    benchmark=False,
    stagger=False,
    dump=None,
    against=None,
    solo=None,
    probe=0,
    active_math=None,
    live_state=False,
):
    import ttnn

    from .layer import Weights, check, run, upload

    hidden = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
    weights = Weights()
    x, expected = hidden[layer_index : layer_index + 2]
    gamma, w = weights.layer(layer_index)
    up = upload(mesh, mamba.pack_in(w), True)
    down = upload(mesh, w["out_proj.weight"].T.reshape(4, 1024, 2688), True)
    g = upload(mesh, gamma.expand(32, -1))
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    aux = mamba.prepare(mesh, w, batch)
    buffers = mamba.cbs()
    if batch == 16 and probe and probe & (7 << 24):
        buffers[11] = (24, ttnn.float32)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (10, 19, 25):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    if vector:
        modes = vector(modes)

    captures = []
    images = None

    def replay(pos):
        rows = torch.zeros(32, 2688)
        # Rotate slot ownership and stagger admission. Negative positions
        # are inactive and must never overwrite live state.
        offsets = torch.arange(batch) if stagger else torch.zeros(batch, dtype=torch.long)
        positions = pos - offsets
        active = positions >= 0
        rows[:batch] = x[positions.clamp_min(0)]
        inp = upload(mesh, rows)
        meta = torch.full((16, 2), -1, dtype=torch.int32)
        meta[:batch, 0] = torch.arange(batch).roll(3)
        meta[:batch, 1] = positions.clamp_min(-1)
        slots = ttnn.from_torch(meta.reshape(1, 32), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        run(
            mesh,
            batch,
            "MAMBA",
            81,
            inp,
            g,
            up,
            down,
            out,
            metadata=slots,
            aux=aux,
            extra_cbs=buffers,
            modes=modes,
            mamba_probe=probe,
            active_math=active_math,
        )
        partials = [ttnn.to_torch(t).reshape(32, -1)[:batch].float() for t in ttnn.get_device_tensors(out)]
        if dump or against or solo:
            captures.append(torch.stack(partials)[:, active].clone())
        actual = sum(partials)[active]
        target = expected[positions[active]]
        desired = target - rows[:batch][active]
        residual = rows[:batch][active] + actual
        maxerr = (residual - target).abs().max()
        print(f"layer={layer_index} pos={pos} B={batch} residual_maxerr={maxerr:.6g}", flush=True)
        check(actual, desired.expand_as(actual))
        check(residual, target)

    if benchmark:
        # Probe actual DRAM slots on partition tests. Ordinary runs
        # replay position zero. Both include the two TP projections.
        inp = upload(mesh, x[:32])
        slots = ttnn.from_torch(
            torch.stack((torch.arange(16), torch.full((16,), int(live_state))), dim=1).int().reshape(1, 32),
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        def launch(timing=None):
            run(
                mesh,
                batch,
                "MAMBA",
                81,
                inp,
                g,
                up,
                down,
                out,
                metadata=slots,
                timing=timing,
                aux=aux,
                extra_cbs=buffers,
                modes=modes,
                mamba_probe=probe,
                active_math=active_math,
            )

        launch()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(32):
                launch()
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
        print(f"TP4 Mamba B={batch}, median us before collective={statistics.median(times):.3f} samples={times}")
        timer = ttnn.from_torch(
            torch.zeros(100, 32, dtype=torch.int32), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        launch(timer)
        ts = torch.stack([ttnn.to_torch(t).to(torch.int64) for t in ttnn.get_device_tensors(timer)])
        prev = 0
        for k in (1, 2, 3, 15, 10, 11, 12, 16, 17, 13, 14, 18, 4, 7, 9):
            d = ((ts[:, :32, k] - ts[:, :32, prev]) % 2**32).float()
            print(f"SSM stage {prev}..{k} median cycles {d.median().item():.0f}, maximum {d.max().item():.0f}")
            prev = k
        if live_state:
            for begin in (0, 32, 64):
                lanes = ts[:, begin : begin + 32]
                if (probe >> 24) & 7:
                    for stage in (26, 27, 28, 29, 30, 31):
                        d = (lanes[:, :, stage] - lanes[:, :, 10] + 2**31) % 2**32 - 2**31
                        print(f"SSM workers {begin} reader {stage} from 10 median {d.median()} max {d.max()}")
                if not ((probe >> 20) & 7):
                    for j in range(6 if begin == 0 else 5):
                        prev = 11 if j == 0 else 19 + j
                        d = (lanes[:, :, 20 + j] - lanes[:, :, prev]) % 2**32
                        print(f"SSM workers {begin} readout {j} median {d.median()} max {d.max()}")
                for a, b in ((3, 10), (10, 11), (11, 12), (12, 16), (16, 17), (10, 16)):
                    d = ((lanes[:, :, b] - lanes[:, :, a]) % 2**32).float()
                    print(f"SSM workers {begin} stage {a}..{b} median {d.median().item():.0f} max {d.max().item():.0f}")
    for pos in range(steps):
        replay(pos)
    if dump or against or solo:
        # Include all live rows of every rank before TP summation and
        # both persistent caches after the last step of the trajectory.
        outputs = torch.cat(captures, dim=1)
        caches = [torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(c)]) for c in aux[2:]]
        images = dict(outputs=outputs, history=caches[0], state=caches[1])
        if dump:
            torch.save(images, dump)
        if solo:
            baseline = torch.load(solo, weights_only=True)["outputs"]
            positions = torch.tensor(
                [
                    pos - (j if stagger else 0)
                    for pos in range(steps)
                    for j in range(min(batch, pos + 1) if stagger else batch)
                ]
            )
            torch.testing.assert_close(outputs, baseline[:, positions], rtol=0, atol=0)
            print(f"Solo outputs matched {len(positions)} active rows exactly across all ranks")
        if against:
            baseline = against if isinstance(against, dict) else torch.load(against, weights_only=True)
            for name, data in images.items():
                same = (data == baseline[name]).double().mean()
                delta = (data - baseline[name]).abs().max()
                print(f"{name} equality={same:.9f} max_delta={delta:.8g}")
            assert all(torch.equal(data, baseline[name]) for name, data in images.items())
    replay(0)  # reset after a live trajectory
    if batch == 1:
        print("Independent HF prefill to 63 tokens, then resume", flush=True)
        for k, data in enumerate(prefill(weights, layer_index, x[:63])):
            aux[2 + k] = ttnn.from_torch(data, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        for pos in range(63, 67):
            replay(pos)
    return images


def bucket_sweep(dev, solo, steps):
    # First take the original 12-tile writer burst and full-row math.
    # For each following schedule compare all active rows with the solo
    # run as well as the complete history and state with this baseline.
    for batch in (2, 4, 8):
        baseline = None
        for i, probe in enumerate((8, 8, 25, 57, 304, 312, 368, 376)):
            print(f"Bucket B={batch} active_math={bool(i)}", flush=True)
            print(f"Mamba probe {probe}", flush=True)
            observed = exercise(
                dev,
                0,
                steps,
                batch,
                benchmark=True,
                stagger=True,
                against=baseline,
                solo=solo,
                probe=probe,
                active_math=bool(i),
            )
            if i == 0:
                baseline = observed


def main():
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--all-layers", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--window-sweep", action="store_true", help="Vary B16 state ownership with a full-size output queue."
    )
    parser.add_argument(
        "--register-sweep", action="store_true", help="Test state arithmetic without temporary Dst products."
    )
    parser.add_argument("--bank-sweep", action="store_true", help="Compare B16 state DRAM order and reader writeback.")
    parser.add_argument(
        "--partition-sweep", action="store_true", help="Compare assignment of live B16 rows to 96 recurrent workers."
    )
    parser.add_argument(
        "--face-gather-sweep",
        action="store_true",
        help="Compare paired packets and one contiguous read for B1 state vectors, group and down inputs.",
    )
    parser.add_argument(
        "--carry-sweep", action="store_true", help="B16 paired state reads, overlapped writes and local lag expansion."
    )
    parser.add_argument(
        "--overlap-sweep",
        action="store_true",
        help="Compare deferred B1 carry, both two-face read methods and grouped RMS with a saved solo run.",
    )
    parser.add_argument("--stagger", action="store_true")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument(
        "--bucket-sweep", action="store_true", help="Compare B2/B4/B8 masks on staggered rows and final caches."
    )
    parser.add_argument("--dump", help="Save per-rank outputs and final caches for exact comparison")
    parser.add_argument("--against", help="Require exact equality with a previous dump")
    parser.add_argument("--solo", help="Require exact agreement with a one-user dump for each active row")
    parser.add_argument("--also-stagger", help="Also verify 32 staggered B16 steps against this baseline")
    parser.add_argument(
        "--probe",
        nargs="+",
        type=int,
        metavar="MASK",
        default=[None],
        help="Bit mask. 1 fuses state terms. B1 2 multicasts, 4 unicasts. Add 8 per 12 writer K tiles (up to 36). "
        "32 prepares history on reader, 64 broadcasts timestep, 128 relays B16 outputs, 256 uses full Dst.",
    )
    args = parser.parse_args()
    if any(probe is not None and (not 0 <= probe < 512 or (probe & 7) >= 6) for probe in args.probe):
        parser.error("Invalid mixer probe mask")
    if args.also_stagger and (args.all_layers or args.batch != 1 or args.steps < 32 or not args.against):
        parser.error("Paired replay expects a single B1 layer and a baseline with at least 32 steps")
    if (args.dump or args.against or args.solo) and (args.all_layers or args.steps < 1):
        parser.error("Capture requires one layer and at least one step")
    if args.bucket_sweep and (
        not args.solo
        or not 8 <= args.steps <= 128
        or args.layer
        or args.all_layers
        or args.also_stagger
        or args.dump
        or args.against
        or args.probe != [None]
    ):
        parser.error("Bucket sweep requires a solo layer-0 dump and 8..128 steps, without other probes")
    if args.register_sweep:
        if (
            args.batch not in (1, 16)
            or args.probe != [None]
            or args.bucket_sweep
            or args.partition_sweep
            or args.bank_sweep
            or args.carry_sweep
            or args.face_gather_sweep
            or args.overlap_sweep
            or not args.against
            or args.dump
            or args.also_stagger
            or not args.benchmark
            or (args.batch == 16 and (not args.solo or not args.stagger))
            or (args.batch == 1 and args.stagger)
        ):
            parser.error(
                "Register sweep requires --benchmark --against and either --batch 1 or --batch 16 --solo --stagger"
            )
        schedules = (1033, 1288) if args.batch == 1 else (496, 496 | (4 << 16), 496 | (7 << 16))
        args.probe = [mode | carry for mode in schedules for carry in (0, 1 << 23)]
    if args.partition_sweep or args.bank_sweep or args.window_sweep:
        if (
            args.probe != [None]
            or args.batch != 16
            or args.bucket_sweep
            or args.carry_sweep
            or args.face_gather_sweep
            or args.overlap_sweep
            or not args.against
            or not args.stagger
            or not args.solo
            or args.dump
            or args.also_stagger
            or not args.benchmark
        ):
            parser.error(
                "Partition sweep requires live --batch 16 --stagger --against <batch> --solo <solo> --benchmark, without other probes"
            )
        if sum([args.bank_sweep, args.partition_sweep, args.window_sweep]) > 1:
            parser.error("Run each B16 sweep separately")
        if args.window_sweep:
            args.probe = [496, 496 | (1 << 23)]
            args.probe.extend((496 | (1 << 23) | (3 << 16) | (mode << 24)) for mode in range(8))
        elif args.bank_sweep:
            args.probe = [496 | (mask << 16) for mask in (*range(8), *range(12, 16))]
        else:
            args.probe = [496 | (schedule << 20) for schedule in range(6)]
    if args.face_gather_sweep:
        if (
            args.probe != [None]
            or args.batch != 1
            or args.bucket_sweep
            or args.carry_sweep
            or args.overlap_sweep
            or not args.against
            or args.stagger
            or args.dump
            or args.also_stagger
        ):
            parser.error("Face-gather sweep requires --batch 1 --against <solo> and no other probes")
        args.probe = [(9 | 1024 | (mask << 16)) for mask in range(16) if mask % 4 != 3]
    if args.carry_sweep:
        if (
            args.probe != [None]
            or args.batch != 16
            or args.bucket_sweep
            or args.overlap_sweep
            or not args.against
            or not args.stagger
            or not args.solo
            or args.dump
        ):
            parser.error(
                "Carry sweep requires --batch 16 --stagger --against <batch> --solo <solo>, without dump or other probes"
            )
        args.probe = [496 | (i << 13) for i in range(8)]
    if args.overlap_sweep:
        if (
            args.probe != [None]
            or args.batch != 1
            or args.bucket_sweep
            or args.also_stagger
            or not args.against
            or args.dump
        ):
            parser.error("Overlap sweep requires --batch 1 --against <solo> with no other probes or dump")
        args.probe = [25 | extra for extra in (0, 512, 1024, 2048, 4096, 5120, 4608, 5632, 6656)]
    torch.set_num_threads(2)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        if args.bucket_sweep:
            bucket_sweep(dev, args.solo, args.steps)
            return
        if args.all_layers:
            from .layer import Weights

            pattern = json.loads((Weights().path / "config.json").read_text())["hybrid_override_pattern"]
            indices = [i for i, kind in enumerate(pattern) if kind == "M"]
        else:
            indices = [args.layer]
        for index in indices:
            for probe in args.probe:
                print(f"Mamba probe {probe}", flush=True)
                exercise(
                    dev,
                    index,
                    args.steps,
                    args.batch,
                    args.benchmark,
                    args.stagger,
                    args.dump,
                    args.against,
                    args.solo,
                    probe,
                    live_state=args.partition_sweep
                    or args.bank_sweep
                    or args.window_sweep
                    or (args.register_sweep and args.batch == 16),
                )
                if args.also_stagger and (probe is None or (probe & 7) in (0, 1)):
                    exercise(
                        dev,
                        index,
                        32,
                        16,
                        args.benchmark,
                        True,
                        against=args.also_stagger,
                        solo=args.against,
                        probe=probe,
                    )
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
