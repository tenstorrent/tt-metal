# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate contiguous prompt projections and TP against B32 blocks."""

import argparse
import os
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import Weights, check, run, upload
from .model import host_tensor, load_layer
from .prompt_projection import post, project
from .sampler import Sampler


def benchmark(mesh, fn, name, length):
    fn()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(12):
            fn()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    try:
        for _ in range(7):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e6 / 12)
    finally:
        ttnn.release_trace(mesh, trace)
    print(f"{name} T{length} median us {statistics.median(times):.3f} samples={times}", flush=True)


def shards(tensor):
    return torch.stack(
        [ttnn.to_torch(t).reshape(tensor.shape[-2], -1).float() for t in ttnn.get_device_tensors(tensor)]
    )


def exercise(mesh, args):
    torch.manual_seed(1435)
    if args.admission_sweep:
        print("Ring routing planes", ttnn.get_num_links(mesh, cluster_axis=1), flush=True)
        assert os.getenv("CASCADE_TP_LEAD", "0") == os.getenv("CASCADE_TP_BALANCE", "0") == "0"
    weights = Weights()
    gold = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    pool = CollectivePool(
        mesh,
        prompt_pairs=args.paired,
        stripe_pairs=True if args.compare_stripe else None,
        worker_pairs=True if args.compare_workers else False if args.compare_probe else None,
    )
    collective = Collective(mesh, 32, pool)
    sampler = Sampler(mesh)
    print(
        f"Helper and sampler allocation {collective.pool.buf.buffer_address()} {sampler.recv.buffer_address()}",
        flush=True,
    )

    def hidden(t, shard=False):
        if not args.fp32:
            return upload(mesh, t, shard)
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
        return ttnn.to_device(
            ttnn.from_torch(t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), mesh
        )

    length = args.length
    if length < 128 or length % 128:
        raise ValueError("Use multiples of 128")
    # Vary group order to catch stale payloads and wrong DRAM offsets.
    positions = torch.cat([torch.arange(128).roll(i * 19) for i in range(length // 128)])

    def sweep(fn, tensor, reference, label):
        if not args.sweep and not args.relay_sweep:
            return
        saved = args.read_noc0, args.multicast, args.striped, args.unicast
        try:
            for args.read_noc0 in (False, True):
                choices = ("relay", "relay_unicast") if args.relay_sweep else ("direct", "grid", "striped", "unicast")
                for mode in choices:
                    args.multicast = mode if args.relay_sweep else mode == "grid"
                    args.striped = mode == "striped"
                    args.unicast = mode == "unicast"
                    name = f"{label} reader={int(not args.read_noc0)} mode={mode}"
                    print(name, flush=True)
                    benchmark(mesh, fn, name, length)
                    torch.testing.assert_close(shards(tensor), reference, rtol=0, atol=0)
        finally:
            args.read_noc0, args.multicast, args.striped, args.unicast = saved

    def compare_probe(fn, tensor, ref, label, stages, workers, suffix="worker pairs"):
        if not (
            args.compare_probe or ((args.compare_stripe or args.compare_workers) and not label.startswith("project"))
        ):
            return
        name = f"{label} striped pairs" if args.compare_stripe else f"{label} grouped probe"
        if args.compare_workers:
            name = f"{label} {suffix}"
        print(name, flush=True)
        fn(probe=True)
        torch.testing.assert_close(shards(tensor), ref, atol=0, rtol=0)
        if args.benchmark:
            benchmark(mesh, lambda: fn(probe=True), name, length)
        if args.profile:
            profile(lambda timer: fn(timer, probe=True), stages, workers)
        torch.testing.assert_close(shards(tensor), ref, atol=0, rtol=0)

    embeddings = []

    def profile(fn, stages, workers):
        timer = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
        fn(timer)
        raw = torch.stack([ttnn.to_torch(t).reshape(100, 32).long()[:workers] for t in ttnn.get_device_tensors(timer)])
        for a, b in zip(stages, stages[1:]):
            elapsed = (raw[:, :, b] - raw[:, :, a]) % 2**32
            print(f"prompt {a}..{b} cycles median={elapsed.median().item()} max={elapsed.max().item()}", flush=True)

    def sender_profile(fn, name, level):
        timer = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
        with patch.dict(os.environ, CASCADE_TP_CYCLES=str(level)):
            fn(timer)
        data = torch.stack([ttnn.to_torch(t).reshape(100, 32).long()[84:] for t in ttnn.get_device_tensors(timer)])
        rows = data.reshape(4, 2, 32, 8)[:, :, : length // 32]
        assert (rows[..., 7] == torch.arange(1, len(rows[0, 0]) + 1)).all()
        durations = torch.diff(rows[..., :5], dim=-1) % 2**32
        assert durations.max() < 5000000
        breakdown = torch.cat([durations, rows[..., 5:7]], dim=-1)
        print(
            "sender",
            name,
            "T",
            length,
            "level",
            level,
            "mean cycles gate/issue/flush/announce/fwd/bwd by row position",
            [[round(float(v), 1) for v in line] for line in breakdown.reshape(-1, 4, 6).float().mean(dim=0)],
            flush=True,
        )
        print(
            "sender",
            name,
            "T",
            length,
            "level",
            level,
            "issue means by rank and plane",
            durations[..., 1].float().mean(dim=-1).round().int().tolist(),
            flush=True,
        )

    if args.embed:
        for part in weights["backbone.embeddings.weight"].chunk(8):
            embeddings.append(ttnn.to_device(host_tensor(mesh, part.reshape(-1, 32).clone()), mesh))
            ttnn.synchronize_device(mesh)
    for idx, kind in [(0, "M"), (5, "*")]:
        layer = load_layer(mesh, weights, idx, kind, 1)
        x_host = gold["hidden"][idx, positions] if args.fp32 else gold["hidden"][idx, positions].bfloat16()
        assert x_host.shape == (length, 2688), (idx, x_host.shape, length)
        x = hidden(x_host)
        embed = {}
        if idx == 0 and embeddings:
            ids = ttnn.to_device(host_tensor(mesh, gold["tokens"][positions].reshape(-1, 32).int()), mesh)
            embed = dict(ids=ids, embeddings=embeddings)
            x = embeddings[0]
        width = layer["width"]
        projected = upload(mesh, torch.zeros(4, length, width * 32), True)
        residual = hidden(torch.zeros(4, length, 2688), True)
        if "project" in args.cases:

            def first(timing=None, probe=False):
                project(
                    mesh,
                    x,
                    layer,
                    projected,
                    timing=timing,
                    broadcast_rms=probe,
                    multicast="unicast" if args.unicast else "striped" if args.striped else args.multicast,
                    read_noc0=args.read_noc0,
                    **embed,
                )

            print(f"project {kind}", flush=True)
            first()
            actual = shards(projected)
            gamma, w = weights.layer(idx)
            norm = torch.nn.functional.rms_norm(x_host.float(), (2688,), gamma.float(), 1e-5)
            matrix = shards_matrix(layer["up"], 2688)
            check(actual, norm @ matrix)
            for block, part in enumerate(x_host.split(32)):
                short = upload(mesh, torch.zeros(4, 32, width * 32), True)
                run(mesh, 32, "PROJECTION_ONLY", width, hidden(part), layer["gamma"], layer["up"], None, short)
                ref = torch.stack([ttnn.to_torch(t).reshape(32, -1) for t in ttnn.get_device_tensors(short)])
                torch.testing.assert_close(actual[:, block * 32 : (block + 1) * 32], ref.float(), atol=0, rtol=0)
            if args.benchmark:
                benchmark(mesh, first, f"project {kind}", length)
            if args.profile:
                profile(first, [0, 1, 2, 3, 4, 5, 11, 12], width)
            assert torch.equal(actual, shards(projected))
            compare_probe(first, projected, actual, f"project {kind}", [0, 1, 2, 3, 4, 5, 11, 12], width)
            sweep(first, projected, actual, f"project {kind}")
            for setting, schedule in (
                [("NORM", i) for i in args.norm_sweep]
                + [("DUAL", i) for i in args.dual_relay]
                + [("PHASE", i) for i in args.phase_sweep]
                + [("SPAN", i) for i in args.span_sweep]
                + [("FACES", i) for i in args.face_sweep]
            ):
                with patch.dict(os.environ, {f"CASCADE_PROMPT_{setting}": str(schedule)}):
                    name = f"project {kind} {setting}={schedule}"
                    print(name, flush=True)
                    first()
                    torch.testing.assert_close(shards(projected), actual, rtol=0, atol=0)
                    if args.benchmark:
                        benchmark(mesh, first, name, length)
                    if args.profile:
                        profile(first, [0, 1, 2, 3, 4, 5, 11, 12], width)
                    torch.testing.assert_close(shards(projected), actual, rtol=0, atol=0)
        for case in ("direct", "post"):
            if case not in args.cases or (case == "direct" and idx != 0):
                continue
            direct = case == "direct"
            raw = torch.randn(4, length, 2688 if direct else 1024, dtype=torch.bfloat16)
            mixed = upload(mesh, raw, True)
            partial = raw.float() if direct else (raw.float() @ shards_matrix(layer["down"], 1024))
            want = partial[0].clone()
            for i in (1, 2, 3):
                want += partial[i]
            want += x_host.float()
            if not args.fp32:
                want = want.bfloat16().float()

            def last(timing=None, probe=None, sender_schedule=None):
                post(
                    mesh,
                    x,
                    mixed,
                    None if direct else layer,
                    residual,
                    collective,
                    timing=timing,
                    overlap_rows=False if args.compare_probe and probe is None else probe,
                    stripe_pairs=bool(probe) if args.compare_stripe else None,
                    worker_pairs=bool(probe) if args.compare_workers else None,
                    sender_schedule=sender_schedule,
                    multicast="unicast" if args.unicast else "striped" if args.striped else args.multicast,
                    read_noc0=args.read_noc0,
                    **embed,
                )

            print(f"{case} {kind}", flush=True)
            last()
            got = shards(residual)
            check(got[0], want)
            if direct:
                torch.testing.assert_close(got[0], want, atol=0, rtol=0)
            assert torch.equal(got, got[:1].expand_as(got))
            if args.benchmark:
                benchmark(mesh, last, f"{case} {kind}", length)
            else:
                last()
            # A pipelined gather runs on the reader. It does not write
            # the writer's timestamps for stages 4 or 5.
            pipelined = args.fp32 and length > 128 and os.getenv("CASCADE_POST_PIPELINE", "1") == "1"
            stages = (
                ([0] if direct or pipelined else [0, 4, 5])
                + ([6, 8, 10] if args.paired else [6, 7, 8, 9, 10])
                + [11, 12]
            )
            if args.profile:
                profile(last, stages, 84)
            compare_probe(last, residual, got, f"{case} {kind}", stages, 84)
            if args.sender_sweep:
                for schedule, suffix in ((1, "grouped flush"), (2, "early send")):

                    def launch(timer=None, probe=None, mode=schedule):
                        return last(timer, probe, mode)

                    compare_probe(launch, residual, got, f"{case} {kind}", stages, 84, suffix)
            if args.granule_sweep and not direct:
                assert length == 128 and args.fp32 and pool.worker_gates and not args.unicast
                assert os.getenv("CASCADE_POST_GRANULE", "4") == "4"
                assert os.getenv("CASCADE_TP_SENDER_SCHEDULE", "2") == "2"
                for granule in (1, 2, 4):
                    name = f"{case} {kind} granule {granule}"
                    with patch.dict(os.environ, CASCADE_POST_GRANULE=str(granule)):
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            profile(last, stages, 84)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            if args.pipeline_sweep and not direct:
                if not args.fp32 or length <= 128 or os.getenv("CASCADE_POST_PIPELINE") == "1":
                    raise ValueError("Compare to a nonpipelined FP32 control for T256 or longer")
                for noc0 in (True, False):
                    name = f"{case} {kind} pipeline read_noc={int(not noc0)}"
                    with patch.dict(os.environ, CASCADE_POST_PIPELINE="1"), patch.object(args, "read_noc0", noc0):
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            profile(last, [s for s in stages if s not in (4, 5)], 84)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            if args.owner_sweep:
                assert args.fp32 and args.paired and pool.worker_gates
                for lead, balance, owner in ((8, 1, 0), (0, 0, 1), (0, 0, 2), (8, 1, 0)):
                    name = f"{case} {kind} owner={owner} lead={lead}"
                    with patch.dict(
                        os.environ,
                        CASCADE_TP_OWNER=str(owner),
                        CASCADE_TP_LEAD=str(lead),
                        CASCADE_TP_BALANCE=str(balance),
                    ):
                        print("testing", name, length, flush=True)
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            profile(last, [6, 8, 10, 11, 12], 84)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            if args.routing_sweep:
                assert args.fp32 and args.paired and pool.worker_gates
                assert os.getenv("CASCADE_TP_LEAD", "0") == "0" and os.getenv("CASCADE_TP_ORDER", "0") == "0"
                for packet_order, slots in (
                    (1, "8,9"),
                    (2, "8,9"),
                    (3, "8,9"),
                    (0, "2,6"),
                    (0, "0,5"),
                    (0, "4,9"),
                    (0, "3,8"),
                    (0, "4,8"),
                    (0, "5,9"),
                    (0, "9,8"),
                    (0, "0,1"),
                    (0, "8,9"),
                ):
                    name = f"{case} {kind} order={packet_order} slots={slots}"
                    with patch.dict(os.environ, CASCADE_TP_ORDER=str(packet_order), CASCADE_TP_HELPERS=slots):
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            sender_profile(last, name, 1)
                            if not packet_order and slots == "8,9":
                                sender_profile(last, name, 2)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            if args.admission_sweep:
                assert args.fp32 and args.paired and pool.worker_gates
                for lead, balance in (
                    (0, 1),
                    (0, 2),
                    (0, 3),
                    (4, 0),
                    (8, 0),
                    (12, 0),
                    (16, 0),
                    (8, 1),
                    (12, 1),
                    (0, 0),
                ):
                    name = f"{case} {kind} lead={lead} balance={balance}"
                    with patch.dict(os.environ, CASCADE_TP_LEAD=str(lead), CASCADE_TP_BALANCE=str(balance)):
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            profile(last, stages, 84)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            if args.dual_sweep:
                for transport in (1, 2):
                    name = f"{case} {kind} dual {transport}"
                    with patch.dict(os.environ, CASCADE_TP_DUAL=str(transport)):
                        last()
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
                        if args.benchmark:
                            benchmark(mesh, last, name, length)
                        if args.profile:
                            profile(last, stages, 84)
                        torch.testing.assert_close(shards(residual), got, atol=0, rtol=0)
            assert torch.equal(got, shards(residual))
            if not direct:
                sweep(last, residual, got, f"post {kind}")


def shards_matrix(tensor, k):
    return torch.stack([ttnn.to_torch(t).reshape(k, -1).float() for t in ttnn.get_device_tensors(tensor)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=["project", "post", "direct"], default=["project", "post", "direct"]
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--profile", action="store_true")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--compare-probe", action="store_true")
    compare.add_argument("--compare-stripe", action="store_true")
    compare.add_argument("--compare-workers", action="store_true")
    compare.add_argument("--sender-sweep", action="store_true")
    compare.add_argument("--dual-sweep", action="store_true")
    compare.add_argument("--pipeline-sweep", action="store_true")
    compare.add_argument("--owner-sweep", action="store_true")
    compare.add_argument("--routing-sweep", action="store_true")
    compare.add_argument("--admission-sweep", action="store_true")
    compare.add_argument("--granule-sweep", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--multicast", action="store_true", default=None)
    mode.add_argument("--direct", action="store_false", dest="multicast")
    parser.add_argument("--striped", action="store_true")
    parser.add_argument("--unicast", action="store_true")
    parser.add_argument("--read-noc0", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dual-relay", type=int, nargs="+", default=[])
    parser.add_argument("--phase-sweep", type=int, nargs="+", default=[])
    parser.add_argument("--span-sweep", type=int, nargs="+", default=[])
    parser.add_argument("--face-sweep", type=int, choices=(0, 1), nargs="+", default=[])
    parser.add_argument("--norm-sweep", type=int, nargs="+", default=[])
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--relay-sweep", action="store_true")
    parser.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if any(
        (
            args.owner_sweep,
            args.admission_sweep,
            args.routing_sweep,
            args.sender_sweep,
            args.dual_sweep,
            args.compare_probe,
            args.compare_stripe,
            args.compare_workers,
        )
    ):
        os.environ.setdefault("CASCADE_TP_OWNER", "0")
    if args.sender_sweep:
        args.compare_workers = True
        os.environ.setdefault("CASCADE_TP_SENDER_SCHEDULE", "0")
    if args.pipeline_sweep:
        os.environ.setdefault("CASCADE_POST_PIPELINE", "0")
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        exercise(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
