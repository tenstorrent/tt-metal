# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare real fused attention for active rows across native and padded decode batches."""

import argparse
import shutil
import statistics
import time
from pathlib import Path

import torch


def compare(mesh, weights, hidden, context, rows, reps):
    import ttnn

    from .collective import Collective
    from .layer import run, upload
    from .model import host_tensor

    mixed = isinstance(context, list)
    positions = context if mixed else [context] * rows
    rows = len(positions)
    sizes = [pos // 128 + 1 for pos in positions]
    count = sum(sizes)
    if count > 8224:
        raise ValueError("Shared physical KV capacity exceeded")
    cache = [upload(mesh, torch.randn(count, 128, 128, dtype=torch.bfloat16)) for _ in range(2)]
    table = torch.randperm(count, dtype=torch.int32).split(sizes)

    def launch(start, active, batch, timed, scatter=False):
        meta = torch.full((16, 2), -1, dtype=torch.int32)
        maps = torch.zeros((16, 8192), dtype=torch.int32)
        data = torch.zeros(32, 2688)
        selected = torch.arange(active) if not scatter else torch.randperm(batch)[:active]
        for i, row in enumerate(selected.tolist()):
            user = start + i
            meta[row, 0] = user
            meta[row, 1] = positions[user]
            maps[row, : sizes[user]] = table[user]
            data[row] = hidden[user]
        inputs = upload(mesh, data, dtype=ttnn.float32)
        out = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        args = dict(
            weights,
            metadata=ttnn.to_device(host_tensor(mesh, meta.view(1, 32)), mesh),
            pages=ttnn.to_device(host_tensor(mesh, maps), mesh),
            aux=cache,
            collective=Collective(mesh, batch),
        )

        def pair(clock=None):
            for site in (0, 1):
                run(mesh, batch, x=inputs, output=out, site=site, timing=clock, **args)

        pair()
        ttnn.synchronize_device(mesh)
        if timed:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                pair()
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            samples = []
            for _ in range(5):
                ttnn.synchronize_device(mesh)
                before = time.perf_counter()
                for _ in range(reps):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                samples.append((time.perf_counter() - before) * 5e5 / reps)
            ttnn.release_trace(mesh, trace)
            timing = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
            cycles = []
            for _ in range(3):
                pair(timing)
                ttnn.synchronize_device(mesh)
                ts = torch.stack([ttnn.to_torch(t).to(torch.int64) for t in ttnn.get_device_tensors(timing)])
                cycles.append(int(((ts[..., 4] - ts[..., 3]) % 2**32).median()))
            floor = sum(positions[start : start + active]) * 512 / 512e3
            print(
                f"ctx={context} live={active} bucket={batch} layer_us={statistics.median(samples):.3f} mixer_cycles={statistics.median(cycles)} kv_floor_us={floor:.3f}",
                flush=True,
            )
        ranks = [ttnn.to_torch(t).view(32, -1)[selected].float() for t in ttnn.get_device_tensors(out)]
        assert torch.isfinite(ranks[0]).all()
        assert all(torch.equal(t.view(torch.int32), ranks[0].view(torch.int32)) for t in ranks)
        return ranks[0].clone()

    solo = torch.cat([launch(i, 1, 1, False) for i in range(rows)])
    active_groups = (rows,) if mixed else (2, 4, 5, 6, 8)
    for active in active_groups:
        if active > rows:
            continue
        native = next(b for b in (2, 4, 6, 8, 16) if b >= active)
        for bucket in sorted({16, native, *([8] if active in (5, 6) else [])}):
            value = launch(0, active, bucket, True)
            assert torch.equal(solo[:active].view(torch.int32), value.view(torch.int32)), (
                context,
                active,
                bucket,
                int(torch.count_nonzero(solo[:active] != value)),
            )
            if mixed:
                permuted = launch(0, active, bucket, False, True)
                assert torch.equal(permuted.view(torch.int32), solo[:active].view(torch.int32))
    if mixed and rows == 16:
        for bucket in (2, 4, 6, 8, 16):
            for used in range(1, bucket):
                permuted = launch(0, used, bucket, False, True)
                assert torch.equal(permuted.view(torch.int32), solo[:used].view(torch.int32))
    print(f"Bitwise all ranks matched B1 at {context}", flush=True)


def main():
    import ttnn

    from . import layer
    from .layer import Weights
    from .model import load_layer
    from .test_attention import synthetic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 32768, 131072])
    parser.add_argument("--goldens", type=Path, default=Path("/tmp/cascade-reference/short.pt"))
    parser.add_argument("--rows", type=int, choices=[6, 8], default=8)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--sdpa", nargs="+", type=int, help="Additionally compare mixed positions to FP32")
    parser.add_argument("--mixed", action="store_true", help="Uneven request lengths and inactive slot tests")
    parser.add_argument("--study", action="store_true", help="Compare both schedulers in isolated kernel directories")
    args = parser.parse_args()
    if any(c < 0 or c >= 1048576 for c in args.contexts) or args.reps < 1:
        parser.error("Provide valid decode contexts and positive repetitions.")
    torch.set_num_threads(2)
    torch.manual_seed(498)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        original = layer.KERNELS
        for adaptive in (0, 1) if args.study else (None,):
            if adaptive is not None:
                print("Adaptive", adaptive, flush=True)
                path = Path.cwd() / f"slot-study-{adaptive}"
                shutil.copytree(original, path)
                common = path / "attention_common.hpp"
                common.write_text(f"#define CASCADE_ADAPTIVE_GQA {adaptive}\n" + common.read_text())
                layer.KERNELS = path
            torch.manual_seed(498)
            if args.sdpa:
                for batch in (2, 4, 6, 8):
                    for pos in args.sdpa:
                        synthetic(mesh, batch, pos, True)
            weights = load_layer(mesh, Weights(), 5, "*", args.rows)
            hidden = torch.load(args.goldens, weights_only=True, mmap=True)["hidden"][5]
            for context in args.contexts:
                compare(mesh, weights, hidden, context, args.rows, args.reps)
            if args.mixed:
                # Nearest observed five- and six-worker Pro30 page-count
                # vectors to the marginal P25, P50 and P75. Exercise tails.
                for counts in (
                    [929, 580, 337, 283, 177],
                    [1436, 803, 505, 450, 219],
                    [1436, 1116, 1008, 926, 442],
                    [922, 573, 485, 331, 260, 161],
                    [1133, 809, 732, 661, 202, 192],
                    [1321, 1026, 902, 852, 448, 371],
                ):
                    compare(mesh, weights, hidden, [128 * n - 33 for n in counts], len(counts), args.reps)
                crossings = [
                    0,
                    127,
                    128,
                    129,
                    6 * 128 - 1,
                    6 * 128,
                    12 * 128,
                    24 * 128 - 1,
                    24 * 128,
                    48 * 128,
                    96 * 128,
                    97 * 128 - 1,
                    32768,
                    65535,
                    127,
                    8192,
                ]
                compare(mesh, weights, hidden, crossings, 16, args.reps)
        layer.KERNELS = original
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
