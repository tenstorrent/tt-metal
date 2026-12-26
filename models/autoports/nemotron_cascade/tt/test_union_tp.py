# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare receive, gate and schedule costs with TP enabled at every MoE layer."""

import json
import statistics
import time

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .sampler import Sampler


def test(
    mesh,
    batch=16,
    padding=False,
    transport=False,
    depth=False,
    shared=False,
    diagnose=False,
    down=False,
    balance=None,
    rank=False,
    publish=False,
):
    w = Weights()
    pattern = json.loads((w.path / "config.json").read_text())["hybrid_override_pattern"]
    ids = [i for i, c in enumerate(pattern) if c == "E"]
    assert len(ids) == 23
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    collective = Collective(mesh, batch, CollectivePool(mesh, prompt_pairs=True))
    # Include the resident L1 allocations made by the real generator.
    _sampler = Sampler(mesh) if shared else None
    layers = []
    for index in ids:
        layer = load_layer(mesh, w, index, "E", batch)
        layer["x"] = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        layer["output"] = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        layers.append(layer)
    clock = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
    cases = [
        (1, False, 0, False),
        (4, False, 0, False),
        (4, True, 0, False),
        (4, True, 1, False),
        (4, True, 2, False),
        (4, True, 3, False),
        (4, True, 3, True),
    ]
    if batch == 1:
        cases = [48, 60, 72, 84] if depth else list(range(5))
    if down:
        cases = [(i, 0) for i in range(5)] + [(0, 1), (0, 60), (0, 72), (1, 60)]
    if balance:
        cases = [(0, 0)] + [(1, cut) for cut in balance]
    if shared:
        assert batch > 1
        cases = [0, 1, 2, 3]
    if publish:
        assert shared and padding and not rank
        cases = [0, 1, 3, 5, 7, 8, 12]
    if rank:
        assert shared and padding
        cases = [False, True]
    if padding:
        assert batch == 16 or shared
        if not shared:
            cases = [False, True]
        order = torch.randperm(batch, generator=torch.Generator().manual_seed(4102))
        metadata = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
    variants = {}
    if transport:
        if padding:
            raise ValueError("Run the padding and sender comparisons separately")
        cases = [0, 3, 1, 2]
        variants = {i: Collective(mesh, batch, collective.pool, transport=i) for i in cases}
    traces = []

    def step(cfg, profile=False):
        if down:
            tuning = dict(shared_io=cfg[0], split=cfg[1])
        elif diagnose:
            tuning = dict(decode_cut=cfg)
        elif publish:
            tuning = dict(union_shared=1, omit_padding=True, metadata=metadata, union_publish=cfg)
        elif rank:
            tuning = dict(union_shared=1, omit_padding=True, metadata=metadata, packed_rank=cfg)
        elif shared:
            tuning = dict(union_shared=cfg, omit_padding=True, metadata=metadata)
        elif transport:
            tuning = {}
        elif padding:
            tuning = dict(omit_padding=cfg, metadata=metadata)
        elif batch == 16:
            split, ring, gate, active = cfg
            tuning = dict(split=split, decode_ring=ring, union_gate=gate, active_math=active)
        else:
            tuning = dict(shared_depth=cfg) if depth else dict(pair_read=cfg)
        # One repeated first call closes the even pair of alternating
        # TP mailboxes. A second timing uses the same inputs on both sites.
        for j, layer in enumerate([*layers, layers[0]]):
            run(
                mesh,
                batch,
                route_union=batch > 1,
                collective=variants[cfg] if transport else collective,
                site=j % 2,
                **tuning,
                timing=clock if (profile and j == 23) or (diagnose and cfg is not None) else None,
                **layer,
            )

    def read():
        actual = []
        for layer in layers:
            ranks = [ttnn.to_torch(t).view(32, -1)[:batch].clone() for t in ttnn.get_device_tensors(layer["output"])]
            assert all(torch.equal(ranks[0], v) for v in ranks)
            actual.append(ranks[0])
        return torch.stack(actual)

    def set_inputs(valid):
        if padding:
            meta = torch.full((16, 2), -1, dtype=torch.int32)
            meta[order[:valid], 0] = torch.arange(valid, dtype=torch.int32)
            meta[order[:valid], 1] = 32
            ttnn.copy_host_to_device_tensor(host_tensor(mesh, meta.reshape(1, -1)), metadata)
        for i, layer in zip(ids, layers, strict=True):
            x = torch.zeros(32, 2688)
            if padding:
                # Identical but nonzero inputs model duplicate padded requests.
                # Rows may be interspersed with active ones.
                x[:batch] = data[i, 126]
                x[order[:valid]] = data[i, ::4][:valid]
            else:
                x[:valid] = data[i, ::4][:valid]
            host = ttnn.from_torch(
                x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )
            ttnn.copy_host_to_device_tensor(host, layer["x"])

    try:
        set_inputs(batch)
        if diagnose:
            # Compare uncut kernels to the deployment program on every
            # rank, then only time the runs with operations removed.
            step(None)
            ref = read()
            for cut in (0, 1, 2, 3, 4, 8, 12, 15, 16, 32, 64, 76, 111, 0):
                step(cut)
                if not cut:
                    torch.testing.assert_close(read(), ref, rtol=0, atol=0)
                ttnn.synchronize_device(mesh)
                trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    step(cut)
                finally:
                    ttnn.end_trace_capture(mesh, trace, cq_id=0)
                try:
                    samples = []
                    for _ in range(21):
                        start = time.perf_counter()
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                        samples.append((time.perf_counter() - start) * 1000)
                    if not cut:
                        torch.testing.assert_close(read(), ref, rtol=0, atol=0)
                    stamps = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(clock)])
                    ticks = [
                        int(((stamps[:, :84, i] - stamps[:, :84, i - 1]) % 2**32).median()) for i in range(1, 10)
                    ]
                    print(
                        "decode cut", cut, "ms", round(statistics.median(samples[1:]), 5), "cycles", ticks, flush=True
                    )
                finally:
                    ttnn.release_trace(mesh, trace)
            return
        for cfg in cases:
            print("TP compile", cfg, flush=True)
            step(cfg, True)
            actual = read()
            if cfg == cases[0]:
                reference = actual
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            stamps = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(clock)])
            if transport:
                phases = [(7, 10), (10, 11), (11, 8), (8, 9)]
                print(
                    "TP sender stages",
                    cfg,
                    [int(((stamps[:, :84, b] - stamps[:, :84, a]) % 2**32).median()) for a, b in phases],
                    flush=True,
                )
            print(
                "writer cycles",
                cfg,
                [int(((stamps[:, :84, i] - stamps[:, :84, i - 1]) % 2**32).median()) for i in range(1, 7)],
                flush=True,
            )
        for cfg in cases:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step(cfg)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            traces.append(trace)
        sizes = (16, 5, 0) if batch == 16 else (1, 0)
        if padding:
            sizes = range(batch, -1, -1) if shared else (16, 15, 8, 5, 2, 1, 0)
        for valid in sizes:
            set_inputs(valid)
            step(cases[0])
            ref = read()
            for trace, cfg in zip(traces, cases, strict=True):
                samples = []
                for _ in range(21 if balance else 7):
                    start = time.perf_counter()
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    samples.append((time.perf_counter() - start) * 1e3)
                current = read()
                if padding:
                    assert current.isfinite().all()
                    torch.testing.assert_close(current[:, order[:valid]], ref[:, order[:valid]], rtol=0, atol=0)
                else:
                    torch.testing.assert_close(current, ref, rtol=0, atol=0)
                print(f"TP B{batch}", valid, cfg, "24 layers ms", round(statistics.median(samples), 4), flush=True)
    finally:
        for trace in traces:
            ttnn.release_trace(mesh, trace)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 6, 8, 16), default=16)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--padding", action="store_true")
    parser.add_argument("--transport", action="store_true")
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--down", action="store_true")
    parser.add_argument("--balance", type=int, nargs="+", choices=range(1, 101))
    args = parser.parse_args()
    if args.balance:
        args.down = True
    if args.down and (args.batch != 1 or args.padding or args.transport or args.depth or args.shared or args.diagnose):
        parser.error("Shared down study requires --batch 1 and no other options")
    if args.diagnose and (args.batch != 1 or args.padding or args.transport or args.depth or args.shared):
        parser.error("Decode diagnostics require --batch 1 and no other options")
    if args.shared:
        if args.transport or args.batch == 1 or args.depth:
            parser.error("Shared-slice study needs batched decode and default transport")
        args.padding = True
    elif args.batch not in (1, 16):
        parser.error("Intermediate batch sizes require --shared")
    if args.depth and (args.batch != 1 or args.padding or args.transport):
        parser.error("The shared depth probe needs --batch 1 and no other options")
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(
            dev,
            args.batch,
            args.padding,
            args.transport,
            args.depth,
            args.shared,
            args.diagnose,
            args.down,
            args.balance,
            args.rank,
            args.publish,
        )
    finally:
        ttnn.close_mesh_device(dev)
