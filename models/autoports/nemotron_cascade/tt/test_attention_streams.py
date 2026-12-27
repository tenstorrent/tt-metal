# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pair full compensated decode layers and compare alternate KV readers under trace."""

import argparse
import os
import shutil
from pathlib import Path

import torch

import ttnn

from . import layer
from .collective import Collective, CollectivePool
from .model import host_tensor, load_layer
from .sampler import Sampler
from .test_attention_precision import download, timing

MOVES = {f"move{n}": str(n) for n in range(1, 32) if n & 18 != 18}


def variants(root, schedules):
    result = {"current": root}
    for name in schedules:
        if name in result:
            continue
        if name in ("b1", "multi") or name in MOVES:
            result[name] = root
            continue
        path = Path.cwd() / f"streams-{name}"
        shutil.copytree(root, path)
        src = path / "attention_dataflow.hpp"
        text = src.read_text()
        if name == "writer":
            before, after = "pages > slots * 8", "pages > slots"
        elif name == "reader":
            before, after = "pages > slots * 8", "pages > 8193"
        elif name == "stagger":
            before, after = "if (!split) {", "if (!split && value) {"
        else:
            raise ValueError(name)
        assert text.count(before) == 1
        src.write_text(text.replace(before, after))
        result[name] = path
    return result


def measure(mesh, pool, weights, x, pages, table, context, batch, mode, paths, mixed=False):
    meta = torch.full((16, 2), -1, dtype=torch.int32)
    meta[:batch, 0] = torch.arange(batch)
    meta[:batch, 1] = context
    if mixed:
        # Preserve the first row to check against B1. Keep enough simultaneous
        # short rows to exercise both readers at once in adaptive groups.
        for i in range(1, batch):
            meta[i, 1] = context // (2 ** (i % 4))
    state = ttnn.to_device(host_tensor(mesh, meta.view(1, 32)), mesh)
    inputs = layer.upload(mesh, x, dtype=ttnn.float32)
    output = layer.upload(mesh, torch.full_like(x, float("nan")), dtype=ttnn.float32)
    tp = Collective(mesh, batch, pool)
    cache = pages if mode.endswith("v") else pages[:3]
    os.environ["CASCADE_QUERY_BITS"] = mode[0]
    os.environ["CASCADE_KEY_BITS"] = mode[1]
    os.environ["CASCADE_ROUND_QUERY"] = "1" if "r" in mode else "0"

    def pair():
        for site in (0, 1):
            layer.run(
                mesh,
                batch,
                x=inputs,
                output=output,
                metadata=state,
                pages=table,
                aux=cache,
                collective=tp,
                site=site,
                **weights,
            )

    expected = None
    for name, directory in paths:
        if any(s == "b1" for s, _ in paths):
            os.environ["CASCADE_GQA_B1_STREAM"] = "1" if name == "b1" else "8"
        if any(s == "multi" for s, _ in paths):
            os.environ["CASCADE_GQA_MULTI_STREAM"] = "1" if name == "multi" else "8"
        if any(s in MOVES for s, _ in paths):
            os.environ["CASCADE_GQA_B1_MOVE"] = MOVES.get(name, "0")
        layer.KERNELS = directory
        pair()
        obs = download(output, 2688)[:, :batch]
        assert torch.isfinite(obs).all() and torch.equal(obs, obs[:1].expand_as(obs))
        if expected is None:
            expected = obs
        torch.testing.assert_close(obs, expected, rtol=0, atol=0)
        us = timing(mesh, pair, batch)
        torch.testing.assert_close(download(output, 2688)[:, :batch], expected, rtol=0, atol=0)
        floor = int(meta[:batch, 1].sum()) * len(cache) * 256 / 512e3
        print(
            "mixed" if mixed else "step",
            mode,
            batch,
            context,
            name,
            "us",
            round(us, 3),
            "KV floor",
            round(floor, 3),
            flush=True,
        )
    return expected


def execute(mesh, args):
    os.environ["CASCADE_WIDE_ATTENTION"] = "4"
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=True)
    sampler = Sampler(mesh)
    print("worker slab", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    root = layer.KERNELS
    directories = variants(root, args.schedules)
    weights = load_layer(mesh, layer.Weights(), args.index, "*", 16)
    torch.manual_seed(21831)
    x = torch.zeros(32, 2688)
    x[:16] = torch.randn(16, 2688)
    try:
        for context in args.contexts:
            count = context // 128 + 1
            total = count * 16
            assert total <= 8224
            index = torch.zeros((16, 8192), dtype=torch.int32)
            index[:, :count] = torch.randperm(total, dtype=torch.int32).view(16, count)
            table = ttnn.to_device(host_tensor(mesh, index), mesh)
            pages = []
            scales = [1.0, 1.0, 0.012, 0.0016] if any(m.endswith("v") for m in args.modes) else [1.0, 1.0, 0.012]
            for scale in scales:
                raw = torch.randn(total, 128, 128, dtype=torch.bfloat16)
                raw.mul_(scale)
                pages.append(layer.upload(mesh, raw))
            for mode in args.modes:
                solo = None
                for b in (1, 2, 4, 6, 8, 16) if args.all_buckets else (1, 16):
                    paths = [("current", root)]
                    if (
                        mode == args.modes[-1]
                        and (b == 1 or args.test_batch)
                        and not (b == 1 and args.schedules == ["multi"])
                    ):
                        paths.extend((name, directories[name]) for name in args.schedules)
                        paths.append(("current", root))
                    obs = measure(mesh, pool, weights, x, pages, table, context, b, mode, paths)
                    if solo is None:
                        solo = obs
                    else:
                        torch.testing.assert_close(obs[:, :1], solo, rtol=0, atol=0)
                        if args.mixed:
                            mixed = measure(mesh, pool, weights, x, pages, table, context, b, mode, paths, mixed=True)
                            torch.testing.assert_close(mixed[:, :1], solo, rtol=0, atol=0)
                print("solo exact", mode, context, flush=True)
    finally:
        layer.KERNELS = root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", nargs="+", type=int, default=[32768])
    p.add_argument(
        "--modes", nargs="+", choices=("00", "44", "45", "45r", "45v", "45rv"), default=["00", "45", "45r", "45rv"]
    )
    p.add_argument(
        "--schedules",
        nargs="+",
        choices=("writer", "reader", "stagger", "b1", "multi", *MOVES),
        default=["writer", "stagger"],
    )
    p.add_argument("--test-batch", action="store_true")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--all-buckets", action="store_true")
    p.add_argument("--index", type=int, default=12)
    args = p.parse_args()
    if any(c < 0 or c >= 65792 for c in args.contexts):
        p.error("Context exceeds independent physical prefix capacity")
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        execute(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
