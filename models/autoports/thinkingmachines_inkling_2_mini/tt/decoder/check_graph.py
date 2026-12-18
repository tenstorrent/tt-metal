# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run the FP32 oracle sequence as traced decode and as packed prefill, with warmed KV state."""

import argparse
import logging
import os
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ...reference.metrics import compare
from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .graph import Backbone, Plan, cache_pages
from .probe import check


def check_plan(net, cache, directory, rows, chunk, variant):
    def golden(name):
        return torch.load(directory / f"{name}.pt", weights_only=True, map_location="cpu")

    ids = golden("ids").int()
    wanted = golden("positions")
    ref = golden("logits")
    print("prepare graph", rows, chunk)
    plan = Plan(net, cache, rows, len(ids), chunk=chunk, variant=variant)
    step = rows if chunk else 1
    page_table = torch.arange((len(ids) + 127) // 128, dtype=torch.int32)[None, :]
    result = []
    durations = []
    try:
        for start in range(0, len(ids), step):
            end = min(start + step, len(ids))
            plan.update(ids[start:end], torch.arange(start, end, dtype=torch.int32), page_table)
            if start == 0:
                print("warm up and capture", rows, chunk)
                plan.capture()
                print("captured", rows, chunk)
            t0 = perf_counter()
            plan.execute()
            ttnn.synchronize_device(net.mesh)
            durations.append((perf_counter() - t0) * 1000)
            if start == 0 or end == len(ids):
                print("step", start, durations[-1])
            if start == 0 and directory.name == "micro_fp32":
                for v, dst in enumerate(plan.outputs):
                    expected = golden(f"layer_{v:02}")["output"][:step]
                    actual = ttnn.to_torch(ttnn.get_device_tensors(dst)[0])[:step]
                    err = (actual - expected).norm() / expected.norm()
                    gain = (actual * expected).sum() / expected.square().sum()
                    print("visit", v, "relative", err.item(), "gain", gain.item())
                    assert torch.isfinite(err)
            x = net.tail.to_host(plan.logits)
            result.append(x[: end - start].clone())
        candidate = torch.cat(result)[wanted]
        print(
            "summary",
            rows,
            chunk,
            "step_ms",
            torch.tensor(durations).median().item(),
            compare(ref, candidate, wanted, golden("mask")),
        )
        return candidate
    finally:
        plan.close()


def main(mesh, ckpt, opts):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    directory = root / opts.dataset
    count = len(torch.load(directory / "ids.pt", weights_only=True))
    net = Backbone(mesh, ckpt, scaled="INK_MOE_OUTER" in opts.variant)
    cache = [cache_pages(mesh, (count + 127) // 128) for _ in VISITS]
    if opts.isolate:
        from ..fabric import Fabric

        fabric = Fabric(mesh, 16)
        for visit, index in enumerate(VISITS):
            check(fabric, net.weights[index], root / "micro_fp32", visit, opts.variant)
    results = []
    for mode in opts.modes:
        results.append(check_plan(net, cache, directory, 1 if mode == "one" else 16, mode == "chunk", opts.variant))
    for test in results[1:]:
        a = results[0]
        print("batch max", float((a - test).abs().max()), "changed", int((a != test).sum()))
        torch.testing.assert_close(a, test, rtol=0, atol=0)


if __name__ == "__main__":
    from .variants import VARIANTS

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        nargs="+",
        choices=VARIANTS,
        default=(),
    )
    ap.add_argument("--dataset", choices=("micro_fp32", "short"), default="micro_fp32")
    ap.add_argument("--modes", choices=("one", "batch", "chunk"), nargs="+", default=["one", "batch", "chunk"])
    ap.add_argument("--isolate", action="store_true")
    opts = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    ckpt = Checkpoint(
        next(
            (Path(os.environ["TT_METAL_HOME"]).parent / "hf/hub").glob(
                "models--thinkingmachines--Inkling-2-Mini/snapshots/*"
            )
        )
    )
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=64 << 20
    )
    try:
        main(mesh, ckpt, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
