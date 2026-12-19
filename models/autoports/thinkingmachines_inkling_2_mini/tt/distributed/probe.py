# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare row partitioning to replication across four chips using non-repeating states."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..attention.packing import injected_projections
from ..decoder.weights import load, put
from ..platform_probe import traced_us
from ..roofline import VISITS
from ..wide.program import front
from . import RowExchange

BASE = (
    "INK_STRIPE_VECTOR",
    "INK_STRIPE_RATIONAL",
    "INK_STRIPE_REUSE",
    "INK_TILED_PAIR",
    "INK_LOW_QKV",
    "INK_MOE_LOW_X",
    "INK_SHARED_COEFF",
    "INK_CORRECT_CTRL",
    "INK_RNE_PACK",
    "INK_WIDE_PIPE",
)


def timeline(counter, visit, rows, mlp):
    """Split each 1024-row launch at the critical worker, in microseconds."""
    branches = 3 if not mlp and (18 <= visit < 42 or VISITS[visit] % 6 == 5) else 1
    devices = [ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(counter)]
    for start in range(0, rows, 1024):
        offset = start // 1024 * 96
        tasks = min(1024, rows - start) // 32 * branches
        n = (tasks + 15) // 16
        stamps = torch.cat([d[offset : offset + 96] for d in devices])
        ticks = (stamps - stamps[:, 16:17]) % (1 << 32)
        worker = int(ticks[:, 72].argmax())
        t = ticks[worker]
        slots = (tasks + 3 - worker % 96 // 24) // 4
        # Include the one barrier before the first pull, if any.
        transfer = sum((t[i + 1] - t[i]).item() for i in range(24, 24 + 2 * slots, 2))
        if slots:
            transfer += int(t[24] - t[23])
        parts = [t[16 + n], t[23] - t[16 + n], transfer, t[72] - t[23] - transfer, t[72]]
        assert all(0 <= x < (1 << 31) for x in parts)
        print(
            "row_us",
            visit,
            rows,
            mlp,
            start,
            worker,
            "controller/exchange/gather/project/total",
            [round(float(x) / 1350, 2) for x in parts],
            flush=True,
        )


def check(exchange, ckpt, visit, w, rows, mlp, variant, profile):
    mesh = exchange.fabric.mesh
    print("checking", visit, rows, mlp, flush=True)

    def golden(v):
        return torch.load(
            Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32" / f"layer_{v:02d}.pt",
            weights_only=True,
            map_location="cpu",
        )

    def upload(x):
        # Keep the first tile for FP32 checks. Make every subsequent
        # tile different to detect offsets, rank order and stale slots.
        data = x.repeat(rows // 32, 1)
        data[32:] += 0.005 * x.square().mean().sqrt() * torch.randn_like(data[32:])
        return put(mesh, data)

    index = VISITS[visit]
    g = golden(visit)
    xs = list(g["blocks"].unbind(1))
    if mlp and index % 6 == 0:
        xs.append(g["input"])
    xs.append(g["residual" if mlp else "input"])
    states = [upload(x) for x in xs]
    prior = []
    if 18 <= visit < 42:
        prev = golden(17 if visit < 30 else 29)
        prior = [upload(prev["blocks"][:, -1]), upload(prev["output"])]

    def output():
        if mlp:
            return [put(mesh, torch.full((rows, 2304), float("nan"), dtype=torch.bfloat16)) for _ in range(2)]
        return [put(mesh, torch.full((rows, 2240), float("nan")), tile=True)]

    expected = output()
    actual = output()
    args = (visit, w, states, prior)
    opts = dict(mlp=mlp, variant=variant)

    grouped = "INK_WIDE_QKV_TILE" in variant and not mlp
    reference = tuple(flag for flag in variant if flag != "INK_WIDE_QKV_TILE")
    replicated = output() if grouped else []
    # Preserve the independent grouped-QKV comparison. Also verify that
    # moving pairs of controller lanes to other workers, blocking their
    # products or reusing the mask ring leaves both front ends unchanged.
    options = {"INK_CTRL_SPLIT_DOWN", "INK_CTRL_BLOCK", "INK_CTRL_REUSE"}
    original = output() if prior and options.intersection(variant) else []

    def base():
        front(mesh, *args, expected[0], low_x=expected[1] if mlp else None, mlp=mlp, variant=reference)

    def candidate(counters=None):
        exchange.front(*args, actual[0], low_x=actual[1] if mlp else None, counters=counters, **opts)

    before = traced_us(mesh, base, repeats=8)
    after = traced_us(mesh, candidate, repeats=8)
    if grouped:
        other = traced_us(mesh, lambda: front(mesh, *args, replicated[0], **opts), repeats=8)
        print("replicated_us", visit, rows, round(before, 2), round(other, 2), flush=True)
    if original:
        plain = tuple(flag for flag in reference if flag not in options)
        front(mesh, *args, original[0], low_x=original[1] if mlp else None, mlp=mlp, variant=plain)
        ttnn.synchronize_device(mesh)
    weights = ckpt.layer(index, experts=None)
    errors = []
    for rank in range(4):

        def copy(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[rank]).float()

        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(copy(x), copy(y), rtol=0, atol=0)
        if grouped:
            torch.testing.assert_close(copy(replicated[0]), copy(expected[0]), rtol=0, atol=0)
        if original:
            for result in (actual, replicated or expected):
                for x, y in zip(result, original, strict=True):
                    torch.testing.assert_close(copy(x), copy(y), rtol=0, atol=0)
        data = sum(copy(x)[:32] for x in actual)
        ref = (
            g["mlp_input"]
            if mlp
            else injected_projections(g, weights, rank, list(range(32))).transpose(0, 1).reshape(32, -1)
        )
        errors.append(float((data - ref).norm() / ref.norm()))
    print("distributed_us", visit, rows, mlp, round(before, 2), round(after, 2), "relative", errors, flush=True)
    assert max(errors) < 0.015
    if profile:
        counters = ttnn.allocate_tensor_on_device(
            ttnn.Shape([192, 128]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        candidate(counters)
        ttnn.synchronize_device(mesh)
        timeline(counters, visit, rows, mlp)
        for rank in range(4):
            for x, y in zip(actual, expected, strict=True):
                torch.testing.assert_close(copy(x), copy(y), rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int, default=[18, 23, 0, 5, 47])
    parser.add_argument("--rows", nargs="+", type=int, default=[512, 128, 1024, 2048])
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--additional", nargs="+", action="append", default=[])
    args = parser.parse_args()
    torch.manual_seed(718)
    torch.set_num_threads(3)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        exchange = RowExchange(mesh, multicast="INK_ROW_CAST" in args.extra)
        # Each format has a separate replicated reference. Reset the
        # random perturbations to compare timings at the same inputs.
        for extra in ([], *args.additional):
            torch.manual_seed(718)
            flags = (*BASE, *args.extra, *extra)
            print("row_options", extra, flush=True)
            for visit in args.visits:
                index = VISITS[visit]
                w = load(mesh, ckpt, index)
                if "INK_HALF_QKV" in flags or "INK_QKV_SIGNS" in flags:
                    from ..decoder.planes import half_weights, signed_projection
                    from ..packing import projection

                    params = ckpt.layer(index, experts=None)
                    packed = [projection(params, rank) for rank in range(4)]
                    if "INK_QKV_SIGNS" in flags:
                        packed = [signed_projection(x) for x in packed]
                        w["qkv_signs"] = True
                    if "INK_HALF_QKV" in flags:
                        packed = [half_weights(x) for x in packed]
                        w["half_qkv"] = True
                    w["qkv"] = put(mesh, packed, tile=True)
                    if not 6 <= index < 18:
                        w["controllers"] = w["qkv"]
                for rows in args.rows:
                    for mlp in (True, False):
                        check(exchange, ckpt, visit, w, rows, mlp, flags, args.profile)
                del w
        del exchange
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
