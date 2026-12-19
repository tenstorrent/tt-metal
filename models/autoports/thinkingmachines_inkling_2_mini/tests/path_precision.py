# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hold a single model in memory for prompt, consecutive and independent row precision checks."""

import argparse
import json
import logging
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.controller.planes import configure as dense
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS, schedule, small_l1_bytes, worker_l1_bytes
from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS
from ..tt.moe.planes import configure as routers
from ..tt.roofline import GBPS, VISITS, decode
from ..tt.tail import LOCAL
from ..tt.wide.graph import Prompt
from ..tt.wide.routes import allocate_records, read_records
from .agent_drift import load


def timer(mesh, replay, reps):
    ttnn.synchronize_device(mesh)
    values = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(reps):
            replay()
        ttnn.synchronize_device(mesh)
        values.append((perf_counter() - start) * 1000 / reps)
    return round(median(values), 4)


def route_ids(plan, n):
    def shard(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    return torch.stack([shard(t)[0, 256 : 256 + 16 * n].long().view(n, 16)[:, :8] for t in plan.stats]).sort().values


def exercise(net, cache, opts, fixture):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts" / fixture
    ids, positions, mask, ref = (load(root / f"{s}.pt") for s in ("ids", "positions", "mask", "logits"))
    n = len(ids)
    assert 144 <= n <= 2048 and torch.equal(positions, torch.arange(n))
    at = (n - 16) // 128 * 128
    rng = torch.Generator().manual_seed(9673)
    pages = torch.randperm(32 * GROUPS, generator=rng).int().add_(1)
    table = pages[: 16 * GROUPS].reshape(GROUPS, 16)
    forks = table.unsqueeze(0).repeat(16, 1, 1)
    forks[:, :, at // 128] = pages[16 * GROUPS :].reshape(16, GROUPS)
    rows = (n + 31) // 32 * 32
    mesh = net.mesh
    variant = schedule(opts.variant, 16)
    opts16 = dict(context=2048, variant=variant, hybrid=True)
    wide = Prompt(net, cache, rows, dynamic=True, **opts16)
    narrow = Plan(net, cache, 16, chunk=True, profile=True, **opts16)
    batch = Plan(net, cache, 16, **opts16)
    solo = Plan(net, cache, 1, 2048, variant=schedule(opts.variant, 1), hybrid=True)
    single = net.tail.allocate(1, LOCAL)
    projection = {k: net.tail.allocate(k, LOCAL) for k in {32, n % 32} if k}
    records = allocate_records(mesh, rows)

    def project():
        net.tail.project(wide.final, 1, out=single, last_indices=[n - 1])

    def replay():
        wide.replay()
        project()

    def host(out):
        v = net.tail.to_host(out).clone()
        assert torch.isfinite(v).all()
        return v

    diagnostic = opts.layers if fixture == "agent_first" else root
    gold = []
    observed = []

    def observe(visit, residual, out):
        assert len(observed) == visit

        def relative(tensor, name):
            actual = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])[:n]
            target = gold[visit][name]
            assert torch.isfinite(actual).all() and actual.shape == target.shape
            difference = actual - target
            scale = target.norm(dim=1).clamp_min(1e-12)
            gain = (target * difference).sum(1) / scale.square()
            return torch.stack((difference.norm(dim=1) / scale, gain), dim=1)

        observed.append(torch.cat((relative(residual, "residual"), relative(out, "output")), dim=1))

    def trial_plans():
        for trial in opts.fork_trials:
            flags = opts.variant
            if trial in ("full", "both"):
                skip = {"INK_TINY_HEADS", "INK_HEAD_CACHE", "INK_DENSE_HEADS", "INK_PREFETCH_HEAD_PLANES"}
                flags = (*(k for k in flags if k not in skip), "INK_TYPED_PLANES")
            if trial in ("activation", "both"):
                flags = (*flags, "INK_MOE_ALL_ACT")
            if trial == "plain":
                skip = {"INK_FOLD_QKV", "INK_EXPAND_UNROLL", "INK_QKV_PAIR", "INK_QKV_LOAD"}
                flags = tuple(k for k in flags if k not in skip)
            drop = {
                "unroll": {"INK_EXPAND_UNROLL"},
                "ahead": {"INK_CTRL_AHEAD"},
                "priority": {"INK_CTRL_PRIORITY"},
                "stage": {"INK_CTRL_STAGE", "INK_CTRL_PRIORITY"},
                "dense": {"INK_DENSE_HEADS"},
                "cache": {"INK_HEAD_CACHE", "INK_PREFETCH_HEAD_PLANES"},
            }
            if trial in drop:
                flags = tuple(k for k in flags if k not in drop[trial])
            if trial == "input":
                flags = (*flags, "INK_CTRL_UP_INPUT")
            yield trial, Plan(net, cache, 1, 2048, variant=schedule(flags, 1), hybrid=True)

    controls = list(trial_plans())

    def diagnose():
        # Every comparison starts at a private page boundary. Only the
        # first token is live in that page, so repetition leaves all
        # historical attention and convolution inputs unchanged.
        def states(plan):
            return torch.stack(
                [
                    ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0].clone()
                    for pair in zip(plan.residuals, plan.outputs, strict=True)
                    for t in pair
                ]
            )

        def raw_rows():
            # Fork offset zero writes row zero of each three-row ring.
            assert at % 128 == 0
            page = int(forks[0, 18 % GROUPS, at // 128])
            index = torch.arange(4) * 3 + page * 12
            return torch.stack([ttnn.to_torch(t)[index].float() for t in ttnn.get_device_tensors(cache[18][0])])

        batch.execute()
        expected_raw = raw_rows()
        reference = host(batch.logits)[0]
        expected = states(batch)
        print("fork batch vs prompt", int((reference != logits[at]).sum()), flush=True)

        def difference(label, plan):
            plan.execute()
            output = host(plan.logits)[0]
            changed = (expected_raw != raw_rows()).sum(dim=(1, 2))
            print("fork raw 18", label, changed.tolist(), flush=True)
            delta = (states(plan) - expected).abs()
            mismatch = (delta != 0).any(dim=1).nonzero().flatten()
            first = int(mismatch[0]) if len(mismatch) else -1
            print(
                "fork drift",
                label,
                "first",
                (first // 2, ("attention", "expert")[first % 2]) if first >= 0 else None,
                "max",
                float(delta[first].max()),
                "count",
                int((delta[first] != 0).sum()),
                "logits",
                int((output != reference).sum()),
                "vs prompt",
                int((output != logits[at]).sum()),
                flush=True,
            )

        difference("primary", solo)
        for trial, control in controls:
            difference(trial, control)
        torch.testing.assert_close(reference, logits[at], atol=0, rtol=0)

    try:
        if diagnostic:
            gold = [load(diagnostic / f"layer_{v:02d}.pt") for v in range(len(VISITS))]
        print("warm", fixture, flush=True)
        wide.update(ids.int(), 0, table)
        wide.run(exact=True, project_last=False, records=records, observe=observe if gold else None)
        expected = read_records(records, n).long().sort().values
        if gold:
            control = torch.stack([layer["router_ids"].long().sort().values for layer in gold])
            changed = (expected != control).any(-1)
            print("route drift", fixture, int(changed.sum()), changed.nonzero()[:5].tolist(), flush=True)
            for v, err in enumerate(observed):
                print(
                    "layer error",
                    fixture,
                    v,
                    int(changed[v].sum()),
                    "ppm",
                    [round(1e6 * float(x), 3) for x in err.median(0).values],
                    "peak",
                    round(float(err[:, 2].max()), 7),
                    flush=True,
                )
        logits = []
        for i in range(0, n, 32):
            k = min(32, n - i)
            out = net.tail.project(wide.final, k, out=projection[k], last_indices=range(i, i + k))
            logits.append(host(out))
        logits = torch.cat(logits)
        print("score", fixture, json.dumps(compare(ref, logits, positions, mask)), flush=True)
        wide.run(exact=True, project_last=False)
        project()
        torch.testing.assert_close(host(single)[0], logits[-1], atol=0, rtol=0)
        narrow.update(ids[:16], positions[:16], table[None])
        batch.update(ids[at : at + 16], positions.new_full((16,), at), forks)
        solo.update(ids[at : at + 1], positions[at : at + 1], forks[:1])
        for plan in (narrow, batch, solo):
            print("warm decoder", plan.rows, plan.chunk, flush=True)
            plan.eager()
            ttnn.synchronize_device(mesh)
        for trial, control in controls:
            print("fork warm", trial, flush=True)
            control.update(ids[at : at + 1], positions[at : at + 1], forks[:1])
            control.eager()
            ttnn.synchronize_device(mesh)
        wide.capture(exact=True, project_last=False)
        for _, control in controls:
            control.capture()
        for plan in (narrow, batch, solo):
            plan.capture()
        prefill = timer(mesh, replay, 1)
        torch.testing.assert_close(host(single)[0], logits[-1], atol=0, rtol=0)
        print("prompt", n, rows, prefill, "ms", flush=True)
        for i in range(0, n, 16):
            k = min(16, n - i)
            narrow.update(ids[i : i + k], positions[i : i + k], table[None])
            narrow.execute()
            got = host(narrow.logits)[:k]
            routes = route_ids(narrow, k)
            if i == 0 or not torch.equal(got, logits[i : i + k]):
                print(
                    "compare",
                    i,
                    "changed",
                    int((got != logits[i : i + k]).sum()),
                    "routes",
                    int((routes != expected[:, i : i + k]).any(-1).sum()),
                    "peak",
                    float((got - logits[i : i + k]).abs().max()),
                    flush=True,
                )
            torch.testing.assert_close(routes, expected[:, i : i + k], atol=0, rtol=0)
            torch.testing.assert_close(got, logits[i : i + k], atol=0, rtol=0)
        print("all routes and logits exact", n, flush=True)
        if opts.fork_trials:
            diagnose()
        results = []
        for plan in (solo, batch):
            step = timer(mesh, plan.execute, 5)
            actual = host(plan.logits)
            torch.testing.assert_close(actual[0], logits[at], atol=0, rtol=0)
            if plan.rows == 1:
                floor = decode(
                    1,
                    at,
                    scaled=True,
                    paired_visits=plan.paired_visits,
                    float_ring=plan.float_ring,
                    byte_kv=plan.byte_kv,
                    expanded_prefix=plan.expanded_prefix,
                )
                print("useful floor ms", round(sum(floor.values()) / GBPS / 1e6, 4), flush=True)
            print("decoder", plan.rows, at, step, "ms", flush=True)
            results.append(actual)
        for j in range(16):
            solo.update(ids[at + j : at + j + 1], positions[at : at + 1], forks[j : j + 1])
            solo.execute()
            torch.testing.assert_close(host(solo.logits)[0], results[-1][j], atol=0, rtol=0)
        print("all independent branches exact", fixture, flush=True)
    finally:
        for _, control in controls:
            control.close()
        for plan in (wide, narrow, batch, solo):
            plan.close()


def run(mesh, args):
    ckpt = Checkpoint(CHECKPOINT)
    net = Backbone(
        mesh, ckpt, scaled=True, direct=True, paired="INK_LOW_REL" in args.variant, signs="INK_TP_SIGNS" in args.variant
    )
    split_qkv(
        net,
        ckpt,
        args.qkv_planes,
        full_depth=True,
        half="INK_HALF_QKV" in args.variant,
        signs="INK_QKV_SIGNS" in args.variant,
        half_wo="INK_HALF_WO" in args.variant,
    )
    routers(net, ckpt, args.route_planes, signs="INK_ROUTE_SIGNS" in args.variant)
    if "INK_HALF_MLP" in args.variant:
        from ..tt.moe.input_format import configure as configure_half

        configure_half(net, Checkpoint(CHECKPOINT))
    dense(net, ckpt, args.dense_planes)
    store = [cache_pages(mesh, 1 + 32 * GROUPS, visit=v * GROUPS, variant=args.variant) for v in range(BUFFER_COUNT)]
    cache = [store[i // GROUPS] for i in range(len(VISITS))]
    for fixture in args.datasets:
        exercise(net, cache, args, fixture)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", nargs="+", required=True, choices=VARIANTS)
    for name in ("qkv", "route", "dense"):
        p.add_argument(f"--{name}-planes", type=int, default=1, choices=(1, 2, 4, 8))
    p.add_argument("--datasets", nargs="+", choices=("short", "agent_first"), default=["short", "agent_first"])
    p.add_argument("--layers", type=Path, help="First SWE request layer records from tests.agent_drift")
    p.add_argument(
        "--fork-trials",
        default=(),
        nargs="+",
        choices=(
            "full",
            "activation",
            "plain",
            "both",
            "unroll",
            "ahead",
            "priority",
            "stage",
            "dense",
            "cache",
            "input",
        ),
    )
    opts = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=small_l1_bytes(opts.variant),
        worker_l1_size=worker_l1_bytes(opts.variant),
        trace_region_size=128 << 20,
    )
    try:
        run(mesh, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
