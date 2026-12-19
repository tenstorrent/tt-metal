# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Trace precision control variants and verify the original output order."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_prefill import check

CONTROL = dict(
    wide=True,
    fixed=True,
    dynamic=True,
    poly_exp=True,
    low_wo=True,
    low_gate=True,
    low_rel=True,
    precise_history=True,
    float_ring=True,
    fp16_kv=True,
    paired=True,
    float_attn=True,
    dense=True,
)


def tau_compare(mesh, checkpoint, data):
    # Same global suffix as tt.attention.slope. Only change the log scaling.
    for pages in (64, 128, 256):
        end = pages * 128
        ref = data["context"][end - 32 : end].flatten(1)
        for precise in (False, True):
            contexts = {}
            check(mesh, checkpoint, data, 5, end - 32, 32, **CONTROL, contexts=contexts, precise_tau=precise)
            ctx = contexts[()]
            err = (ctx - ref).norm(dim=1) / ref.norm(dim=1)
            gain = ((ctx - ref) * ref).sum() / ref.square().sum()
            print(
                "tau",
                pages,
                precise,
                "context mean",
                float(err.mean()),
                "max",
                float(err.max()),
                "gain error",
                float(gain),
                flush=True,
            )
            assert torch.isfinite(err).all() and err.max() < 0.04 and gain.abs() < 0.015


def compare(
    mesh,
    checkpoint,
    data,
    visit,
    start,
    failures,
    pipeline,
    tiles,
    inner=False,
    stages=False,
    exp8=(),
    words=(),
    sparse=(),
    edge=(),
    finish=(),
    update=(),
):
    # One full wave of 96 workers. Long and local windows see the
    # same queries, with 257–260 pages and 8–9 pages respectively.
    args = mesh, checkpoint, data, visit, start, 512
    common = dict(**CONTROL, profile=True, repeats=8, precise_tau=True)
    print("control timing", visit, start, "original", flush=True)
    base = check(*args, **common)
    merged = ("cache", "store", "aligned")
    if update:
        prefix = tuple(x for x in update if x not in ("keep", "vector_update", "coeff")) + ("clocks",)
        cases = tuple(
            (*prefix, *exp, *extra) for exp in ((), ("coeff",)) for extra in ((), ("keep",), ("vector_update",))
        )
    elif finish:
        prefix = tuple(
            x
            for x in finish
            if x not in ("early_gate", "mass", "keep", "coeff", "early_query", "cache_rows", "cache_triples")
        ) + ("clocks",)
        both = (*prefix, "mass", "early_gate")
        front = (*both, "early_query", "cache_rows")
        cases = (
            prefix,
            (*prefix, "early_gate"),
            (*prefix, "mass"),
            both,
            (*both, "early_query"),
            (*both, "cache_rows"),
            front,
            (*front, "cache_triples"),
            (*front, "cache_triples", "coeff", "keep"),
        )
    elif edge:
        prefix = (
            *merged,
            "exp8",
            "cast",
            "mop",
            "double",
            "rel",
            "ahead",
            "tile",
            "bias",
            "fold",
            "cross",
            "row",
            "defer",
            "ahead_pv",
            "word8",
            *edge,
        )
        cases = (prefix, (*prefix, "three"), (*prefix, "three", "edge"), (*prefix, "three", "edge", "edge4"))
    elif sparse:
        prefix = tuple(sparse) + ("clocks",)
        extra = tuple(x for x in prefix if x not in ("word4", "word8", "merge32", "merge64", "lane4"))
        simple = tuple(x for x in prefix if x not in ("merge32", "merge64", "lane4"))
        cases = (
            prefix,
            (*simple, "stride"),
            (*simple, "three"),
            (*extra, "staged", "stride"),
        )
    elif words:
        prefix = (
            *merged,
            "exp8",
            "cast",
            "mop",
            "double",
            "rel",
            "ahead",
            "tile",
            "bias",
            "fold",
            "cross",
            "row",
            "defer",
            "ahead_pv",
            *words,
        )
        cases = (
            prefix,
            (*prefix, "word4"),
            (*prefix, "word8"),
            (*prefix, "lane4"),
            (*prefix, "merge64"),
            (*prefix, "word4", "lane4"),
            (*prefix, "word8", "lane4"),
        )
    elif exp8:
        prefix = (
            *merged,
            "exp8",
            "cast",
            "mop",
            "double",
            "rel",
            "ahead",
            "tile",
            "bias",
            "fold",
            "cross",
            "row",
            *exp8,
        )
        cases = (
            prefix,
            (*prefix, "scaled"),
            (*prefix, "coeff"),
            (*prefix, "scaled", "coeff"),
        )
        if "defer" in exp8:
            cases += ((*prefix, "keep"), (*prefix, "scaled", "coeff", "keep"))
    elif stages:
        prefix = (*merged, "exp8", "cast", "mop", "double", "rel", "ahead", "tile", "bias", "fold", "cross")
        row = (*prefix, "row")
        cases = (
            prefix,
            row,
            (*row, "native"),
            (*row, "staged"),
            (*row, "defer"),
            (*row, "staged", "defer"),
            (*row, "staged", "defer", "native"),
            (*row, "ahead_pv"),
            (*row, "staged", "defer", "ahead_pv"),
            (*row, "staged", "defer", "native", "ahead_pv"),
        )
    elif inner:
        prefix = (*merged, "exp8", "cast", "mop", "double", "rel", "ahead", "tile", "bias", "fold")
        cases = (
            prefix,
            (*prefix, "merge32"),
            (*prefix, "merge64"),
            (*prefix, "row"),
            (*prefix, "row", "merge32"),
            (*prefix, "row", "merge64"),
        )
    elif tiles:
        prefix = (*merged, "exp8", *tiles)
        cases = (
            prefix,
            (*prefix, "fold"),
            (*prefix, "tile"),
            (*prefix, "tile", "bias"),
            (*prefix, "tile", "bias", "fold"),
        )
    elif pipeline is not None:
        merged = (*merged, *pipeline)
        cases = (
            merged,
            (*merged, "mop"),
            (*merged, "double"),
            (*merged, "rel"),
            (*merged, "ahead"),
            (*merged, "mop", "double", "rel", "ahead"),
        )
    else:
        cases = (("cache",), ("store",), ("aligned",), ("exp8",), merged, (*merged, "exp8"), (*merged, "exp8", "cast"))
        full = ("mop", "double", "rel", "ahead")
        cases += ((*merged, *full), (*merged, "exp8", "cast", *full))
    for modes in cases:
        print("control timing", visit, start, modes, flush=True)
        try:
            result = check(*args, **common, float_options=modes)
            torch.testing.assert_close(result, base, atol=0, rtol=0)
            print("exact", visit, start, modes, flush=True)
        except AssertionError as failure:
            failures.append((visit, start, modes, str(failure)))
            print("failed", visit, start, modes, str(failure), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--pipeline", nargs="*", choices=("exp8", "cast"))
    parser.add_argument("--tiles", nargs="+", choices=("cast", "double", "mop", "rel", "ahead"))
    parser.add_argument("--inner", action="store_true")
    parser.add_argument("--stages", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/prefill_34816"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    failures = []
    try:
        for visit in (5, 0):
            data = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
            if (
                visit == 5
                and not args.short
                and args.pipeline is None
                and not args.tiles
                and not args.inner
                and not args.stages
            ):
                tau_compare(mesh, ckpt, data)
            compare(
                mesh,
                ckpt,
                data,
                visit,
                0 if args.short else 32768,
                failures,
                args.pipeline,
                args.tiles,
                args.inner,
                args.stages,
            )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
