# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""B1, B16 and wide equality around the logarithmic scale threshold."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from . import edge
from .check_prefill import check
from .control_speed import CONTROL
from .control_speed import compare as compare_speed
from .probe import check as decode


def compare(mesh, checkpoint, directory, gold, pages, options):
    # CPU GEMV supplies identical projection words to every schedule.
    print("position", pages * 128 - 1, "options", options, flush=True)
    base = check(
        mesh, checkpoint, gold, 5, edge.ROW, 1, **CONTROL, last_position=True, edge_pages=pages, precise_tau=True
    )
    common = {k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")}
    prior = None
    for batch in (1, 16):
        data, ctx = decode(
            mesh,
            checkpoint,
            directory,
            5,
            [edge.ROW] * batch,
            True,
            **common,
            last_position=True,
            edge_pages=pages,
            extra=("INK_PRECISE_TAU", "INK_HALF_RNE", "INK_ALIGNED_HALF_RNE", "INK_CONTEXT_RNE", "INK_COMBINE_FOUR"),
        )
        torch.testing.assert_close(ctx, base[:1].expand_as(ctx), atol=0, rtol=0)
        if prior is not None:
            torch.testing.assert_close(data, prior.expand_as(data), atol=0, rtol=0)
        prior = data
        print("exact", pages, batch, flush=True)
    if options:
        test = check(
            mesh,
            checkpoint,
            gold,
            5,
            edge.ROW,
            1,
            **CONTROL,
            last_position=True,
            edge_pages=pages,
            precise_tau=True,
            float_options=options,
        )
        torch.testing.assert_close(test, base, atol=0, rtol=0)
        print("exact options", pages, options, flush=True)


def isolate(mesh, checkpoint, gold, failures):
    # Every test uses the last row of the same page, identical projections
    # and a read-only page repeated just past the 32-stripe rollover.
    pages = 65
    opts = dict(**CONTROL, last_position=True, edge_pages=pages, precise_tau=True)
    args = mesh, checkpoint, gold, 5, edge.ROW, 1
    base = check(*args, **opts)
    merged = ("cache", "store", "aligned")
    cast = (*merged, "exp8", "cast")
    nine = (*cast, "mop", "double", "rel", "ahead")
    modes = (
        merged,
        ("exp8",),
        ("exp8", "cast"),
        cast,
        nine,
        (*nine, "fold"),
        (*nine, "tile"),
        (*nine, "tile", "bias"),
        (*nine, "tile", "bias", "fold"),
    )
    for mode in modes:
        print("isolate", pages, mode, flush=True)
        try:
            context = check(*args, **opts, float_options=mode)
            torch.testing.assert_close(context, base, rtol=0, atol=0)
            print("exact isolate", pages, mode, flush=True)
        except AssertionError as exc:
            failures.append(("isolate", mode, str(exc)))
            print("failed isolate", pages, mode, str(exc), flush=True)


def resumed(mesh, checkpoint, gold, visit, options, corners=False):
    # Padded tails, straddled stripes, and a second wave of queries
    # exercise both the aligned and fallback implementations.
    cases = ((32765, 2039), (32768, 2048))
    if corners:
        # Include one invalid leading query page for 1..31 older rows,
        # the local window edge and the first wrap of the global stripes.
        cases = cases + ((0, 1), (97, 32), (127, 2), (1151, 31), (3967, 32), (4095, 32), (4193, 32))
    for start, valid in cases:
        args = mesh, checkpoint, gold, visit, start, valid
        base = check(*args, **CONTROL, precise_tau=True)
        result = check(*args, **CONTROL, precise_tau=True, float_options=options)
        torch.testing.assert_close(result, base, atol=0, rtol=0)
        print("exact resumed", visit, start, valid, options, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--float-options", nargs="+", default=())
    parser.add_argument("--tiles", nargs="+", choices=("cast", "double", "mop", "rel", "ahead"))
    parser.add_argument("--resumed", action="store_true")
    parser.add_argument("--isolate", action="store_true")
    parser.add_argument("--corners", action="store_true")
    parser.add_argument("--rhs-lsb", action="store_true")
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--exp8", nargs="+", choices=("staged", "defer", "native", "clocks", "ahead_pv"))
    parser.add_argument("--words", nargs="+", choices=("scaled", "coeff", "keep", "clocks"))
    parser.add_argument("--edge", nargs="+", choices=("scaled", "coeff", "keep", "clocks"))
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    if args.corners and not args.resumed:
        parser.error("--corners requires --resumed")
    if args.update and not {"cross", "defer", "store"}.issubset(args.float_options):
        parser.error("--update requires --float-options with cross, defer, store")
    if args.finish and not {"row", "fold", "cross", "defer"}.issubset(args.float_options):
        parser.error("--finish requires --float-options with row, fold, cross, defer")
    if args.resumed and not args.float_options:
        parser.error("--resumed requires --float-options")
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    gold = torch.load(directory / "layer_05.pt", weights_only=True, map_location="cpu")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    failures = []
    try:
        if args.rhs_lsb:
            from .half_probe import rhs_lsb

            try:
                rhs_lsb(mesh)
            except AssertionError as exc:
                print("RHS LSB mismatch", str(exc), flush=True)
                failures.append(("RHS LSB", str(exc)))
        for pages in (64, 65, 128, 256, edge.PAGES):
            try:
                compare(mesh, checkpoint, directory, gold, pages, args.float_options)
            except AssertionError as exc:
                print("failed", pages, str(exc), flush=True)
                failures.append((pages, str(exc)))
        if args.isolate:
            isolate(mesh, checkpoint, gold, failures)
        if (
            args.tiles
            or args.resumed
            or args.stages
            or args.exp8
            or args.words
            or args.edge
            or args.finish
            or args.update
        ):
            long = directory.parent / "prefill_34816"
            for visit in (5, 0):
                data = torch.load(long / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
                if args.stages:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, stages=True)
                if args.exp8:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, exp8=args.exp8)
                if args.words:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, words=args.words)
                if args.edge:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, edge=args.edge)
                if args.update:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, update=args.float_options)
                if args.finish:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, None, finish=args.float_options)
                if args.tiles:
                    compare_speed(mesh, checkpoint, data, visit, 32768, failures, None, args.tiles)
                if args.resumed:
                    try:
                        resumed(mesh, checkpoint, data, visit, args.float_options, args.corners)
                    except AssertionError as exc:
                        print("failed resumed", visit, str(exc), flush=True)
                        failures.append(("resumed", visit, str(exc)))
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
