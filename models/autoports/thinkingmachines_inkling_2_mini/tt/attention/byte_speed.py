# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare correction expansion schedules on otherwise identical paired visits."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_bytes import OPTIONS
from .check_prefill import check as wide
from .control_speed import CONTROL
from .decode_speed import ALIGNED, BASE, HEADS, VECTOR
from .probe import check as narrow


def compare(fn, args, modes, common, failures):
    base = None
    for i, mode in enumerate(modes):
        print("expansion", i, mode, flush=True)
        try:
            cache = {}
            result = fn(*args, **common, **mode, cache_capture=cache)
            if i == 0:
                base = result, cache
            else:
                if base is None:
                    raise AssertionError("Missing expanded reference")
                torch.testing.assert_close(cache["cache"], base[1]["cache"], rtol=0, atol=0)
                if fn is narrow:
                    torch.testing.assert_close(cache["projections"], base[1]["projections"], rtol=0, atol=0)
                torch.testing.assert_close(result, base[0], rtol=0, atol=0)
            print("exact expansion", i, flush=True)
        except AssertionError as exc:
            failures.append((i, mode, str(exc)))
            print("expansion failure", i, str(exc), flush=True)


def decode(
    mesh,
    checkpoint,
    directory,
    failures,
    large,
    small,
    plain,
    ninth_bit,
    offset_kv,
    physical,
    carry=False,
    heads=False,
    saturate=False,
):
    common = {k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")}
    common.update(fast=True, teams=True, pipeline=True, dual=True, grouped_prologue=True, timing=True, repeated=True)
    cases = ((0, 2048, 1), (5, 4096, 16), (5, 32768, 1))
    if heads:
        cases += ((0, 2048, 16), (5, 4096, 4), (5, 32768, 16))
    if large:
        cases += ((5, 128, 1),)
    width = ("INK_WIDE_BYTES",)
    both = (*width, "INK_PIPE_BYTES")
    first = (*HEADS, "INK_TINY_HEADS")
    vector = (*VECTOR, "INK_TINY_HEADS")
    native = (*vector, "INK_HALF_RNE", "INK_ALIGNED_HALF_RNE")
    cache = (*native, "INK_HEAD_CACHE")
    cached_dense = (*cache, "INK_DENSE_HEADS")
    for visit, pos, batch in cases:
        edge = visit == 5 and pos == 128
        full_sweep = batch == 1 and not edge
        args = mesh, checkpoint, directory / "short", visit, [pos] * batch, True
        print("decode case", visit, pos, batch, flush=True)
        modes = [dict(extra=BASE + ALIGNED, byte_reference=True)] if not plain else [dict(extra=BASE + ALIGNED)]
        if not plain:
            choices = ((), width, both) if full_sweep else (both,)
            for options in choices:
                modes.append(dict(extra=BASE + ALIGNED + options, byte_kv=True))
        if small:
            variants = (first, vector, native, cache, cached_dense) if full_sweep else (first, cached_dense)
            for variant in variants:
                modes.append(dict(extra=BASE + variant + (() if plain else both), byte_kv=not plain))
        if carry:
            modes = [modes[0]]
            for variant in (ALIGNED, cached_dense):
                for options in (both, ("INK_PIPE_BYTES", "INK_CARRY_BYTES"), (*both, "INK_CARRY_BYTES")):
                    modes.append(dict(extra=BASE + variant + options, byte_kv=True))
        if heads:
            # Use exactly the same uncompressed reference for the two
            # layouts. Both use the production non-row-MOP head kernel.
            modes = []
            for compact in (False, True):
                extras = (*both, "INK_CARRY_BYTES") if compact else ()
                for opts in ((), ("INK_HEAD_LOOP",), ("INK_REL_AHEAD",), ("INK_HEAD_LOOP", "INK_REL_AHEAD")):
                    modes.append(
                        dict(extra=BASE + cached_dense + extras + opts, byte_kv=compact, byte_reference=not compact)
                    )
            if saturate:
                control = modes[4]
                test = dict(control, extra=control["extra"] + ("INK_SAT_BYTES",))
                modes = [modes[0], control, test]
        compare(
            narrow,
            args,
            modes,
            dict(
                **common,
                final_page_start=edge,
                correction_physical=edge and physical,
                ninth_bit=ninth_bit,
                offset_kv=offset_kv,
            ),
            failures,
        )


def prefill(mesh, checkpoint, directory, failures, cross, ninth_bit, offset_kv, physical):
    cases = [(5, False), (0, False)]
    if physical:
        cases.append((5, True))
    for visit, edge in cases:
        data = torch.load(
            directory / "prefill_34816" / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        print("prefill case", visit, flush=True)
        args = mesh, checkpoint, data, visit, 128 if edge else 32768, 512
        modes = [dict(byte_reference=True)]
        combos = (("wide", "pipe"),) if edge else ((), ("wide",), ("wide", "pipe"))
        for opts in combos:
            modes.append(dict(byte_kv=True, byte_options=opts))
        options = OPTIONS + (("tile", "bias", "fold", "cross") if cross else ())
        common = dict(
            **CONTROL,
            profile=True,
            repeats=8,
            tail=edge,
            correction_physical=edge,
            ninth_bit=ninth_bit,
            offset_kv=offset_kv,
            precise_tau=True,
            float_options=options,
        )
        compare(wide, args, modes, common, failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--heads", action="store_true")
    parser.add_argument("--saturate", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--ninth-bit", action="store_true")
    parser.add_argument("--offset-kv", action="store_true")
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    if args.saturate and not args.heads:
        parser.error("Use --saturate with --heads")
    if args.heads and (
        args.carry or args.small or args.plain or not (args.narrow and args.ninth_bit and args.offset_kv)
    ):
        parser.error("--heads needs --narrow --ninth-bit --offset-kv without other variants")
    if args.carry and not (args.narrow and args.ninth_bit and args.offset_kv and not args.plain):
        parser.error("--carry requires --narrow --offset-kv --ninth-bit")
    if args.physical and args.plain:
        parser.error("--physical measures correction formats")
    if args.physical:
        args.large = True
    if (args.ninth_bit or args.offset_kv) and args.plain:
        parser.error("The correction format requires compact measurements")
    if args.narrow and args.wide:
        parser.error("Use neither switch to measure both paths")
    if args.plain and not (args.small and args.narrow):
        parser.error("--plain compares only --small --narrow controls")
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    failures = []
    try:
        if not args.wide:
            decode(
                mesh,
                checkpoint,
                directory,
                failures,
                args.large,
                args.small,
                args.plain,
                args.ninth_bit,
                args.offset_kv,
                args.physical,
                args.carry,
                args.heads,
                args.saturate,
            )
        if not args.narrow:
            prefill(mesh, checkpoint, directory, failures, args.cross, args.ninth_bit, args.offset_kv, args.physical)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
