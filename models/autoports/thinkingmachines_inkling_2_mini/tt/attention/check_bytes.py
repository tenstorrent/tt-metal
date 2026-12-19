# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate byte cache words, live updates, page crossings and repeated-page timing."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_prefill import check as wide
from .control_speed import CONTROL
from .decode_speed import ALIGNED, BASE
from .probe import check as narrow

OPTIONS = ("cache", "store", "aligned", "exp8", "cast", "mop", "double", "rel", "ahead")


def compare(fn, *args, **kwargs):
    # The expanded reference uses the same signed correction rule during
    # construction and normal FP16 page reads at attention. The compact
    # path must agree on every live word, including new writes.
    expected, observed = {}, {}
    streamed = kwargs.pop("streamed", False)
    compact = kwargs.copy()
    if streamed:
        if fn is narrow:
            compact["extra"] = (*compact["extra"], "INK_WIDE_BYTES", "INK_PIPE_BYTES")
        else:
            compact["byte_options"] = ("wide", "pipe")
    print("expanded correction", flush=True)
    baseline = fn(*args, **kwargs, byte_reference=True, cache_capture=expected)
    print("compact correction", flush=True)
    result = fn(*args, **compact, byte_kv=True, cache_capture=observed)
    torch.testing.assert_close(observed["cache"], expected["cache"], atol=0, rtol=0)
    if fn is narrow:
        torch.testing.assert_close(observed["projections"], expected["projections"], atol=0, rtol=0)
    torch.testing.assert_close(result, baseline, atol=0, rtol=0)
    print("exact cache and output", flush=True)
    return result


def validate(mesh, checkpoint, directory, visit, options, extra, failures, timing, ninth_bit, offset_kv, streamed):
    short = torch.load(directory / "short" / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    decode = dict(
        **{k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")},
        fast=True,
        teams=True,
        pipeline=True,
        dual=True,
        grouped_prologue=True,
        extra=BASE + extra,
        ninth_bit=ninth_bit,
        offset_kv=offset_kv,
        streamed=streamed,
    )
    prefill = dict(
        **CONTROL, float_options=options, precise_tau=True, ninth_bit=ninth_bit, offset_kv=offset_kv, streamed=streamed
    )
    args = mesh, checkpoint, directory / "short", visit
    inputs = mesh, checkpoint, short, visit

    def batch():
        members = [0, 1, 127, 128, 129, 255, -1, 256, 383, 384, 385, 511, 512, 513, 577, 578]
        compare(narrow, *args, members, True, **decode)

    def point():
        suffix = dict(last_position=True, edge_pages=65) if visit == 5 else {}
        context = compare(wide, *inputs, 255, 1, **prefill, **suffix)
        for batch in (1, 16) if visit == 5 else (1,):
            _, result = compare(narrow, *args, [255] * batch, True, **decode, **suffix)
            torch.testing.assert_close(result, context[:1].expand_as(result), atol=0, rtol=0)
            print("exact compact point", visit, batch, flush=True)

    tasks = [
        ("point", point),
        ("batch", batch),
        ("cold", lambda: compare(wide, *inputs, 0, 128, **prefill)),
        ("resume", lambda: compare(wide, *inputs, 125, 47, **prefill)),
    ]
    if timing:
        data = torch.load(
            directory / "prefill_34816" / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        tasks += [
            (
                "timed solo",
                lambda: compare(
                    narrow, *args, [32768 if visit == 5 else 2048], True, **decode, timing=True, repeated=True
                ),
            ),
            (
                "timed wide",
                lambda: compare(wide, mesh, checkpoint, data, visit, 32768, 512, **prefill, profile=True, repeats=8),
            ),
        ]
    for name, task in tasks:
        print("byte check", visit, name, flush=True)
        try:
            task()
        except AssertionError as exc:
            failures.append((visit, name, str(exc)))
            print("byte failure", visit, name, str(exc), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--ninth-bit", action="store_true")
    parser.add_argument("--compare-bits", action="store_true")
    parser.add_argument("--offset-kv", action="store_true")
    parser.add_argument("--streamed", action="store_true")
    parser.add_argument("--also-offset", action="store_true")
    args = parser.parse_args()
    if args.also_offset and args.offset_kv:
        parser.error("--also-offset already includes the offset format")
    if args.compare_bits and args.ninth_bit:
        parser.error("--compare-bits includes --ninth-bit")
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
        options = OPTIONS + (("tile", "bias", "fold", "cross") if args.cross else ())
        extra = ("INK_HEAD_PLANES", "INK_TINY_HEADS") if args.tiny else ALIGNED
        widths = (False, True) if args.compare_bits else (args.ninth_bit,)
        cases = [(bits, args.offset_kv) for bits in widths]
        if args.also_offset:
            cases.append((True, True))
        for ninth, offset in cases:
            print("correction bits", 9 if ninth else 8, "offset", offset, "streamed", args.streamed, flush=True)
            for visit in (5, 0):
                validate(
                    mesh,
                    checkpoint,
                    directory,
                    visit,
                    options,
                    extra,
                    failures,
                    args.timing,
                    ninth,
                    offset,
                    args.streamed,
                )
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
