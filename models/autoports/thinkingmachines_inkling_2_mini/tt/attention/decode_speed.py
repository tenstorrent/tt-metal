# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare narrow high-product schedules with and without row masking."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .control_speed import CONTROL
from .control_speed import compare as compare_wide
from .probe import check

BASE = ("INK_PRECISE_TAU", "INK_CONTEXT_RNE", "INK_COMBINE_FOUR", "INK_NEW_PARTIAL", "INK_EARLY_PAD")
HEADS = ("INK_HEAD_PLANES",)
VECTOR = (*HEADS, "INK_HEAD_VECTOR")
MOP = (*VECTOR, "INK_TYPED_PLANES")
ALIGNED = (*MOP, "INK_HALF_RNE", "INK_ALIGNED_HALF_RNE")


def compare(mesh, checkpoint, directory, failures, tiny):
    common = {k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")}
    common.update(timing=True, repeated=True, fast=True, teams=True, pipeline=True, dual=True, grouped_prologue=True)
    for visit, position in ((0, 128), (0, 2048), (5, 4096), (5, 32768)):
        batches = (1, 16) if position in (2048, 4096) else (1,)
        original = None
        for batch in batches:
            sweep = batch == 1 and position in (2048, 32768)
            modes = ((), HEADS, VECTOR, MOP, ALIGNED) if sweep else ((), ALIGNED)
            if tiny:
                compact = (*ALIGNED, "INK_TINY_HEADS")
                old_compact = (*HEADS, "INK_TINY_HEADS")
                modes = ((), ALIGNED, old_compact, compact) if sweep else ((), compact)
            for flags in modes:
                print("paired schedule", visit, position, batch, flags, flush=True)
                try:
                    result = check(
                        mesh,
                        checkpoint,
                        directory,
                        visit,
                        [position] * batch,
                        True,
                        **common,
                        extra=BASE + flags,
                        clocks=sweep and (flags in ((), ALIGNED) or "INK_TINY_HEADS" in flags),
                    )
                    if original is None:
                        original = result
                    for base, out in zip(original, result, strict=True):
                        torch.testing.assert_close(out, base.expand_as(out), atol=0, rtol=0)
                    print("exact paired decode", visit, position, batch, flags, flush=True)
                except AssertionError as exc:
                    failures.append((visit, position, batch, flags, str(exc)))
                    print("failed paired decode", visit, position, batch, flags, str(exc), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inner", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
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
        compare(mesh, checkpoint, directory / "short", failures, args.tiny)
        if args.inner:
            for visit in (5, 0):
                data = torch.load(
                    directory / "prefill_34816" / f"layer_{visit:02d}.pt",
                    weights_only=True,
                    mmap=True,
                    map_location="cpu",
                )
                compare_wide(mesh, checkpoint, data, visit, 32768, failures, None, None, inner=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
