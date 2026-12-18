# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate the paired precision control at fixed QKV projections."""

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_prefill import check as prefill
from .half_probe import run as half_check
from .probe import check as decode


def test_visit(mesh, checkpoint, directory, visit):
    data = torch.load(directory / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu")
    common = dict(
        fixed=True,
        fp16_kv=True,
        low_wo=True,
        paired=True,
        low_rel=True,
        low_gate=True,
        poly_exp=True,
        precise_history=True,
        float_ring=True,
    )
    control = dict(common, float_attn=True)
    args = mesh, checkpoint, data, visit
    for start, valid in ((0, 128), (125, 47), (0, 512)):
        if valid == 512:
            print("ordinary BF16 pair", visit, start, valid, flush=True)
            prefill(*args, start, valid, wide=True, dynamic=True, **common)
        print("paired half", visit, start, valid, flush=True)
        full = prefill(*args, start, valid, wide=True, dynamic=True, dense=True, **control)
        serial = prefill(*args, start, valid, **control)
        torch.testing.assert_close(full, serial, rtol=0, atol=0)
        print("serial and wide identical", visit, start, valid, flush=True)
    args = mesh, checkpoint, directory, visit
    fast = dict(
        control,
        fast=True,
        teams=True,
        pipeline=True,
        dual=True,
        grouped_prologue=True,
        extra=("INK_COMBINE_FOUR", "INK_CONTEXT_RNE", "INK_NEW_PARTIAL", "INK_EARLY_PAD"),
    )
    tokens = [0, 1, 2, 3, 127, 128, 129, 255, 256, 257, 383, 384, 385, 509, 510, 511]
    print("ordinary four-product half decode", visit, flush=True)
    decode(*args, tokens, True, **(fast | dict(extra=(*fast["extra"], "INK_UNSPLIT_QK"))))
    print("paired decode", visit, flush=True)
    batch = decode(*args, tokens, True, **fast)
    for i in (0, 4, 5, 8, 15):
        # Match the B16 projection GEMM. A host GEMV uses a different FP32 reduction order.
        solo = decode(*args, [tokens[i]], True, repeated=True, **fast)
        for v, b in zip(solo, batch, strict=True):
            torch.testing.assert_close(v, b[..., i : i + 1, :], rtol=0, atol=0)
        print("B1 and B16 identical", visit, tokens[i], flush=True)
    # Only the first position has no prior device-generated cache, so
    # every input to all three schedules is identical here.
    torch.testing.assert_close(full[0], batch[1][0], rtol=0, atol=0)
    print("first position identical across all schedules", visit, flush=True)


def main():
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    errors = []
    try:
        try:
            half_check(mesh, rounded_rhs=True, per_block=True)
        except AssertionError as err:
            print("ordinary half GEMM failed", repr(err), flush=True)
            errors.append(("ordinary half GEMM", repr(err)))
        for visit in (0, 5):
            try:
                test_visit(mesh, checkpoint, directory, visit)
            except AssertionError as err:
                print("visit failed", visit, repr(err), flush=True)
                errors.append((visit, repr(err)))
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if errors:
        raise AssertionError(errors)


if __name__ == "__main__":
    main()
