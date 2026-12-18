# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate wide attention experiments against the original fixed schedule."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_prefill import check


def compare(mesh, checkpoint, data, visit, failures):
    # Unaligned starts include one straddled query tile, skip trace timing,
    # and exercise a previous update to each stripe on the global visit.
    start = 1281 if visit == 0 else 4609
    rows = 671  # Force reuse of the same gate and sink slot on a second task.
    print("stage baseline", visit, start, flush=True)
    common = dict(
        wide=True,
        fixed=True,
        dynamic=True,
        poly_exp=True,
        low_wo=True,
        low_gate=True,
        low_rel=True,
        precise_history=True,
        fp16_kv=True,
    )
    args = mesh, checkpoint, data, visit, start, rows
    baseline = check(*args, **common)
    exp = dict(dense=True, sfpu_exp=True)
    cast = dict(**exp, sfpu_cast=True, sfpu_shift=True)
    update = dict(**cast, sfpu_accum=True)
    cases = {
        "shared": dict(shared_pages=True),
        "masked": dict(**exp, sfpu_masked=True),
        "masked and cast": dict(**cast, sfpu_masked=True),
        "accum": update,
    }
    if visit:
        cases["resident"] = dict(**update, resident=True)
        cases["resident and shared"] = dict(**update, resident=True, shared_pages=True)
    for label, config in cases.items():
        print("stage", visit, label, flush=True)
        try:
            output = check(*args, **common, **config)
            torch.testing.assert_close(output, baseline, atol=0, rtol=0)
            print("exact", visit, label, flush=True)
        except AssertionError as failure:
            print("failed", visit, label, str(failure), flush=True)
            failures.append((visit, label, str(failure)))


def timing(mesh, checkpoint, data, failures):
    # One wave of 96 workers on a real 256-page physical prefix. Compare
    # every optional change with the ordinary fixed schedule.
    args = mesh, checkpoint, data, 5, 32768, 512
    common = dict(
        wide=True,
        fixed=True,
        dynamic=True,
        poly_exp=True,
        low_wo=True,
        low_gate=True,
        low_rel=True,
        precise_history=True,
        fp16_kv=True,
        profile=True,
    )
    base = dict(
        dense=True,
        sfpu_exp=True,
        sfpu_cast=True,
        sfpu_shift=True,
        sfpu_accum=True,
        sfpu_masked=True,
        resident=True,
        shared_pages=True,
    )
    rows = dict(fused_exp=True, row_softmax=True)
    cases = {
        "resident": {},
        "independent": dict(shared_pages=False),
        "fused": dict(fused_exp=True),
        "native": dict(native_pack=True),
        "twin": dict(twin_pv=True),
        "stable": dict(stable_pv=True),
        "row": rows,
        "row twin": dict(**rows, twin_pv=True),
        "row twin native": dict(**rows, twin_pv=True, native_pack=True),
        "four": dict(wide_four=True),
        "block K": dict(wide_block_k=True),
        "row twin four block K": dict(**rows, twin_pv=True, wide_four=True, wide_block_k=True),
        "fresh": dict(**rows, fresh=True),
        "bias": dict(**rows, fresh=True, bias_tiles=True),
        "split": dict(split_pages=True),
        "split row twin four block K": dict(**rows, twin_pv=True, wide_four=True, wide_block_k=True, split_pages=True),
    }
    print("timing baseline", flush=True)
    baseline = check(*args, **common)
    for label, changes in cases.items():
        print("timing", label, flush=True)
        try:
            output = check(*args, **common, **(base | changes))
            torch.testing.assert_close(output, baseline, atol=0, rtol=0)
            print("exact", label, flush=True)
        except AssertionError as failure:
            print("failed", label, str(failure), flush=True)
            failures.append((label, str(failure)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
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
        for visit in (5,) if args.timing else (0, 5):
            data = torch.load(directory / f"layer_{visit:02d}.pt", weights_only=True, mmap=True)
            if args.timing:
                timing(mesh, ckpt, data, failures)
            else:
                compare(mesh, ckpt, data, visit, failures)
    finally:
        ttnn.close_mesh_device(mesh)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
