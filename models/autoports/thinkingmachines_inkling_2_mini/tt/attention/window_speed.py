# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare K/V expansion by 256-page window with a complete paired control."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_bytes import OPTIONS
from .check_prefill import check
from .control_speed import CONTROL

TILED = (*OPTIONS, "tile", "bias", "fold", "cross")


def compare(mesh, checkpoint, gold, workspace, options, start, valid, *, physical=False):
    print("window check", start, valid, "physical", physical, options, flush=True)
    args = mesh, checkpoint, gold, 5, start, valid
    common = dict(
        **CONTROL, **options, precise_tau=True, tail=physical, correction_physical=physical, profile=True, repeats=8
    )
    expected = {}
    baseline = check(*args, **common, byte_reference=True, cache_capture=expected)
    observed = {}
    actual = check(
        *args, **common, byte_kv=True, byte_options=("wide", "pipe"), byte_workspace=workspace, cache_capture=observed
    )
    torch.testing.assert_close(observed["cache"], expected["cache"], rtol=0, atol=0)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    print("window exact", start, valid, physical, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--eight", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--stages", nargs="+", choices=("row", "defer", "staged", "native"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/prefill_34816"
    gold = torch.load(directory / "layer_05.pt", weights_only=True, mmap=True, map_location="cpu")
    options = dict(ninth_bit=not args.eight, offset_kv=not args.signed, float_options=TILED + tuple(args.stages or ()))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    failures = []
    try:
        workspace = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1024, 128, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cases = [(0, 512, False), (32768, 512, False), (32765, 2039, False), (32768, 2048, False)]
        if args.physical:
            cases.append((128, 512, True))
        for start, valid, physical in cases:
            try:
                compare(mesh, ckpt, gold, workspace, options, start, valid, physical=physical)
            except AssertionError as failure:
                failures.append((start, valid, physical, str(failure)))
                print("window failure", start, valid, physical, str(failure), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    main()
