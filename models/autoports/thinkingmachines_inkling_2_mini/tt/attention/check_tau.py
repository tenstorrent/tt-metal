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
from .probe import check as decode


def compare(mesh, checkpoint, directory, gold, pages, options):
    # CPU GEMV supplies identical projection words to every schedule.
    print("position", pages * 128 - 1, "options", options, flush=True)
    base = check(
        mesh, checkpoint, gold, 5, edge.ROW, 1, **CONTROL, last_position=True, edge_pages=pages, precise_tau=True
    )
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--float-options", nargs="+", default=())
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    gold = torch.load(directory / "layer_05.pt", weights_only=True, map_location="cpu")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for pages in (64, 65, 128, 256, edge.PAGES):
            compare(mesh, checkpoint, directory, gold, pages, args.float_options)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
