# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolated B1 diagnostic. Compare raw rank outputs and router records before considering timing."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .precision_probe import check
from .probe import validate_grid


def schedules(mode):
    common = "ROUTE+SINGLE+BLOCK+GROUP"
    if mode == "folded":
        pair = common + "+FOLD_PAIR"
        one = pair + "+FOLD_ACT+FOLD_ONE"
        return (
            pair,
            pair + "+B1_CAST",
            one,
            one + "+ONE_SEND",
            one + "+B1_CAST",
            one + "+ONE_SPLIT",
            one + "+ONE_SPLIT+B1_CAST",
            pair,
        )
    if mode == "ordered":
        cached = common + "+CACHE+AHEAD"
        return (
            cached,
            cached + "+B1_CAST",
            cached + "+CACHE_LINE",
            cached + "+CACHE_LINE+B1_CAST",
            cached + "+CACHE_PAIR+CACHE_LINE",
            cached + "+CACHE_PAIR+CACHE_LINE+B1_CAST",
            cached,
        )
    if mode == "ordinary":
        return (common, common + "+PUSH", common + "+B1_CAST", common)
    raise ValueError(mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--modes", choices=("folded", "ordered", "ordinary"), nargs="+", default=("folded", "ordered", "ordinary")
    )
    p.add_argument("--visits", nargs="+", type=int, default=(0, 5, 18, 23, 47))
    p.add_argument(
        "--unsigned", action="store_true", help="Run the unsigned TP control instead of odd-rank W2 negation"
    )
    args = p.parse_args()
    root = Path(os.environ["TT_METAL_HOME"])
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    ckpt = Checkpoint(
        root.parent
        / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
    )
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1328 * 1024, l1_small_size=4096, trace_region_size=33554432
    )
    try:
        validate_grid(mesh, root)
        for visit in args.visits:
            for mode in args.modes:
                print("B1 expert comparison", visit, mode, "signed", not args.unsigned, flush=True)
                check(
                    mesh,
                    golden,
                    ckpt,
                    visit,
                    ("XA",),
                    schedules(mode),
                    precise_situ=True,
                    precise_norm=True,
                    batches=(1,),
                    planes=1 if mode == "ordinary" else 8,
                    route_planes=8,
                    route_sum=True,
                    fold=mode == "folded",
                    signed_down=not args.unsigned,
                )
                print("B1 exact", visit, mode, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
