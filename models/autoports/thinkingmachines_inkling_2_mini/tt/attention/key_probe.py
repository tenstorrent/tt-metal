# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare expanded, SAT and assisted K reads on the isolated paired global path."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .control_speed import CONTROL
from .decode_speed import BASE, VECTOR
from .probe import check

CASES = {
    "4k": [4096],
    "32k": [32768],
    "1m": [128],  # physical_table repeats the immutable prefix over 8,192 addresses
    "short": [128],
    "ragged": [0, 1, 127, 128, 255, 256, 383, 384, 511, 578, -1, 3, -1, 257, 513, -1],
    "idle": [-1] * 16,
    "16x32k": [32768] * 16,
}
HEADS = (
    *BASE,
    *VECTOR,
    "INK_TINY_HEADS",
    "INK_HALF_RNE",
    "INK_ALIGNED_HALF_RNE",
    "INK_HEAD_CACHE",
    "INK_DENSE_HEADS",
    "INK_HEAD_SHORT",
)
COMPACT = (*HEADS, "INK_WIDE_BYTES", "INK_PIPE_BYTES", "INK_CARRY_BYTES", "INK_SAT_BYTES")


def compare(mesh, checkpoint, directory, name):
    tokens = CASES[name]
    edge = name == "1m"
    timed = name not in ("idle", "ragged")
    opts = {k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")}
    opts.update(
        fast=True,
        teams=True,
        pipeline=True,
        dual=True,
        grouped_prologue=True,
        timing=timed,
        repeated=timed,
        final_page_start=edge,
        correction_physical=edge,
        ninth_bit=True,
        offset_kv=True,
    )
    reference = None
    us = {}
    for mode, switch in (("expanded", None), ("sat", None), ("standby", False), ("active", True)):
        print("key probe", name, mode, flush=True)
        words = {"words": True}
        compact = mode != "expanded"
        output = check(
            mesh,
            checkpoint,
            directory,
            5,
            tokens,
            True,
            **opts,
            extra=COMPACT if compact else HEADS,
            byte_kv=compact,
            byte_reference=not compact,
            key_mode=switch,
            cache_capture=words,
        )
        if name == "idle":
            assert output is None
        else:
            vectors, context = output
            words["projection_fp32"] = vectors.contiguous().view(torch.int32)
            words["sum_fp32"] = context.contiguous().view(torch.int32)
        if timed:
            us[mode] = words.pop("us")
        del words["words"]
        if reference is not None:
            for field, expected in reference.items():
                torch.testing.assert_close(words[field], expected, rtol=0, atol=0, msg=lambda s: f"{field} {s}")
        if switch is None:
            # After comparing SAT against the expanded control also require
            # the physical six-plane words in both helper configurations.
            reference = words
        print("exact key probe", name, mode, sorted(words), flush=True)
    if timed:
        print("key timings us", name, us, flush=True)
        print(
            "key saved us",
            name,
            "sat-active",
            us["sat"] - us["active"],
            "standby-active",
            us["standby"] - us["active"],
            "four visits",
            4 * (us["sat"] - us["active"]),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["4k", "32k", "1m", "ragged", "idle"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for name in args.cases:
            compare(mesh, checkpoint, directory, name)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
