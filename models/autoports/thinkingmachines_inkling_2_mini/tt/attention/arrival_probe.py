# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise isolated SDPA and arrivals independently from the decoder."""

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from .byte_speed import compare
from .control_speed import CONTROL
from .decode_speed import BASE, VECTOR
from .probe import check


def exercise(mesh):
    directory = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short"
    checkpoint = Checkpoint(CHECKPOINT)
    opts = {k: v for k, v in CONTROL.items() if k not in ("wide", "dynamic", "dense")}
    opts.update(fast=True, teams=True, pipeline=True, dual=True, grouped_prologue=True, timing=True, repeated=True)
    selected = (
        BASE
        + VECTOR
        + (
            "INK_HEAD_SHORT",
            "INK_TINY_HEADS",
            "INK_HALF_RNE",
            "INK_ALIGNED_HALF_RNE",
            "INK_HEAD_CACHE",
            "INK_DENSE_HEADS",
        )
    )
    failures = []
    schedules = ((), ("INK_HEAD_ARRIVAL",), ("INK_HEAD_ARRIVAL", "INK_HEAD_SEND"))
    for visit, pos, rows in (
        (0, 128, 1),
        (0, 2048, 1),
        (5, 32768, 1),
        (5, 4096, 2),
        (0, 2048, 2),
        (5, 4096, 16),
    ):
        print("arrival", visit, pos, rows, flush=True)
        modes = [dict(extra=selected + flags, clocks=rows == 1) for flags in schedules]
        compare(check, (mesh, checkpoint, directory, visit, [pos] * rows, True), modes, opts, failures)
    if failures:
        raise AssertionError(failures)


if __name__ == "__main__":
    torch.set_num_threads(1)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1328 * 1024, trace_region_size=33554432
    )
    try:
        exercise(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
