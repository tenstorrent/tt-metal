# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure ungated context error on 32 suffix rows as the global cache grows."""

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from .check_prefill import check


def compare(mesh, checkpoint, data, count):
    valid = 32
    end = count * 128
    start = end - valid
    contexts = {}
    for direct in ((), ("PV",), ("QK",), ("QK", "PV")):
        print("pages", count, "direct", direct, flush=True)
        check(
            mesh,
            checkpoint,
            data,
            5,
            start,
            valid,
            wide=True,
            fixed=True,
            dynamic=True,
            poly_exp=True,
            low_wo=True,
            low_gate=True,
            fp16_kv=True,
            low_rel=True,
            paired=True,
            precise_history=True,
            float_ring=True,
            float_attn=True,
            dense=True,
            contexts=contexts,
            direct=direct,
        )
    ref = data["context"][start:end].flatten(1)
    base = contexts[()]
    for name, value, target in (
        ("baseline", base, ref),
        ("PV contribution", base, contexts[("PV",)]),
        ("QK contribution", base, contexts[("QK",)]),
        ("both direct", contexts[("QK", "PV")], ref),
    ):
        err = (value - target).norm(dim=1) / target.norm(dim=1)
        gain = ((value - target) * target).sum() / target.square().sum()
        print(
            "context",
            count,
            name,
            "mean",
            float(err.mean()),
            "max",
            float(err.max()),
            "gain error",
            float(gain),
            flush=True,
        )
        assert torch.isfinite(err).all() and err.max() < 0.04 and gain.abs() < 0.015


def main():
    torch.set_num_threads(1)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    path = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/prefill_34816/layer_05.pt"
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for count in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            compare(mesh, checkpoint, data, count)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
