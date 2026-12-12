# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for k:reduce_scatter_minimal_async_line_reduction_*: the real reduce_scatter_minimal_async on a
2x2 mesh (FABRIC_1D), as the Wan DiT calls it (models/tt_dit CCLManager, Linear topology, num_links 2, reduce over
mesh axis 1 = the tp axis, scatter dim 3), so the line program factory and its reduction kernel run exactly as traced.
A = TT_LLK2 unset (1.0 line_reduction.cpp), B = TT_LLK2=1 (the factory selects tt_metal/tt-llk/llk2/kernels/
line_reduction.cpp). Every device holds different seeded data; the outputs of all four devices are compared.

Usage: TTSIM_FAST_DISPATCH=1 tools/llk2_regen/ttsim_env.sh bh_x4 -- \
         python tools/llk2_regen/compare/compare.py kernel --mesh 2x2 --fabric FABRIC_1D \
         --case tools/llk2_regen/compare/cases/line_reduction.py:v1_f264b95c --out r.json

Variants (kernels.json; the factory keys a variant by its CT args and compute config, and rows are a run-time count
(runtime_rows = 1), so a reduced row count is the same variant):
  v1_f264b95c   bf16, persistent ping-pong buffers, per device [1,1,rows,5120] -> [1,1,rows,2560]
                (traced rows 16384; G = 8, slice_Wt = 80)
  v2_9436ab6d   fp32 (fp32 Dest by default for fp32 input), no persistent buffers, [1,1,1,30720] -> [1,1,1,15360]
                (traced; G = 4, slice_Wt = 480)
  v3_dce9aabe   bf16, persistent buffers, [1,1,512,4096] -> [1,1,512,2048] (traced; G = 8, slice_Wt = 64)
  v1_full       v1 at the traced rows (16384)
  v1_ragged     v1 with rows 32: 80 pages per output slice over the workers leaves a last step of n < 8 tiles
  neg_perturb   v3, but B's input has one element changed (LR_NEG_PERTURB=1 in B's env): must fail
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

MESH_AXIS = 1  # Wan 2x2: sp_axis 0, tp_axis 1
NUM_LINKS = 2


def _manager(mesh):
    root = os.environ.get("TT_METAL_HOME") or os.getcwd()
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.tt_dit.parallel.manager import CCLManager

    return CCLManager(mesh, num_links=NUM_LINKS, topology=ttnn.Topology.Linear)


def _rs_case(mesh, seed, shape, dtype, persistent, name, perturb_env=None):
    rows, cols = tuple(mesh.shape)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    per_dev = torch.stack(
        [
            generate({"shape": list(shape), "dist": "activation", "dtype": str(torch_dtype).split(".")[1]}, seed, i)
            .reshape(shape)
            .to(torch_dtype)
            for i in range(rows * cols)
        ]
    ).reshape(rows, cols, *shape[-2:])
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1))

    def upload(t):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)

    tt_in = upload(per_dev)
    tt_in_perturbed = None
    if perturb_env:
        bad = per_dev.clone()
        bad[0, 0, 0, 0] += 1.0
        tt_in_perturbed = upload(bad)
    ccl = _manager(mesh)

    def launch():
        x = tt_in_perturbed if (perturb_env and os.environ.get(perturb_env) == "1") else tt_in
        return ccl.reduce_scatter(x, dim=3, mesh_axis=MESH_AXIS, use_persistent_buffer=persistent)

    def run():
        out = launch()
        ttnn.synchronize_device(mesh)
        res = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
        return res

    full_w = shape[-1]
    return {
        "run": run,
        "launch": launch,
        "meta": {
            "op": "ReduceScatterMinimalAsyncDeviceOperation",
            "variant": name,
            "per_device_input": list(shape),
            "per_device_output": list(shape[:-1]) + [full_w // cols],
            "dtype": str(dtype),
            "persistent_buffers": persistent,
            "mesh": [rows, cols],
            "mesh_axis": MESH_AXIS,
            "num_links": NUM_LINKS,
            "topology": "Linear",
        },
        "tolerance_class": "eltwise_fpu",
    }


def v1_f264b95c(mesh, seed, rows=512):
    return _rs_case(
        mesh, seed, [1, 1, rows, 5120], ttnn.bfloat16, True, "reduce_scatter_minimal_async_line_reduction_f264b95c"
    )


def v1_full(mesh, seed):
    return v1_f264b95c(mesh, seed, rows=16384)


def v1_ragged(mesh, seed):
    return v1_f264b95c(mesh, seed, rows=32)


def v2_9436ab6d(mesh, seed):
    return _rs_case(
        mesh, seed, [1, 1, 1, 30720], ttnn.float32, False, "reduce_scatter_minimal_async_line_reduction_9436ab6d"
    )


def v3_dce9aabe(mesh, seed):
    return _rs_case(
        mesh, seed, [1, 1, 512, 4096], ttnn.bfloat16, True, "reduce_scatter_minimal_async_line_reduction_dce9aabe"
    )


def neg_perturb(mesh, seed):
    return _rs_case(
        mesh,
        seed,
        [1, 1, 512, 4096],
        ttnn.bfloat16,
        True,
        "reduce_scatter_minimal_async_line_reduction_dce9aabe (negative control)",
        perturb_env="LR_NEG_PERTURB",
    )
