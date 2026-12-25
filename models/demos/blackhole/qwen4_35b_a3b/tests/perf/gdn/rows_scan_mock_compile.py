# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Cold JIT compile of the TP4 Qwen4 row scan on the MOCK device, never on silicon.

Run one geometry per process, for example::

    python rows_scan_mock_compile.py --lanes 4 --rows 8
    python rows_scan_mock_compile.py --lanes 8 --rows 4

The mock cluster descriptor is installed before ``import ttnn`` and visible real
devices are unset.  A private cache makes each invocation cold.  The generic op
is enqueued only to compile its three kernels; mock programs do not execute and
this test says nothing about numerical behaviour or timing.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.environ.get(
    "GS_MOCK_DESC",
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml",
)
os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ["QWEN4_GDN_ROWS_SCAN"] = "1"

ap = argparse.ArgumentParser()
ap.add_argument("--lanes", type=int, required=True, choices=(4, 8))
ap.add_argument("--rows", type=int, required=True, choices=(4, 8))
ap.add_argument("--cache", default=None)
args = ap.parse_args()
os.environ["TT_METAL_CACHE"] = args.cache or tempfile.mkdtemp(prefix=f"rows_scan_b{args.lanes}_r{args.rows}_")
assert os.path.isfile(os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"]), "a mock cluster descriptor is required"

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_rows_scan as scan  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402


def main():
    scan.check_rows(args.lanes, args.rows)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    up = lambda t, dt, mem=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(  # noqa: E731
        t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep
    )
    weights = H.make_layer(7)
    taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
    constants = gs.constant_tiles(
        mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
    )
    tap_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG) for i in range(4)]
    norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
    projected = up(torch.zeros(1, 1, 32, gs.PROJECTION_WIDTH), ttnn.bfloat16)
    history = [up(torch.zeros(1, 1, args.lanes, D.QKV_WIDTH), ttnn.bfloat16) for _ in range(3)]
    writes = [up(torch.zeros(1, 1, args.lanes, D.QKV_WIDTH), ttnn.bfloat16) for _ in range(args.rows)]
    state = gdn_p3.alloc_state(mesh, args.lanes)
    snaps = [gdn_p3.alloc_state(mesh, args.lanes) for _ in range(args.rows - 1)]
    out = fp.allocate((1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    scan.run(
        projected,
        history,
        writes,
        tap_dev,
        constants,
        norm_dev,
        state,
        snaps,
        out,
        lanes=args.lanes,
        rows=args.rows,
    )
    print(
        f"COMPILED B={args.lanes} R={args.rows} cb_bytes={scan.l1_bytes(args.rows)} "
        f"margin={scan.MODEL_L1_BUDGET - scan.l1_bytes(args.rows)} cache={os.environ['TT_METAL_CACHE']}",
        flush=True,
    )
    os._exit(0)  # Mock teardown can hang after programs that intentionally never ran.


if __name__ == "__main__":
    main()
