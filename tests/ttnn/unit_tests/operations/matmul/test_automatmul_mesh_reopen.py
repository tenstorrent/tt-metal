# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GCL4: the package's weight caches (_RAW for matmul / linear, _CCL_RAW for the collectives) are keyed on the mesh's
own id (MeshDevice::id(), never reused). They were keyed on the Python mesh object's id(), which CPython reuses: after a
mesh was closed and another opened, a same-spec weight hit the closed mesh's wrapped weight and the call raised
"this collective weight was prepared on mesh 6, the input is on mesh 13" (REL2, exabox 291754 / 291817).

The test opens a mesh, calls matmul, all_gather_matmul and matmul_reduce_scatter with ttnn weights, closes the mesh,
opens another and makes the same calls with same-spec weights, three times. Each call must succeed and be right; the
cache entries are the new mesh's. It opens its own meshes (no fixture): run it in its own process."""
import gc
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole


def _galaxy():
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


GLX = _galaxy()
R, C = (8, 4) if GLX else (1, 4)
pytestmark = [
    pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole"),
    pytest.mark.skipif(ttnn.get_num_devices() < 4, reason="needs QB2's (1, 4) ring or a Galaxy"),
]


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def per_die(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


@pytest.mark.timeout(1200)
def test_mesh_reopen_same_spec_weights():
    from ttnn._experimental import automatmul as amm

    axis = 1
    n = C
    S, K, Nn, Kr, N = 128, 1024, 512, 512, 1024
    fab = ttnn.FabricConfig.FABRIC_1D_RING if GLX else ttnn.FabricConfig.FABRIC_1D
    ids = []
    for rnd in range(3):
        ttnn.set_fabric_config(fab)
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(R, C), l1_small_size=24576)
        try:
            ids.append(mesh.id())
            torch.manual_seed(rnd)
            rep = ttnn.ReplicateTensorToMesh(mesh)
            # matmul / linear with a raw weight (_RAW)
            a = torch.randn(1, 1, 64, K)
            wm = torch.randn(K, 256) / math.sqrt(K)
            ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            tw = ttnn.from_torch(wm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            y = amm.matmul(ta, tw)
            ref = a.reshape(64, K) @ wm
            for d, g in enumerate(per_die(y)):
                assert pcc(g.reshape(64, 256), ref) > 0.999, f"round {rnd} matmul die {d}"
            assert amm._raw_key(tw, "HiFi2")[0] == ("mesh", mesh.id())
            # all_gather_matmul with a ttnn weight read in place (_CCL_RAW): x [S, K / n] per die, the same W everywhere
            xs = torch.randn(R * C, 1, S, K // n) * 0.5
            x = ttnn.from_torch(xs, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            W = torch.randn(K, Nn) / math.sqrt(K)
            tW = ttnn.from_torch(W, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            Wd = per_die(tW)[0].reshape(K, Nn)
            yag = amm.all_gather_matmul(x, tW, cluster_axis=axis)
            cw, _ = amm._ccl_weight(tW, "ag", cluster_axis=axis)
            for d, g in enumerate(per_die(yag)):
                row = d // C
                f = torch.cat([xs[row * C + r].reshape(S, K // n) for r in range(C)], dim=-1)
                assert pcc(g.reshape(S, Nn), f @ Wd) > 0.998, f"round {rnd} all_gather_matmul die {d}"
            # matmul_reduce_scatter with a ttnn weight
            xr = torch.randn(R * C, 1, S, Kr) * 0.5
            txr = ttnn.from_torch(xr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            Wr = torch.randn(Kr, N) / math.sqrt(Kr * n)
            tWr = ttnn.from_torch(Wr, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            Wrd = per_die(tWr)[0].reshape(Kr, N)
            yrs = amm.matmul_reduce_scatter(txr, tWr, cluster_axis=axis)
            Nb = N // n
            for d, g in enumerate(per_die(yrs)):
                row, r = d // C, d % C
                tot = sum(xr[row * C + q].reshape(S, Kr) @ Wrd for q in range(C))
                assert pcc(g.reshape(S, Nb), tot[:, r * Nb:(r + 1) * Nb]) > 0.998, f"round {rnd} RS die {d}"
            for t in (ta, tw, y, x, tW, yag, txr, tWr, yrs):
                ttnn.deallocate(t)
            del cw
        finally:
            ttnn.close_mesh_device(mesh)
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            del mesh
            gc.collect()  # (the next mesh object may now take the closed one's Python id)
    assert len(set(ids)) == len(ids), f"mesh ids reused: {ids}"
