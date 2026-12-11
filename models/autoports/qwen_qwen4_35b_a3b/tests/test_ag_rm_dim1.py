# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Probe: ttnn.all_gather of a ROW_MAJOR bf16 [1, H, n, 256] tensor on dim 1 (cluster_axis 1, Linear) as the QSA sparse
pair split uses it (tt/qsa_prefill.py _sparse_pair). Values encode (chip, head, row); every chip's gathered copy must
be chip-ordered and exact. Also the TILE -> ROW_MAJOR slice of q as built there."""

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def main():
    mesh = open_mesh()
    nd = mesh.get_num_devices()
    ok = True
    for H, n, lay in ((4, 8192, "rm"), (8, 4096, "rm"), (4, 8192, "tile_slice")):
        # value = chip * 1000 + head * 100 + (row % 97) / 4 (exact in bf16? keep small integers: chip*16 + head)
        t = torch.zeros(nd, H, n, 256)
        for c in range(nd):
            for h in range(H):
                t[c, h] = c * 16 + h + torch.arange(n).remainder(7).float()[:, None] * 0.25
        if lay == "tile_slice":
            big = torch.cat([t, torch.zeros(nd, H, 64, 256)], 2)  # q16-like TILE source, then slice + to RM
            src = ttnn.from_torch(
                big,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            x = ttnn.to_layout(ttnn.slice(src, (0, 0, 0, 0), (1, H, n, 256)), ttnn.ROW_MAJOR_LAYOUT)
        else:
            x = ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        g = ttnn.all_gather(x, 1, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        got = ttnn.to_torch(g, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()  # [nd, nd*H, n, 256]
        want = t.reshape(1, nd * H, n, 256)
        for c in range(nd):
            bad = (got[c] != want[0]).reshape(nd, H, n, 256).any(-1)  # [src chip, head, row]
            nb = bad.sum(-1)
            if bad.any():
                ok = False
                print(f"{lay} H {H} n {n} chip {c}: wrong rows per [src chip][head] {nb.tolist()}; first bad rows "
                      f"{[(s, int(bad[s].any(0).nonzero()[0])) for s in range(nd) if bad[s].any()]}", flush=True)  # fmt: skip
            else:
                print(f"{lay} H {H} n {n} chip {c}: exact", flush=True)
    print("PASS" if ok else "FAIL")
    close_mesh(mesh)


if __name__ == "__main__":
    main()
